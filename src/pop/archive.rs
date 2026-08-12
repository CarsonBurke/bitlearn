//! MAP-Elites behaviour archive — quality-diversity parent selection.
//!
//! # Why selection needed a second mode
//!
//! Rank selection fixed the *sampler* (see [`super::select`]) and the clock
//! plateau survived it, because the plateau is not a sampling problem: it is
//! **deception**. Getting from the byte-position marginal (5.78 bpb, a clock
//! that never reads the sensor) to the byte unigram (5.04) requires a
//! construction of several coordinated cells whose intermediate states score
//! *worse* than the clock — `examples/first_step.rs` measured that no
//! single-cell mutation rescues the `full_cp7` champion at all, and three runs
//! across three machine revisions all parked on the marginal family. Any
//! selection scheme that ranks on the objective, however well-tempered, starves
//! those intermediates every generation.
//!
//! MAP-Elites keeps organisms because they *behave differently*, not because
//! they score well: the population is binned by behaviour descriptors, each
//! occupied cell keeps its best-scoring organism, and parents are drawn
//! uniformly over occupied cells. A sensor-reading organism at 6.5 bpb keeps
//! re-earning its cell every generation so long as nothing better-scoring
//! shares the same behaviour — exactly the stepping stone a rank gate discards
//! — while *within* a cell the charged score still rules, so the objective is
//! not abandoned, it is localized. Ownership is per-generation, not tenure:
//! only the ctx axis is probe-fixed; the emit and description axes are read
//! off the rotating train window, so an organism can migrate cells and be
//! evicted by a stronger incumbent where it lands.
//!
//! Uniform-over-cells makes the realized effective parent count equal the
//! occupied-cell count — tens, one to two orders of magnitude below rank's
//! design value of ~1113 ([`super::select`]). That is not the old softmax
//! collapse returning: the softmax lottery was fatal because a lineage that
//! lost the draw *died*, so standing variation was re-rolled every generation.
//! Here an elite survives without being drawn at all — persistence is decoupled
//! from parent-draw multiplicity, which is the entire point of the archive.
//!
//! # Descriptors
//!
//! Three axes, all read off the evaluations the loop already runs:
//!
//! 1. **Mean emission width** (`n_pred / n_steps`, 12 bins): widths 1..8 get a
//!    bin each — the ladder's first rung is byte alignment, and an organism
//!    exploring `m = 3` must not compete with the byte-aligned incumbent —
//!    then octave bins to 168.
//! 2. **Causal cross-byte dependence** (8 bins): mean per-bit absolute
//!    prediction change between one fixed probe evaluated normally and with
//!    lag-8-and-older sensor history replaced by the absent marker. The newest
//!    truth is preserved so online learning itself is unchanged. Bin 0 is
//!    **exact** invariance; remaining bins are one decade of effect each.
//!    Deliberate blind spot: at a byte boundary `pos-1` is the previous byte's
//!    final bit, and remains as the update channel, so dependence used only on
//!    that one boundary prediction is not classified as cross-byte.
//! 3. **Description bits** (8 bins, log-spaced): parameter-count complexity,
//!    so a heavily parameterized organism and a minimal one both persist.
//!
//! The grid is 12 × 8 × 8 = 768 cells; in practice a population occupies tens
//! of them, so the archive adds ≤ a few percent to the eval batch.
//!
//! # The archive is re-scored every generation
//!
//! Elites are appended to the candidate batch and re-evaluated on the current
//! train window, and the archive is rebuilt from scratch from that batch. An
//! archive that kept stale scores would fill with window luck: the train
//! window rotates and its difficulty swings by more than most real
//! improvements (sd ~0.077 bpb, `examples/selection_snr.rs`), so a record set
//! on an easy window would be unbeatable on honest ones. Rebuilding makes
//! every incumbent-vs-challenger comparison same-window, at the price of
//! re-evaluating at most a few hundred genomes.

use std::collections::BTreeMap;

use rand::Rng;

use crate::fitness::AgentScore;

/// Mean-emission-width bins: 1..=8 one each, then octaves to the 168-bit max.
const EMIT_BINS: u8 = 12;
/// Normal-vs-causally-ablated sketch-distance bins.
const CTX_BINS: u8 = 8;
/// Description-bits bins: exact zero, then log-spaced.
const DESC_BINS: u8 = 8;

/// Total grid capacity — the hard ceiling on archive size and therefore on the
/// extra eval work the archive can ever add to a generation.
pub const GRID_CELLS: usize = EMIT_BINS as usize * CTX_BINS as usize * DESC_BINS as usize;

/// Behaviour-space cell key: `(emit bin, ctx bin, description bin)`.
pub type CellKey = (u8, u8, u8);

/// Bin a mean emission width (stream bits per step, `>= 1`).
fn emit_bin(mean_emit: f64) -> u8 {
    if !mean_emit.is_finite() || mean_emit < 1.0 {
        return 0;
    }
    let r = mean_emit.round();
    if r <= 8.0 {
        (r as u8).saturating_sub(1)
    } else if mean_emit <= 16.0 {
        8
    } else if mean_emit <= 32.0 {
        9
    } else if mean_emit <= 64.0 {
        10
    } else {
        11
    }
}

/// Bin a context-dependence distance. **Exact zero is its own bin**: equality
/// of the two sketches is exact invariance to removal of lag-8-and-older sensor
/// history (see [`crate::chem::sketch_weight`]), not a threshold. The discovery
/// readout remains score-based (see [`Archive::best_ctx_score`]).
///
/// `d` is the mean per-bit L1 distance, so it lives in `[0, 1]` independently
/// of probe length. A signed projection is deliberately insufficient here:
/// positive and negative prediction changes could cancel and falsely land a
/// causally dependent organism in the exact-zero bin. One decade per bin over
/// `1e-7..1` retains resolution near causal invariance.
///
/// Public because diagnostics (`examples/jump_probe.rs`) need "did the child
/// move up a ctx bin", which must mean exactly what the archive means by it.
pub fn ctx_bin(d: f64) -> u8 {
    if d.is_nan() || d <= 0.0 {
        return 0;
    }
    let b = (d.log10() + 7.0).floor();
    1 + (b.clamp(0.0, (CTX_BINS - 2) as f64) as u8)
}

/// Bin a description-bits total (log-spaced octave pairs).
fn desc_bin(bits: f64) -> u8 {
    if bits.is_nan() || bits <= 0.0 {
        return 0;
    }
    let b = (bits.log2() / 2.0).floor();
    1 + (b.clamp(0.0, (DESC_BINS - 2) as f64) as u8)
}

/// The full descriptor for one evaluated organism.
pub fn cell_key(score: &AgentScore, ctx: f64) -> CellKey {
    let mean_emit = if score.n_steps > 0 {
        score.n_pred as f64 / score.n_steps as f64
    } else {
        0.0
    };
    (
        emit_bin(mean_emit),
        ctx_bin(ctx),
        desc_bin(score.description_bits),
    )
}

/// One occupied cell: the best-scoring organism seen in this behaviour bin
/// this generation, kept alive into the next generation's candidate batch.
#[derive(Debug, Clone)]
pub struct Elite {
    pub genome: Vec<f32>,
    /// Charged score on the window it was (re-)evaluated on this generation.
    pub score: f64,
    pub bpb: f64,
    /// Index into the candidate batch the archive was rebuilt from — what
    /// parent sampling hands to the birth loop. Valid for one generation.
    pub candidate_idx: usize,
}

/// The MAP-Elites grid. `BTreeMap` for deterministic iteration order: parent
/// sampling indexes into the sorted key list, so a run is reproducible.
#[derive(Debug, Default)]
pub struct Archive {
    cells: BTreeMap<CellKey, Elite>,
}

impl Archive {
    pub fn new() -> Self {
        Self::default()
    }

    /// Occupied cells.
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Cells whose organisms have left the exact-zero context bin — the
    /// number the whole mode exists to make nonzero.
    pub fn ctx_nonzero_cells(&self) -> usize {
        self.cells.keys().filter(|k| k.1 > 0).count()
    }

    /// Best charged score standing anywhere in the archive.
    pub fn best_score(&self) -> f64 {
        self.cells
            .values()
            .map(|e| e.score)
            .fold(f64::INFINITY, f64::min)
    }

    /// Best charged score among cells **outside** the exact-zero context bin —
    /// the strongest standing organism whose prediction stream provably reads
    /// the window. This closing on [`Archive::best_score`] is the discovery
    /// readout: merely *occupying* a `ctx > 0` cell is generic (random tape
    /// leaves bin 0 ~78% of the time), but a sensor reader whose score
    /// approaches the clock family's is the stepping stone the mode exists to
    /// keep alive.
    pub fn best_ctx_score(&self) -> Option<f64> {
        self.cells
            .iter()
            .filter(|(k, _)| k.1 > 0)
            .map(|(_, e)| e.score)
            .min_by(|a, b| a.total_cmp(b))
    }

    /// The standing elites' genomes, in deterministic key order — appended to
    /// the next generation's candidate batch for same-window re-scoring.
    pub fn genomes(&self) -> impl Iterator<Item = &Vec<f32>> {
        self.cells.values().map(|e| &e.genome)
    }

    /// Rebuild the grid from this generation's full candidate batch (children
    /// plus last generation's elites, all scored on the *same* window).
    /// Iterates in index order, so ties keep the earliest candidate and the
    /// result is deterministic.
    pub fn rebuild(&mut self, scores: &[AgentScore], ctx: &[f64], genomes: &[Vec<f32>]) {
        assert_eq!(scores.len(), genomes.len());
        assert_eq!(scores.len(), ctx.len());
        let mut next: BTreeMap<CellKey, Elite> = BTreeMap::new();
        for (i, (s, &c)) in scores.iter().zip(ctx.iter()).enumerate() {
            if !s.score.is_finite() {
                continue;
            }
            let key = cell_key(s, c);
            let better = next.get(&key).is_none_or(|e| s.score < e.score);
            if better {
                next.insert(
                    key,
                    Elite {
                        genome: genomes[i].clone(),
                        score: s.score,
                        bpb: s.bpb,
                        candidate_idx: i,
                    },
                );
            }
        }
        self.cells = next;
    }

    /// One parent draw: a uniformly random occupied cell's elite, as an index
    /// into the candidate batch [`Archive::rebuild`] last saw. Uniform over
    /// *cells* is the point — a cell earns its owner one expected slot per
    /// draw round however the objective ranks it.
    pub fn sample_parent<R: Rng + ?Sized>(&self, rng: &mut R) -> Option<usize> {
        if self.cells.is_empty() {
            return None;
        }
        let k = rng.gen_range(0..self.cells.len());
        self.cells.values().nth(k).map(|e| e.candidate_idx)
    }

    /// Draw `n` `(parent_a, parent_b)` pairs, both uniform over cells.
    pub fn sample_pairs<R: Rng + ?Sized>(&self, rng: &mut R, n: usize) -> Vec<(usize, usize)> {
        // `nth` on the BTreeMap is O(cells); index through a flat list instead.
        let idx: Vec<usize> = self.cells.values().map(|e| e.candidate_idx).collect();
        if idx.is_empty() {
            return Vec::new();
        }
        (0..n)
            .map(|_| {
                (
                    idx[rng.gen_range(0..idx.len())],
                    idx[rng.gen_range(0..idx.len())],
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn score(bpb: f64, n_pred: usize, n_steps: usize, desc: f64) -> AgentScore {
        crate::fitness::score::AgentScore::from_life(
            crate::fitness::score::LifeCost {
                bpb,
                n_pred,
                n_steps,
                description_bits: desc,
                genome_len: 1024,
                ops_granted: 1000,
                ..Default::default()
            },
            0.0,
            1_000_000,
            0.0,
        )
    }

    #[test]
    fn narrow_widths_get_a_bin_each_and_wide_widths_octaves() {
        for m in 1..=8u8 {
            assert_eq!(emit_bin(m as f64), m - 1, "width {m}");
        }
        assert_eq!(emit_bin(12.0), 8);
        assert_eq!(emit_bin(24.0), 9);
        assert_eq!(emit_bin(60.0), 10);
        assert_eq!(emit_bin(168.0), 11);
        // Byte alignment and its neighbours are distinct niches.
        assert_ne!(emit_bin(7.0), emit_bin(8.0));
    }

    /// Exact zero is a niche of its own — the clock bin — and any positive
    /// distance leaves it. (Leaving it is necessary for reading the sensor,
    /// not sufficient; the discovery readout is `best_ctx_score`.)
    #[test]
    fn the_clock_bin_is_exact_zero_only() {
        assert_eq!(ctx_bin(0.0), 0);
        assert_eq!(ctx_bin(-0.0), 0);
        assert_eq!(ctx_bin(f64::NAN), 0);
        assert!(ctx_bin(1e-12) > 0);
        assert!(ctx_bin(1e-4) > ctx_bin(1e-8));
        assert!(ctx_bin(1e6) <= CTX_BINS - 1);
    }

    #[test]
    fn rebuild_keeps_the_best_per_cell_and_is_bounded() {
        let mut a = Archive::new();
        // Three organisms in one cell (same behaviour), one in another.
        let scores = vec![
            score(6.0, 8000, 1000, 100.0),
            score(5.5, 8000, 1000, 100.0), // same cell, better
            score(5.9, 8000, 1000, 100.0), // same cell, worse than best
            score(7.0, 8000, 8000, 100.0), // different emit width
        ];
        let ctx = vec![0.0; 4];
        let genomes: Vec<Vec<f32>> = (0..4).map(|i| vec![i as f32; 8]).collect();
        a.rebuild(&scores, &ctx, &genomes);
        assert_eq!(a.len(), 2);
        assert!(a.len() <= GRID_CELLS);
        let elites: Vec<&Elite> = a.cells.values().collect();
        let by_idx: Vec<usize> = elites.iter().map(|e| e.candidate_idx).collect();
        assert!(by_idx.contains(&1), "cell must keep its best: {by_idx:?}");
        assert!(by_idx.contains(&3));
    }

    /// The property rank selection cannot have: a *worse-scoring* organism
    /// with new behaviour survives, while the same score in an occupied cell
    /// dies. That asymmetry is the whole mechanism.
    #[test]
    fn new_behaviour_survives_at_a_score_that_would_die_in_an_occupied_cell() {
        let mut a = Archive::new();
        let scores = vec![
            score(5.0, 8000, 1000, 100.0), // strong clock
            score(6.5, 8000, 1000, 100.0), // weak clock, same cell: dies
            score(6.5, 8000, 1000, 0.0),   // same weak score, new desc bin: lives
        ];
        // ...and the ctx axis works the same way.
        let ctx = vec![0.0, 0.0, 0.0];
        let genomes: Vec<Vec<f32>> = (0..3).map(|i| vec![i as f32; 8]).collect();
        a.rebuild(&scores, &ctx, &genomes);
        let idxs: Vec<usize> = a.cells.values().map(|e| e.candidate_idx).collect();
        assert!(idxs.contains(&0));
        assert!(!idxs.contains(&1), "occupied cell must keep only its best");
        assert!(idxs.contains(&2), "new behaviour must survive a weak score");

        let scores = vec![score(5.0, 8000, 1000, 100.0), score(6.5, 8000, 1000, 100.0)];
        let ctx = vec![0.0, 1e-3];
        let genomes: Vec<Vec<f32>> = (0..2).map(|i| vec![i as f32; 8]).collect();
        a.rebuild(&scores, &ctx, &genomes);
        assert_eq!(a.len(), 2, "leaving the clock bin is its own niche");
        assert_eq!(a.ctx_nonzero_cells(), 1);
    }

    #[test]
    fn infinite_scores_never_enter_the_archive() {
        let mut a = Archive::new();
        let scores = vec![score(f64::INFINITY, 8000, 1000, 100.0)];
        a.rebuild(&scores, &[0.0], &[vec![0.0; 8]]);
        assert!(a.is_empty());
        // ...and sampling an empty archive is a None, not a panic.
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        assert_eq!(a.sample_parent(&mut rng), None);
        assert!(a.sample_pairs(&mut rng, 4).is_empty());
    }

    /// Parent mass is uniform over *cells*: a niche's owner draws the same
    /// expected share whether its score leads the archive or trails it.
    #[test]
    fn sampling_is_uniform_over_cells_not_scores() {
        let mut a = Archive::new();
        let scores = vec![
            score(4.0, 8000, 1000, 100.0), // far better score...
            score(7.9, 8000, 8000, 100.0), // ...must not out-draw this one
        ];
        let genomes: Vec<Vec<f32>> = (0..2).map(|i| vec![i as f32; 8]).collect();
        a.rebuild(&scores, &[0.0, 0.0], &genomes);
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let pairs = a.sample_pairs(&mut rng, 20_000);
        let n0 = pairs.iter().filter(|&&(p, _)| p == 0).count();
        let f = n0 as f64 / 20_000.0;
        assert!((f - 0.5).abs() < 0.02, "cell 0 drew {f} of the mass");
    }
}
