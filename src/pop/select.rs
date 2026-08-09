//! Parent selection.
//!
//! Both schemes here are **order-based**: neither reads the numeric spacing of
//! scores, only their ranking (or, for lexicase, their per-case ordering). That
//! is the whole point of the module, and it is worth being explicit about why.
//!
//! # The bug this replaces
//!
//! Selection used to be a gated *score* softmax with
//! `τ = select_temp · (s_max − s_min)` inside the gate — Boltzmann selection
//! with an adaptive temperature. Because τ tracked the score *range*, the
//! sampler got sharper exactly as the population converged: measured on
//! `runs/btcheck`, `select/effective_n` fell from 507.5 at gen 0 to **2.90** by
//! gen 24 (minimum 1.28) against a constant gate of 512, as τ shrank from 3.905
//! to 0.0019. The schedule was inverted — near-uniform sampling while everything
//! was equally bad, near-argmax exactly when the differences were subtle and
//! noisy.
//!
//! That is fatal here specifically. The first rung out of the constant emitter
//! is worth 0.026 bpb (`examples/online_prize`), while the generation-to-
//! generation window noise has sd 0.077 (`examples/selection_snr`). With an
//! effective parent count near 2, a 63%-accurate signal is a lineage lottery
//! re-rolled every generation and no standing variation survives to accumulate.
//!
//! Rank weights fix it structurally rather than by tuning: the reproductive
//! distribution is a function of `(pool, select_rank_temp)` and the population's
//! *tie* structure — never of the score scale — so `effective_n` is a quantity
//! you largely *set* rather than one you watch decay. This is the same reasoning
//! behind CMA-ES fixing `μ_eff` through its log-rank weights, and behind
//! tournament selection setting pressure through `k`.
//!
//! "Largely", not "entirely": ties are the exception worth stating, and they move
//! it *upward*. At the shipping config (pop 16384, gate 4096, `rank_temp` 0.1)
//! distinct scores give `effective_n` 1112.9; a fully tied gate gives 4096.0, its
//! ceiling. So the number is bounded below by its design value and rises toward
//! the pool as the population converges — the opposite of the softmax's collapse,
//! and harmless. What it is *not* is a constant of the configuration, so a
//! reading above the design value is not evidence of a bug.
//!
//! # `Selection::Rank` (default)
//!
//! 1. **Hard gate**: only the top `⌈select_frac · pop⌉` by rank may parent
//!    (bottom ranks get zero weight — V-MPO's "only improve on the better half").
//! 2. **Exponential ranking** inside the gate (Michalewicz), with the decay
//!    length expressed in *ranks*:
//!    ```text
//!    τ_r = select_rank_temp · pool
//!    w_r ∝ exp(−r / τ_r),   r = 0 .. pool−1
//!    ```
//!    For a geometric weight profile the effective parent count is
//!    `exp(H) ≈ e · τ_r` (saturating at `pool`), so `select_rank_temp = 0.1` at
//!    the shipping gate of 4096 (pop 16384, `select_frac` 0.25) holds ~1113
//!    parents — every generation, whatever the scores happen to be worth. The
//!    approximation is close: 1112.9 measured against 1113.4 predicted.
//!
//! **Ties share weight.** Scores tie *constantly* here: a converged population
//! of constant emitters produces bit-identical `bpb` and identical rent. Naive
//! rank weights would then hand the whole prize to whichever genome index the
//! sort happened to put first — a fixed, meaningless lineage bias applied every
//! generation. So equal scores get the mean of the weights their rank block
//! spans.
//!
//! # `Selection::Lexicase`
//!
//! See [`super::lexicase`].

use rand::Rng;

use super::lexicase::LexicaseSampler;

/// Return indices sorted by ascending score (lower better).
pub fn rank_indices(scores: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx
}

/// Precomputed CDF for gated exponential-rank selection (one per generation).
#[derive(Debug, Clone)]
pub struct RankSampler {
    /// Hard gate size: only `ranked[0..pool]` are sampleable.
    pub pool: usize,
    /// cdf length = `pool`; cdf[i] = P(local_rank ≤ i).
    cdf: Vec<f64>,
    /// Decay length actually used, in **ranks** (not score units).
    pub rank_tau: f64,
    /// Effective number of parents: `exp(entropy)` under the gated distribution.
    /// A function of `(pool, rank_temp)` and the tie structure only — never of
    /// the score scale. Ties raise it toward `pool`; see the module docs.
    pub effective_n: f64,
}

impl RankSampler {
    /// - `gate_frac`: fraction of pop in the hard top gate, clamped to (0, 1].
    /// - `rank_temp`: decay length as a fraction of the gate. `0` ⇒ argmax
    ///   (shared across everything tied with the best); `≥ 1` ⇒ effectively
    ///   uniform on the gate.
    ///
    /// `scores` is read only to find tie blocks; its scale never enters.
    pub fn new(scores: &[f64], ranked: &[usize], gate_frac: f64, rank_temp: f64) -> Self {
        let n = ranked.len().min(scores.len()).max(1);
        let gate_frac = gate_frac.clamp(1e-12, 1.0);
        let pool = (((n as f64) * gate_frac).ceil() as usize).clamp(1, n);

        let rank_tau = (rank_temp.max(0.0) * pool as f64).max(1e-12);
        // exp underflows to 0 for r > 0 once tau is tiny, which is the intended
        // argmax limit; r = 0 always weighs 1, so the sum is never zero.
        let mut weights: Vec<f64> = (0..pool)
            .map(|r| {
                let w = (-(r as f64) / rank_tau).exp();
                if w.is_finite() && w > 0.0 {
                    w
                } else {
                    0.0
                }
            })
            .collect();

        // Ties share: average each block of equal gated scores. Without this the
        // sort order (i.e. the genome index) decides who reproduces among
        // behaviourally identical organisms.
        let gate_scores: Vec<f64> = ranked
            .iter()
            .take(pool)
            .map(|&gi| {
                let s = scores.get(gi).copied().unwrap_or(f64::INFINITY);
                if s.is_finite() {
                    s
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        let mut lo = 0usize;
        while lo < pool {
            let mut hi = lo + 1;
            while hi < pool && gate_scores[hi] == gate_scores[lo] {
                hi += 1;
            }
            if hi - lo > 1 {
                let mean = weights[lo..hi].iter().sum::<f64>() / (hi - lo) as f64;
                weights[lo..hi].fill(mean);
            }
            lo = hi;
        }

        let mut sum: f64 = weights.iter().sum();
        if !(sum > 0.0) || !sum.is_finite() {
            weights.fill(0.0);
            weights[0] = 1.0;
            sum = 1.0;
        }

        let mut ent = 0.0f64;
        let mut cdf = Vec::with_capacity(pool);
        let mut acc = 0.0f64;
        for &w in &weights {
            let p = w / sum;
            if p > 0.0 {
                ent -= p * p.ln();
            }
            acc += p;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        let effective_n = ent.exp().clamp(1.0, pool as f64);

        Self {
            pool,
            cdf,
            rank_tau,
            effective_n,
        }
    }

    /// Sample local rank in `0..pool`.
    #[inline]
    pub fn sample_rank<R: Rng + ?Sized>(&self, rng: &mut R) -> usize {
        let n = self.cdf.len();
        if n <= 1 {
            return 0;
        }
        let u: f64 = rng.gen::<f64>().clamp(0.0, 0.999_999_999_999);
        let i = self.cdf.partition_point(|&c| c < u);
        i.min(n - 1)
    }

    /// Sample one parent genome index (`ranked` must be the best-first full ranking).
    #[inline]
    pub fn sample_parent<R: Rng + ?Sized>(&self, rng: &mut R, ranked: &[usize]) -> usize {
        let r = self.sample_rank(rng);
        ranked
            .get(r.min(self.pool.saturating_sub(1)))
            .copied()
            .unwrap_or(0)
    }
}

/// The generation's parent-sampling scheme.
#[derive(Debug, Clone)]
pub enum ParentSampler {
    Rank(RankSampler),
    Lexicase(LexicaseSampler),
}

impl ParentSampler {
    /// Number of genomes with nonzero reproductive weight.
    pub fn pool(&self) -> usize {
        match self {
            Self::Rank(s) => s.pool,
            Self::Lexicase(s) => s.pool(),
        }
    }

    /// Design-time effective parent count (see [`RankSampler::effective_n`]).
    /// Lexicase has no closed form, so it reports its distinct-behaviour count;
    /// the comparable number for both schemes is the *realised*
    /// [`realized_effective_n`] over the generation's actual draws.
    pub fn effective_n(&self) -> f64 {
        match self {
            Self::Rank(s) => s.effective_n,
            Self::Lexicase(s) => s.n_groups() as f64,
        }
    }

    /// Decay length in ranks (rank scheme) or mean cases consulted (lexicase).
    pub fn intensity_readout(&self) -> f64 {
        match self {
            Self::Rank(s) => s.rank_tau,
            Self::Lexicase(s) => s.n_cases() as f64,
        }
    }

    /// Draw `n` `(parent_a, parent_b)` pairs. Owning the loop lets lexicase keep
    /// one scratch buffer for the whole generation instead of one per draw.
    pub fn sample_pairs<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        ranked: &[usize],
        n: usize,
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(n);
        match self {
            Self::Rank(s) => {
                for _ in 0..n {
                    out.push((s.sample_parent(rng, ranked), s.sample_parent(rng, ranked)));
                }
            }
            Self::Lexicase(s) => {
                let mut scratch = s.scratch();
                for _ in 0..n {
                    let a = s.sample_parent(rng, &mut scratch);
                    let b = s.sample_parent(rng, &mut scratch);
                    out.push((a, b));
                }
            }
        }
        out
    }
}

/// `exp(H)` of the empirical distribution of replicating parents over one
/// generation's draws.
///
/// This is the number to watch. It is scheme-independent, it counts what
/// actually happened rather than what the sampler intended, and it is the
/// statistic whose collapse to ~2 is the failure the rank scheme exists to
/// prevent.
///
/// **Counts `pa` only.** Each child is a replication of `pa`; `pb` donates
/// material to the `crossover_p` share of births but is not the lineage the
/// child continues. So this is reproductive concentration, not gene flow.
///
/// **Miller-Madow corrected.** The plain plug-in `exp(H)` of a histogram is
/// biased *low* by about `(K̂ − 1) / 2N` nats, and here `N` is one draw per child
/// while the support is a whole gate — at pop 16384 that is a permanent −8%, and
/// at a 512-agent pool a −22%, against exactly the design value the docs tell you
/// to compare it to. The correction adds that term back using the observed
/// support `K̂`, which brings the shipping config from 1019 to ~1100 against a
/// design 1113. It cannot exceed the number of distinct parents actually drawn.
pub fn realized_effective_n(pairs: &[(usize, usize)], pop: usize) -> f64 {
    if pairs.is_empty() || pop == 0 {
        return 0.0;
    }
    let mut counts = vec![0u32; pop];
    for &(a, _) in pairs {
        if a < pop {
            counts[a] += 1;
        }
    }
    let total = pairs.len() as f64;
    let mut ent = 0.0f64;
    let mut support = 0usize;
    for &c in &counts {
        if c > 0 {
            support += 1;
            let p = c as f64 / total;
            ent -= p * p.ln();
        }
    }
    if support == 0 {
        return 0.0;
    }
    ent += (support as f64 - 1.0) / (2.0 * total);
    ent.exp().min(support as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn counts_from(
        s: &RankSampler,
        ranked: &[usize],
        n: usize,
        trials: usize,
        seed: u64,
    ) -> Vec<usize> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut counts = vec![0usize; n];
        for _ in 0..trials {
            counts[s.sample_parent(&mut rng, ranked)] += 1;
        }
        counts
    }

    #[test]
    fn ranks_lower_better() {
        let scores = vec![3.0, 1.0, 2.0];
        let r = rank_indices(&scores);
        assert_eq!(r, vec![1, 2, 0]);
    }

    #[test]
    fn gate_excludes_bottom_half() {
        let n = 100;
        let scores: Vec<f64> = (0..n).map(|i| i as f64).collect(); // low index = better
        let ranked = rank_indices(&scores);
        let s = RankSampler::new(&scores, &ranked, 0.5, 1.0);
        assert_eq!(s.pool, 50);
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        for _ in 0..2000 {
            let p = s.sample_parent(&mut rng, &ranked);
            assert!(p < 50, "sampled bottom-half genome {p}");
        }
    }

    #[test]
    fn sharp_temp_prefers_best_in_gate() {
        let n = 100;
        let scores: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let ranked = rank_indices(&scores);
        let s = RankSampler::new(&scores, &ranked, 0.5, 0.05); // τ_r = 2.5 ranks
        let counts = counts_from(&s, &ranked, n, 5000, 1);
        assert!(counts[0] > counts[10], "best should beat mid-gate");
        assert_eq!(counts[50..].iter().sum::<usize>(), 0);
    }

    #[test]
    fn high_temp_near_uniform_on_gate() {
        let n = 40;
        let scores: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let ranked = rank_indices(&scores);
        let s = RankSampler::new(&scores, &ranked, 0.5, 100.0);
        assert_eq!(s.pool, 20);
        let counts = counts_from(&s, &ranked, n, 20_000, 2);
        let mean = 20_000.0 / 20.0;
        let max_dev = counts[..20]
            .iter()
            .map(|&c| (c as f64 - mean).abs())
            .fold(0.0f64, f64::max);
        assert!(max_dev < mean * 0.4, "max_dev={max_dev} mean={mean}");
        assert_eq!(counts[20..].iter().sum::<usize>(), 0);
        assert!(s.effective_n > 19.0, "eff_n={}", s.effective_n);
    }

    /// The regression test for the collapse. Under the old score softmax,
    /// squeezing every score toward the mean drove τ → 0 and `effective_n` → 1.
    /// Rank weights must not notice at all.
    #[test]
    fn reproductive_distribution_is_invariant_to_score_scale() {
        let n = 512;
        let ranked: Vec<usize> = (0..n).collect();
        let wide: Vec<f64> = (0..n).map(|i| i as f64).collect();
        // Same ordering, range compressed by 1e9 and shifted — what convergence
        // does to a population's scores.
        let tight: Vec<f64> = (0..n).map(|i| 5.8978 + i as f64 * 1e-9).collect();

        let a = RankSampler::new(&wide, &ranked, 0.25, 0.1);
        let b = RankSampler::new(&tight, &ranked, 0.25, 0.1);
        assert_eq!(a.pool, b.pool);
        assert!(
            (a.effective_n - b.effective_n).abs() < 1e-9,
            "{} vs {}",
            a.effective_n,
            b.effective_n
        );
        // exp(H) of a geometric profile with decay τ_r is ≈ e·τ_r.
        let expected = std::f64::consts::E * 0.1 * 128.0;
        assert!(
            (a.effective_n - expected).abs() / expected < 0.05,
            "eff_n={} expected≈{expected}",
            a.effective_n
        );
    }

    /// Behaviourally identical organisms must be equally likely to parent. The
    /// sort is stable on genome index, so without tie-averaging rank 0 — i.e.
    /// the lowest index — would collect the whole exponential head every
    /// generation, for no reason at all.
    #[test]
    fn tied_scores_share_reproductive_weight() {
        let n = 64;
        // Top 16 are a single tie block; the rest are strictly worse.
        let scores: Vec<f64> = (0..n)
            .map(|i| if i < 16 { 5.0 } else { 6.0 + i as f64 })
            .collect();
        let ranked = rank_indices(&scores);
        let s = RankSampler::new(&scores, &ranked, 0.5, 0.05); // very peaky
        assert_eq!(s.pool, 32);
        let counts = counts_from(&s, &ranked, n, 40_000, 3);
        let tied = &counts[..16];
        let mean = tied.iter().sum::<usize>() as f64 / 16.0;
        assert!(mean > 100.0, "tie block should carry the mass: {mean}");
        let max_dev = tied
            .iter()
            .map(|&c| (c as f64 - mean).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_dev < mean * 0.15,
            "tie block not uniform: counts={tied:?} mean={mean}"
        );
    }

    #[test]
    fn flat_scores_are_uniform_on_the_gate() {
        let scores = vec![7.5f64; 32];
        let ranked = rank_indices(&scores);
        let s = RankSampler::new(&scores, &ranked, 0.5, 0.1);
        assert_eq!(s.pool, 16);
        assert!((s.effective_n - 16.0).abs() < 1e-9, "eff={}", s.effective_n);
    }

    #[test]
    fn zero_temp_is_argmax() {
        let n = 20;
        let scores: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let ranked = rank_indices(&scores);
        let s = RankSampler::new(&scores, &ranked, 0.5, 0.0);
        assert!((s.effective_n - 1.0).abs() < 1e-9);
        let counts = counts_from(&s, &ranked, n, 500, 4);
        assert_eq!(counts[0], 500);
    }

    #[test]
    fn realized_effective_n_counts_replicating_parents() {
        // Four parents used equally → exp(H) = 4.
        let pairs: Vec<(usize, usize)> = (0..400).map(|i| (i % 4, 7)).collect();
        assert!((realized_effective_n(&pairs, 8) - 4.0).abs() < 1e-9);
        // One parent taking everything → 1.
        let pairs: Vec<(usize, usize)> = (0..400).map(|_| (2, 7)).collect();
        assert!((realized_effective_n(&pairs, 8) - 1.0).abs() < 1e-9);
    }

    /// The sampled rank frequencies must be the geometric profile the docs
    /// claim, not merely "sharper at low temperature".
    ///
    /// The other tests here are qualitative — best beats mid-gate, high τ is
    /// near-uniform — and every one of them would still pass if the weights were
    /// some other decreasing function of rank. `effective_n ≈ e · τ_r`, the
    /// number a run is configured by, only follows from the profile being
    /// exactly `exp(−r/τ_r)`.
    ///
    /// Tolerance: at 400 000 draws a per-rank frequency has binomial sd below
    /// `0.5/√400000 = 7.9e-4`, and the largest weight here is ~0.02, so `2e-3`
    /// is comfortably outside noise while catching any wrong functional form.
    #[test]
    fn rank_weights_are_the_documented_geometric_profile() {
        const POP: usize = 512;
        const TRIALS: usize = 400_000;
        let gate_frac = 0.25;
        let rank_temp = 0.1;

        // Distinct scores throughout, so no tie-averaging is in play.
        let scores: Vec<f64> = (0..POP).map(|i| i as f64 * 0.001).collect();
        let ranked = rank_indices(&scores);
        let s = RankSampler::new(&scores, &ranked, gate_frac, rank_temp);
        assert_eq!(s.pool, 128);

        let tau = rank_temp * s.pool as f64;
        let z: f64 = (0..s.pool).map(|r| (-(r as f64) / tau).exp()).sum();
        let counts = counts_from(&s, &ranked, POP, TRIALS, 0xC0FFEE);
        for r in 0..s.pool {
            let want = (-(r as f64) / tau).exp() / z;
            let got = counts[ranked[r]] as f64 / TRIALS as f64;
            assert!(
                (got - want).abs() < 2e-3,
                "rank {r}: sampled {got:.5}, exp(-r/tau)/Z {want:.5}"
            );
        }

        // And the closed form the config is expressed in.
        let predicted = std::f64::consts::E * tau;
        assert!(
            (s.effective_n - predicted).abs() / predicted < 0.01,
            "effective_n {} vs e*tau {predicted}",
            s.effective_n
        );
    }

    /// The Miller-Madow correction must remove the plug-in bias it exists for,
    /// not merely nudge it: with one draw per child over a wide gate the raw
    /// `exp(H)` reads ~8% low at the shipping size, against a design value the
    /// docs tell operators to compare it to.
    #[test]
    fn realized_effective_n_recovers_the_design_value() {
        const POP: usize = 16384;
        let scores: Vec<f64> = (0..POP).map(|i| i as f64 * 0.001).collect();
        let ranked = rank_indices(&scores);
        let s = ParentSampler::Rank(RankSampler::new(&scores, &ranked, 0.25, 0.1));
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let pairs = s.sample_pairs(&mut rng, &ranked, POP);
        let realized = realized_effective_n(&pairs, POP);
        let design = s.effective_n();
        assert!(
            (realized - design).abs() / design < 0.05,
            "realized {realized:.1} vs design {design:.1} — corrected estimate \
             should land within 5%"
        );
    }
}
