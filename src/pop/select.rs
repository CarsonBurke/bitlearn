//! Parent selection.
//!
//! Selection here is **order-based**: it never reads the numeric spacing of
//! scores, only their ranking. That is the whole point of the module, and it is
//! worth being explicit about why.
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
//! 1. **Exploit gate**: the top `⌈select_frac · pop⌉` by rank supplies the
//!    ordinary parent distribution (V-MPO's "only improve on the better half").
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
//! A small systematic exploration reserve gives the full finite ranking a
//! fixed share of births. This is the no-elite answer to noisy gate extinction:
//! it changes no score, adds no evaluation, and keeps selection pressure on the
//! exploit share, while broad lineages retain descendants through transient
//! rank reversals. Sampling the full ranking avoids a discontinuity at the gate
//! boundary; a randomized systematic grid has much lower variance than iid
//! uniform draws.
//!
//! ε-lexicase over per-case errors was implemented and measured against this
//! scheme (`runs/`, job 1632: realised `effective_n` 8–38 for its best case
//! partition against 140–320 for rank, because one text window does not supply
//! genuinely disagreeing test cases). It lost and was removed; revisit only
//! with disjoint corpora as cases.

use rand::{seq::SliceRandom, Rng};

/// What a systematic full-support reserve actually changed this generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExplorationReserveStats {
    /// Child slots assigned to the reserve (including coincidental same-parent
    /// replacements).
    pub births: usize,
    /// Distinct replicating parents among the reserved child slots.
    pub unique_parents: usize,
    /// Reserved child slots whose parent was outside the exploit gate.
    pub below_gate_births: usize,
}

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
    /// Exploit gate size: ordinary rank draws use `ranked[0..pool]`.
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

    /// Draw `n` `(parent_a, parent_b)` pairs.
    pub fn sample_pairs<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        ranked: &[usize],
        n: usize,
    ) -> Vec<(usize, usize)> {
        (0..n)
            .map(|_| {
                (
                    self.sample_parent(rng, ranked),
                    self.sample_parent(rng, ranked),
                )
            })
            .collect()
    }

    /// Replace a fraction of already-drawn exploit parents with a low-variance
    /// systematic sample over the full finite ranking.
    ///
    /// `pairs` must first be produced by [`Self::sample_pairs`] from the main
    /// evolution RNG. This method then uses an independently namespaced RNG and
    /// overwrites only `pa`, the replicating lineage. Consequently enabling the
    /// reserve leaves future training windows, every baseline `pb`, and every
    /// non-reserved child-id assignment bit-identical. `pb` remains an exploit
    /// draw: it is inert under the asexual default and donates normally when
    /// crossover is enabled.
    ///
    /// Equal-score blocks are shuffled before laying down the systematic grid,
    /// avoiding permanent genome-index or rank-modulo privilege. The child
    /// slots are themselves systematically spread, so reserve status is not
    /// concentrated in a contiguous range of birth RNG streams.
    pub fn apply_exploration_reserve<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        scores: &[f64],
        ranked: &[usize],
        pairs: &mut [(usize, usize)],
        exploration_frac: f64,
    ) -> ExplorationReserveStats {
        let n_explore = ((pairs.len() as f64) * exploration_frac.clamp(0.0, 1.0)).round() as usize;
        let n_explore = n_explore.min(pairs.len());
        if n_explore == 0 {
            return ExplorationReserveStats::default();
        }

        let mut exploration_order = ranked
            .iter()
            .copied()
            .filter(|&i| scores.get(i).is_some_and(|score| score.is_finite()))
            .collect::<Vec<_>>();
        if exploration_order.is_empty() {
            return ExplorationReserveStats::default();
        }

        // The ranking is score-sorted, so equal scores form contiguous blocks.
        // Shuffle only inside those blocks: the reserve remains order-based.
        let mut lo = 0usize;
        while lo < exploration_order.len() {
            let score = scores[exploration_order[lo]];
            let mut hi = lo + 1;
            while hi < exploration_order.len() && scores[exploration_order[hi]] == score {
                hi += 1;
            }
            exploration_order[lo..hi].shuffle(rng);
            lo = hi;
        }

        let n_children = pairs.len();
        let n_candidates = exploration_order.len();
        let child_phase = rng.gen_range(0..n_children);
        let rank_phase = rng.gen_range(0..n_candidates);
        let mut gate_member = vec![false; scores.len()];
        for &i in ranked.iter().take(self.pool) {
            if let Some(v) = gate_member.get_mut(i) {
                *v = true;
            }
        }
        let mut parents = Vec::with_capacity(n_explore);
        let mut below_gate_births = 0usize;
        for j in 0..n_explore {
            // Integer phases avoid float rounding and produce distinct slots
            // whenever n_explore <= n_children. Candidate repeats differ by at
            // most one when the reserve exceeds the finite population.
            let child = ((j as u128 * n_children as u128 + child_phase as u128) / n_explore as u128)
                as usize;
            let rank = ((j as u128 * n_candidates as u128 + rank_phase as u128) / n_explore as u128)
                as usize;
            let pa = exploration_order[rank];
            pairs[child].0 = pa;
            parents.push(pa);
            below_gate_births += usize::from(!gate_member.get(pa).copied().unwrap_or(false));
        }
        parents.sort_unstable();
        parents.dedup();

        ExplorationReserveStats {
            births: n_explore,
            unique_parents: parents.len(),
            below_gate_births,
        }
    }

    /// Marginal `exp(H)` of the exploit/exploration mixture.
    ///
    /// Systematic samples are dependent rather than iid, but each finite rank
    /// has the same marginal exploration probability. This is therefore the
    /// appropriate configured diversity target; the empirical readout remains
    /// [`realized_effective_n`].
    pub fn effective_n_with_exploration(
        &self,
        scores: &[f64],
        ranked: &[usize],
        exploration_frac: f64,
    ) -> f64 {
        let finite = ranked
            .iter()
            .copied()
            .filter(|&i| scores.get(i).is_some_and(|score| score.is_finite()))
            .collect::<Vec<_>>();
        if finite.is_empty() {
            return self.effective_n;
        }
        let q = exploration_frac.clamp(0.0, 1.0);
        let mut probabilities = vec![0.0f64; scores.len()];
        for (r, &i) in ranked.iter().take(self.pool).enumerate() {
            if let Some(p) = probabilities.get_mut(i) {
                let previous = if r == 0 { 0.0 } else { self.cdf[r - 1] };
                *p += (1.0 - q) * (self.cdf[r] - previous);
            }
        }
        let explore_p = q / finite.len() as f64;
        for &i in &finite {
            probabilities[i] += explore_p;
        }
        probabilities
            .into_iter()
            .filter(|&p| p > 0.0)
            .map(|p| -p * p.ln())
            .sum::<f64>()
            .exp()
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
        let s = RankSampler::new(&scores, &ranked, 0.25, 0.1);
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let pairs = s.sample_pairs(&mut rng, &ranked, POP);
        let realized = realized_effective_n(&pairs, POP);
        let design = s.effective_n;
        assert!(
            (realized - design).abs() / design < 0.05,
            "realized {realized:.1} vs design {design:.1} — corrected estimate \
             should land within 5%"
        );
    }

    #[test]
    fn exploration_reserve_does_not_advance_the_main_rng() {
        let scores = (0..256).map(|i| i as f64).collect::<Vec<_>>();
        let ranked = rank_indices(&scores);
        let sampler = RankSampler::new(&scores, &ranked, 0.25, 0.1);
        let mut baseline_rng = ChaCha8Rng::seed_from_u64(77);
        let mut reserve_main_rng = ChaCha8Rng::seed_from_u64(77);
        let _ = sampler.sample_pairs(&mut baseline_rng, &ranked, 1024);
        let mut reserved = sampler.sample_pairs(&mut reserve_main_rng, &ranked, 1024);
        let mut reserve_rng = ChaCha8Rng::seed_from_u64(91);
        sampler.apply_exploration_reserve(&mut reserve_rng, &scores, &ranked, &mut reserved, 0.05);
        assert_eq!(baseline_rng.gen::<u64>(), reserve_main_rng.gen::<u64>());
    }

    #[test]
    fn systematic_exploration_covers_broad_below_gate_lineages() {
        const POP: usize = 16_384;
        let scores = (0..POP).map(|i| i as f64).collect::<Vec<_>>();
        let ranked = rank_indices(&scores);
        let sampler = RankSampler::new(&scores, &ranked, 0.25, 0.1);
        let mut main_rng = ChaCha8Rng::seed_from_u64(91);
        let baseline = sampler.sample_pairs(&mut main_rng, &ranked, POP);
        let mut pairs = baseline.clone();
        let mut reserve_rng = ChaCha8Rng::seed_from_u64(92);
        let stats =
            sampler.apply_exploration_reserve(&mut reserve_rng, &scores, &ranked, &mut pairs, 0.05);
        assert_eq!(stats.births, (POP as f64 * 0.05).round() as usize);
        assert_eq!(stats.unique_parents, stats.births);
        assert!(
            (614..=615).contains(&stats.below_gate_births),
            "below-gate births={}",
            stats.below_gate_births
        );

        // `pb` and every non-reserved pair stay exactly as the baseline draw.
        assert!(pairs
            .iter()
            .zip(&baseline)
            .all(|(pair, base)| pair.1 == base.1));
        let changed = pairs
            .iter()
            .zip(&baseline)
            .filter(|(pair, base)| pair.0 != base.0)
            .count();
        assert!(changed <= stats.births);
        assert!(
            changed >= stats.births - 2,
            "too many coincidental replacements"
        );

        // The failed low5 generation occupied thousands of consecutive ranks;
        // even a much narrower 205-rank band anywhere below the gate receives
        // descendants instead of relying on a rare iid draw.
        let reserved_parents = pairs
            .iter()
            .zip(&baseline)
            .filter(|(pair, base)| pair.0 != base.0)
            .map(|(pair, _)| pair.0)
            .collect::<Vec<_>>();
        for start in [sampler.pool, 8_000, POP - 205] {
            let descendants = reserved_parents
                .iter()
                .filter(|&&rank| (start..start + 205).contains(&rank))
                .count();
            assert!(
                descendants >= 8,
                "rank band {start}..{} got only {descendants} reserve births",
                start + 205,
            );
        }
    }

    #[test]
    fn exploration_preserves_pb_ignores_nonfinite_and_randomizes_ties() {
        let mut scores = (0..64).map(|i| i as f64).collect::<Vec<_>>();
        scores[..32].fill(1.0);
        scores[60..].fill(f64::INFINITY);
        let ranked = rank_indices(&scores);
        let sampler = RankSampler::new(&scores, &ranked, 0.25, 0.1);
        let mut main_rng = ChaCha8Rng::seed_from_u64(93);
        let baseline = sampler.sample_pairs(&mut main_rng, &ranked, 128);
        let mut a = baseline.clone();
        let mut b = baseline.clone();
        let mut ra = ChaCha8Rng::seed_from_u64(94);
        let mut rb = ChaCha8Rng::seed_from_u64(95);
        let sa = sampler.apply_exploration_reserve(&mut ra, &scores, &ranked, &mut a, 1.0);
        let _ = sampler.apply_exploration_reserve(&mut rb, &scores, &ranked, &mut b, 1.0);
        assert_eq!(sa.births, 128);
        assert_eq!(sa.unique_parents, 60);
        assert!(a.iter().all(|&(pa, _)| pa < 60));
        assert!(a.iter().zip(&baseline).all(|(pair, base)| pair.1 == base.1));
        assert_ne!(a, b, "different reserve phases/tie shuffles should differ");
    }

    #[test]
    fn exploration_effective_n_includes_the_full_support_mixture() {
        const POP: usize = 16_384;
        let scores = (0..POP).map(|i| i as f64).collect::<Vec<_>>();
        let ranked = rank_indices(&scores);
        let sampler = RankSampler::new(&scores, &ranked, 0.25, 0.1);
        let mixed = sampler.effective_n_with_exploration(&scores, &ranked, 0.05);
        assert!(mixed > sampler.effective_n * 1.3, "mixed={mixed}");
        assert!(mixed < sampler.effective_n * 1.5, "mixed={mixed}");
    }

    #[test]
    fn systematic_slots_are_even_and_candidate_repeats_are_balanced() {
        const POP: usize = 1_000;
        let scores = (0..POP).map(|i| i as f64).collect::<Vec<_>>();
        let ranked = rank_indices(&scores);
        let sampler = RankSampler::new(&scores, &ranked, 0.25, 0.1);
        let mut pairs = vec![(usize::MAX, 7); POP];
        let mut rng = ChaCha8Rng::seed_from_u64(96);
        let stats = sampler.apply_exploration_reserve(&mut rng, &scores, &ranked, &mut pairs, 0.05);
        let slots = pairs
            .iter()
            .enumerate()
            .filter_map(|(i, &(pa, pb))| {
                assert_eq!(pb, 7);
                (pa != usize::MAX).then_some(i)
            })
            .collect::<Vec<_>>();
        assert_eq!(slots.len(), stats.births);
        let max_gap = slots
            .windows(2)
            .map(|w| w[1] - w[0])
            .chain(std::iter::once(slots[0] + POP - slots[slots.len() - 1]))
            .max()
            .unwrap();
        assert!(max_gap <= POP.div_ceil(stats.births));

        let tiny_scores = (0..7).map(|i| i as f64).collect::<Vec<_>>();
        let tiny_ranked = rank_indices(&tiny_scores);
        let tiny_sampler = RankSampler::new(&tiny_scores, &tiny_ranked, 1.0, 1.0);
        let mut repeated = vec![(usize::MAX, 3); 100];
        let mut rng = ChaCha8Rng::seed_from_u64(97);
        let stats = tiny_sampler.apply_exploration_reserve(
            &mut rng,
            &tiny_scores,
            &tiny_ranked,
            &mut repeated,
            1.0,
        );
        let mut counts = [0usize; 7];
        for &(pa, pb) in &repeated {
            counts[pa] += 1;
            assert_eq!(pb, 3);
        }
        assert_eq!(stats.unique_parents, 7);
        assert_eq!(
            counts.iter().max().unwrap() - counts.iter().min().unwrap(),
            1
        );
    }
}
