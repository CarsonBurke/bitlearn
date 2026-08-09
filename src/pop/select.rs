//! Ranking and parent selection (V-MPO-style).
//!
//! 1. **Hard gate**: only the top `⌈select_frac · pop⌉` by rank may parent
//!    (bottom ranks get zero weight — like V-MPO’s “only improve on the better half”).
//! 2. **Softmax inside the gate** on scores (lower score = better):
//!    ```text
//!    pref_i = −score_i
//!    w_i ∝ exp( (pref_i − max_pref) / τ )
//!    τ = select_temp · (max_score − min_score)   within the gate
//!    ```
//!    If all gated scores are equal, weights are uniform on the gate.
//!
//! Default `select_frac=0.25`, `select_temp=0.1`: top quarter gate, peaky softmax.

use rand::Rng;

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

/// Precomputed CDF for V-MPO-style gated softmax (one per generation).
#[derive(Debug, Clone)]
pub struct RankExpSampler {
    /// Hard gate size: only `ranked[0..pool]` are sampleable.
    pub pool: usize,
    /// cdf length = `pool`; cdf[i] = P(local_rank ≤ i).
    cdf: Vec<f64>,
    /// Softmax temperature τ used (score units).
    pub temperature: f64,
    /// Effective number of parents: exp(entropy) under the gated dist.
    pub effective_n: f64,
}

impl RankExpSampler {
    /// V-MPO-style sampler.
    ///
    /// - `gate_frac`: fraction of pop in the hard top gate, clamped to (0, 1].
    /// - `temp_frac`: τ = temp_frac · (max−min score) inside the gate.
    ///   Large → near-uniform on the gate; small → peaky on the best gated agents.
    pub fn vmpo(scores: &[f64], ranked: &[usize], gate_frac: f64, temp_frac: f64) -> Self {
        let n = ranked.len().min(scores.len()).max(1);
        let gate_frac = gate_frac.clamp(1e-12, 1.0);
        let pool = ((n as f64) * gate_frac).ceil() as usize;
        let pool = pool.clamp(1, n);

        // Scores in gate (rank order: best first).
        let mut gate_scores = Vec::with_capacity(pool);
        for &gi in ranked.iter().take(pool) {
            let s = scores.get(gi).copied().unwrap_or(f64::INFINITY);
            gate_scores.push(if s.is_finite() { s } else { 1e30 });
        }

        let s_min = gate_scores.iter().cloned().fold(f64::INFINITY, f64::min);
        let s_max = gate_scores
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let range = (s_max - s_min).max(0.0);

        // Softmax on pref = -score. τ scales with score range so the knob is scale-free.
        let tau = if range > 1e-15 {
            (temp_frac.max(0.0) * range).max(1e-12)
        } else {
            // Flat gate: uniform.
            1.0
        };

        // pref_i - max_pref = -(s_i - s_min) since max pref = -s_min.
        let mut weights = Vec::with_capacity(pool);
        let mut sum = 0.0f64;
        if range <= 1e-15 {
            weights.resize(pool, 1.0);
            sum = pool as f64;
        } else {
            for &s in &gate_scores {
                let w = (-(s - s_min) / tau).exp();
                let w = if w.is_finite() && w > 0.0 { w } else { 0.0 };
                weights.push(w);
                sum += w;
            }
        }
        if sum <= 0.0 || !sum.is_finite() {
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
            temperature: tau,
            effective_n,
        }
    }

    /// Sample local rank in `0..pool`.
    #[inline]
    pub fn sample_rank<R: Rng + ?Sized>(&self, rng: &mut R) -> usize {
        let n = self.cdf.len();
        if n == 0 {
            return 0;
        }
        if n == 1 {
            return 0;
        }
        let u: f64 = rng.gen::<f64>().clamp(0.0, 0.999_999_999_999);
        let i = self.cdf.partition_point(|&c| c < u);
        i.min(n - 1)
    }

    /// Sample one parent genome index (`ranked` must be best-first full ranking).
    #[inline]
    pub fn sample_parent<R: Rng + ?Sized>(&self, rng: &mut R, ranked: &[usize]) -> usize {
        let r = self.sample_rank(rng);
        // Only the gated prefix is valid.
        ranked
            .get(r.min(self.pool.saturating_sub(1)))
            .copied()
            .unwrap_or(0)
    }
}

/// Sample two parents via V-MPO gated softmax.
pub fn select_parents<R: Rng + ?Sized>(
    rng: &mut R,
    ranked: &[usize],
    sampler: &RankExpSampler,
) -> (usize, usize) {
    let a = sampler.sample_parent(rng, ranked);
    let b = sampler.sample_parent(rng, ranked);
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn ranks_lower_better() {
        let scores = vec![3.0, 1.0, 2.0];
        let r = rank_indices(&scores);
        assert_eq!(r, vec![1, 2, 0]);
    }

    #[test]
    fn gate_excludes_bottom_half() {
        let n = 100;
        let scores: Vec<f64> = (0..n).map(|i| i as f64).collect(); // low index = better score
        let ranked = rank_indices(&scores);
        // top half = ranks 0..50 → genome ids 0..50
        let s = RankExpSampler::vmpo(&scores, &ranked, 0.5, 1.0);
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
        // Distinct scores so softmax has a gradient.
        let scores: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let ranked = rank_indices(&scores);
        let s = RankExpSampler::vmpo(&scores, &ranked, 0.5, 0.05); // peaky
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut counts = vec![0usize; n];
        for _ in 0..5000 {
            counts[s.sample_parent(&mut rng, &ranked)] += 1;
        }
        assert!(counts[0] > counts[10], "best should beat mid-gate");
        assert_eq!(counts[50..].iter().sum::<usize>(), 0);
    }

    #[test]
    fn high_temp_near_uniform_on_gate() {
        let n = 40;
        let scores: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let ranked = rank_indices(&scores);
        let s = RankExpSampler::vmpo(&scores, &ranked, 0.5, 10.0); // very soft on gate of 20
        assert_eq!(s.pool, 20);
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let mut counts = vec![0usize; 20];
        let trials = 20_000;
        for _ in 0..trials {
            let p = s.sample_parent(&mut rng, &ranked);
            assert!(p < 20);
            counts[p] += 1;
        }
        let mean = trials as f64 / 20.0;
        let max_dev = counts
            .iter()
            .map(|&c| (c as f64 - mean).abs())
            .fold(0.0f64, f64::max);
        assert!(max_dev < mean * 0.4, "max_dev={max_dev} mean={mean}");
        assert!(s.effective_n > 15.0, "eff_n={}", s.effective_n);
    }

    #[test]
    fn flat_scores_uniform_on_gate() {
        let scores = vec![7.5f64; 32];
        let ranked = rank_indices(&scores);
        let s = RankExpSampler::vmpo(&scores, &ranked, 0.5, 0.25);
        assert_eq!(s.pool, 16);
        // Near-uniform → effective_n ≈ pool
        assert!((s.effective_n - 16.0).abs() < 0.5, "eff={}", s.effective_n);
    }
}
