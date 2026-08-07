//! Scalar selection score: compression quality under compute.
//!
//! ## Model (lower is better for ranking)
//!
//! 1. **Hard ops budget** `B`: prediction life may execute at most `B` ISA ops.
//!    Past that, the machine is frozen (no more updates); scoring continues.
//!
//! 2. **Compute used** (dimensionless “work units”):
//!    ```text
//!    compute = ops_executed + mem_coeff * genome_len * n_pred
//!    ```
//!    The second term is an *existence / capacity* rent: longer open-ended
//!    genomes pay every scored step even if idle. This is the analogue of
//!    “parameters × time” for a net, without requiring a separate parameter count.
//!
//! 3. **Soft efficiency** (log):
//!    ```text
//!    score = bpb * ln(e + κ * compute) / ln(e + κ * B_ref)
//!    ```
//!    - `bpb` alone when compute → 0 (up to the log floor).
//!    - Using the full budget multiplies bpb by a fixed factor `> 1`.
//!    - Log is gentler than exp (no explosion) and stricter than pure linear
//!      at low compute (small programs stay cheap).
//!
//! Baselines report raw bpb at ~0 organism compute for comparison.

/// Default κ in the log efficiency factor.
pub const DEFAULT_KAPPA: f64 = 1.0;

/// Work units for a life.
#[inline]
pub fn compute_used(ops_executed: usize, genome_len: usize, n_pred: usize, mem_coeff: f64) -> f64 {
    let ops = ops_executed as f64;
    let mem = mem_coeff * (genome_len as f64) * (n_pred as f64);
    ops + mem
}

/// Log efficiency multiplier in `[1, ∞)` roughly scaled so compute=ref → factor depends on κ.
#[inline]
pub fn log_efficiency_factor(compute: f64, ref_compute: f64, kappa: f64) -> f64 {
    let kappa = kappa.max(1e-12);
    let ref_c = ref_compute.max(1.0);
    let num = (std::f64::consts::E + kappa * compute.max(0.0)).ln();
    let den = (std::f64::consts::E + kappa * ref_c).ln();
    (num / den).max(1e-6)
}

/// Selection score (lower better).
#[inline]
pub fn selection_score(bpb: f64, compute: f64, ref_compute: f64, kappa: f64) -> f64 {
    if !bpb.is_finite() {
        return f64::INFINITY;
    }
    bpb * log_efficiency_factor(compute, ref_compute, kappa)
}

/// Bundle returned for each agent after eval.
#[derive(Debug, Clone, Copy)]
pub struct AgentScore {
    pub bpb: f64,
    pub ops_executed: usize,
    pub genome_len: usize,
    pub n_pred: usize,
    pub compute: f64,
    /// Scalar used for ranking (lower better).
    pub score: f64,
}

impl AgentScore {
    pub fn from_parts(
        bpb: f64,
        ops_executed: usize,
        genome_len: usize,
        n_pred: usize,
        mem_coeff: f64,
        hard_ops_budget: usize,
        kappa: f64,
    ) -> Self {
        let compute = compute_used(ops_executed, genome_len, n_pred, mem_coeff);
        // Ref compute ≈ full ops budget + mem of a mid-size genome at this n_pred
        let ref_compute = hard_ops_budget.max(1) as f64;
        let score = selection_score(bpb, compute, ref_compute, kappa);
        Self {
            bpb,
            ops_executed,
            genome_len,
            n_pred,
            compute,
            score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn more_compute_worsens_score_at_fixed_bpb() {
        let a = selection_score(8.0, 1e3, 1e6, 1.0);
        let b = selection_score(8.0, 1e6, 1e6, 1.0);
        assert!(b > a, "a={a} b={b}");
    }

    #[test]
    fn better_bpb_can_beat_heavier_compute() {
        let light_bad = selection_score(8.0, 1e3, 1e6, 1.0);
        let heavy_good = selection_score(4.0, 1e6, 1e6, 1.0);
        assert!(heavy_good < light_bad, "light_bad={light_bad} heavy_good={heavy_good}");
    }
}
