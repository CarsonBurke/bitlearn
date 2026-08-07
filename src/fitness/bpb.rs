//! Bits-per-byte from codepoint-patch next-bit NLL.

use crate::chem::{binary_nll_bits as chem_nll, eval_genome, EvalStats};
use crate::data::CpSlice;
use crate::fitness::score::AgentScore;

#[inline]
pub fn bits_per_byte(nll_bits: f64, n_bytes: usize) -> f64 {
    if n_bytes == 0 {
        return f64::INFINITY;
    }
    nll_bits / n_bytes as f64
}

pub fn score_genome(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> EvalStats {
    eval_genome(genome, stream, ops_per_step, eps, hard_ops_budget)
}

pub fn score_genome_bpb(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> f64 {
    score_genome(genome, stream, ops_per_step, eps, hard_ops_budget).bpb()
}

/// Full agent score for selection.
pub fn score_genome_full(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
    mem_coeff: f64,
    kappa: f64,
) -> AgentScore {
    let s = score_genome(genome, stream, ops_per_step, eps, hard_ops_budget);
    AgentScore::from_parts(
        s.bpb(),
        s.ops_executed,
        genome.len(),
        s.n_bits,
        mem_coeff,
        hard_ops_budget,
        kappa,
    )
}

pub fn bpb_from_predictions(bits: &[u8], probs: &[f64], eps: f64, n_bytes: usize) -> f64 {
    assert_eq!(bits.len(), probs.len());
    if bits.is_empty() || n_bytes == 0 {
        return f64::INFINITY;
    }
    let mut nll = 0.0;
    for (&x, &p) in bits.iter().zip(probs.iter()) {
        let p = p.clamp(eps, 1.0 - eps);
        nll += chem_nll(x, p);
    }
    bits_per_byte(nll, n_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CP_BITS;
    use crate::data::CpStream;

    #[test]
    fn half_is_cp_bits_bpb_on_ascii() {
        // 80 soft-bits at p=0.5 → nll = 80; if 80/CP_BITS ASCII bytes → bpb = CP_BITS
        let n_cp = 10;
        let bits = vec![0u8; n_cp * CP_BITS];
        let probs = vec![0.5; n_cp * CP_BITS];
        let b = bpb_from_predictions(&bits, &probs, 1e-6, n_cp);
        assert!((b - CP_BITS as f64).abs() < 1e-9, "bpb={b}");
    }

    #[test]
    fn score_genome_finite() {
        let stream = CpStream::from_str("hello world");
        let sl = stream.slice(0, stream.n_cp());
        let g = vec![0.5f32; 512];
        let b = score_genome_bpb(&g, &sl, 0, 1e-6, 1000);
        assert!(b.is_finite());
    }
}
