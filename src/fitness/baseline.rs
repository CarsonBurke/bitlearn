//! Harness baselines (not organisms): constant, unigram, bit Markov on codepoint soft-bits.

use crate::chem::binary_nll_bits;
use crate::data::CpSlice;
use super::bpb::bits_per_byte;

#[derive(Debug, Clone)]
pub struct BaselineReport {
    pub constant_bpb: f64,
    pub unigram_bpb: f64,
    pub markov1_bpb: f64,
    pub unigram_p1: f64,
}

/// Constant p=0.5 predictor on all soft-bits of the codepoint stream.
pub fn constant_bpb(stream: &CpSlice<'_>, eps: f64) -> f64 {
    report(stream, eps).constant_bpb
}

/// Empirical P(bit=1) on the soft-bit stream, used as iid predictor.
pub fn unigram_bpb(stream: &CpSlice<'_>, eps: f64) -> f64 {
    report(stream, eps).unigram_bpb
}

/// Order-1 Markov on soft-bits: p(x_t | x_{t-1}).
pub fn markov_bpb(stream: &CpSlice<'_>, eps: f64) -> f64 {
    report(stream, eps).markov1_bpb
}

/// Single-pass baselines: ones count + Markov transition counts + NLL walks fused
/// where possible (two linear passes over bits total, not three separate full reports).
pub fn report(stream: &CpSlice<'_>, eps: f64) -> BaselineReport {
    let bits = stream.bits;
    let n_bytes = stream.n_bytes();
    if bits.is_empty() || n_bytes == 0 {
        return BaselineReport {
            constant_bpb: f64::INFINITY,
            unigram_bpb: f64::INFINITY,
            markov1_bpb: f64::INFINITY,
            unigram_p1: 0.5,
        };
    }

    // Pass 1: ones + Markov transition counts.
    let mut ones = 0usize;
    let mut cnt = [[0u64; 2]; 2];
    ones += (bits[0] != 0) as usize;
    for t in 0..bits.len().saturating_sub(1) {
        let a = bits[t] as usize;
        let b = bits[t + 1] as usize;
        cnt[a][b] += 1;
        ones += (bits[t + 1] != 0) as usize;
    }
    let p1 = (ones as f64 / bits.len() as f64).clamp(eps, 1.0 - eps);
    let p_const = 0.5_f64.clamp(eps, 1.0 - eps);

    let mut p_table = [[0.5f64; 2]; 2];
    for prev in 0..2 {
        let tot = cnt[prev][0] + cnt[prev][1];
        if tot > 0 {
            p_table[prev][1] = (cnt[prev][1] as f64 / tot as f64).clamp(eps, 1.0 - eps);
            p_table[prev][0] = 1.0 - p_table[prev][1];
        }
    }

    // Pass 2: all three NLLs in one walk.
    let mut nll_c = 0.0;
    let mut nll_u = 0.0;
    let mut nll_m = 0.0;
    nll_c += binary_nll_bits(bits[0], p_const);
    nll_u += binary_nll_bits(bits[0], p1);
    nll_m += binary_nll_bits(bits[0], p_const);
    for t in 0..bits.len() - 1 {
        let x = bits[t + 1];
        let prev = bits[t] as usize;
        nll_c += binary_nll_bits(x, p_const);
        nll_u += binary_nll_bits(x, p1);
        nll_m += binary_nll_bits(x, p_table[prev][1]);
    }

    BaselineReport {
        constant_bpb: bits_per_byte(nll_c, n_bytes),
        unigram_bpb: bits_per_byte(nll_u, n_bytes),
        markov1_bpb: bits_per_byte(nll_m, n_bytes),
        unigram_p1: p1,
    }
}
