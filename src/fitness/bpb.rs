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

/// Full agent score for selection (`bpb + compute rent`).
///
/// `bpb_marg` is carried purely as a reported reference line — it is a
/// per-window constant and must not influence ranking. See [`crate::fitness::score`].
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
    let bpb_marg = crate::fitness::baseline::pos_bit_marginal_bpb(stream, eps);
    AgentScore::from_parts(
        s.bpb(),
        s.ops_executed,
        genome.len(),
        s.n_bits,
        mem_coeff,
        hard_ops_budget,
        kappa,
        bpb_marg,
    )
}

/// Score a long held-out slice as a sequence of independent **train-length
/// lives** rather than one very long life.
///
/// `hard_ops_budget` is a per-life total that [`crate::chem::ops_this_step`]
/// auto-splits over the life's prediction steps, so evaluating a 4× longer
/// stream in one life silently runs the organism at a 4× smaller ops-per-step
/// share — a different machine from the one selection ranked. This confound was
/// invisible while champions were constant-motor emitters (a constant output is
/// invariant to op share); it is not invisible once anything context-dependent
/// evolves.
///
/// Each window gets a fresh machine and the full budget. `bpb` pools NLL over
/// all bytes actually scored; `ops_executed` and `n_pred` are reported as
/// **per-life means** so the compute rent stays on the same scale as a train
/// score (which is a single life).
pub fn score_genome_windowed_full(
    genome: &[f32],
    stream: &CpSlice<'_>,
    window_bytes: usize,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
    mem_coeff: f64,
    kappa: f64,
) -> AgentScore {
    let mut nll = 0.0f64;
    let mut bytes = 0usize;
    let mut bits = 0usize;
    let mut ops = 0usize;
    let mut marg_nll = 0.0f64;
    let mut lives = 0usize;
    for w in stream.byte_windows(window_bytes) {
        let s = score_genome(genome, &w, ops_per_step, eps, hard_ops_budget);
        let w_bytes = s.n_bytes;
        nll += s.nll_bits;
        bytes += w_bytes;
        bits += s.n_bits;
        ops += s.ops_executed;
        // Reference line under the same protocol: the marginal is fit per window.
        marg_nll += crate::fitness::baseline::pos_bit_marginal_bpb(&w, eps) * w_bytes as f64;
        lives += 1;
    }
    if lives == 0 || bytes == 0 {
        return AgentScore::from_parts(
            f64::INFINITY,
            0,
            genome.len(),
            0,
            mem_coeff,
            hard_ops_budget,
            kappa,
            f64::INFINITY,
        );
    }
    AgentScore::from_parts(
        nll / bytes as f64,
        ops / lives,
        genome.len(),
        bits / lives,
        mem_coeff,
        hard_ops_budget,
        kappa,
        marg_nll / bytes as f64,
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

    /// The whole point of windowing: four repeats of the same text score exactly
    /// like one copy, because each life sees the same window at the same
    /// ops-per-step share. Scoring the 4× stream as one life does *not* — that
    /// gap is the train/val confound this exists to remove.
    #[test]
    fn windowed_score_is_invariant_to_stream_length() {
        let unit = "the quick brown fox jumps over the lazy dog. ";
        let one = CpStream::from_str(unit);
        let four = CpStream::from_str(&unit.repeat(4));
        let win = one.n_bytes();
        let g = crate::genome::seeds::seed_predictor_identity_replicator(512);
        let (eps, budget, mem_c, kappa) = (1e-6, 4096, 0.25, 0.25);

        let single = score_genome_full(&g, &one.slice(0, one.n_cp()), 0, eps, budget, mem_c, kappa);
        let windowed = score_genome_windowed_full(
            &g,
            &four.slice(0, four.n_cp()),
            win,
            0,
            eps,
            budget,
            mem_c,
            kappa,
        );
        assert!(
            (windowed.bpb - single.bpb).abs() < 1e-9,
            "windowed={} single={}",
            windowed.bpb,
            single.bpb
        );
        assert_eq!(
            windowed.ops_executed, single.ops_executed,
            "per-life ops must match"
        );

        // Teeth: the un-windowed long-stream score is a different machine.
        let long = score_genome_full(
            &g,
            &four.slice(0, four.n_cp()),
            0,
            eps,
            budget,
            mem_c,
            kappa,
        );
        assert!(
            (long.ops_executed as f64 - single.ops_executed as f64).abs() > 1.0
                || (long.bpb - single.bpb).abs() > 1e-9,
            "one-long-life scoring is indistinguishable here; test has no teeth"
        );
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
