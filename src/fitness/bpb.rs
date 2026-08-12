//! Bits-per-byte from next-bit NLL over the raw stream.

use crate::chem::{binary_nll_bits as chem_nll, eval_genome, EvalStats};
use crate::data::BitSlice;
use crate::fitness::score::{AgentScore, LifeCost};
use rayon::prelude::*;

#[inline]
pub fn bits_per_byte(nll_bits: f64, n_bytes: usize) -> f64 {
    if n_bytes == 0 {
        return f64::INFINITY;
    }
    nll_bits / n_bytes as f64
}

/// Teacher-forced eval of one genome over one window.
pub fn score_genome(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> EvalStats {
    eval_genome(genome, w, ops_per_step, eps, hard_ops_budget)
}

pub fn score_genome_bpb(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> f64 {
    score_genome(genome, w, ops_per_step, eps, hard_ops_budget).bpb()
}

/// Full agent score for selection (`bpb + compute rent`).
///
/// The reference line is [`crate::fitness::baseline::byte_pos_marginal_bpb`] —
/// the byte-aligned constant emitter. It is a per-window constant, carried for
/// reporting and never ranked on: see [`crate::fitness::score`] for why
/// subtracting one cannot change a within-generation ranking.
pub fn score_genome_full(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
    mem_coeff: f64,
    kappa: f64,
) -> AgentScore {
    let (s, trace) = crate::chem::eval_genome_traced(genome, w, ops_per_step, eps, hard_ops_budget);
    let bpb_marg = crate::fitness::baseline::byte_pos_marginal_bpb(w, eps);
    AgentScore::from_life(
        LifeCost {
            description_bits: trace.description_bits(s.n_steps),
            ..LifeCost::from_eval(&s, bpb_marg)
        },
        mem_coeff,
        hard_ops_budget,
        kappa,
    )
}

/// Score a long held-out slice as a sequence of independent **train-length
/// lives** rather than one very long life.
///
/// The per-step allowance is `hard_ops_budget / n_bits`
/// ([`crate::chem::ops_per_step`]), read off the window being evaluated, so
/// evaluating a 4x longer stream in one life silently runs the organism at a 4x
/// smaller ops-per-step share — a different machine from the one selection
/// ranked. This confound was invisible while champions were constant-motor
/// emitters (a constant output is invariant to op share); it is not invisible
/// once anything context-dependent evolves.
///
/// Each window gets a fresh machine and the full budget. `bpb` pools NLL over
/// all bytes actually scored; `ops_executed`, `ops_granted` and `n_pred` are
/// reported as **per-life means** so the compute rent stays on the same scale as
/// a train score (which is a single life).
pub fn score_genome_windowed_full(
    genome: &[f32],
    w: &BitSlice<'_>,
    window_bytes: usize,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
    mem_coeff: f64,
    kappa: f64,
) -> AgentScore {
    // Lives are independent — each window gets a fresh machine — so this is
    // embarrassingly parallel, and it is the val path's whole cost: widening
    // `val_bytes` to cover a real val file is hundreds of traced lives per
    // pass, which serially would dominate a GPU run's wall clock. The windows
    // are mapped in parallel but **reduced in index order** below, so the
    // float accumulation is bit-identical to the serial version.
    let wins: Vec<BitSlice<'_>> = w.byte_windows(window_bytes).collect();
    let per_win: Vec<(f64, usize, usize, usize, usize, usize, f64, f64)> = wins
        .par_iter()
        .map(|win| {
            let (s, trace) =
                crate::chem::eval_genome_traced(genome, win, ops_per_step, eps, hard_ops_budget);
            (
                s.nll_bits,
                s.n_bytes,
                s.n_bits,
                s.ops_executed,
                s.ops_granted,
                s.n_steps,
                trace.description_bits(s.n_steps),
                // Reference line under the same protocol: refit per window,
                // weighted by the window's own byte count (== `s.n_bytes`,
                // since a life scores every byte of its window — but the
                // reference is a property of the window, so it is priced off
                // the window).
                crate::fitness::baseline::byte_pos_marginal_bpb(win, eps) * win.n_bytes() as f64,
            )
        })
        .collect();

    let (mut nll, mut bytes, mut bits, mut ops, mut granted, mut marg_nll, mut lives) =
        (0.0f64, 0usize, 0usize, 0usize, 0usize, 0.0f64, 0usize);
    let mut desc_bits = 0.0f64;
    let mut steps = 0usize;
    for &(w_nll, w_bytes, w_bits, w_ops, w_granted, w_steps, w_desc, w_marg) in &per_win {
        nll += w_nll;
        bytes += w_bytes;
        bits += w_bits;
        ops += w_ops;
        granted += w_granted;
        steps += w_steps;
        desc_bits += w_desc;
        marg_nll += w_marg;
        lives += 1;
    }
    let life = if lives == 0 || bytes == 0 {
        LifeCost {
            bpb: f64::INFINITY,
            bpb_marg: f64::INFINITY,
            genome_len: genome.len(),
            ..Default::default()
        }
    } else {
        LifeCost {
            bpb: nll / bytes as f64,
            bpb_marg: marg_nll / bytes as f64,
            ops_executed: ops / lives,
            ops_granted: granted / lives,
            genome_len: genome.len(),
            n_pred: bits / lives,
            // Per-life mean, like the ops terms: the rent divides by a
            // per-life `n_pred / 8`, so the ratio matches a train score.
            description_bits: desc_bits / lives as f64,
            n_steps: steps / lives,
            // A sketch is a property of one life on one window; sketches from
            // different windows do not sum to anything an archive could bin
            // on, so the windowed score reports none rather than a fiction.
            motor_sketch: 0.0,
        }
    };
    AgentScore::from_life(life, mem_coeff, hard_ops_budget, kappa)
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
    use crate::data::ByteStream;

    #[test]
    fn half_probability_costs_exactly_eight_bits_per_byte() {
        let n_bytes = 10;
        let bits = vec![0u8; n_bytes * 8];
        let probs = vec![0.5; n_bytes * 8];
        let b = bpb_from_predictions(&bits, &probs, 1e-6, n_bytes);
        assert!((b - 8.0).abs() < 1e-9, "bpb={b}");
    }

    /// The whole point of windowing: four repeats of the same text score exactly
    /// like one copy, because each life sees the same window at the same
    /// ops-per-step share. Scoring the 4x stream as one life does *not* — that
    /// gap is the train/val confound this exists to remove.
    #[test]
    fn windowed_score_is_invariant_to_stream_length() {
        let unit = "the quick brown fox jumps over the lazy dog. ";
        let one = ByteStream::from_str(unit);
        let four = ByteStream::from_str(&unit.repeat(4));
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

    /// The charge only exists if production scorers populate it: delete the
    /// `description_bits` wiring from `score_genome_full` and this fails on a
    /// CPU-only machine — `gpu_parity` cannot cover for it there.
    #[test]
    fn full_scorers_charge_the_traced_description() {
        let unit = "the quick brown fox jumps over the lazy dog. ";
        let one = ByteStream::from_str(unit);
        let four = ByteStream::from_str(&unit.repeat(4));
        let g = crate::genome::seeds::seed_predictor_identity_replicator(512);
        let (eps, budget, mem_c, kappa) = (1e-6, 4096, 0.25, 0.25);

        let sl = one.slice(0, one.n_cp());
        let single = score_genome_full(&g, &sl, 0, eps, budget, mem_c, kappa);
        let (stats, trace) = crate::chem::eval_genome_traced(&g, &sl, 0, eps, budget);
        let expect = trace.description_bits(stats.n_steps);
        assert!(expect > 0.0, "fixture must have parameters to charge");
        assert_eq!(single.description_bits, expect, "score_genome_full");
        assert!(
            single.description_bpb > 0.0,
            "the charge must reach the ranked score"
        );

        // Same invariance the ops terms get: four identical windows charge
        // the per-life description, not four lives' worth.
        let windowed = score_genome_windowed_full(
            &g,
            &four.slice(0, four.n_cp()),
            one.n_bytes(),
            0,
            eps,
            budget,
            mem_c,
            kappa,
        );
        assert_eq!(windowed.description_bits, expect, "windowed per-life mean");
    }

    #[test]
    fn score_genome_finite() {
        let stream = ByteStream::from_str("hello world");
        let sl = stream.slice(0, stream.n_cp());
        let g = vec![0.5f32; 512];
        let b = score_genome_bpb(&g, &sl, 0, 1e-6, 1000);
        assert!(b.is_finite());
    }
}
