//! Rayon / serial CPU evaluation → AgentScore.

use crate::chem::eval_genome_traced_with_history_mode;
use crate::config::Config;
use crate::data::BitSlice;
use crate::fitness::baseline::byte_pos_marginal_bpb;
use crate::fitness::score::{AgentScore, LifeCost};
use rayon::prelude::*;

/// Mean absolute change in the probability assigned to each stream bit when
/// history is causally removed (all input in thin mode, older cross-byte input
/// in native mode). Unlike a signed sketch,
/// this cannot hide dependence through cancellation, and exact zero means the
/// two prediction streams are bit-for-bit identical.
pub fn evaluate_pop_cpu_cross_byte_l1(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> Vec<f64> {
    let f = |g: &Vec<f32>| {
        let (_, normal) = crate::chem::eval_genome_trace_with_history_mode(
            g,
            stream,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            false,
            cfg.thin_io,
        );
        let (_, ablated) = crate::chem::eval_genome_trace_with_history_mode(
            g,
            stream,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            true,
            cfg.thin_io,
        );
        let n = normal.len().min(ablated.len());
        if n == 0 {
            return 0.0;
        }
        normal
            .iter()
            .zip(&ablated)
            .take(n)
            .map(|(a, b)| (a.p - b.p).abs())
            .sum::<f64>()
            / n as f64
    };
    if cfg.parallel {
        genomes.par_iter().map(f).collect()
    } else {
        genomes.iter().map(f).collect()
    }
}

pub fn evaluate_pop_cpu(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> Vec<AgentScore> {
    evaluate_pop_cpu_with_history_mode(genomes, stream, cfg, false)
}

pub fn evaluate_pop_cpu_cross_byte_ablated(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> Vec<AgentScore> {
    evaluate_pop_cpu_with_history_mode(genomes, stream, cfg, true)
}

fn evaluate_pop_cpu_with_history_mode(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
    ablate_cross_byte_history: bool,
) -> Vec<AgentScore> {
    // One oracle pass for the whole pop (same train window).
    let bpb_marg = byte_pos_marginal_bpb(stream, cfg.eps);
    let f = |g: &Vec<f32>| {
        // Traced: the score charges description rent, and the trace is where
        // description bits come from. Same physics as `eval_genome` — the
        // trace is bookkeeping on the side, never an input to the machine.
        let (s, trace) = eval_genome_traced_with_history_mode(
            g,
            stream,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            ablate_cross_byte_history,
            cfg.thin_io,
        );
        AgentScore::from_life(
            LifeCost {
                description_bits: trace.description_bits(s.n_steps),
                ..LifeCost::from_eval(&s, bpb_marg)
            },
            cfg.mem_coeff,
            cfg.hard_ops_budget,
            cfg.efficiency_kappa,
        )
    };
    if cfg.parallel {
        genomes.par_iter().map(f).collect()
    } else {
        genomes.iter().map(f).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ByteStream;

    /// The train-side charge only exists if this evaluator populates it: on a
    /// CPU-only machine nothing else covers the wiring, so deleting the
    /// `description_bits` line above must fail here, not in `gpu_parity`.
    #[test]
    fn population_eval_charges_the_traced_description() {
        let stream = ByteStream::from_str("the quick brown fox jumps over the lazy dog. ");
        let sl = stream.slice(0, stream.n_cp());
        let g = crate::genome::seeds::seed_predictor_identity_replicator(512);
        let cfg = Config {
            parallel: false,
            ..Config::default()
        };

        let scores = evaluate_pop_cpu(&[g.clone()], &sl, &cfg);
        let (s, trace) = crate::chem::eval_genome_traced(
            &g,
            &sl,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
        );
        let expect = trace.description_bits(s.n_steps);
        assert!(expect > 0.0, "fixture must have parameters to charge");
        assert_eq!(scores[0].description_bits, expect);
        assert!(scores[0].description_bpb > 0.0);
    }

    #[test]
    fn causal_ablation_ignores_within_byte_learning_and_detects_lag8() {
        let stream =
            ByteStream::from_str(&"the quick brown fox; le café; 日本語; abracadabra. ".repeat(80));
        let sl = stream.slice(0, stream.n_cp());
        let genomes = vec![
            crate::genome::online_chain_scaffold(1024, 0.04),
            crate::genome::lag8_chain_reference(1024, 0.04),
        ];
        let cfg = Config {
            parallel: false,
            ops_per_step: 128,
            hard_ops_budget: 128 * sl.n_bits(),
            ..Config::default()
        };
        let normal = evaluate_pop_cpu(&genomes, &sl, &cfg);
        let ablated = evaluate_pop_cpu_cross_byte_ablated(&genomes, &sl, &cfg);
        let causal_l1 = evaluate_pop_cpu_cross_byte_l1(&genomes, &sl, &cfg);
        assert_eq!(
            normal[0].motor_sketch, ablated[0].motor_sketch,
            "within-byte learner moved under a cross-byte intervention"
        );
        assert_eq!(causal_l1[0], 0.0);
        let lag8_distance = causal_l1[1];
        assert!(
            lag8_distance > 1e-7,
            "lag-8 positive control did not move under its causal ablation"
        );
        assert!(
            crate::pop::archive::ctx_bin(lag8_distance) > 1,
            "lag-8 positive control did not clear the descriptor's dust bin"
        );
    }
}
