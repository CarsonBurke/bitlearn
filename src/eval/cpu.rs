//! Rayon / serial CPU evaluation → AgentScore.

use crate::chem::eval_genome_cases;
use crate::config::Config;
use crate::data::BitSlice;
use crate::fitness::baseline::byte_pos_marginal_bpb;
use crate::fitness::score::{AgentScore, CasePartition, LifeCost};
use rayon::prelude::*;

pub fn evaluate_pop_cpu(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> Vec<AgentScore> {
    evaluate_pop_cpu_cases(genomes, stream, cfg, 0, CasePartition::default()).0
}

/// As [`evaluate_pop_cpu`], also returning raw per-case NLL bits in case-major
/// order (`out[case * pop + agent]`). `n_cases == 0` returns an empty vector.
pub fn evaluate_pop_cpu_cases(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
    n_cases: usize,
    case_mode: CasePartition,
) -> (Vec<AgentScore>, Vec<f64>) {
    // One oracle pass for the whole pop (same train window).
    let bpb_marg = byte_pos_marginal_bpb(stream, cfg.eps);
    let f = |g: &Vec<f32>| {
        let mut cases = vec![0.0f64; n_cases];
        let s = eval_genome_cases(
            g,
            stream,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            &mut cases,
            case_mode,
        );
        let score = AgentScore::from_life(
            LifeCost::from_eval(&s, bpb_marg),
            cfg.mem_coeff,
            cfg.hard_ops_budget,
            cfg.efficiency_kappa,
        );
        (score, cases)
    };
    let per_agent: Vec<(AgentScore, Vec<f64>)> = if cfg.parallel {
        genomes.par_iter().map(f).collect()
    } else {
        genomes.iter().map(f).collect()
    };

    let pop = per_agent.len();
    let mut scores = Vec::with_capacity(pop);
    let mut nll = vec![0.0f64; n_cases * pop];
    for (a, (s, cases)) in per_agent.into_iter().enumerate() {
        scores.push(s);
        for (c, v) in cases.into_iter().enumerate() {
            nll[c * pop + a] = v;
        }
    }
    (scores, nll)
}
