//! Rayon / serial CPU evaluation → AgentScore.

use crate::config::Config;
use crate::data::CpSlice;
use crate::fitness::baseline::pos_bit_marginal_bpb;
use crate::fitness::score::AgentScore;
use crate::fitness::score_genome;
use rayon::prelude::*;

pub fn evaluate_pop_cpu(
    genomes: &[Vec<f32>],
    stream: &CpSlice<'_>,
    cfg: &Config,
) -> Vec<AgentScore> {
    // One oracle pass for the whole pop (same train window).
    let bpb_marg = pos_bit_marginal_bpb(stream, cfg.eps);
    let f = |g: &Vec<f32>| {
        let s = score_genome(g, stream, cfg.ops_per_bit, cfg.eps, cfg.hard_ops_budget);
        AgentScore::from_parts(
            s.bpb(),
            s.ops_executed,
            g.len(),
            s.n_bits,
            cfg.mem_coeff,
            cfg.hard_ops_budget,
            cfg.efficiency_kappa,
            bpb_marg,
        )
    };
    if cfg.parallel {
        genomes.par_iter().map(f).collect()
    } else {
        genomes.iter().map(f).collect()
    }
}
