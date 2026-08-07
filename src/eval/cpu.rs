//! Rayon / serial CPU evaluation → AgentScore.

use crate::config::Config;
use crate::data::CpSlice;
use crate::fitness::score_genome_full;
use crate::fitness::AgentScore;
use rayon::prelude::*;

pub fn evaluate_pop_cpu(
    genomes: &[Vec<f32>],
    stream: &CpSlice<'_>,
    cfg: &Config,
) -> Vec<AgentScore> {
    let f = |g: &Vec<f32>| {
        score_genome_full(
            g,
            stream,
            cfg.ops_per_bit,
            cfg.eps,
            cfg.hard_ops_budget,
            cfg.mem_coeff,
            cfg.efficiency_kappa,
        )
    };
    if cfg.parallel {
        genomes.par_iter().map(f).collect()
    } else {
        genomes.iter().map(f).collect()
    }
}
