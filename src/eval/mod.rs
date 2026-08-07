//! Population evaluation backends (CPU / CUDA).

mod cpu;
#[cfg(feature = "cuda")]
mod cuda;

use crate::config::{Config, Device};
use crate::data::CpSlice;
use crate::fitness::AgentScore;

pub use cpu::evaluate_pop_cpu;

/// Score every genome; returns per-agent selection bundles (lower `score` better).
pub fn evaluate_pop(
    genomes: &[Vec<f32>],
    stream: &CpSlice<'_>,
    cfg: &Config,
) -> anyhow::Result<Vec<AgentScore>> {
    match cfg.device {
        Device::Cpu => Ok(evaluate_pop_cpu(genomes, stream, cfg)),
        Device::Cuda => {
            #[cfg(feature = "cuda")]
            {
                match cuda::evaluate_pop_cuda(genomes, stream, cfg) {
                    Ok(v) => Ok(v),
                    Err(e) => {
                        eprintln!("cuda eval failed ({e}); falling back to CPU");
                        Ok(evaluate_pop_cpu(genomes, stream, cfg))
                    }
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("binary built without `cuda` feature")
            }
        }
        Device::Auto => {
            #[cfg(feature = "cuda")]
            {
                if cuda::cuda_available() {
                    match cuda::evaluate_pop_cuda(genomes, stream, cfg) {
                        Ok(v) => return Ok(v),
                        Err(e) => eprintln!("cuda auto failed ({e}); using CPU"),
                    }
                }
            }
            Ok(evaluate_pop_cpu(genomes, stream, cfg))
        }
    }
}

/// Flatten genomes into **cell-major** layout matching the CUDA kernel:
/// `out[cell * pop + agent] = genome[agent][cell]` for `cell < L`, else untouched.
///
/// Only true-length cells are written (no full pad fill). Caller must size
/// `out` to `pop * n_max`. Returns per-agent lengths.
pub fn flatten_genomes_cell_major(
    genomes: &[Vec<f32>],
    n_max: usize,
    out: &mut [f32],
) -> Vec<u32> {
    let pop = genomes.len();
    debug_assert_eq!(out.len(), pop.saturating_mul(n_max));
    let mut lengths = vec![0u32; pop];
    for (agent, g) in genomes.iter().enumerate() {
        let l = g.len().min(n_max);
        lengths[agent] = l as u32;
        for cell in 0..l {
            out[cell * pop + agent] = g[cell];
        }
    }
    lengths
}

/// Agent-major pad (legacy helpers / benches). Prefer cell-major for CUDA.
pub fn flatten_genomes_padded(genomes: &[Vec<f32>], n_max: usize) -> (Vec<f32>, Vec<u32>) {
    let pop = genomes.len();
    let mut out = vec![0.0f32; pop * n_max];
    let mut lengths = vec![0u32; pop];
    for (i, g) in genomes.iter().enumerate() {
        let l = g.len().min(n_max);
        lengths[i] = l as u32;
        out[i * n_max..i * n_max + l].copy_from_slice(&g[..l]);
    }
    (out, lengths)
}
