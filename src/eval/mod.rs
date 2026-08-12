//! Population evaluation backends (CPU / CUDA).

mod cpu;
#[cfg(feature = "cuda")]
mod cuda;

use crate::config::{Config, Device};
use crate::data::BitSlice;
use crate::fitness::AgentScore;

pub use cpu::{
    evaluate_pop_cpu, evaluate_pop_cpu_cross_byte_ablated, evaluate_pop_cpu_cross_byte_l1,
};

/// Whether a CUDA device is present and the kernel loaded.
///
/// `false` without the `cuda` feature. Parity tests gate on this and then treat
/// a CUDA error as a *failure*, so "no GPU here" and "the GPU path is broken"
/// stay distinguishable.
pub fn cuda_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        cuda::cuda_available()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Score every genome; returns per-agent selection bundles (lower `score` better).
pub fn evaluate_pop(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> anyhow::Result<Vec<AgentScore>> {
    match cfg.device {
        Device::Cpu => Ok(evaluate_pop_cpu(genomes, stream, cfg)),
        // Explicit `--device cuda` does **not** fall back. Silently running on
        // CPU turns a GPU-sized run into one that will not finish, and it makes
        // every CUDA/CPU parity test compare CPU against CPU and pass green
        // exactly when the device is broken. `Device::Auto` is the mode that
        // means "use CUDA if you can"; this one means "use CUDA".
        Device::Cuda => {
            #[cfg(feature = "cuda")]
            {
                cuda::evaluate_pop_cuda(genomes, stream, cfg)
                    .map_err(|e| e.context("cuda eval failed (--device cuda does not fall back)"))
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
                        Ok(s) => return Ok(s),
                        Err(e) => eprintln!("cuda auto failed ({e}); using CPU"),
                    }
                }
            }
            Ok(evaluate_pop_cpu(genomes, stream, cfg))
        }
    }
}

/// Score every genome after causally masking sensor history preceding the
/// current byte. Used by the QD behavior descriptor, never by fitness.
pub fn evaluate_pop_cross_byte_ablated(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> anyhow::Result<Vec<AgentScore>> {
    match cfg.device {
        Device::Cpu => Ok(evaluate_pop_cpu_cross_byte_ablated(genomes, stream, cfg)),
        Device::Cuda => {
            #[cfg(feature = "cuda")]
            {
                cuda::evaluate_pop_cuda_cross_byte_ablated(genomes, stream, cfg).map_err(|e| {
                    e.context("cuda ablated eval failed (--device cuda does not fall back)")
                })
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
                    if let Ok(s) = cuda::evaluate_pop_cuda_cross_byte_ablated(genomes, stream, cfg)
                    {
                        return Ok(s);
                    }
                }
            }
            Ok(evaluate_pop_cpu_cross_byte_ablated(genomes, stream, cfg))
        }
    }
}

/// Mean per-bit L1 prediction change under causal removal of lag-8-and-older
/// history. Used only as a QD behavior descriptor, never as fitness.
pub fn evaluate_pop_cross_byte_l1(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> anyhow::Result<Vec<f64>> {
    match cfg.device {
        Device::Cpu => Ok(evaluate_pop_cpu_cross_byte_l1(genomes, stream, cfg)),
        Device::Cuda => {
            #[cfg(feature = "cuda")]
            {
                cuda::evaluate_pop_cuda_cross_byte_l1(genomes, stream, cfg).map_err(|e| {
                    e.context("cuda causal-L1 eval failed (--device cuda does not fall back)")
                })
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
                    if let Ok(d) = cuda::evaluate_pop_cuda_cross_byte_l1(genomes, stream, cfg) {
                        return Ok(d);
                    }
                }
            }
            Ok(evaluate_pop_cpu_cross_byte_l1(genomes, stream, cfg))
        }
    }
}

/// Flatten genomes into **cell-major** layout matching the CUDA kernel:
/// `out[cell * pop + agent] = genome[agent][cell]` for `cell < L`, else untouched.
///
/// Only true-length cells are written (no full pad fill). Caller must size
/// `out` to `pop * n_max`. Returns per-agent lengths.
pub fn flatten_genomes_cell_major(genomes: &[Vec<f32>], n_max: usize, out: &mut [f32]) -> Vec<u32> {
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
