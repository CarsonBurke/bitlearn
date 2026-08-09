//! Population evaluation backends (CPU / CUDA).

mod cpu;
#[cfg(feature = "cuda")]
mod cuda;

use crate::config::{Config, Device};
use crate::data::BitSlice;
use crate::fitness::{AgentScore, CaseErrors, CasePartition};

pub use cpu::{evaluate_pop_cpu, evaluate_pop_cpu_cases};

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

/// One generation's evaluation: scalar scores plus, when lexicase selection is
/// running, the per-case errors those scores aggregate.
#[derive(Debug, Clone, Default)]
pub struct PopEval {
    pub scores: Vec<AgentScore>,
    pub cases: CaseErrors,
}

/// Score every genome; returns per-agent selection bundles (lower `score` better).
pub fn evaluate_pop(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> anyhow::Result<Vec<AgentScore>> {
    evaluate_pop_cases(genomes, stream, cfg, 0, CasePartition::default()).map(|e| e.scores)
}

/// [`evaluate_pop`], additionally splitting each life's code length across
/// `n_cases` cases of the window, cut by `case_mode` (see [`CaseErrors`]).
///
/// `n_cases == 0` skips the extra output entirely, so the default rank scheme
/// pays nothing for lexicase existing.
pub fn evaluate_pop_cases(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
    n_cases: usize,
    case_mode: CasePartition,
) -> anyhow::Result<PopEval> {
    // The CUDA kernel accumulates cases in a fixed per-thread `double[MAX_CASES]`,
    // so a larger `n_cases` is an out-of-bounds device write that produces no
    // error and no CPU-side symptom. `Config::validate` catches it for a
    // configured run, but this function takes `n_cases` as a bare argument and is
    // called directly by tests and examples, so the bound is enforced where the
    // value is actually used.
    anyhow::ensure!(
        n_cases <= crate::config::MAX_LEXICASE_CASES,
        "n_cases {n_cases} exceeds MAX_LEXICASE_CASES {}",
        crate::config::MAX_LEXICASE_CASES
    );
    let n_bits = stream.n_bits();
    let finish = |scores: Vec<AgentScore>, nll: Vec<f64>| PopEval {
        cases: CaseErrors::from_case_nll(n_cases, n_bits, case_mode, &nll, &scores),
        scores,
    };
    let on_cpu = || {
        let (s, nll) = evaluate_pop_cpu_cases(genomes, stream, cfg, n_cases, case_mode);
        finish(s, nll)
    };
    match cfg.device {
        Device::Cpu => Ok(on_cpu()),
        // Explicit `--device cuda` does **not** fall back. Silently running on
        // CPU turns a GPU-sized run into one that will not finish, and it makes
        // every CUDA/CPU parity test compare CPU against CPU and pass green
        // exactly when the device is broken. `Device::Auto` is the mode that
        // means "use CUDA if you can"; this one means "use CUDA".
        Device::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let (s, nll) =
                    cuda::evaluate_pop_cuda_cases(genomes, stream, cfg, n_cases, case_mode)
                        .map_err(|e| {
                            e.context("cuda eval failed (--device cuda does not fall back)")
                        })?;
                Ok(finish(s, nll))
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
                    match cuda::evaluate_pop_cuda_cases(genomes, stream, cfg, n_cases, case_mode) {
                        Ok((s, nll)) => return Ok(finish(s, nll)),
                        Err(e) => eprintln!("cuda auto failed ({e}); using CPU"),
                    }
                }
            }
            Ok(on_cpu())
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
