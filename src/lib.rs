//! bitlearn: evolve von Neumann soft-bit programs that compress language under
//! a compute budget (fitness ≈ accuracy/compute, reported as bpb).
//!
//! I/O is the **raw UTF-8 bit stream**, MSB-first. Soft `K_IN` / `K_OUT` select
//! a sensor reach and an emission length in `1..=SENSOR_BITS_MAX` /
//! `1..=MOTOR_BITS_MAX` **bits**, both re-read every step, so how far ahead the
//! organism commits is its own decision *at each point* rather than a constant
//! of the harness. Nothing marks a character boundary: the already-revealed
//! prefix of the current byte is simply the most recent sensor bits, which is
//! what makes the chain rule available without a special slot for it. Metric is
//! **bits-per-byte**, and `n_bits = 8 * n_bytes` exactly, so the denominator
//! needs no separate accounting.
//!
//! See `PLAN.md` for the design lock.

pub mod checkpoint;
pub mod chem;
pub mod config;
pub mod data;
pub mod emergence;
pub mod eval;
pub mod field;
pub mod fitness;
pub mod genome;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_alg;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_machine;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_ringram;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_tcpu;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_ha32;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_ht32;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_ht24;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_softvm;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_unifield;
#[cfg(all(feature = "mujoco", feature = "rocm"))]
pub mod hc_soft;
#[cfg(feature = "mujoco")]
pub mod hc_field;
#[cfg(feature = "mujoco")]
pub mod hc_field32;
#[cfg(feature = "mujoco")]
pub mod hc_mujoco;
#[cfg(feature = "rocm")]
pub mod hip_rt;
pub mod pop;
pub mod rng;
pub mod softcpu;
pub mod substrate;
pub mod tb;

pub use config::Config;
pub use pop::EvolutionResult;
