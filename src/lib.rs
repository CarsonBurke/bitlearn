//! bitlearn: evolve von Neumann soft-bit programs that compress language under
//! a compute budget (fitness ≈ accuracy/compute, reported as bpb).
//!
//! I/O is **codepoint-aligned**: soft `K_IN` / `K_OUT` select patch sizes in
//! `1..=K_MAX` codepoints; each codepoint is a `CP_BITS`-wide soft-bit scalar
//! plane. Mid-character splits never occur. Metric is still **bits-per-byte**
//! over the underlying UTF-8 bytes.
//!
//! See `PLAN.md` for the design lock.

pub mod checkpoint;
pub mod chem;
pub mod config;
pub mod data;
pub mod eval;
pub mod fitness;
pub mod genome;
pub mod pop;
pub mod rng;
pub mod tb;

pub use config::Config;
pub use pop::EvolutionResult;
