//! Controlled emergence experiments; no handcrafted prediction algorithms.

pub mod collective;
#[cfg(feature = "cuda")]
pub mod collective_cuda;
pub mod collective_ecology;
pub mod collective_genome;
pub mod collective_life;

pub mod environment;
pub mod graph;
pub mod runner;
pub mod select;

/// A score under a hard resource ceiling. No description or compute rent.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Score {
    pub bpb: f64,
    pub work: u64,
}
