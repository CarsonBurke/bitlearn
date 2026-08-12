//! Population evaluation, selection, and evolution loop.

pub mod analytics;
pub mod archive;
mod evolve;
mod metrics;
pub mod select;

pub use archive::Archive;
pub use evolve::{evaluate_pop_bpb_only, evolve, EvolutionResult};
pub use metrics::GenMetrics;
pub use select::{rank_indices, realized_effective_n, RankSampler};
