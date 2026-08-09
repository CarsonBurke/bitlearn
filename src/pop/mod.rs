//! Population evaluation, selection, and evolution loop.

pub mod analytics;
mod evolve;
pub mod lexicase;
pub mod select;

pub use evolve::{evaluate_pop_bpb_only, evolve, EvolutionResult, GenMetrics};
pub use lexicase::LexicaseSampler;
pub use select::{rank_indices, realized_effective_n, ParentSampler, RankSampler};
