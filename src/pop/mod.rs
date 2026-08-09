//! Population evaluation, selection, and evolution loop.

pub mod analytics;
mod evolve;
mod select;

pub use evolve::{evaluate_pop_bpb_only, evolve, EvolutionResult, GenMetrics};
pub use select::{rank_indices, select_parents, RankExpSampler};
