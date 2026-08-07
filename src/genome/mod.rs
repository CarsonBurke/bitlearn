//! Germline genomes: seeds, replication birth, optional crossover.

mod crossover;
mod init;
mod mutate;
mod replicate;
pub mod seeds;

pub use crossover::crossover;
pub use init::init_population;
pub use mutate::{mutate, mutate_budgeted};
pub use replicate::{
    apply_residual_entropy, change_fraction, content_change_fraction, finalize_zygote,
    pair_distance, replicate, replicate_with_stats, BirthEntropy, PairDistance,
};
