//! Germline genomes: seeds, replication birth, optional crossover.

mod crossover;
mod init;
mod mutate;
pub mod reference;
mod replicate;
pub mod seeds;

pub use crossover::crossover;
pub use init::init_population;
pub use mutate::{mutate, mutate_budgeted};
pub use replicate::{
    apply_residual_entropy, change_fraction, content_change_fraction, delete_segment,
    duplicate_segment, finalize_zygote, length_log2_ratio, length_step, pair_distance,
    realign_parent, replicate, replicate_chemistry, replicate_with_stats, BirthEntropy, LengthEdit,
    MutationPhysics, PairDistance,
};
