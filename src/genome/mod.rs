//! Germline genomes: seeds, replication birth, optional crossover.

pub mod chain;
pub mod cross_byte;
mod crossover;
mod init;
mod mutate;
pub mod reference;
mod replicate;
pub mod seeds;

pub use chain::{
    lag8_chain_reference, online_chain_bridge_scaffold, online_chain_scaffold, ONLINE_CHAIN_END,
    ONLINE_CHAIN_LAG8_BRIDGE, ONLINE_CHAIN_LAG8_RATE,
};
pub use cross_byte::{
    cross_byte_chain_scaffold, CROSS_BYTE_CHAIN_MIN_LEN, CROSS_BYTE_CHAIN_OPS_PER_STEP,
    CROSS_BYTE_TABLE_BASE, CROSS_BYTE_TABLE_END,
};
pub use crossover::crossover;
pub use init::{
    init_population, init_population_with_bridge_share, init_population_with_chain_shares,
};
pub use mutate::{mutate, mutate_budgeted};
pub use replicate::{
    apply_residual_entropy, birth, change_fraction, content_change_fraction, delete_segment,
    duplicate_segment, finalize_zygote, length_log2_ratio, length_step, pair_distance,
    realign_parent, replicate, replicate_chemistry, replicate_with_stats, BirthEntropy, LengthEdit,
    MutationPhysics, PairDistance,
};
