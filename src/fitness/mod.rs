//! Scoring: binary NLL, bits-per-byte, and efficiency selection scores.

pub mod baseline;
pub mod bpb;
pub mod score;

pub use crate::chem::binary_nll_bits;
pub use baseline::{
    byte_pos_marginal_bpb, byte_pos_marginals, constant_bpb, markov_bpb, report as baseline_report,
    report_windowed as baseline_report_windowed, unigram_bpb, BaselineReport,
};
pub use bpb::{
    bits_per_byte, score_genome, score_genome_bpb, score_genome_full, score_genome_windowed_full,
};
pub use score::{
    case_bit_count, case_of_bit, compute_granted, description_rent, selection_score, AgentScore,
    CaseErrors, CasePartition, LifeCost,
};
