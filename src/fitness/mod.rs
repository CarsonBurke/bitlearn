//! Scoring: binary NLL, bits-per-byte, and efficiency selection scores.

pub mod baseline;
pub mod bpb;
pub mod score;

pub use baseline::{constant_bpb, markov_bpb, report as baseline_report, unigram_bpb, BaselineReport};
pub use bpb::{bits_per_byte, score_genome, score_genome_bpb, score_genome_full};
pub use score::{compute_used, selection_score, AgentScore};
pub use crate::chem::binary_nll_bits;
