//! Fixed chemistry: soft-bit von Neumann machine.

pub mod isa;
pub mod machine;

pub use isa::{decode_addr, decode_opcode, encode_addr, encode_opcode, Opcode, INSN_STRIDE};
pub use machine::{
    binary_nll_bits, eval_genome, eval_genome_nll_bits, eval_genome_trace, ops_this_step,
    CpPrediction, EvalStats, Machine,
};
