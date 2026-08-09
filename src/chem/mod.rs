//! Fixed chemistry: soft-bit von Neumann machine.

pub mod gemm;
pub mod isa;
pub mod machine;
pub mod profile;

pub use gemm::{
    block_mac_cost, block_mac_cost_max, block_mac_cost_optimal, exec_block_mac, gemm_waste,
};
pub use isa::{
    decode_addr, decode_ip, decode_opcode, encode_addr, encode_addr_at, encode_ip, encode_opcode,
    insn_cost, tile_index, Opcode, BLOCK_K, INSN_STRIDE,
};
pub use machine::{
    binary_nll_bits, context_dependence, context_sensitivity, eval_genome, eval_genome_cases,
    eval_genome_nll_bits, eval_genome_trace, eval_genome_traced, ops_granted, ops_per_step,
    BitPrediction, CellRole, CellTrace, EvalStats, Machine,
};
pub use profile::{profile_dynamic, profile_static, ChemProfile, CHEM_PROBE_BUDGET};
