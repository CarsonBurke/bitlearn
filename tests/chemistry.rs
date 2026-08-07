//! Chemistry / ISA unit tests (codepoint-aligned patches).

use bitlearn::chem::isa::{decode_addr, decode_opcode, encode_addr, encode_opcode, Opcode};
use bitlearn::chem::{eval_genome, Machine};
use bitlearn::config::{
    encode_k, BULK_START, CP_BITS, IP_IDX, K_IN_IDX, K_OUT_IDX, MOTOR_BASE, SENSOR_BASE,
};
use bitlearn::data::CpStream;

#[test]
fn opcode_roundtrip() {
    for code in 0..8u8 {
        let op = Opcode::from_u8(code);
        let cell = encode_opcode(op);
        assert_eq!(decode_opcode(cell), op);
    }
}

#[test]
fn addr_roundtrip() {
    let n = 128;
    for i in 0..n {
        let cell = encode_addr(i, n);
        assert_eq!(decode_addr(cell, n), i);
    }
}

#[test]
fn copy_sensor_to_motor_predicts_repeat() {
    // Plant COPY of each of first CP_BITS sensor→motor cells, then JMP.
    let n = BULK_START + (CP_BITS + 2) * 4;
    let mut g = vec![0.5f32; n];
    g[IP_IDX] = encode_addr(BULK_START, n);
    g[K_IN_IDX] = encode_k(1);
    g[K_OUT_IDX] = encode_k(1);
    for b in 0..CP_BITS {
        let at = BULK_START + b * 4;
        g[at] = encode_opcode(Opcode::Copy);
        g[at + 1] = encode_addr(MOTOR_BASE + b, n);
        g[at + 2] = encode_addr(SENSOR_BASE + b, n);
        g[at + 3] = encode_addr(0, n);
    }
    let jmp_at = BULK_START + CP_BITS * 4;
    g[jmp_at] = encode_opcode(Opcode::Jmp);
    g[jmp_at + 1] = encode_addr(0, n);
    g[jmp_at + 2] = encode_addr(BULK_START, n);
    g[jmp_at + 3] = encode_addr(0, n);

    // Stream of identical codepoints: lag-1 copy is perfect after first step.
    let stream = CpStream::from_str("aaaaaaaa");
    let sl = stream.slice(0, stream.n_cp());
    let stats = eval_genome(&g, &sl, 64, 1e-6, 1_000_000);
    // First prediction has empty/wrong context → some NLL; rest near-perfect.
    assert!(stats.bpb() < 8.0, "bpb={}", stats.bpb());
    assert!(stats.n_bytes > 0);
}

#[test]
fn run_ops_charges_budget() {
    let n = BULK_START + 32;
    let mut g = vec![0.5f32; n];
    g[IP_IDX] = encode_addr(BULK_START, n);
    let mut m = Machine::from_genome(&g, 10);
    let exec = m.run_ops(10);
    assert_eq!(exec, 10);
    assert_eq!(m.ops_left, 0);
}
