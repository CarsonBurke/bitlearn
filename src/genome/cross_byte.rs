//! Corpus-blind online byte-order-1 chain learner.
//!
//! The predictor emits one stream bit at a time. Its context is the Cartesian
//! product of the 255 nodes in the current byte's MSB-first prefix tree and the
//! low five bits of the previous byte. The resulting 8,160 probabilities begin
//! at the substrate's distinguished blank value, exactly `0.5`, and share one
//! fixed EMA rate:
//!
//! ```text
//! p[node, previous_byte & 31] += rate * (truth - p[node, previous_byte & 31])
//! ```
//!
//! The first byte has no previous-byte context: it is predicted at `0.5` and
//! does not update the table. Thereafter each bit is predicted, scored by the
//! harness, then updated at the beginning of the following step from the newly
//! revealed teacher-forced truth.
//!
//! The table begins outside the absolute-address window. Both indexed accesses
//! name it through ordinary relative base operands, while their computed index
//! uses the fixed 16K coordinate frame. Appending tape therefore retargets
//! neither the base nor the offset.

use crate::chem::{encode_addr_at, encode_index, encode_opcode, Opcode, INSN_STRIDE};
use crate::config::{
    encode_width, ABSOLUTE_N_MAX, BULK_START, K_IN_IDX, K_OUT_IDX, MOTOR_BASE, MOTOR_BITS_MAX,
    SENSOR_BASE, SENSOR_BITS_MAX,
};
use crate::genome::seeds::{blank_genome, predict_entry};

const CLASSES: usize = 32;
const CHAIN_NODES: usize = 255;

// Keep the data in the absolute window, but out of the straight-line entry.
const ZERO: usize = BULK_START + INSN_STRIDE;
const NODE_UNIT: usize = ZERO + 1;
const RATE: usize = NODE_UNIT + 1;
const ACTIVE_RATE: usize = RATE + 1;
const INDEX: usize = ACTIVE_RATE + 1;
const UPDATE_INDEX: usize = INDEX + 1;
const NODE: usize = UPDATE_INDEX + 1;
const CLASS: usize = NODE + 1;
const CONTEXT_PRESENT: usize = CLASS + 1;
const HISTORY_PRESENT: usize = CONTEXT_PRESENT + 1;
const ONE: usize = HISTORY_PRESENT + 1;
const BOUNDARY: usize = ONE + 1;
const CLASS_GATE: usize = BOUNDARY + 1;
const CANDIDATE: usize = CLASS_GATE + 1;
const SCALED: usize = CANDIDATE + 1;
const SENSOR_SCALED: usize = SCALED + 1;
const ROTATE_TMP: usize = SENSOR_SCALED + 1;
const RING_BASE: usize = ROTATE_TMP + 1;
const WEIGHT_16: usize = RING_BASE + 8;
const WEIGHT_8: usize = WEIGHT_16 + 1;
const WEIGHT_4: usize = WEIGHT_8 + 1;
const WEIGHT_2: usize = WEIGHT_4 + 1;
const WEIGHT_1: usize = WEIGHT_2 + 1;
const DATA_END: usize = WEIGHT_1 + 1;

const CODE_ENTRY: usize = 628;
const BODY_INSNS: usize = 37;
const CODE_END: usize = CODE_ENTRY + BODY_INSNS * INSN_STRIDE;
const INDEXED_STORE_AT: usize = CODE_ENTRY + 3 * INSN_STRIDE;
const INDEXED_LOAD_AT: usize = CODE_ENTRY + 35 * INSN_STRIDE;

/// First cell of the contiguous `(node, previous-byte-low-five-bits)` table.
pub const CROSS_BYTE_TABLE_BASE: usize = 1024;
/// Exclusive end of the 8,160-cell probability table.
pub const CROSS_BYTE_TABLE_END: usize = CROSS_BYTE_TABLE_BASE + CHAIN_NODES * CLASSES;
/// Smallest tape that contains the complete learner.
pub const CROSS_BYTE_CHAIN_MIN_LEN: usize = CROSS_BYTE_TABLE_END;
/// Scalar instructions executed for every emitted bit, including entry and halt.
pub const CROSS_BYTE_CHAIN_OPS_PER_STEP: usize = BODY_INSNS + 1;

const _: () = {
    assert!(DATA_END <= CODE_ENTRY);
    assert!(CODE_END <= CROSS_BYTE_TABLE_BASE);
    assert!(CROSS_BYTE_TABLE_END == 9184);
    assert!(CROSS_BYTE_TABLE_END <= ABSOLUTE_N_MAX);
    assert!(CROSS_BYTE_CHAIN_OPS_PER_STEP == 38);
};

/// Build the corpus-blind 32-context cross-byte chain learner.
///
/// `rate = 0.12` is the train-calibrated fixed-rate setting, but the rate remains one
/// ordinary heritable cell and is accepted as an argument so experiments can
/// change it without changing the program architecture.
///
/// # Panics
///
/// Panics if the tape is shorter than [`CROSS_BYTE_CHAIN_MIN_LEN`], longer than
/// the fixed machine ceiling, or if `rate` is not finite and inside `[0, 1]`.
pub fn cross_byte_chain_scaffold(n: usize, rate: f32) -> Vec<f32> {
    assert!(
        (CROSS_BYTE_CHAIN_MIN_LEN..=ABSOLUTE_N_MAX).contains(&n),
        "cross-byte chain needs n in {CROSS_BYTE_CHAIN_MIN_LEN}..={ABSOLUTE_N_MAX}, got {n}"
    );
    assert!(
        (0.0..=1.0).contains(&rate),
        "cross-byte chain rate must be finite and in [0,1], got {rate}"
    );
    debug_assert_eq!(predict_entry(n), BULK_START);

    let mut g = blank_genome(n);
    g[K_IN_IDX] = encode_width(SENSOR_BITS_MAX, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);

    g[ZERO] = 0.0;
    g[NODE_UNIT] = 1.0 / crate::chem::isa::ADDR_UNITS as f32;
    g[RATE] = rate;
    g[ACTIVE_RATE] = 0.0;
    g[INDEX] = encode_index(0);
    // Until a complete previous byte exists, indexed stores must genuinely
    // dangle rather than merely rewrite a blank table cell with another 0.5.
    g[UPDATE_INDEX] = encode_index(ABSOLUTE_N_MAX - 1);
    g[NODE] = 0.0;
    g[CLASS] = 0.0;
    g[CONTEXT_PRESENT] = 0.0;
    g[HISTORY_PRESENT] = 0.0;
    g[ONE] = 1.0;
    g[BOUNDARY] = 0.0;
    g[CLASS_GATE] = 0.0;
    g[CANDIDATE] = 0.0;
    g[SCALED] = 0.0;
    g[SENSOR_SCALED] = 0.0;
    g[ROTATE_TMP] = 0.0;
    for k in 0..8 {
        g[RING_BASE + k] = if k == 7 { 0.0 } else { 1.0 };
    }
    for (cell, weight) in [
        (WEIGHT_16, 16usize),
        (WEIGHT_8, 8),
        (WEIGHT_4, 4),
        (WEIGHT_2, 2),
        (WEIGHT_1, 1),
    ] {
        g[cell] = weight as f32 / ABSOLUTE_N_MAX as f32;
    }
    g[CROSS_BYTE_TABLE_BASE..CROSS_BYTE_TABLE_END].fill(0.5);

    let mut plant = |at: usize, op: Opcode, d: usize, a: usize, b: usize| {
        g[at] = encode_opcode(op);
        g[at + 1] = encode_addr_at(d, at);
        g[at + 2] = encode_addr_at(a, at);
        g[at + 3] = encode_addr_at(b, at);
    };

    // The fixed harness entry remains in the absolute window. A one-word head
    // reaches code close enough to use the table through exact relative bases.
    plant(BULK_START, Opcode::Jmp, ZERO, CODE_ENTRY, ZERO);

    let truth = SENSOR_BASE + SENSOR_BITS_MAX - 1;
    let low_five = [
        SENSOR_BASE + SENSOR_BITS_MAX - 5,
        SENSOR_BASE + SENSOR_BITS_MAX - 4,
        SENSOR_BASE + SENSOR_BITS_MAX - 3,
        SENSOR_BASE + SENSOR_BITS_MAX - 2,
        SENSOR_BASE + SENSOR_BITS_MAX - 1,
    ];
    let mut at = CODE_ENTRY;
    let mut emit = |op: Opcode, d: usize, a: usize, b: usize| {
        plant(at, op, d, a, b);
        at += INSN_STRIDE;
    };

    // Complete the previous bit's predict -> score -> update transaction.
    // UPDATE_INDEX remains the dangling sentinel throughout byte zero, then
    // follows INDEX exactly once CONTEXT_PRESENT becomes one at byte one.
    emit(Opcode::Mul, ACTIVE_RATE, RATE, CONTEXT_PRESENT);
    emit(Opcode::Lerp, UPDATE_INDEX, INDEX, CONTEXT_PRESENT);
    emit(Opcode::Lerp, MOTOR_BASE, truth, ACTIVE_RATE);
    emit(
        Opcode::IndexedStore,
        CROSS_BYTE_TABLE_BASE,
        MOTOR_BASE,
        UPDATE_INDEX,
    );

    // Rotate the byte-phase ring. Its zero arrives at ring[0] exactly on phase
    // zero; the same bit both resets NODE and opens the class-update gate.
    emit(Opcode::Copy, ROTATE_TMP, RING_BASE + 7, ZERO);
    for k in (0..7).rev() {
        emit(Opcode::Copy, RING_BASE + k + 1, RING_BASE + k, ZERO);
    }
    emit(Opcode::Copy, RING_BASE, ROTATE_TMP, ZERO);
    emit(Opcode::Nand, BOUNDARY, RING_BASE, ONE);

    // At a byte boundary sensor[-5..] is the previous byte's low five bits,
    // MSB to LSB. Powers of two in the fixed index frame produce class/16384.
    emit(Opcode::Mul, CANDIDATE, low_five[0], WEIGHT_16);
    for (&sensor, weight) in low_five[1..]
        .iter()
        .zip([WEIGHT_8, WEIGHT_4, WEIGHT_2, WEIGHT_1])
    {
        emit(Opcode::Mul, SCALED, sensor, weight);
        emit(Opcode::SatAdd, CANDIDATE, CANDIDATE, SCALED);
    }
    emit(Opcode::Mul, CLASS_GATE, BOUNDARY, HISTORY_PRESENT);
    emit(Opcode::Lerp, CLASS, CANDIDATE, CLASS_GATE);
    emit(Opcode::Lerp, CONTEXT_PRESENT, ONE, CLASS_GATE);
    emit(Opcode::Copy, HISTORY_PRESENT, ONE, ZERO);

    // Heap descent within the current byte. Values are in units of 1/2048,
    // matching the 255-node chain scaffold and remaining exact in f32.
    emit(Opcode::SatAdd, NODE, NODE, NODE);
    emit(Opcode::Mul, SENSOR_SCALED, truth, NODE_UNIT);
    emit(Opcode::SatAdd, NODE, NODE, SENSOR_SCALED);
    emit(Opcode::SatAdd, NODE, NODE, NODE_UNIT);
    emit(Opcode::Mul, NODE, NODE, RING_BASE);

    // `(node * 32 + class) / 16384 = node / 512 + class / 16384`.
    emit(Opcode::SatAdd, INDEX, NODE, NODE);
    emit(Opcode::SatAdd, INDEX, INDEX, INDEX);
    emit(Opcode::SatAdd, INDEX, INDEX, CLASS);
    emit(
        Opcode::IndexedLoad,
        MOTOR_BASE,
        CROSS_BYTE_TABLE_BASE,
        INDEX,
    );
    emit(Opcode::Halt, ZERO, BULK_START, ZERO);

    debug_assert_eq!(at, CODE_END);
    debug_assert_eq!(INDEXED_STORE_AT, CODE_ENTRY + 3 * INSN_STRIDE);
    debug_assert_eq!(INDEXED_LOAD_AT, CODE_ENTRY + 35 * INSN_STRIDE);
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::{decode_addr, decode_index, eval_genome_trace, eval_genome_traced, Machine};
    use crate::data::BitSlice;

    fn oracle(w: &BitSlice<'_>, rate: f32) -> (Vec<f32>, [[bool; CLASSES]; CHAIN_NODES]) {
        let mut p = [[0.5f32; CLASSES]; CHAIN_NODES];
        let mut visited = [[false; CLASSES]; CHAIN_NODES];
        let mut out = Vec::with_capacity(w.n_bits());
        for (t, &byte) in w.bytes.iter().enumerate() {
            let class = if t == 0 {
                None
            } else {
                Some((w.bytes[t - 1] & 31) as usize)
            };
            let mut prefix = 0usize;
            for phase in 0..8 {
                let node = (1usize << phase) - 1 + prefix;
                let truth = (byte >> (7 - phase)) & 1;
                if let Some(class) = class {
                    visited[node][class] = true;
                    out.push(p[node][class]);
                    p[node][class] += (truth as f32 - p[node][class]) * rate;
                } else {
                    out.push(0.5);
                }
                prefix = (prefix << 1) | truth as usize;
            }
        }
        (out, visited)
    }

    #[test]
    fn trace_matches_independent_prequential_oracle_for_every_node_and_class() {
        // Each `(class, byte)` pair occurs explicitly, so the current byte's
        // paths collectively visit all 255 nodes under every one of 32 classes.
        let mut bytes = Vec::with_capacity(CLASSES * 256 * 2);
        for class in 0u8..CLASSES as u8 {
            for byte in 0u8..=255 {
                bytes.push(class);
                bytes.push(byte);
            }
        }
        let w = BitSlice { bytes: &bytes };
        let rate = 0.10;
        let (want, visited) = oracle(&w, rate);
        assert!(visited.iter().flatten().all(|&v| v));

        let mut inspect = Machine::from_owned(
            cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, rate),
            128 * w.n_bits(),
        );
        for pos in 0..w.n_bits() {
            inspect.inject_sensor_bits(&w, pos, inspect.sensor_bits());
            inspect.run_ops(128);
            if pos >= 8 && pos & 7 == 0 {
                assert_eq!(
                    decode_index(inspect.c[CLASS]),
                    (w.bytes[pos / 8 - 1] & 31) as usize,
                    "wrong class at bit {pos}"
                );
                assert_eq!(
                    decode_index(inspect.c[INDEX]),
                    (w.bytes[pos / 8 - 1] & 31) as usize,
                    "wrong root index at bit {pos}"
                );
            }
        }

        let (_, got) = eval_genome_trace(
            &cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, rate),
            &w,
            128,
            1e-6,
            128 * w.n_bits(),
        );
        assert_eq!(got.len(), want.len());
        for (record, expected) in got.iter().zip(want) {
            assert_eq!(record.m_bits, 1);
            assert!(
                (record.p - expected as f64).abs() < 2e-6,
                "pos {}: got {}, expected {expected}",
                record.pos,
                record.p,
            );
        }
    }

    #[test]
    fn first_byte_is_half_and_does_not_touch_the_table() {
        let bytes = [0b1010_0110u8];
        let w = BitSlice { bytes: &bytes };
        let rate = 0.10;
        let genome = cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, rate);
        let (_, trace) = eval_genome_traced(&genome, &w, 128, 1e-6, 128 * w.n_bits());
        assert!(trace.written[CROSS_BYTE_TABLE_BASE..CROSS_BYTE_TABLE_END]
            .iter()
            .all(|&written| !written));
        let (_, predictions) = eval_genome_trace(&genome, &w, 128, 1e-6, 128 * w.n_bits());
        assert!(predictions.iter().all(|record| record.p == 0.5));
    }

    #[test]
    fn layout_is_compact_blank_and_uses_relative_table_bases() {
        let g = cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, 0.10);
        assert_eq!(g.len(), CROSS_BYTE_TABLE_END);
        assert_eq!(CROSS_BYTE_TABLE_BASE, 1024);
        assert_eq!(CROSS_BYTE_TABLE_END, 9184);
        assert!(g[CROSS_BYTE_TABLE_BASE..CROSS_BYTE_TABLE_END]
            .iter()
            .all(|&p| p.to_bits() == 0.5f32.to_bits()));
        assert_eq!(
            crate::chem::decode_opcode(g[INDEXED_STORE_AT]),
            Opcode::IndexedStore
        );
        assert_eq!(
            crate::chem::decode_opcode(g[INDEXED_LOAD_AT]),
            Opcode::IndexedLoad
        );
        assert_eq!(
            decode_addr(g[INDEXED_STORE_AT + 1], INDEXED_STORE_AT, g.len()),
            Some(CROSS_BYTE_TABLE_BASE)
        );
        assert_eq!(
            decode_addr(g[INDEXED_LOAD_AT + 2], INDEXED_LOAD_AT, g.len()),
            Some(CROSS_BYTE_TABLE_BASE)
        );
        assert!(CROSS_BYTE_TABLE_BASE >= crate::chem::isa::ADDR_ABS_WINDOW);
        assert_eq!(decode_index(g[UPDATE_INDEX]), ABSOLUTE_N_MAX - 1);
    }

    #[test]
    fn executes_38_scalar_ops_per_bit() {
        let bytes = [0x2a, 0x17, 0xff, 0x00];
        let w = BitSlice { bytes: &bytes };
        let (stats, _) = eval_genome_trace(
            &cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, 0.10),
            &w,
            128,
            1e-6,
            128 * w.n_bits(),
        );
        assert_eq!(stats.n_steps, w.n_bits());
        assert_eq!(
            stats.ops_executed,
            CROSS_BYTE_CHAIN_OPS_PER_STEP * stats.n_steps
        );
    }

    #[test]
    fn appended_blank_tail_does_not_change_predictions() {
        let bytes = (0u8..=255).collect::<Vec<_>>();
        let w = BitSlice { bytes: &bytes };
        let rate = 0.10;
        let (_, compact) = eval_genome_trace(
            &cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, rate),
            &w,
            128,
            1e-6,
            128 * w.n_bits(),
        );
        let (_, extended) = eval_genome_trace(
            &cross_byte_chain_scaffold(ABSOLUTE_N_MAX, rate),
            &w,
            128,
            1e-6,
            128 * w.n_bits(),
        );
        assert_eq!(compact.len(), extended.len());
        for (a, b) in compact.iter().zip(&extended) {
            assert_eq!(a.p, b.p);
        }
    }

    #[test]
    #[should_panic(expected = "cross-byte chain needs n")]
    fn rejects_short_tape() {
        let _ = cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN - 1, 0.10);
    }

    #[test]
    #[should_panic(expected = "rate must be finite")]
    fn rejects_non_finite_rate() {
        let _ = cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, f32::NAN);
    }
}
