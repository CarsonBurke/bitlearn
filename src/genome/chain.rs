//! Compact, corpus-free online chain-rule scaffold.
//!
//! The tape emits one bit at a time and learns one probability at every node of
//! the within-byte prefix tree. All 255 estimates share one ordinary, evolvable
//! EMA rate. The full sensor history is exposed, but the seed reads only the
//! newest truth and the current-byte prefix, so this is behaviorally the same
//! within-byte model. A traversed blank-NOP garden after the fixed body gives
//! local mutations and tandem duplications executable room without relocating
//! the probability table.

use crate::chem::isa::{
    encode_addr_at, encode_opcode, Opcode, ADDR_ABS_WINDOW, ADDR_UNITS, INSN_STRIDE,
};
use crate::config::{
    encode_width, BULK_START, K_IN_IDX, K_OUT_IDX, MOTOR_BASE, MOTOR_BITS_MAX, SENSOR_BASE,
    SENSOR_BITS_MAX,
};
use crate::genome::seeds::{blank_genome, predict_entry};

const CHAIN_NODES: usize = 255;
const N_INSN: usize = 21;
const DATA_BASE: usize = BULK_START + N_INSN * INSN_STRIDE;

const ZERO: usize = DATA_BASE;
const C_UNIT: usize = ZERO + 1;
const P_BASE_ADDR: usize = C_UNIT + 1;
const NODE_INDEX: usize = P_BASE_ADDR + 1;
const SENSOR_SCALED: usize = NODE_INDEX + 1;
const ROTATE_TMP: usize = SENSOR_SCALED + 1;
const HISTORY_PRESENT: usize = ROTATE_TMP + 1;
const ONE: usize = HISTORY_PRESENT + 1;
const GATED_RATE: usize = ONE + 1;
const RATE: usize = GATED_RATE + 1;
const RING_BASE: usize = RATE + 1;
const P_TABLE_BASE: usize = RING_BASE + 8;
const STATE_END: usize = P_TABLE_BASE + CHAIN_NODES;
/// Evolvable magnitude used only by the opt-in typed lag-8 bridge species.
pub const ONLINE_CHAIN_LAG8_RATE: usize = STATE_END;
const EXTENSION_ENTRY: usize =
    (ONLINE_CHAIN_LAG8_RATE + 1 + INSN_STRIDE - 1) / INSN_STRIDE * INSN_STRIDE;
/// First executable garden word; the opt-in typed bridge prewires its operands.
pub const ONLINE_CHAIN_LAG8_BRIDGE: usize = EXTENSION_ENTRY;
/// Neutral executable words after the fixed body, including the final `Halt`.
const EXTENSION_WORDS: usize = 32;

/// Exclusive end of every cell occupied by [`online_chain_scaffold`].
pub const ONLINE_CHAIN_END: usize = EXTENSION_ENTRY + EXTENSION_WORDS * INSN_STRIDE;

const _: () = {
    assert!(STATE_END == 697);
    assert!(EXTENSION_ENTRY == 700);
    assert!(ONLINE_CHAIN_END == 828);
    assert!(ONLINE_CHAIN_END <= ADDR_ABS_WINDOW);
};

/// Build an online byte-categorical learner with no corpus-derived parameters.
///
/// Every node begins at one half and performs the fixed-rate update
/// `p <- p + (truth-p)*rate` after its prediction is revealed. `rate` is one
/// writable tape cell, not a harness hyperparameter. The seed exposes the full
/// 168-bit sensor and reads the newest truth at its stable final slot; older
/// history is available to evolved instructions without changing this seed's
/// prediction trace.
pub fn online_chain_scaffold(n: usize, rate: f32) -> Vec<f32> {
    assert!(
        n >= ADDR_ABS_WINDOW,
        "online_chain_scaffold needs n >= {ADDR_ABS_WINDOW}, got {n}"
    );
    assert!(
        (0.0..=1.0).contains(&rate),
        "online_chain_scaffold rate must be finite and in [0,1], got {rate}"
    );
    debug_assert_eq!(predict_entry(n), BULK_START);

    let entry = predict_entry(n);
    let mut g = blank_genome(n);
    g[K_IN_IDX] = encode_width(SENSOR_BITS_MAX, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);

    g[ZERO] = 0.0;
    g[C_UNIT] = 1.0 / ADDR_UNITS as f32;
    g[P_BASE_ADDR] = encode_addr_at(P_TABLE_BASE, entry);
    g[NODE_INDEX] = 0.0;
    g[SENSOR_SCALED] = 0.0;
    g[ROTATE_TMP] = 0.0;
    g[HISTORY_PRESENT] = 0.0;
    g[ONE] = 1.0;
    g[GATED_RATE] = 0.0;
    g[RATE] = rate;
    for k in 0..8 {
        g[RING_BASE + k] = if k == 7 { 0.0 } else { 1.0 };
    }
    for p in &mut g[P_TABLE_BASE..STATE_END] {
        *p = 0.5;
    }

    let mut at = entry;
    let mut emit = |g: &mut Vec<f32>, op: Opcode, d: usize, a: usize, b: usize| {
        g[at] = encode_opcode(op);
        g[at + 1] = encode_addr_at(d, at);
        g[at + 2] = encode_addr_at(a, at);
        g[at + 3] = encode_addr_at(b, at);
        at += INSN_STRIDE;
    };

    // The latest revealed bit always occupies the final sensor slot when the
    // full history port is exposed. Gate the absent first sensor to rate zero.
    let truth = SENSOR_BASE + SENSOR_BITS_MAX - 1;
    emit(&mut g, Opcode::Mul, GATED_RATE, RATE, HISTORY_PRESENT);
    let update_p_at = entry + INSN_STRIDE * 2;
    emit(
        &mut g,
        Opcode::SatAdd,
        update_p_at + 1,
        NODE_INDEX,
        P_BASE_ADDR,
    );
    emit(&mut g, Opcode::Lerp, P_TABLE_BASE, truth, GATED_RATE);
    emit(&mut g, Opcode::Copy, HISTORY_PRESENT, ONE, ZERO);

    // Rotate: ring[k] -> ring[k+1], ring[7] wraps to ring[0].
    emit(&mut g, Opcode::Copy, ROTATE_TMP, RING_BASE + 7, ZERO);
    for k in (0..7).rev() {
        emit(&mut g, Opcode::Copy, RING_BASE + k + 1, RING_BASE + k, ZERO);
    }
    emit(&mut g, Opcode::Copy, RING_BASE, ROTATE_TMP, ZERO);

    // Descend: node <- (2*node + 1 + revealed_bit) * byte_boundary_gate.
    emit(&mut g, Opcode::SatAdd, NODE_INDEX, NODE_INDEX, NODE_INDEX);
    emit(&mut g, Opcode::Mul, SENSOR_SCALED, truth, C_UNIT);
    emit(
        &mut g,
        Opcode::SatAdd,
        NODE_INDEX,
        NODE_INDEX,
        SENSOR_SCALED,
    );
    emit(&mut g, Opcode::SatAdd, NODE_INDEX, NODE_INDEX, C_UNIT);
    emit(&mut g, Opcode::Mul, NODE_INDEX, NODE_INDEX, RING_BASE);

    let load_p_at = entry + 19 * INSN_STRIDE;
    emit(
        &mut g,
        Opcode::SatAdd,
        load_p_at + 2,
        NODE_INDEX,
        P_BASE_ADDR,
    );
    emit(&mut g, Opcode::Copy, MOTOR_BASE, P_TABLE_BASE, ZERO);
    // Leave the fixed body through an absolute jump. State lies entirely before
    // the garden, so a tandem duplication inside the garden does not relocate
    // the learned table. Blank words decode as neutral NOPs; mutating one can
    // activate new history-consuming code on the very next life.
    emit(&mut g, Opcode::Jmp, ZERO, EXTENSION_ENTRY, ZERO);

    debug_assert_eq!(at, entry + N_INSN * INSN_STRIDE);
    let halt_at = EXTENSION_ENTRY + (EXTENSION_WORDS - 1) * INSN_STRIDE;
    g[halt_at] = encode_opcode(Opcode::Halt);
    g[halt_at + 1] = encode_addr_at(ZERO, halt_at);
    g[halt_at + 2] = encode_addr_at(entry, halt_at);
    g[halt_at + 3] = encode_addr_at(ZERO, halt_at);
    g
}

/// Opt-in typed stepping-stone control: the ordinary chain plus a dormant NOP
/// whose operands already name a lag-8 residual update. Activating its opcode
/// tests one-cell *activation* of a hand-specified dependency, not discovery.
pub fn online_chain_bridge_scaffold(n: usize, rate: f32, residual_rate: f32) -> Vec<f32> {
    assert!(
        (0.0..=1.0).contains(&residual_rate),
        "bridge rate must be finite and in [0,1]"
    );
    let mut g = online_chain_scaffold(n, rate);
    let lag8 = SENSOR_BASE + SENSOR_BITS_MAX - 8;
    g[ONLINE_CHAIN_LAG8_RATE] = residual_rate;
    g[ONLINE_CHAIN_LAG8_BRIDGE + 1] = encode_addr_at(MOTOR_BASE, ONLINE_CHAIN_LAG8_BRIDGE);
    g[ONLINE_CHAIN_LAG8_BRIDGE + 2] = encode_addr_at(lag8, ONLINE_CHAIN_LAG8_BRIDGE);
    g[ONLINE_CHAIN_LAG8_BRIDGE + 3] =
        encode_addr_at(ONLINE_CHAIN_LAG8_RATE, ONLINE_CHAIN_LAG8_BRIDGE);
    g
}

/// Cross-byte positive control: condition every within-byte node on the bit
/// exactly eight stream positions back.
///
/// This remains corpus-free and fits in the 1024-cell absolute window, but it
/// supplies the cross-byte architecture explicitly. It is therefore a measured
/// destination/reference for scaffold reachability experiments, not a default
/// discovery seed.
pub fn lag8_chain_reference(n: usize, rate: f32) -> Vec<f32> {
    const N: usize = 24;
    const DATA: usize = BULK_START + N * INSN_STRIDE;
    const Z: usize = DATA;
    const UNIT: usize = Z + 1;
    const BASE: usize = UNIT + 1;
    const NODE: usize = BASE + 1;
    const TABLE_INDEX: usize = NODE + 1;
    const SCALED: usize = TABLE_INDEX + 1;
    const ROT: usize = SCALED + 1;
    const PRESENT: usize = ROT + 1;
    const O: usize = PRESENT + 1;
    const GATED: usize = O + 1;
    const LR: usize = GATED + 1;
    const RING: usize = LR + 1;
    const TABLE: usize = RING + 8;
    const END: usize = TABLE + 2 * CHAIN_NODES;
    const _: () = assert!(END == 965);

    assert!(
        n >= ADDR_ABS_WINDOW,
        "lag8 chain needs n >= {ADDR_ABS_WINDOW}"
    );
    assert!(
        (0.0..=1.0).contains(&rate),
        "rate must be finite and in [0,1]"
    );
    let entry = predict_entry(n);
    let mut g = blank_genome(n);
    g[K_IN_IDX] = encode_width(SENSOR_BITS_MAX, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
    g[Z] = 0.0;
    g[UNIT] = 1.0 / ADDR_UNITS as f32;
    g[BASE] = encode_addr_at(TABLE, entry);
    g[NODE] = 0.0;
    g[TABLE_INDEX] = 0.0;
    g[SCALED] = 0.0;
    g[ROT] = 0.0;
    g[PRESENT] = 0.0;
    g[O] = 1.0;
    g[GATED] = 0.0;
    g[LR] = rate;
    for k in 0..8 {
        g[RING + k] = if k == 7 { 0.0 } else { 1.0 };
    }
    g[TABLE..END].fill(0.5);

    let newest = SENSOR_BASE + SENSOR_BITS_MAX - 1;
    let lag8 = SENSOR_BASE + SENSOR_BITS_MAX - 8;
    let mut at = entry;
    let mut emit = |g: &mut Vec<f32>, op: Opcode, d: usize, a: usize, b: usize| {
        g[at] = encode_opcode(op);
        g[at + 1] = encode_addr_at(d, at);
        g[at + 2] = encode_addr_at(a, at);
        g[at + 3] = encode_addr_at(b, at);
        at += INSN_STRIDE;
    };

    emit(&mut g, Opcode::Mul, GATED, LR, PRESENT);
    let update_at = entry + 2 * INSN_STRIDE;
    emit(&mut g, Opcode::SatAdd, update_at + 1, TABLE_INDEX, BASE);
    emit(&mut g, Opcode::Lerp, TABLE, newest, GATED);
    emit(&mut g, Opcode::Copy, PRESENT, O, Z);
    emit(&mut g, Opcode::Copy, ROT, RING + 7, Z);
    for k in (0..7).rev() {
        emit(&mut g, Opcode::Copy, RING + k + 1, RING + k, Z);
    }
    emit(&mut g, Opcode::Copy, RING, ROT, Z);

    emit(&mut g, Opcode::SatAdd, NODE, NODE, NODE);
    emit(&mut g, Opcode::Mul, SCALED, newest, UNIT);
    emit(&mut g, Opcode::SatAdd, NODE, NODE, SCALED);
    emit(&mut g, Opcode::SatAdd, NODE, NODE, UNIT);
    emit(&mut g, Opcode::Mul, NODE, NODE, RING);

    emit(&mut g, Opcode::SatAdd, TABLE_INDEX, NODE, NODE);
    emit(&mut g, Opcode::Mul, SCALED, lag8, UNIT);
    emit(&mut g, Opcode::SatAdd, TABLE_INDEX, TABLE_INDEX, SCALED);
    let load_at = entry + 22 * INSN_STRIDE;
    emit(&mut g, Opcode::SatAdd, load_at + 2, TABLE_INDEX, BASE);
    emit(&mut g, Opcode::Copy, MOTOR_BASE, TABLE, Z);
    emit(&mut g, Opcode::Halt, Z, entry, Z);
    debug_assert_eq!(at, entry + N * INSN_STRIDE);
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::{eval_genome_trace, Machine};
    use crate::data::BitSlice;

    fn prequential_trace(w: &BitSlice<'_>, rate: f32) -> Vec<f32> {
        let mut probs = [0.5f32; CHAIN_NODES];
        let mut previous_node = None;
        let mut out = Vec::with_capacity(w.n_bits());
        for pos in 0..w.n_bits() {
            if let Some(node) = previous_node {
                let truth = w.bit(pos - 1) as f32;
                probs[node] += (truth - probs[node]) * rate;
            }
            let phase = pos & 7;
            let mut prefix = 0usize;
            for k in 0..phase {
                prefix = (prefix << 1) | w.bit(pos - phase + k) as usize;
            }
            let node = (1usize << phase) - 1 + prefix;
            out.push(probs[node]);
            previous_node = Some(node);
        }
        out
    }

    #[test]
    fn trace_matches_independent_fixed_rate_model() {
        let bytes = (0u8..=255).collect::<Vec<_>>();
        let w = BitSlice { bytes: &bytes };
        let rate = 0.037;
        let want = prequential_trace(&w, rate);
        for n in [1024, 4096] {
            let (_, got) = eval_genome_trace(
                &online_chain_scaffold(n, rate),
                &w,
                128,
                1e-6,
                128 * w.n_bits(),
            );
            for (record, &expected) in got.iter().zip(&want) {
                assert_eq!(record.m_bits, 1);
                assert!(
                    (record.p - expected as f64).abs() < 2e-6,
                    "n={n} pos={} got={} expected={expected}",
                    record.pos,
                    record.p,
                );
            }
        }
    }

    #[test]
    fn first_absent_sensor_does_not_update_root() {
        let bytes = [b'A'];
        let w = BitSlice { bytes: &bytes };
        let rate = 0.04;
        let mut machine = Machine::from_owned(online_chain_scaffold(1024, rate), 256);
        machine.inject_sensor_bits(&w, 0, machine.sensor_bits());
        machine.run_ops(128);
        assert_eq!(machine.c[P_TABLE_BASE], 0.5);
        machine.inject_sensor_bits(&w, 1, machine.sensor_bits());
        machine.run_ops(128);
        let expected = 0.5 + (w.bit(0) as f32 - 0.5) * rate;
        assert!((machine.c[P_TABLE_BASE] - expected).abs() < 1e-7);
    }

    #[test]
    fn exposes_history_and_leaves_growth_room() {
        use crate::genome::seeds::REPLICATION_ENTRY;
        assert_eq!(STATE_END, 697);
        assert_eq!(ONLINE_CHAIN_END, 828);
        assert!(ONLINE_CHAIN_END < REPLICATION_ENTRY);
        let g = online_chain_scaffold(1024, 0.04);
        assert_eq!(
            crate::config::decode_width(g[K_IN_IDX], SENSOR_BITS_MAX),
            SENSOR_BITS_MAX
        );
        for at in (EXTENSION_ENTRY..ONLINE_CHAIN_END - INSN_STRIDE).step_by(INSN_STRIDE) {
            assert_eq!(crate::chem::decode_opcode(g[at]), Opcode::Nop);
        }
        assert_eq!(
            crate::chem::decode_opcode(g[ONLINE_CHAIN_END - INSN_STRIDE]),
            Opcode::Halt
        );
        assert!(g[ONLINE_CHAIN_END..REPLICATION_ENTRY]
            .iter()
            .all(|&c| c == 0.5));
    }

    #[test]
    fn lag8_bridge_is_behaviorally_neutral_until_one_opcode_activation() {
        let bytes = (0u8..=255).cycle().take(512).collect::<Vec<_>>();
        let w = BitSlice { bytes: &bytes };
        let untyped = online_chain_scaffold(1024, 0.04);
        assert!(
            untyped[ONLINE_CHAIN_LAG8_BRIDGE..ONLINE_CHAIN_LAG8_BRIDGE + INSN_STRIDE]
                .iter()
                .all(|&v| v == 0.5)
        );
        let base = online_chain_bridge_scaffold(1024, 0.04, 0.008);
        let (_, plain) = eval_genome_trace(&base, &w, 128, 1e-6, 128 * w.n_bits());
        assert_eq!(
            crate::chem::decode_opcode(base[ONLINE_CHAIN_LAG8_BRIDGE]),
            Opcode::Nop
        );
        let mut active = base.clone();
        active[ONLINE_CHAIN_LAG8_BRIDGE] = encode_opcode(Opcode::Lerp);
        let (_, bridged) = eval_genome_trace(&active, &w, 128, 1e-6, 128 * w.n_bits());
        assert!(
            plain.iter().zip(&bridged).skip(8).any(|(a, b)| a.p != b.p),
            "one opcode activation did not express lag-8 history"
        );
    }

    #[test]
    fn tandem_duplication_inside_code_garden_preserves_prediction() {
        let bytes = (0u8..=127).collect::<Vec<_>>();
        let w = BitSlice { bytes: &bytes };
        let parent = online_chain_scaffold(1024, 0.04);
        let mut child = parent.clone();
        crate::genome::replicate::duplicate_segment(
            &mut child,
            EXTENSION_ENTRY + INSN_STRIDE,
            INSN_STRIDE,
        );
        let (_, a) = eval_genome_trace(&parent, &w, 128, 1e-6, 128 * w.n_bits());
        let (_, b) = eval_genome_trace(&child, &w, 128, 1e-6, 128 * w.n_bits());
        assert_eq!(a.len(), b.len());
        for (left, right) in a.iter().zip(&b) {
            assert_eq!(left.p, right.p);
        }
    }

    #[test]
    #[should_panic(expected = "rate must be finite and in [0,1]")]
    fn rejects_non_finite_rate() {
        let _ = online_chain_scaffold(1024, f32::NAN);
    }

    #[test]
    fn lag8_reference_is_a_real_cross_byte_tape() {
        let bytes = (0u8..=255).cycle().take(2048).collect::<Vec<_>>();
        let w = BitSlice { bytes: &bytes };
        let rate = 0.04f32;
        let mut table = [0.5f32; 2 * CHAIN_NODES];
        let mut previous = None;
        let mut want = Vec::with_capacity(w.n_bits());
        for pos in 0..w.n_bits() {
            if let Some(i) = previous {
                table[i] += (w.bit(pos - 1) as f32 - table[i]) * rate;
            }
            let phase = pos & 7;
            let mut prefix = 0usize;
            for k in 0..phase {
                prefix = (prefix << 1) | w.bit(pos - phase + k) as usize;
            }
            let node = (1usize << phase) - 1 + prefix;
            let context = if pos < 8 { 1 } else { w.bit(pos - 8) as usize };
            let i = 2 * node + context;
            want.push(table[i]);
            previous = Some(i);
        }
        let (_, got) = eval_genome_trace(
            &lag8_chain_reference(1024, rate),
            &w,
            128,
            1e-6,
            128 * w.n_bits(),
        );
        for (record, expected) in got.iter().zip(want) {
            assert!(
                (record.p - expected as f64).abs() < 2e-6,
                "pos {}",
                record.pos
            );
        }
    }
}
