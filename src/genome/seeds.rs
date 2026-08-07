//! Seed organisms (initial conditions, not harness laws).
//!
//! Under codepoint-aligned patches:
//! - weak next-codepoint predictor (COPY sensor-patch bits → motor-patch bits)
//! - mutating replicator that, during the harness *replication phase*
//!   (sensor fed with thermal noise), sparsely perturbs the bulk
//!
//! Evolution may overwrite or abandon them. They are not privileged opcodes.

use rand::Rng;

use crate::chem::{encode_addr, encode_opcode, Opcode};
use crate::config::{
    encode_k, BULK_START, CP_BITS, INSN_STRIDE, IP_IDX, K_IN_IDX, K_OUT_IDX, LEN_IDX, MOTOR_BASE,
    SENSOR_BASE, SENSOR_IDX,
};
use crate::genome::replicate::encode_length;

/// Default entry for prediction life (harness resets IP here after birth).
pub fn predict_entry(_n: usize) -> usize {
    BULK_START
}

/// Words occupied by the lag-1 codepoint predictor (CP_BITS COPYs + JMP).
pub fn predictor_words() -> usize {
    CP_BITS + 1
}

/// Default entry for replication phase.
///
/// Placed **after** the predictor island so mutator sites never overwrite
/// the lag-1 COPY program. Aligned to `INSN_STRIDE` within free bulk.
pub fn replicate_entry(n: usize) -> usize {
    let after_pred = BULK_START + predictor_words() * INSN_STRIDE;
    let raw = (n / 2).max(after_pred + INSN_STRIDE);
    let aligned = raw - (raw.saturating_sub(BULK_START) % INSN_STRIDE);
    let max_at = n.saturating_sub(INSN_STRIDE);
    aligned.min(max_at).max(after_pred.min(max_at))
}

/// Blank bulk with ports initialized (k_in=k_out=1, length proposal = n).
pub fn blank_genome(n: usize) -> Vec<f32> {
    use crate::config::{MOTOR_CELLS, SENSOR_CELLS};
    let mut g = vec![0.5f32; n];
    // Clear full sensor / motor patches.
    let sens_end = (SENSOR_BASE + SENSOR_CELLS).min(n);
    for i in SENSOR_BASE..sens_end {
        g[i] = 0.0;
    }
    let mot_end = (MOTOR_BASE + MOTOR_CELLS).min(n);
    for i in MOTOR_BASE..mot_end {
        g[i] = 0.5;
    }
    if n > IP_IDX {
        g[IP_IDX] = encode_addr(predict_entry(n), n);
    }
    if n > K_IN_IDX {
        g[K_IN_IDX] = encode_k(1);
    }
    if n > K_OUT_IDX {
        g[K_OUT_IDX] = encode_k(1);
    }
    if n > LEN_IDX {
        g[LEN_IDX] = encode_length(n, n, n.max(n));
    }
    g
}

fn plant_insn(g: &mut [f32], n: usize, at: usize, op: Opcode, d: usize, a: usize, b: usize) {
    if at + INSN_STRIDE > n {
        return;
    }
    g[at] = encode_opcode(op);
    g[at + 1] = encode_addr(d, n);
    g[at + 2] = encode_addr(a, n);
    g[at + 3] = encode_addr(b, n);
}

/// Predictor stub: COPY each of the first codepoint's sensor bits → motor bits,
/// then JMP back to predict entry. With default k_in=k_out=1 this is lag-1 CP copy.
pub fn plant_predictor(g: &mut [f32], n: usize) {
    let pe = predict_entry(n);
    // Need CP_BITS COPY words + 1 JMP.
    let words_needed = CP_BITS + 1;
    if pe + words_needed * INSN_STRIDE > n {
        // Fallback: single COPY of first soft-bit.
        plant_insn(g, n, pe, Opcode::Copy, MOTOR_BASE, SENSOR_BASE, SENSOR_BASE);
        if pe + INSN_STRIDE * 2 <= n {
            plant_insn(g, n, pe + INSN_STRIDE, Opcode::Jmp, 0, pe, pe);
        }
        return;
    }
    for b in 0..CP_BITS {
        let at = pe + b * INSN_STRIDE;
        plant_insn(
            g,
            n,
            at,
            Opcode::Copy,
            MOTOR_BASE + b,
            SENSOR_BASE + b,
            SENSOR_BASE + b,
        );
    }
    let halt_at = pe + CP_BITS * INSN_STRIDE;
    plant_insn(g, n, halt_at, Opcode::Jmp, 0, pe, pe);
}

/// Mutating replicator island: under thermal sensor noise, COPY sensor into
/// several bulk targets, then JMP spin at replicate entry.
pub fn plant_mutating_replicator(g: &mut [f32], n: usize, n_sites: usize) {
    let re = replicate_entry(n);
    let pe = predict_entry(n);
    let prog_words = n_sites + 1; // sites + terminal jmp
    let prog_len = prog_words * INSN_STRIDE;
    let targets_start = (re + prog_len + INSN_STRIDE).min(n.saturating_sub(1));

    for i in 0..n_sites {
        let at = re + i * INSN_STRIDE;
        if at + INSN_STRIDE > n {
            break;
        }
        let span = n.saturating_sub(targets_start).max(1);
        let dest = targets_start + ((i * 7 + 3) % span);
        // Never write over ports/patches or the predictor entry island.
        let dest = if dest < BULK_START || (dest >= pe && dest < pe + (CP_BITS + 1) * INSN_STRIDE) {
            targets_start
        } else {
            dest
        };
        plant_insn(g, n, at, Opcode::Copy, dest, SENSOR_IDX, SENSOR_IDX);
    }
    let halt_at = re + n_sites * INSN_STRIDE;
    if halt_at + INSN_STRIDE <= n {
        plant_insn(g, n, halt_at, Opcode::Jmp, 0, re, re);
    }
}

/// Full seed: predictor + mutating replicator.
pub fn seed_predictor_mutating_replicator(n: usize, n_mut_sites: usize) -> Vec<f32> {
    let mut g = blank_genome(n);
    for i in BULK_START..n {
        g[i] = 0.5;
    }
    plant_predictor(&mut g, n);
    plant_mutating_replicator(&mut g, n, n_mut_sites);
    if n > LEN_IDX {
        g[LEN_IDX] = encode_length(n, 512.min(n), n.max(512));
    }
    if n > K_IN_IDX {
        g[K_IN_IDX] = encode_k(1);
    }
    if n > K_OUT_IDX {
        g[K_OUT_IDX] = encode_k(1);
    }
    g
}

/// Identity-leaning seed: predictor only; replicate entry is JMP spin.
pub fn seed_predictor_identity_replicator(n: usize) -> Vec<f32> {
    let mut g = blank_genome(n);
    plant_predictor(&mut g, n);
    let re = replicate_entry(n);
    plant_insn(&mut g, n, re, Opcode::Jmp, 0, re, re);
    if n > LEN_IDX {
        g[LEN_IDX] = encode_length(n, 512.min(n), n.max(512));
    }
    if n > K_IN_IDX {
        g[K_IN_IDX] = encode_k(1);
    }
    if n > K_OUT_IDX {
        g[K_OUT_IDX] = encode_k(1);
    }
    g
}

/// Random soup with optional light structure.
pub fn seed_random<R: Rng + ?Sized>(rng: &mut R, n: usize, with_predictor: bool) -> Vec<f32> {
    let mut g = blank_genome(n);
    for i in BULK_START..n {
        g[i] = rng.gen_range(0.0f32..1.0);
    }
    if with_predictor {
        plant_predictor(&mut g, n);
    }
    g
}

/// Initialize population: mixture of seed species + random.
///
/// `seed_frac` of slots get hand-crafted seeds (half mutating, half identity);
/// remainder is random soup (half with predictor stub).
pub fn init_population<R: Rng + ?Sized>(
    rng: &mut R,
    pop: usize,
    n: usize,
    seed_frac: f64,
    mut_sites: usize,
) -> Vec<Vec<f32>> {
    let n_seed = ((pop as f64) * seed_frac.clamp(0.0, 1.0)).round() as usize;
    let n_seed = n_seed.min(pop);
    let mut out = Vec::with_capacity(pop);
    for i in 0..pop {
        if i < n_seed {
            if i % 2 == 0 {
                let mut g = seed_predictor_mutating_replicator(n, mut_sites);
                if n > BULK_START {
                    let j = rng.gen_range(BULK_START..n);
                    g[j] = (g[j] + rng.gen_range(-0.05..0.05)).clamp(0.0, 1.0);
                }
                out.push(g);
            } else {
                out.push(seed_predictor_identity_replicator(n));
            }
        } else {
            let with_pred = rng.gen_bool(0.5);
            out.push(seed_random(rng, n, with_pred));
        }
    }
    for i in (1..out.len()).rev() {
        let j = rng.gen_range(0..=i);
        out.swap(i, j);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::replicate::replicate;
    use crate::config::Config;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn seed_shapes() {
        let g = seed_predictor_mutating_replicator(512, 4);
        assert_eq!(g.len(), 512);
        assert!(g.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn mutating_seed_varies_under_replication() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let parent = seed_predictor_mutating_replicator(512, 6);
        let cfg = Config {
            n_init: 512,
            n_min: 512,
            n_max: 1024,
            replication_ops: 64,
            fallback_edits: 0,
            birth_entropy_target: 0.05,
            ..Config::default()
        };
        let mut differed = false;
        for _ in 0..8 {
            let child = replicate(&mut rng, &parent, &cfg);
            if child
                .iter()
                .zip(parent.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6)
                || child.len() != parent.len()
            {
                differed = true;
                break;
            }
        }
        assert!(differed, "mutating replicator seed should change under thermal noise");
    }

    #[test]
    fn replicate_entry_after_predictor() {
        let n = 512;
        let pe = predict_entry(n);
        let re = replicate_entry(n);
        let pred_end = pe + predictor_words() * INSN_STRIDE;
        assert!(re >= pred_end, "re={re} pred_end={pred_end}");
    }

    #[test]
    fn dual_seed_keeps_predictor_copies() {
        use crate::chem::isa::decode_opcode;
        use crate::chem::Opcode;
        let g = seed_predictor_mutating_replicator(512, 6);
        let pe = predict_entry(512);
        // First few predictor words must still be COPY (not overwritten by mutator).
        for b in 0..CP_BITS {
            let at = pe + b * INSN_STRIDE;
            assert_eq!(
                decode_opcode(g[at]),
                Opcode::Copy,
                "predictor word {b} clobbered"
            );
        }
    }
}
