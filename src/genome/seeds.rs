//! Seed organisms (initial conditions, not harness laws).
//!
//! - weak lag-1 **byte** predictor (COPY sensor-patch bits → motor-patch bits)
//! - mutating replicator that, during the harness *replication phase*
//!   (sensor fed with thermal noise), sparsely perturbs the bulk
//!
//! Evolution may overwrite or abandon them. They are not privileged opcodes.

use rand::Rng;

use crate::chem::isa::{ADDR_ABS_WINDOW, ADDR_FINE_REACH};
use crate::chem::{encode_addr, encode_addr_at, encode_ip, encode_opcode, Opcode};
use crate::config::{
    encode_width, BULK_START, INSN_STRIDE, IP_IDX, K_IN_IDX, K_OUT_IDX, LEN_IDX, MOTOR_BASE,
    MOTOR_BITS_MAX, SENSOR_BASE, SENSOR_BITS_MAX, SENSOR_IDX,
};

/// Stream bits the seed predictor reads and emits per step.
///
/// Eight, so the seed is the lag-1 *byte* predictor: sensor cell `j` holds the
/// bit at the same position of the previous byte, and the emission is a whole
/// byte. That also lands the seed on the byte-aligned rung, which is where a
/// constant emitter does best (see `fitness::baseline::byte_pos_marginals`) —
/// the seed starts where the cheap structure is and has to earn the rest.
///
/// Not a law: `K_IN`/`K_OUT` are ordinary cells and the first mutation can move
/// them anywhere in `1..=168`.
pub const SEED_PORT_BITS: usize = 8;
use crate::genome::replicate::encode_length;

/// Default entry for prediction life (harness resets IP here after birth).
pub fn predict_entry(_n: usize) -> usize {
    BULK_START
}

/// Words occupied by the lag-1 byte predictor (`SEED_PORT_BITS` COPYs + JMP).
pub fn predictor_words() -> usize {
    SEED_PORT_BITS + 1
}

/// Default entry for replication phase.
///
/// Placed **after** the predictor island so mutator sites never overwrite
/// the lag-1 COPY program. Aligned to `INSN_STRIDE` within free bulk.
///
/// **A fixed address, not `n/2`.** It used to be the latter, which made the
/// replication entry point literally a fraction of genome length — the same
/// disease as the old `decode_addr`, on the control-flow axis: every length
/// change moved where replication began. It also has to sit inside
/// [`crate::chem::isa::ADDR_ABS_WINDOW`] so a jump to it is absolute and
/// therefore position-independent. `n` is kept in the signature only to clamp
/// on tapes shorter than the entry, which `n_min` already precludes.
pub fn replicate_entry(n: usize) -> usize {
    let after_pred = BULK_START + predictor_words() * INSN_STRIDE;
    let at = after_pred + INSN_STRIDE;
    debug_assert!(at < crate::chem::isa::ADDR_ABS_WINDOW);
    at.min(n.saturating_sub(INSN_STRIDE))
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
        g[IP_IDX] = encode_ip(predict_entry(n));
    }
    if n > K_IN_IDX {
        g[K_IN_IDX] = encode_width(SEED_PORT_BITS, SENSOR_BITS_MAX);
    }
    if n > K_OUT_IDX {
        g[K_OUT_IDX] = encode_width(SEED_PORT_BITS, MOTOR_BITS_MAX);
    }
    if n > LEN_IDX {
        g[LEN_IDX] = encode_length(n);
    }
    g
}

/// Plant one instruction word at `at`.
///
/// Operands are encoded **relative to `at`**, which is what makes a planted
/// program relocatable. `encode_addr_at` panics on an unreachable target: for a
/// seed that is a layout bug (state placed further than `ADDR_FINE_REACH` from
/// the code that uses it), not a runtime condition.
fn plant_insn(g: &mut [f32], n: usize, at: usize, op: Opcode, d: usize, a: usize, b: usize) {
    if at + INSN_STRIDE > n {
        return;
    }
    g[at] = encode_opcode(op);
    g[at + 1] = encode_addr_at(d, at);
    g[at + 2] = encode_addr_at(a, at);
    g[at + 3] = encode_addr_at(b, at);
}

/// Predictor stub: COPY each sensor bit → the motor cell at the same offset,
/// then JMP back to predict entry.
///
/// With the seed's `SEED_PORT_BITS` ports this is the lag-1 byte predictor —
/// "the next byte is the byte I just saw". A deliberately weak organism: it
/// emits hard 0/1 probabilities, so every bit it gets wrong costs `-log2(eps)`,
/// and it loses to a blank tape on any real text. What it plants is *structure*
/// — a loop that reads the sensor and writes the motor every step — which
/// mutation can soften and specialise. Half the initial population is random
/// soup precisely because this one is not meant to win as-is.
pub fn plant_predictor(g: &mut [f32], n: usize) {
    let pe = predict_entry(n);
    let words_needed = predictor_words();
    if pe + words_needed * INSN_STRIDE > n {
        // Fallback: single COPY of first soft-bit.
        plant_insn(g, n, pe, Opcode::Copy, MOTOR_BASE, SENSOR_BASE, SENSOR_BASE);
        if pe + INSN_STRIDE * 2 <= n {
            plant_insn(g, n, pe + INSN_STRIDE, Opcode::Jmp, 0, pe, pe);
        }
        return;
    }
    for b in 0..SEED_PORT_BITS {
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
    let halt_at = pe + SEED_PORT_BITS * INSN_STRIDE;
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

    // Mutator targets must be *nameable* from the instruction that writes them:
    // either inside [`ADDR_ABS_WINDOW`], which any instruction can name from
    // anywhere, or within `ADDR_FINE_REACH` of it. Spreading them across the
    // whole tape (the old `n - targets_start`) was fine when an address was a
    // fraction of `L`; it is a layout bug now, and `encode_addr_at` panics on
    // it.
    //
    // The window is the `max` of the two, not the relative reach alone: the old
    // form gave `min(n, re + 512) = 944`, which threw away the 80 cells between
    // there and the absolute window that every site can name for free.
    let reach_end = n.min((re + ADDR_FINE_REACH).max(ADDR_ABS_WINDOW));
    let span = reach_end.saturating_sub(targets_start);
    for i in 0..n_sites {
        let at = re + i * INSN_STRIDE;
        if at + INSN_STRIDE > n || span == 0 {
            break;
        }
        let dest = targets_start + ((i * 7 + 3) % span);
        // Never write over ports/patches or the predictor entry island.
        let dest =
            if dest < BULK_START || (dest >= pe && dest < pe + predictor_words() * INSN_STRIDE) {
                targets_start
            } else {
                dest
            };
        // A seed that cannot name its own target plants nothing there rather
        // than panicking: `n_sites` is a config knob (`--seed-mut-sites`), and a
        // request the layout cannot honour is a quiet no-op, not a crash. The
        // reachable maximum is pinned in `Config::validate`.
        if encode_addr(dest, at).is_none() {
            continue;
        }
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
        g[LEN_IDX] = encode_length(n);
    }
    if n > K_IN_IDX {
        g[K_IN_IDX] = encode_width(SEED_PORT_BITS, SENSOR_BITS_MAX);
    }
    if n > K_OUT_IDX {
        g[K_OUT_IDX] = encode_width(SEED_PORT_BITS, MOTOR_BITS_MAX);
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
        g[LEN_IDX] = encode_length(n);
    }
    if n > K_IN_IDX {
        g[K_IN_IDX] = encode_width(SEED_PORT_BITS, SENSOR_BITS_MAX);
    }
    if n > K_OUT_IDX {
        g[K_OUT_IDX] = encode_width(SEED_PORT_BITS, MOTOR_BITS_MAX);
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
    use crate::config::Config;
    use crate::genome::replicate::replicate;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn seed_shapes() {
        let g = seed_predictor_mutating_replicator(1024, 4);
        assert_eq!(g.len(), 1024);
        assert!(g.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn mutating_seed_varies_under_replication() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let parent = seed_predictor_mutating_replicator(1024, 6);
        let cfg = Config {
            n_init: 1024,
            n_min: 1024,
            n_max: 2048,
            replication_ops: 64,
            birth_mutation_cells: 2.0,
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
        assert!(
            differed,
            "mutating replicator seed should change under thermal noise"
        );
    }

    #[test]
    fn replicate_entry_after_predictor() {
        let n = 1024;
        let pe = predict_entry(n);
        let re = replicate_entry(n);
        let pred_end = pe + predictor_words() * INSN_STRIDE;
        assert!(re >= pred_end, "re={re} pred_end={pred_end}");
    }

    #[test]
    fn dual_seed_keeps_predictor_copies() {
        use crate::chem::isa::decode_opcode;
        use crate::chem::Opcode;
        let g = seed_predictor_mutating_replicator(1024, 6);
        let pe = predict_entry(1024);
        // First few predictor words must still be COPY (not overwritten by mutator).
        for b in 0..SEED_PORT_BITS {
            let at = pe + b * INSN_STRIDE;
            assert_eq!(
                decode_opcode(g[at]),
                Opcode::Copy,
                "predictor word {b} clobbered"
            );
        }
    }
    /// Every mutator site the seed is asked for must actually be planted, and
    /// `Config::validate` must reject a count the layout cannot name. Silently
    /// dropping sites gives a seed with fewer mutators than the config says.
    #[test]
    fn every_requested_mutator_site_is_planted_up_to_the_validated_bound() {
        use crate::chem::isa::{decode_addr, decode_opcode, ADDR_ABS_WINDOW};
        use crate::chem::Opcode;

        let n = 1024usize;
        let re = replicate_entry(n);
        let max_sites = (ADDR_ABS_WINDOW - (re + 2 * INSN_STRIDE)) / INSN_STRIDE;
        for sites in [1usize, 6, 32, max_sites] {
            let g = seed_predictor_mutating_replicator(n, sites);
            for i in 0..sites {
                let at = re + i * INSN_STRIDE;
                assert_eq!(
                    decode_opcode(g[at]),
                    Opcode::Copy,
                    "sites={sites} site {i} missing"
                );
                let dest = decode_addr(g[at + 1], at, n);
                assert!(dest.is_some(), "sites={sites} site {i} target dangles");
                assert!(
                    dest.unwrap() >= BULK_START,
                    "sites={sites} site {i} writes a port"
                );
            }
            // Terminal spin.
            let halt_at = re + sites * INSN_STRIDE;
            assert_eq!(decode_opcode(g[halt_at]), Opcode::Jmp, "sites={sites}");
        }

        let ok = Config {
            n_init: n,
            n_min: n,
            seed_mut_sites: max_sites,
            ..Config::default()
        };
        assert!(ok.validate().is_ok(), "{:?}", ok.validate());
        let too_many = Config {
            seed_mut_sites: max_sites + 1,
            ..ok.clone()
        };
        assert!(
            too_many.validate().is_err(),
            "unnameable site count was accepted"
        );
    }
}
