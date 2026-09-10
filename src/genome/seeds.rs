//! Seed organisms (initial conditions, not harness laws).
//!
//! - weak lag-1 **byte** predictor (COPY sensor-patch bits → motor-patch bits)
//! - mutating replicator that, during the harness *replication phase*
//!   (sensor fed with thermal noise), sparsely perturbs the live predictor
//!   island — the only code a prediction life executes, so the perturbations
//!   are expressed rather than silent
//!
//! Evolution may overwrite or abandon them. They are not privileged opcodes.

use rand::Rng;

use crate::chem::{encode_addr_at, encode_ip, encode_opcode, Opcode};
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

/// Fixed germline entry, reserved above every shipped prediction scaffold.
///
/// The earlier entry immediately followed the tiny lag-1 seed. That put it
/// inside the adaptive chain program, so opt-in replication chemistry would
/// start in the middle of prediction code and corrupt the child. Cell 976 is
/// still absolutely addressable, leaves room for eleven mutator words plus a
/// terminal jump at the 1024-cell length floor, and reserves `340..976` for
/// prediction programs and their state.
pub const REPLICATION_ENTRY: usize = 976;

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
    debug_assert_eq!(REPLICATION_ENTRY % INSN_STRIDE, 0);
    debug_assert!(REPLICATION_ENTRY < crate::chem::isa::ADDR_ABS_WINDOW);
    REPLICATION_ENTRY.min(n.saturating_sub(INSN_STRIDE))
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

/// The mutating-replicator seed's mutation rate, planted in
/// [`mutation_rate_cell`]. An ordinary heritable cell, not a law: the harness
/// background can mutate it, so a lineage under `--replication-ops` evolves its
/// own mutation rate.
pub const SEED_MUT_RATE: f32 = 0.25;

/// Heritable rate cell for the mutating-replicator seed: the spare word between
/// the predictor island and [`replicate_entry`]. Inside `ADDR_ABS_WINDOW`, so
/// every mutator site can name it absolutely.
pub fn mutation_rate_cell(n: usize) -> usize {
    let after_pred = BULK_START + predictor_words() * INSN_STRIDE;
    after_pred.min(n.saturating_sub(1))
}

/// Mutating replicator island: under thermal sensor noise, LERP cells of the
/// **predictor island** toward the sensor bit at [`SEED_MUT_RATE`], then JMP
/// spin at replicate entry.
///
/// The targets are the live program, deliberately. A prediction life executes
/// exactly the predictor island — [`predictor_words`] words from
/// [`predict_entry`] — and nothing else, so a mutator that writes anywhere else
/// edits description that is never read: heritable, but expressed nowhere. That
/// was the previous layout (targets in the free bulk *behind* this island's own
/// terminating jump), and it made the chemistry channel's measured phenotypic
/// contribution exactly zero — the same inert-append failure `PLAN.md`
/// documents for whole-bulk duplication. A mutation channel whose every edit is
/// silent cannot be favoured or purged by selection; aiming at the island is
/// what makes `--replication-ops` an experiment about *expressed* variation.
///
/// LERP, not COPY: the replication-phase sensor is a hard thermal 0.0/1.0, and
/// copying that into a live cell saturates it — an operand snaps to address 0
/// or a dangling extreme, an opcode to bin 0 or the tile op. Every hit would be
/// a jump to an extreme rather than a perturbation, which is an error
/// catastrophe, not a mutation channel. `Lerp dest ← dest + (bit − dest)·rate`
/// nudges instead, with the rate read from [`mutation_rate_cell`] — itself
/// heritable, so the rate is evolvable. Lethality at a given rate is
/// selection's problem, and `birth/expressed_frac` exists to watch it.
pub fn plant_mutating_replicator(g: &mut [f32], n: usize, n_sites: usize) {
    let re = replicate_entry(n);
    let pe = predict_entry(n);
    let island = predictor_words() * INSN_STRIDE;
    let rate_at = mutation_rate_cell(n);
    if rate_at < n {
        g[rate_at] = SEED_MUT_RATE;
    }
    for i in 0..n_sites {
        let at = re + i * INSN_STRIDE;
        if at + INSN_STRIDE > n {
            break;
        }
        // Stride-7 scatter over the island's cells (gcd(7, island) = 1, so 36
        // sites cover every cell once); sites past one cover revisit. Island
        // cells sit inside `ADDR_ABS_WINDOW`, so every site can name its target
        // from wherever the site itself landed.
        let dest = pe + (i * 7 + 3) % island;
        plant_insn(g, n, at, Opcode::Lerp, dest, SENSOR_IDX, rate_at);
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

/// Corpus-blind within-byte categorical learner.
///
/// The exact phase/index/indirect-load scaffold is an initial-condition prior,
/// like [`plant_predictor`]. Unlike the offline reference organism, no table
/// value is fitted by the host: all 255 probabilities begin at 1/2 and are
/// updated from teacher-forced stream bits during each life. Every cell remains
/// ordinary writable, heritable tape.
pub fn seed_adaptive_chain(n: usize, rho0: f32) -> Vec<f32> {
    let mut g = crate::genome::online_chain_scaffold(n, rho0);
    let re = replicate_entry(n);
    plant_insn(&mut g, n, re, Opcode::Jmp, 0, re, re);
    g
}

/// Explicit typed lag-8 stepping-stone control. Corpus-blind, but it supplies
/// the dependency's lag and wiring; use only in the bridge-seed ablation.
pub fn seed_adaptive_chain_bridge(n: usize, rho0: f32) -> Vec<f32> {
    let mut g = crate::genome::online_chain_bridge_scaffold(n, rho0, 0.008);
    let re = replicate_entry(n);
    plant_insn(&mut g, n, re, Opcode::Jmp, 0, re, re);
    g
}

/// Constructed cross-byte architectural prior. The 8,160 probability cells
/// are corpus-blind substrate defaults and learn online; only the generic
/// previous-byte-low-five-bit wiring is supplied.
pub fn seed_cross_byte_chain(n: usize, rate: f32) -> Vec<f32> {
    let n = n.max(crate::genome::CROSS_BYTE_CHAIN_MIN_LEN);
    let mut g = crate::genome::cross_byte_chain_scaffold(n, rate);
    let re = replicate_entry(n);
    plant_insn(&mut g, n, re, Opcode::Jmp, 0, re, re);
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

/// Unstructured initial tapes for emergence experiments.
///
/// A dedicated ChaCha8 stream (`stream_rng(seed, 0)`) draws each cell
/// independently with rand's uniform `f32` distribution on `[0, 1)` (24 random
/// mantissa bits, i.e. equiprobable multiples of 2^-24). This includes length,
/// width, sensor, motor, opcode and operand cells. Only IP is then overwritten
/// to route execution to `BULK_START`; no predictor, byte width, replicator,
/// constants, or instruction garden is planted.
pub fn unseeded_population(pop: usize, n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = crate::rng::stream_rng(seed, 0);
    (0..pop)
        .map(|_| {
            let mut g: Vec<f32> = (0..n).map(|_| rng.gen::<f32>()).collect();
            if n > IP_IDX {
                g[IP_IDX] = encode_ip(predict_entry(n));
            }
            g
        })
        .collect()
}

/// Initialize population: mixture of seed species + random.
///
/// `seed_frac` of slots get hand-crafted seeds. `chain_seed_share` of those are
/// corpus-blind adaptive chain learners; the remainder stays split between the
/// legacy mutating and identity predictor species. This public default leaves
/// every chain code garden untyped; evolve's explicit bridge-share ablation can
/// substitute typed lag-8 activation controls. Everything else is random soup.
pub fn init_population<R: Rng + ?Sized>(
    rng: &mut R,
    pop: usize,
    n: usize,
    seed_frac: f64,
    chain_seed_share: f64,
    mut_sites: usize,
) -> Vec<Vec<f32>> {
    init_population_with_bridge_share(rng, pop, n, seed_frac, chain_seed_share, 0.0, mut_sites)
}

/// Initialize with an explicit typed-bridge ablation inside the chain species.
pub fn init_population_with_bridge_share<R: Rng + ?Sized>(
    rng: &mut R,
    pop: usize,
    n: usize,
    seed_frac: f64,
    chain_seed_share: f64,
    bridge_seed_share: f64,
    mut_sites: usize,
) -> Vec<Vec<f32>> {
    init_population_with_chain_shares(
        rng,
        pop,
        n,
        seed_frac,
        chain_seed_share,
        bridge_seed_share,
        0.0,
        mut_sites,
    )
}

/// Initialize with explicit shares of the chain seed allocation.
///
/// `bridge_seed_share + low5_seed_share <= 1`; the remainder is the untyped
/// within-byte chain. Low5 genomes alone start at their true 9,184-cell length,
/// leaving `n_init` and the cost of every other species unchanged.
pub fn init_population_with_chain_shares<R: Rng + ?Sized>(
    rng: &mut R,
    pop: usize,
    n: usize,
    seed_frac: f64,
    chain_seed_share: f64,
    bridge_seed_share: f64,
    low5_seed_share: f64,
    mut_sites: usize,
) -> Vec<Vec<f32>> {
    let n_seed = ((pop as f64) * seed_frac.clamp(0.0, 1.0)).round() as usize;
    let n_seed = n_seed.min(pop);
    let n_chain = ((n_seed as f64) * chain_seed_share.clamp(0.0, 1.0)).round() as usize;
    let n_low5 =
        (((n_chain as f64) * low5_seed_share.clamp(0.0, 1.0)).round() as usize).min(n_chain);
    // Independent rounding can otherwise allocate two one-member ablations
    // into a one-member chain population even when their shares sum to one.
    let n_bridge = (((n_chain as f64) * bridge_seed_share.clamp(0.0, 1.0)).round() as usize)
        .min(n_chain - n_low5);
    // A small fixed species library gives selection a speed/stability choice
    // without fitting or otherwise consulting the corpus.
    const CHAIN_RATES: [f32; 3] = [0.03, 0.04, 0.05];
    let mut out = Vec::with_capacity(pop);
    for i in 0..pop {
        if i < n_chain {
            let rate = CHAIN_RATES[i % CHAIN_RATES.len()];
            if i < n_low5 {
                // Selected once on a train-pool calibration slice; the named
                // held-out split independently confirms it (see the example).
                out.push(seed_cross_byte_chain(n, 0.12));
            } else if i < n_low5 + n_bridge {
                out.push(seed_adaptive_chain_bridge(n, rate));
            } else {
                out.push(seed_adaptive_chain(n, rate));
            }
        } else if i < n_seed {
            if (i - n_chain) % 2 == 0 {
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
            out.push(seed_random(rng, n, false));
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
    fn population_allocates_the_configured_chain_share_exactly() {
        use crate::config::{decode_width, MOTOR_BITS_MAX};
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let pop = init_population(&mut rng, 40, 1024, 0.5, 0.4, 6);
        // 20 handcrafted seeds, 40% adaptive-chain = 8. Only that species
        // starts at m=1; all legacy and random initializers start at m=8.
        let chains = pop
            .iter()
            .filter(|g| decode_width(g[K_OUT_IDX], MOTOR_BITS_MAX) == 1)
            .count();
        assert_eq!(chains, 8);
    }

    #[test]
    fn bridge_share_is_an_explicit_ablation_not_the_default_seed() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let plain = init_population_with_bridge_share(&mut rng, 8, 1024, 1.0, 1.0, 0.0, 6);
        assert!(plain.iter().all(|g| {
            g[crate::genome::ONLINE_CHAIN_LAG8_BRIDGE
                ..crate::genome::ONLINE_CHAIN_LAG8_BRIDGE + INSN_STRIDE]
                .iter()
                .all(|&v| v == 0.5)
        }));
        let typed = init_population_with_bridge_share(&mut rng, 8, 1024, 1.0, 1.0, 1.0, 6);
        assert!(typed.iter().all(|g| {
            g[crate::genome::ONLINE_CHAIN_LAG8_BRIDGE + 1
                ..crate::genome::ONLINE_CHAIN_LAG8_BRIDGE + INSN_STRIDE]
                .iter()
                .any(|&v| v != 0.5)
        }));
    }

    #[test]
    fn low5_share_creates_only_the_requested_ragged_species() {
        let mut rng = ChaCha8Rng::seed_from_u64(12);
        let pop = init_population_with_chain_shares(&mut rng, 40, 1024, 0.5, 0.5, 0.0, 0.2, 6);
        // 20 seeds × 50% chain × 20% low5 = two long genomes. Every other
        // species retains n_init rather than paying for the architectural prior.
        assert_eq!(
            pop.iter()
                .filter(|g| g.len() == crate::genome::CROSS_BYTE_CHAIN_MIN_LEN)
                .count(),
            2
        );
        assert_eq!(pop.iter().filter(|g| g.len() == 1024).count(), 38);
    }

    #[test]
    fn low5_seed_keeps_replication_and_table_islands_disjoint() {
        use crate::chem::isa::decode_opcode;

        let g = seed_cross_byte_chain(crate::genome::CROSS_BYTE_CHAIN_MIN_LEN, 0.10);
        assert_eq!(g.len(), crate::genome::CROSS_BYTE_CHAIN_MIN_LEN);
        assert_eq!(decode_opcode(g[REPLICATION_ENTRY]), Opcode::Jmp);
        assert!(REPLICATION_ENTRY + INSN_STRIDE <= crate::genome::CROSS_BYTE_TABLE_BASE);
    }

    #[test]
    fn tiny_chain_allocation_never_overallocates_rounded_subspecies() {
        let mut rng = ChaCha8Rng::seed_from_u64(13);
        let pop = init_population_with_chain_shares(&mut rng, 1, 1024, 1.0, 1.0, 0.5, 0.5, 6);
        assert_eq!(pop.len(), 1);
        assert_eq!(pop[0].len(), crate::genome::CROSS_BYTE_CHAIN_MIN_LEN);
    }

    #[test]
    fn low5_seed_respects_a_larger_initial_length() {
        let mut rng = ChaCha8Rng::seed_from_u64(14);
        let pop = init_population_with_chain_shares(&mut rng, 2, 10_000, 1.0, 1.0, 0.0, 1.0, 6);
        assert!(pop.iter().all(|g| g.len() == 10_000));
    }

    #[test]
    fn adaptive_chain_seed_keeps_prediction_and_replication_islands_disjoint() {
        use crate::chem::isa::decode_opcode;

        let g = seed_adaptive_chain(1024, 0.25);
        assert_eq!(g.len(), 1024);
        assert!(g.iter().all(|&x| (0.0..=1.0).contains(&x)));
        assert_eq!(decode_opcode(g[replicate_entry(g.len())]), Opcode::Jmp);
        assert!(crate::genome::ONLINE_CHAIN_END <= replicate_entry(g.len()));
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
    /// Every mutator site the seed is asked for must actually be planted, must
    /// target a **live** cell (the predictor island is the only code a
    /// prediction life executes — a mutation written anywhere else is silent),
    /// and `Config::validate` must reject a count the tape cannot hold.
    #[test]
    fn every_requested_mutator_site_is_planted_and_targets_the_live_island() {
        use crate::chem::isa::{decode_addr, decode_opcode};
        use crate::chem::Opcode;

        let n = 1024usize;
        let re = replicate_entry(n);
        let pe = predict_entry(n);
        let island = predictor_words() * INSN_STRIDE;
        let max_sites = (n - re - INSN_STRIDE) / INSN_STRIDE;
        for sites in [1usize, 6, max_sites] {
            let g = seed_predictor_mutating_replicator(n, sites);
            assert_eq!(g[mutation_rate_cell(n)], SEED_MUT_RATE, "sites={sites}");
            for i in 0..sites {
                let at = re + i * INSN_STRIDE;
                assert_eq!(
                    decode_opcode(g[at]),
                    Opcode::Lerp,
                    "sites={sites} site {i} missing"
                );
                let dest = decode_addr(g[at + 1], at, n);
                assert!(dest.is_some(), "sites={sites} site {i} target dangles");
                let dest = dest.unwrap();
                assert!(
                    (pe..pe + island).contains(&dest),
                    "sites={sites} site {i} writes dead tape at {dest}"
                );
                let rate = decode_addr(g[at + 3], at, n);
                assert_eq!(
                    rate,
                    Some(mutation_rate_cell(n)),
                    "sites={sites} site {i} rate operand"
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
