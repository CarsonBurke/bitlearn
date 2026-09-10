//! Population / birth / program activity analytics for logging.

use rand::Rng;

use crate::chem::isa::{decode_addr, decode_ip, decode_opcode, insn_cost, Opcode, INSN_STRIDE};
use crate::chem::{ops_granted, ops_per_step, Machine};
use crate::config::{
    decode_width, BULK_START, IP_IDX, K_IN_IDX, K_OUT_IDX, MOTOR_BASE, MOTOR_BITS_MAX, MOTOR_IDX,
    SENSOR_BASE, SENSOR_BITS_MAX,
};
use crate::data::BitSlice;
use crate::genome::seeds::predict_entry;

/// Cap total budget units per analytics probe (keeps TB stats cheap).
/// Sized so the per-step allowance matches train life and an optimal BLOCK_MAC
/// (64 units) can fire.
pub const ANALYTICS_PROBE_MAX_BUDGET: usize = 16_384;
/// Emissions walked by the program-activity probe.
pub const ANALYTICS_PROBE_STEPS: usize = 16;

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BirthStats {
    /// Mean fraction of cells that changed parent → child (|Δ| > tol).
    pub mean_mutation_rate: f64,
    /// Mean L1 distance / N.
    pub mean_l1_frac: f64,
    /// Fraction of births with zero cell changes (before counting elites).
    pub frac_identical: f64,
    /// Mean |motor_child - motor_parent| (first motor soft-bit).
    pub mean_motor_drift: f64,
    /// Number of non-elite births measured.
    pub n_births: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ProgramStats {
    /// Mean number of distinct IP values visited in a probe run.
    pub mean_ip_unique: f64,
    /// Mean fraction of executed ops that are NOP.
    pub mean_nop_frac: f64,
    /// Mean fraction of executed ops that are JMP.
    pub mean_jmp_frac: f64,
    /// Mean number of cells that changed during a short prediction probe.
    pub mean_active_cells: f64,
    /// Mean **effective program length**: distinct IP sites that executed with
    /// a destination that resolved.
    ///
    /// This, not `L`, is the complexity ratchet readout. `L` can grow with the
    /// added cells never executing — that is exactly what the old whole-bulk
    /// append did, and a length curve then draws a ratchet made entirely of
    /// junk. Tandem duplication expresses its copy far more often, but only in
    /// proportion to coding density, so the distinction still matters.
    ///
    /// Two deliberate choices about the line it draws. It is an absolute count
    /// and **not** a fraction of instruction-word capacity: a duplication
    /// halves any such fraction while the program is unchanged, so a coverage
    /// curve reads a neutral event as a collapse. And it excludes exactly the
    /// two junk classes — words that decode to `Nop` (which is where blank
    /// `0.5` tape lands) and words whose destination dangles, which run, are
    /// charged, and provably change nothing. It does **not** ask whether the
    /// written value differed from the one already there: a `Copy` that rewrites
    /// the value it finds is a converged loop, which is functional code, not
    /// junk, and a metric that dropped it would fall as a program stabilised.
    pub mean_eff_prog_len: f64,
    /// Mean **parameter count**: cells read before ever being written.
    ///
    /// The second complexity readout, and the one `mean_eff_prog_len` cannot
    /// give. Effective length counts the sites the IP *runs*; this counts the
    /// cells the organism *depends on and does not produce*. A motor patch of
    /// hand-tuned constants has no effective length at all and is pure
    /// parameter; a loop that recomputes those numbers is the reverse. Which of
    /// the two an organism is made of is exactly the question `bpb` alone cannot
    /// ask — see [`crate::fitness::score::description_rent`].
    pub mean_params: f64,
    /// Best individual's first motor cell.
    pub best_motor: f64,
    /// Mean motor across pop.
    pub mean_motor: f64,
    /// Fraction of genomes whose predict-entry opcode decodes as COPY.
    pub frac_copy_at_predict: f64,
    /// Fraction of genomes carrying at least one **conditioning instruction**:
    /// a [`Opcode::Lerp`] whose `dest` lands in the motor patch and whose
    /// `src_a` lands in the sensor patch.
    ///
    /// This is the structure `Lerp` was added to make reachable — it is the one
    /// shape that blends a context bit into an emitted probability at a
    /// continuously tunable strength, which no other opcode can do (see
    /// `Opcode::Lerp`). Without this metric a run that stays on the marginal is
    /// uninterpretable: it cannot be told apart from a run where the primitive
    /// is present but never wired up. Measured at ~1.4% of a gen-0 population
    /// by `examples/first_step.rs`.
    pub frac_sensor_to_motor_lerp: f64,
    /// Mean fraction of executed ops that were charged but provably changed no
    /// cell, because their destination dangled. See [`crate::chem::Machine::null_ops`].
    pub mean_null_frac: f64,
    /// Mean fraction of executed ops with at least one dangling operand slot.
    /// See [`crate::chem::Machine::dangling_ops`].
    pub mean_dangling_frac: f64,
    /// Mean **emission length**, in stream bits per step, read off `K_OUT`.
    ///
    /// The one decision the compute rent prices directly: a step is one
    /// execution episode, so an organism committing `m` bits at a time is
    /// granted `1/m` of the compute over the same window
    /// (`crate::fitness::score`). It is also what says whether the population
    /// has found byte alignment, which is the first rung of the ladder and worth
    /// ~1.9 bpb on its own (`examples/reach_horizon.rs`). Read off the genome
    /// rather than the probe because it is heritable and re-read every step:
    /// this is the birth value, the one selection acts on.
    pub mean_emit_bits: f64,
    /// Mean **sensor reach**, in stream bits per step, read off `K_IN`. The
    /// other half of the same decision: how far back the organism looks.
    pub mean_sensor_bits: f64,
    /// Best individual's emission length, in bits.
    pub best_emit_bits: f64,
    /// Fraction of the sample emitting a whole number of bytes per step.
    /// Off-alignment widths straddle byte phases and score near the raw-bit
    /// marginal, so this is the sharpest single readout of the first rung.
    pub frac_byte_aligned_emit: f64,
}

/// One program-activity probe. Named rather than a tuple because it is seven
/// numbers wide and every one of them is a rate whose denominator matters.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProbeStats {
    /// Distinct IP values visited.
    pub ip_unique: f64,
    /// Distinct IP sites that executed with a **live destination** — the
    /// effective program length. An instruction whose destination dangles runs,
    /// is charged, and provably does nothing; counting it here would let a body
    /// of dangling words report a long program. See
    /// [`ProgramStats::mean_eff_prog_len`] for where this line is drawn and why.
    pub eff_prog_len: f64,
    pub nop_frac: f64,
    pub jmp_frac: f64,
    pub null_frac: f64,
    pub dangling_frac: f64,
    /// Cells that changed value over the probe.
    pub active_cells: f64,
    /// Cells the life **read before ever writing** — its parameter count.
    ///
    /// A cell the program writes first is reconstructed, so its birth value
    /// carries no information however specific it looks in the genome. This is
    /// the static-table/computed-value distinction that neither `L` nor
    /// [`ProbeStats::eff_prog_len`] can see. See
    /// [`crate::fitness::score::description_rent`].
    pub params: f64,
}

fn cell_changed(a: f32, b: f32) -> bool {
    (a - b).abs() > 1e-5
}

/// Stats for one parent→child birth: `(mut_rate, l1_frac, identical, motor_drift)`.
///
/// Both rates are measured over the **shared prefix only**, `0..min(L, L')`,
/// against a parent realigned by `edit`. Scanning to `max` and padding the short
/// genome with `0.5` made a length step read as a mutation storm: a duplication
/// appends cells that differ from `0.5` almost everywhere and the birth reported
/// a ~50% mutation rate for an operator that changed no existing cell at all.
///
/// `edit` closes the same hole for the operator that replaced it. A tandem
/// insertion *does* move existing cells — every one downstream of it — so a
/// shared-prefix scan alone would report the displacement as mutation. Passing
/// the [`crate::genome::LengthEdit`] the birth actually took re-cuts the parent
/// the same way, leaving only real content change. The length channel has its
/// own readout, [`crate::genome::length_log2_ratio`], and conflating the two
/// hides the mutation load this metric exists to show.
pub fn birth_delta(
    parent: &[f32],
    child: &[f32],
    edit: Option<crate::genome::LengthEdit>,
) -> (f64, f64, bool, f64) {
    let parent_len = parent.len();
    let aligned = crate::genome::realign_parent(parent, edit);
    let parent = aligned.as_ref();
    let n = parent.len().min(child.len());
    if n == 0 {
        return (0.0, 0.0, parent_len == child.len(), 0.0);
    }
    let mut changed = 0usize;
    let mut l1 = 0.0f64;
    for i in 0..n {
        let d = (parent[i] - child[i]).abs() as f64;
        l1 += d;
        if cell_changed(parent[i], child[i]) {
            changed += 1;
        }
    }
    let mut_rate = changed as f64 / n as f64;
    let l1_frac = l1 / n as f64;
    // `identical` is judged against the *original* parent: a tandem duplication
    // that changes no cell value is still not a clone.
    let identical = changed == 0 && parent_len == child.len();
    let motor_drift = if parent.len() > MOTOR_IDX && child.len() > MOTOR_IDX {
        (parent[MOTOR_IDX] - child[MOTOR_IDX]).abs() as f64
    } else {
        0.0
    };
    (mut_rate, l1_frac, identical, motor_drift)
}

pub fn aggregate_births(samples: &[(f64, f64, bool, f64)]) -> BirthStats {
    if samples.is_empty() {
        return BirthStats::default();
    }
    let n = samples.len() as f64;
    let mut s = BirthStats {
        n_births: samples.len(),
        ..Default::default()
    };
    for (mr, l1, id, md) in samples {
        s.mean_mutation_rate += mr;
        s.mean_l1_frac += l1;
        s.mean_motor_drift += md;
        if *id {
            s.frac_identical += 1.0;
        }
    }
    s.mean_mutation_rate /= n;
    s.mean_l1_frac /= n;
    s.mean_motor_drift /= n;
    s.frac_identical /= n;
    s
}

/// Budget for a short probe: the per-step allowance life eval would grant over
/// a window of `n_bits`, spent over `steps` steps and capped so a TensorBoard
/// probe stays cheap.
///
/// The allowance does not depend on how many steps the organism takes — that is
/// the whole point of [`ops_per_step`] — so the probe needs no estimate of the
/// full life length to reproduce it.
fn probe_budget(
    ops_per_step_cfg: usize,
    hard_ops_budget: usize,
    n_bits: usize,
    steps: usize,
) -> usize {
    let share = ops_per_step(ops_per_step_cfg, hard_ops_budget, n_bits);
    // Whole steps only: if the cap binds and is not a multiple of the share,
    // the final probed step gets a partial offer, stalling words priced in
    // `(offer, share]` that a real life fires. Round down to full steps, but
    // never below one — the probe must afford at least one true step.
    let cap = (ANALYTICS_PROBE_MAX_BUDGET / share.max(1))
        .max(1)
        .saturating_mul(share);
    ops_granted(share, steps, cap)
}

/// Probe program dynamics over the first few emissions (does not affect
/// evolution).
///
/// Grants the same per-step allowance life eval does ([`ops_per_step`], auto
/// when `ops_per_step_cfg == 0`). Multi-unit ops (BLOCK_MAC) are charged
/// correctly so they can fire — unlike the old `run_ops(1)` loop that could
/// never afford them.
///
/// `max_steps` counts **emissions**, not bits: how far a step advances is the
/// program's own decision, so the probe walks a fixed number of the organism's
/// steps rather than a fixed slice of the stream. Because the allowance is
/// per-step, a wide emitter is probed at exactly the rate it would run at in a
/// real life — it simply covers more of the stream per step.
pub fn probe_program(
    genome: &[f32],
    stream: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    hard_ops_budget: usize,
    max_steps: usize,
) -> ProbeStats {
    let n = genome.len();
    let n_bits = stream.n_bits();
    if n == 0 || n_bits == 0 {
        return ProbeStats::default();
    }
    let steps = max_steps.min(n_bits.div_ceil(emission_bits(genome)));
    let share = ops_per_step(ops_per_step_cfg, hard_ops_budget, n_bits);
    let budget = probe_budget(ops_per_step_cfg, hard_ops_budget, n_bits, steps);
    let mut m = Machine::from_genome(genome, budget).with_trace();
    let mut ip_seen = vec![false; n];
    let mut non_nop_ip = vec![false; n];
    let mut nops = 0usize;
    let mut jmps = 0usize;
    let mut exec = 0usize;
    let before = m.c.clone();

    let mut pos = 0usize;
    let mut step = 0usize;
    while pos < n_bits && step < steps && m.ops_left > 0 {
        let s_bits = m.sensor_bits();
        let m_bits = m.emit_bits();
        m.note_harness_reads();
        m.inject_sensor_bits(stream, pos, s_bits);
        // Execute one step's offer, one instruction at a time (correct MAC
        // cost). The offer is what `run_ops` would be handed for this step —
        // `share` until the tank runs lower than it — because the stall/park
        // split below keys on the *offer*, not on `share`.
        let offer = share.min(m.ops_left);
        let mut spent = 0usize;
        while spent < offer && m.ops_left > 0 {
            if n < INSN_STRIDE {
                break;
            }
            let ip = decode_ip(m.c[IP_IDX], n) % n;
            let opcode = decode_opcode(m.c[ip]);
            let d = decode_addr(m.c[(ip + 1) % n], ip, n);
            let a = decode_addr(m.c[(ip + 2) % n], ip, n);
            let b = decode_addr(m.c[(ip + 3) % n], ip, n);
            // The probe must charge what the machine charges, or it walks a
            // different program than the one being measured.
            let cost = insn_cost(opcode, n, d, a, b);
            if cost > offer {
                // The machine stalls over a word priced above the whole offer
                // (one unit charged, IP advanced, nothing run). Reproduce that
                // through the interpreter itself: a 1-unit offer cannot fit
                // the word, so `run_ops` takes its stall path.
                ip_seen[ip] = true;
                let done_before = m.ops_done;
                m.run_ops(1);
                let advanced = m.ops_done.saturating_sub(done_before);
                if advanced == 0 {
                    break;
                }
                spent += advanced;
                continue;
            }
            if cost > m.ops_left || cost > offer - spent {
                break;
            }
            ip_seen[ip] = true;
            match opcode {
                Opcode::Nop => nops += 1,
                // `Halt` counts as control flow, not as "other". Every looping
                // organism's tail is now expected to be a `Halt`, so tallying
                // it outside `jmps` would make the readout show control flow
                // collapsing at exactly the moment it appeared.
                Opcode::Jmp | Opcode::Halt => jmps += 1,
                _ => {}
            }
            exec += 1;
            let done_before = m.ops_done;
            let null_before = m.null_ops;
            m.run_ops(cost);
            let advanced = m.ops_done.saturating_sub(done_before);
            if advanced == 0 {
                break;
            }
            // Effective only if it ran *and* its destination resolved.
            // `Jmp`/`Halt` never store, so they are never inert and always count
            // — control flow is program. A `Copy` into a dangling destination is
            // charged and changes nothing, and under this addressing that is a
            // common accident, not a rare one.
            if opcode != Opcode::Nop && m.null_ops == null_before {
                non_nop_ip[ip] = true;
            }
            spent += advanced;
            // This driver calls `run_ops` one instruction at a time, so the
            // end-of-share `break` inside `run_ops` is invisible to it — it
            // would keep stepping past a `Halt` and report coverage for
            // instructions the organism never reaches. Honour it here.
            if opcode == Opcode::Halt {
                break;
            }
        }
        // The probe scores nothing, so the emission read has to be noted by
        // hand or every motor cell would look like dead tape. It goes **after**
        // the ops, exactly where `eval_genome_traced` puts it: a life emits what
        // its program just computed. Noting it before the ops would mark every
        // motor cell read-first and charge a program as if it were a table —
        // the precise distinction this readout exists to draw.
        m.note_motor_emission(m_bits);
        pos += m_bits.min(n_bits - pos);
        step += 1;
    }

    let mut active = 0usize;
    for i in 0..n {
        if cell_changed(before[i], m.c[i]) {
            active += 1;
        }
    }

    let eff = non_nop_ip.iter().filter(|&&b| b).count() as f64;
    let rate = |x: usize| {
        if exec == 0 {
            0.0
        } else {
            x as f64 / exec as f64
        }
    };
    ProbeStats {
        ip_unique: ip_seen.iter().filter(|&&b| b).count() as f64,
        eff_prog_len: eff,
        nop_frac: rate(nops),
        jmp_frac: rate(jmps),
        null_frac: rate(m.null_ops),
        dangling_frac: rate(m.dangling_ops),
        active_cells: active as f64,
        params: m.trace.as_ref().map_or(0.0, |t| t.parameters() as f64),
    }
}

pub fn probe_population(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    ops_per_step: usize,
    hard_ops_budget: usize,
    best_i: usize,
    sample: usize,
    rng: &mut impl Rng,
) -> ProgramStats {
    let mut stats = ProgramStats::default();
    if genomes.is_empty() {
        return stats;
    }

    let mut indices: Vec<usize> = (0..genomes.len()).collect();
    indices.swap(0, best_i);
    let take = sample.min(genomes.len());
    for i in 1..take {
        let j = rng.gen_range(i..genomes.len());
        indices.swap(i, j);
    }

    let mut n = 0.0;
    for &i in indices.iter().take(take) {
        let p = probe_program(
            &genomes[i],
            stream,
            ops_per_step,
            hard_ops_budget,
            ANALYTICS_PROBE_STEPS,
        );
        stats.mean_ip_unique += p.ip_unique;
        stats.mean_nop_frac += p.nop_frac;
        stats.mean_jmp_frac += p.jmp_frac;
        stats.mean_active_cells += p.active_cells;
        stats.mean_eff_prog_len += p.eff_prog_len;
        stats.mean_params += p.params;
        stats.mean_null_frac += p.null_frac;
        stats.mean_dangling_frac += p.dangling_frac;
        let emit = emission_bits(&genomes[i]);
        stats.mean_emit_bits += emit as f64;
        stats.mean_sensor_bits += sensor_bits(&genomes[i]) as f64;
        if emit % 8 == 0 {
            stats.frac_byte_aligned_emit += 1.0;
        }
        if genomes[i].len() > MOTOR_IDX {
            stats.mean_motor += genomes[i][MOTOR_IDX] as f64;
        }
        let g = &genomes[i];
        let gn = g.len();
        let conditions = (BULK_START..gn.saturating_sub(INSN_STRIDE - 1))
            .step_by(INSN_STRIDE)
            .any(|w| {
                matches!(decode_opcode(g[w]), Opcode::Lerp | Opcode::NLerp)
                    && decode_addr(g[w + 1], w, gn)
                        .is_some_and(|d| (MOTOR_BASE..BULK_START).contains(&d))
                    && decode_addr(g[w + 2], w, gn)
                        .is_some_and(|a| (SENSOR_BASE..MOTOR_BASE).contains(&a))
            });
        if conditions {
            stats.frac_sensor_to_motor_lerp += 1.0;
        }
        let pe = predict_entry(genomes[i].len());
        if pe < genomes[i].len() {
            let op = decode_opcode(genomes[i][pe]);
            if op == Opcode::Copy {
                stats.frac_copy_at_predict += 1.0;
            }
        }
        n += 1.0;
    }
    if n > 0.0 {
        stats.mean_ip_unique /= n;
        stats.mean_nop_frac /= n;
        stats.mean_jmp_frac /= n;
        stats.mean_active_cells /= n;
        stats.mean_eff_prog_len /= n;
        stats.mean_params /= n;
        stats.mean_null_frac /= n;
        stats.mean_dangling_frac /= n;
        stats.mean_emit_bits /= n;
        stats.mean_sensor_bits /= n;
        stats.frac_byte_aligned_emit /= n;
        stats.mean_motor /= n;
        stats.frac_copy_at_predict /= n;
        stats.frac_sensor_to_motor_lerp /= n;
    }
    if genomes[best_i].len() > MOTOR_IDX {
        stats.best_motor = genomes[best_i][MOTOR_IDX] as f64;
    }
    stats.best_emit_bits = emission_bits(&genomes[best_i]) as f64;
    stats
}

/// Stream bits this genome commits to per step, as born. `1` for a genome too
/// short to carry the port cell — the machine reads the same default.
fn emission_bits(g: &[f32]) -> usize {
    if g.len() > K_OUT_IDX {
        decode_width(g[K_OUT_IDX], MOTOR_BITS_MAX)
    } else {
        1
    }
}

/// Stream bits of history this genome reads per step, as born.
fn sensor_bits(g: &[f32]) -> usize {
    if g.len() > K_IN_IDX {
        decode_width(g[K_IN_IDX], SENSOR_BITS_MAX)
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::isa::{encode_addr_at, encode_ip, encode_opcode};
    use crate::config::{encode_width, BULK_START};
    use crate::data::ByteStream;
    use crate::genome::reference::LANES;

    /// The probe's allowance is the life allowance, not a rescaling of it: it
    /// depends on the window, never on how many of the organism's steps are
    /// walked. A wide emitter must be probed at the same ops/step as a narrow
    /// one, or `program/*` reads as if emission length bought compute — which is
    /// exactly the effect the per-step allowance exists to remove.
    #[test]
    fn probe_grants_the_life_allowance_per_step_and_caps() {
        // 4096 bytes = 32768 bits; hard/n_bits = 128 units a step.
        let n_bits = 4096 * 8;
        assert_eq!(probe_budget(0, 4_194_304, n_bits, 16), 128 * 16);
        assert_eq!(probe_budget(0, 4_194_304, n_bits, 64), 128 * 64);
        // Same window, same allowance, whatever the emission length implies.
        assert_eq!(
            probe_budget(0, 4_194_304, n_bits, 16),
            probe_budget(0, 4_194_304, n_bits, 16)
        );
        // The cap still bounds a long probe.
        assert_eq!(
            probe_budget(0, 4_194_304, n_bits, 10_000),
            ANALYTICS_PROBE_MAX_BUDGET
        );
        // A configured override wins over the auto allowance.
        assert_eq!(probe_budget(32, 4_194_304, n_bits, 10), 320);
        assert_eq!(probe_budget(0, 4_194_304, n_bits, 0), 0);
    }

    #[test]
    fn probe_can_fire_block_mac_under_the_auto_allowance() {
        // Plant a single BLOCK_MAC at predict entry; auto share must be ≥ 64.
        let n = 1024;
        let mut g = vec![0.0f32; n];
        g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
        g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
        g[IP_IDX] = encode_ip(BULK_START);
        let a = 512usize;
        let b = 768usize;
        let d = 256usize;
        g[BULK_START] = encode_opcode(Opcode::BlockMac);
        g[BULK_START + 1] = encode_addr_at(d, BULK_START);
        g[BULK_START + 2] = encode_addr_at(a, BULK_START);
        g[BULK_START + 3] = encode_addr_at(b, BULK_START);
        // JMP back so it can fire again if share allows
        g[BULK_START + 4] = encode_opcode(Opcode::Jmp);
        g[BULK_START + 5] = encode_addr_at(0, BULK_START + INSN_STRIDE);
        g[BULK_START + 6] = encode_addr_at(BULK_START, BULK_START + INSN_STRIDE);
        g[BULK_START + 7] = encode_addr_at(BULK_START, BULK_START + INSN_STRIDE);
        // tile fill
        for i in 0..16 * 16 {
            g[a + i] = 0.1;
            g[b + i] = 0.1;
            g[d + i] = 0.0;
        }
        let _ = SENSOR_BASE;
        let stream = ByteStream::from_str("aaaaaaaaaaaaaaaa"); // 16 bytes = 128 bits
        let sl = stream.slice(0, stream.n_cp());
        // Old bug: ops=16 or run_ops(1) → zero MAC. Fixed path with hard budget.
        let p = probe_program(&g, &sl, 0, 4_194_304, 16);
        assert!(
            p.eff_prog_len >= 1.0,
            "expected at least one non-NOP site (BLOCK_MAC and/or JMP), eff={}",
            p.eff_prog_len
        );
        // An op is null only if its *destination* dangles, so nulls are a
        // subset of dangling ops by construction — if this inverts, the probe's
        // denominator has drifted from the machine's counters. (Both are
        // nonzero here: the planted C tile at 256 overlaps `BULK_START`, so the
        // tile op overwrites its own instruction words.)
        assert!(p.null_frac <= p.dangling_frac, "{p:?}");
        assert!(p.dangling_frac < 0.5, "{p:?}");
    }
    /// The probe's parameter count must mean the same thing as the eval path's,
    /// or `program/mean_params` is a different metric wearing the same name.
    ///
    /// The specific way this broke: noting the motor emission *before* the ops
    /// instead of after marks every motor cell read-before-written, so a program
    /// that computes its motor patch is charged as if it had stored one. That
    /// inverts exactly the distinction the readout exists to draw, and it is
    /// invisible in every other statistic.
    #[test]
    fn the_probe_counts_the_same_parameters_the_eval_path_does() {
        use crate::chem::eval_genome_traced;
        let s = ByteStream::from_str(&"the quick brown fox jumps over the lazy dog. ".repeat(24));
        let sl = s.slice(0, s.n_cp());
        let n = 1024;

        // A table: motor cells set at birth, nothing writes them, `Halt` so the
        // IP cannot wander into the sensor patch (a 1-bit there is BLOCK_MAC).
        // Emits one byte a step, so exactly `LANES` motor cells are read.
        let mut table = crate::genome::seeds::blank_genome(n);
        for b in 0..LANES {
            table[MOTOR_BASE + b] = 0.25 + 0.5 * (b as f32 / LANES as f32);
        }
        let entry = predict_entry(n);
        table[entry] = encode_opcode(Opcode::Halt);
        for k in 1..INSN_STRIDE {
            table[entry + k] = encode_addr_at(entry, entry);
        }

        // A program: writes each motor cell from elsewhere before it is emitted,
        // so those cells are reconstructed and must not be charged.
        let mut prog = table.clone();
        let src = n - 64;
        for b in 0..LANES {
            let at = entry + b * INSN_STRIDE;
            prog[at] = encode_opcode(Opcode::Copy);
            prog[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
            prog[at + 2] = encode_addr_at(src + b, at);
            prog[at + 3] = encode_addr_at(src + b, at);
        }
        let at = entry + LANES * INSN_STRIDE;
        prog[at] = encode_opcode(Opcode::Halt);
        for k in 1..INSN_STRIDE {
            prog[at + k] = encode_addr_at(entry, at);
        }

        // The probe walks `steps` emissions of `LANES` bits each; the trace has
        // to live over exactly the same stretch of stream or the two charge
        // different cells for reasons that have nothing to do with parameters.
        let steps = ANALYTICS_PROBE_STEPS.min(sl.n_bits().div_ceil(LANES));
        let probe_window = s.slice(0, steps * LANES / 8);
        // The trace runs over a window of its own, so let it derive its share
        // from `sl` — the window the probe saw — and hand that over as a fixed
        // per-step allowance rather than letting the short window inflate it.
        let share = ops_per_step(0, 100_000, sl.n_bits());
        let traced = |g: &[f32]| {
            eval_genome_traced(g, &probe_window, share, 1e-6, share * probe_window.n_bits())
        };
        for (name, g) in [("table", &table), ("program", &prog)] {
            let probed = probe_program(g, &sl, 0, 100_000, ANALYTICS_PROBE_STEPS).params as usize;
            let (_, trace) = traced(g);
            assert_eq!(
                probed,
                trace.parameters(),
                "{name}: probe and eval disagree on the parameter count"
            );
        }

        // And it must actually separate the two, or agreeing is cheap. The
        // discriminator is *which* cells are charged, not how many: the program
        // pays more in total (eight instruction words is 32 cells), but it must
        // not pay for the motor patch it computes. That is the whole distinction.
        let motor_charged = |g: &[f32]| {
            let (_, tr) = traced(g);
            (0..LANES)
                .filter(|&b| tr.read_first[MOTOR_BASE + b])
                .count()
        };
        assert_eq!(
            motor_charged(&table),
            LANES,
            "a stored table must pay for every motor cell it emits"
        );
        assert_eq!(
            motor_charged(&prog),
            0,
            "a computed motor patch must cost nothing: its birth value washes out"
        );
    }

    /// A duplication changes no existing cell, and the birth readout has to say
    /// so — including the **tandem** case, where every cell downstream of the
    /// insertion moves index. Scanning to `max(len)` and padding the parent with
    /// `0.5` reported ~50% of cells mutated for the old append operator; a
    /// shared-prefix scan with no realignment does the same for a tandem insert,
    /// and worse, because the displacement is real rather than padding.
    #[test]
    fn a_duplication_is_not_a_mutation_storm() {
        use crate::genome::seeds::seed_predictor_mutating_replicator;
        use crate::genome::{duplicate_segment, LengthEdit};

        let parent = seed_predictor_mutating_replicator(1024, 6);
        let bulk = parent.len() - BULK_START;
        // The old operator: the whole bulk, appended. `at + len` is the tape
        // end, so no existing cell moves and no realignment is needed.
        let append = LengthEdit {
            at: BULK_START,
            len: bulk,
            grow: true,
        };
        // The new one: a tandem copy of the first 16 words, inserted mid-bulk.
        let tandem = LengthEdit {
            at: BULK_START,
            len: 16 * crate::config::INSN_STRIDE,
            grow: true,
        };
        for edit in [append, tandem] {
            let mut child = parent.clone();
            duplicate_segment(&mut child, edit.at, edit.len);
            assert_eq!(child.len(), parent.len() + edit.len);

            let (mut_rate, l1_frac, identical, motor_drift) =
                birth_delta(&parent, &child, Some(edit));
            assert_eq!(
                mut_rate, 0.0,
                "{edit:?} reported {mut_rate} of cells mutated"
            );
            assert_eq!(l1_frac, 0.0);
            assert_eq!(motor_drift, 0.0);
            // Not "identical": the length did change, and that channel is
            // reported separately as rungs.
            assert!(!identical);

            // One real mutation on top must still show up — one cell in the
            // realigned tape, not one in a prefix truncated by the length step,
            // and not swamped by the displacement.
            let mut mutated = child.clone();
            mutated[BULK_START + 3] = 1.0 - mutated[BULK_START + 3];
            let (r, _, _, _) = birth_delta(&parent, &mutated, Some(edit));
            assert!(
                (r - 1.0 / child.len() as f64).abs() < 1e-12,
                "{edit:?} rate={r}"
            );
        }
        assert_eq!(crate::genome::length_log2_ratio(1024, 2048), 1.0);
        assert_eq!(crate::genome::length_log2_ratio(2048, 1024), -1.0);
    }
}
