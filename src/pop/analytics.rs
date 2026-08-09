//! Population / birth / program activity analytics for logging.

use rand::Rng;

use crate::chem::isa::{decode_addr, decode_ip, decode_opcode, insn_cost, Opcode, INSN_STRIDE};
use crate::chem::{ops_this_step, Machine};
use crate::config::{BULK_START, IP_IDX, MOTOR_BASE, MOTOR_IDX, SENSOR_BASE};
use crate::data::CpSlice;
use crate::genome::seeds::predict_entry;

/// Cap total budget units per analytics probe (keeps TB stats cheap).
/// Sized so auto-split share ≈ train life and optimal BLOCK_MAC (64) can fire.
pub const ANALYTICS_PROBE_MAX_BUDGET: usize = 16_384;
/// Codepoint steps in the program-activity probe.
pub const ANALYTICS_PROBE_STEPS: usize = 16;

#[derive(Debug, Clone, Default)]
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

/// Life-budget for a short probe so per-step share matches real auto-split.
///
/// - fixed `ops_per_step > 0`: `ops_per_step * steps`
/// - auto (`0`): scale `hard_ops_budget` by `steps / stream.n_cp`, capped
fn probe_life_budget(
    ops_per_step: usize,
    hard_ops_budget: usize,
    steps: usize,
    stream_n_cp: usize,
) -> usize {
    if steps == 0 {
        return 0;
    }
    if ops_per_step > 0 {
        return ops_per_step
            .saturating_mul(steps)
            .min(ANALYTICS_PROBE_MAX_BUDGET);
    }
    if hard_ops_budget == 0 || stream_n_cp == 0 {
        return 0;
    }
    // ceil(hard * steps / n_cp) — same average share as early full-life auto-split
    let scaled = (hard_ops_budget as u128)
        .saturating_mul(steps as u128)
        .saturating_add(stream_n_cp as u128 - 1)
        / stream_n_cp as u128;
    (scaled.min(ANALYTICS_PROBE_MAX_BUDGET as u128) as usize).max(1)
}

/// Probe program dynamics on a short codepoint prefix (does not affect evolution).
///
/// Uses the same [`ops_this_step`] share rule as life eval (auto-split when
/// `ops_per_step == 0`). Multi-unit ops (BLOCK_MAC) are charged correctly so
/// they can fire — unlike the old `run_ops(1)` loop that could never afford them.
pub fn probe_program(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    hard_ops_budget: usize,
    max_steps: usize,
) -> ProbeStats {
    let n = genome.len();
    if n == 0 || stream.n_cp == 0 {
        return ProbeStats::default();
    }
    let steps = max_steps.min(stream.n_cp);
    let budget = probe_life_budget(ops_per_step, hard_ops_budget, steps, stream.n_cp);
    let mut m = Machine::from_genome(genome, budget).with_trace();
    let mut ip_seen = vec![false; n];
    let mut non_nop_ip = vec![false; n];
    let mut nops = 0usize;
    let mut jmps = 0usize;
    let mut exec = 0usize;
    let before = m.c.clone();

    let probe_end = steps.min(stream.n_cp);
    let mut pos = 0usize;
    while pos < probe_end && m.ops_left > 0 {
        let k_in = m.k_in();
        let k_out = m.k_out().max(1);
        let remaining_cps = stream.n_cp - pos;
        // Match eval_genome remaining-steps, but only over the probe window.
        let remaining_in_probe = probe_end - pos;
        let remaining_steps = (remaining_in_probe + k_out - 1) / k_out;
        m.note_harness_reads();
        m.inject_sensor_patch(stream, pos, k_in);
        let share = ops_this_step(ops_per_step, m.ops_left, remaining_steps.max(1));
        // Execute `share` budget units, one instruction at a time (correct MAC cost).
        let mut spent = 0usize;
        while spent < share && m.ops_left > 0 {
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
            if cost > m.ops_left || cost > share - spent {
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
        m.note_motor_emission(k_out);
        pos += k_out.min(remaining_cps).max(1);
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
    stream: &CpSlice<'_>,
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
        stats.mean_motor /= n;
        stats.frac_copy_at_predict /= n;
        stats.frac_sensor_to_motor_lerp /= n;
    }
    if genomes[best_i].len() > MOTOR_IDX {
        stats.best_motor = genomes[best_i][MOTOR_IDX] as f64;
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::isa::{encode_addr_at, encode_ip, encode_opcode};
    use crate::config::{
        encode_k, BULK_START, CP_BITS, K_IN_IDX, K_OUT_IDX, MOTOR_BASE, SENSOR_BASE,
    };
    use crate::data::CpStream;

    #[test]
    fn auto_probe_budget_scales_and_caps() {
        // hard=4_194_304, n_cp=4096, steps=16 → ceil(hard*16/4096)=16384
        let b = probe_life_budget(0, 4_194_304, 16, 4096);
        assert_eq!(b, 16_384);
        let b2 = probe_life_budget(0, 4_194_304, 64, 4096);
        assert_eq!(b2, ANALYTICS_PROBE_MAX_BUDGET);
        assert_eq!(
            probe_life_budget(32, 0, 10, 100),
            320.min(ANALYTICS_PROBE_MAX_BUDGET)
        );
    }

    #[test]
    fn probe_can_fire_block_mac_under_auto_split() {
        // Plant a single BLOCK_MAC at predict entry; auto share must be ≥ 64.
        let n = 1024;
        let mut g = vec![0.0f32; n];
        g[K_IN_IDX] = encode_k(1);
        g[K_OUT_IDX] = encode_k(1);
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
        let _ = (MOTOR_BASE, SENSOR_BASE);
        let stream = CpStream::from_str("aaaaaaaaaaaaaaaa"); // 16 cps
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
        let s = CpStream::from_str(&"the quick brown fox jumps over the lazy dog. ".repeat(24));
        let sl = s.slice(0, s.n_cp());
        let n = 1024;

        // A table: motor cells set at birth, nothing writes them, `Halt` so the
        // IP cannot wander into the sensor patch (a 1-bit there is BLOCK_MAC).
        let mut table = crate::genome::seeds::blank_genome(n);
        for b in 0..CP_BITS {
            table[MOTOR_BASE + b] = 0.25 + 0.5 * (b as f32 / CP_BITS as f32);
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
        for b in 0..CP_BITS {
            let at = entry + b * INSN_STRIDE;
            prog[at] = encode_opcode(Opcode::Copy);
            prog[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
            prog[at + 2] = encode_addr_at(src + b, at);
            prog[at + 3] = encode_addr_at(src + b, at);
        }
        let at = entry + CP_BITS * INSN_STRIDE;
        prog[at] = encode_opcode(Opcode::Halt);
        for k in 1..INSN_STRIDE {
            prog[at + k] = encode_addr_at(entry, at);
        }

        let steps = ANALYTICS_PROBE_STEPS.min(sl.n_cp);
        let probe_window = s.slice(0, steps);
        for (name, g) in [("table", &table), ("program", &prog)] {
            let budget = probe_life_budget(0, 100_000, steps, sl.n_cp);
            let probed = probe_program(g, &sl, 0, 100_000, ANALYTICS_PROBE_STEPS).params as usize;
            let (_, trace) = eval_genome_traced(g, &probe_window, 0, 1e-6, budget);
            assert_eq!(
                probed,
                trace.parameters(),
                "{name}: probe and eval disagree on the parameter count"
            );
        }

        // And it must actually separate the two, or agreeing is cheap. The
        // discriminator is *which* cells are charged, not how many: the program
        // pays more in total (21 instruction words is 84 cells), but it must not
        // pay for the motor patch it computes. That is the whole distinction.
        let budget = probe_life_budget(0, 100_000, steps, sl.n_cp);
        let motor_charged = |g: &[f32]| {
            let (_, tr) = eval_genome_traced(g, &probe_window, 0, 1e-6, budget);
            (0..CP_BITS)
                .filter(|&b| tr.read_first[MOTOR_BASE + b])
                .count()
        };
        assert_eq!(
            motor_charged(&table),
            CP_BITS,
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
