//! Population / birth / program activity analytics for logging.

use rand::Rng;

use crate::chem::isa::{decode_ip, decode_opcode, Opcode};
use crate::chem::Machine;
use crate::config::{IP_IDX, MOTOR_IDX};
use crate::data::CpSlice;
use crate::genome::seeds::predict_entry;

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
    /// Mean "effective program length": unique IP sites that executed non-NOP.
    pub mean_eff_prog_len: f64,
    /// Best individual's first motor cell.
    pub best_motor: f64,
    /// Mean motor across pop.
    pub mean_motor: f64,
    /// Fraction of genomes whose predict-entry opcode decodes as COPY.
    pub frac_copy_at_predict: f64,
}

fn cell_changed(a: f32, b: f32) -> bool {
    (a - b).abs() > 1e-5
}

/// Stats for one parent→child birth.
pub fn birth_delta(parent: &[f32], child: &[f32]) -> (f64, f64, bool, f64) {
    let n = parent.len().max(child.len());
    if n == 0 {
        return (0.0, 0.0, true, 0.0);
    }
    let mut changed = 0usize;
    let mut l1 = 0.0f64;
    for i in 0..n {
        let a = parent.get(i).copied().unwrap_or(0.5);
        let b = child.get(i).copied().unwrap_or(0.5);
        let d = (a - b).abs() as f64;
        l1 += d;
        if cell_changed(a, b) {
            changed += 1;
        }
    }
    if parent.len() != child.len() {
        changed += 1;
    }
    let mut_rate = changed as f64 / n as f64;
    let l1_frac = l1 / n as f64;
    let identical = changed == 0 && parent.len() == child.len();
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

/// Probe program dynamics on a short codepoint prefix (does not affect evolution).
pub fn probe_program(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    max_steps: usize,
) -> (f64, f64, f64, f64, f64) {
    let n = genome.len();
    if n == 0 || stream.n_cp == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut m = Machine::from_genome(genome, 1_000_000);
    let mut ip_seen = vec![false; n];
    let mut non_nop_ip = vec![false; n];
    let mut nops = 0usize;
    let mut jmps = 0usize;
    let mut exec = 0usize;
    let before = m.c.clone();

    let steps = max_steps.min(stream.n_cp);
    let mut pos = 0usize;
    for _ in 0..steps {
        if pos >= stream.n_cp {
            break;
        }
        let k_in = m.k_in();
        let k_out = m.k_out();
        m.inject_sensor_patch(stream, pos, k_in);
        let ops = if ops_per_step > 0 { ops_per_step } else { 16 };
        for _ in 0..ops {
            let ip = decode_ip(m.c[IP_IDX], n) % n;
            ip_seen[ip] = true;
            let op = decode_opcode(m.c[ip]);
            match op {
                Opcode::Nop => nops += 1,
                Opcode::Jmp => {
                    jmps += 1;
                    non_nop_ip[ip] = true;
                }
                _ => {
                    non_nop_ip[ip] = true;
                }
            }
            exec += 1;
            m.run_ops(1);
        }
        pos += k_out.min(stream.n_cp - pos).max(1);
    }

    let mut active = 0usize;
    for i in 0..n {
        if cell_changed(before[i], m.c[i]) {
            active += 1;
        }
    }
    let _ = active;

    let ip_unique = ip_seen.iter().filter(|&&b| b).count() as f64;
    let eff = non_nop_ip.iter().filter(|&&b| b).count() as f64;
    let nop_frac = if exec == 0 { 0.0 } else { nops as f64 / exec as f64 };
    let jmp_frac = if exec == 0 { 0.0 } else { jmps as f64 / exec as f64 };
    (ip_unique, nop_frac, jmp_frac, active as f64, eff)
}

pub fn probe_population(
    genomes: &[Vec<f32>],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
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
        let (ipu, nop, jmp, act, eff) = probe_program(&genomes[i], stream, ops_per_step, 16);
        stats.mean_ip_unique += ipu;
        stats.mean_nop_frac += nop;
        stats.mean_jmp_frac += jmp;
        stats.mean_active_cells += act;
        stats.mean_eff_prog_len += eff;
        if genomes[i].len() > MOTOR_IDX {
            stats.mean_motor += genomes[i][MOTOR_IDX] as f64;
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
        stats.mean_motor /= n;
        stats.frac_copy_at_predict /= n;
    }
    if genomes[best_i].len() > MOTOR_IDX {
        stats.best_motor = genomes[best_i][MOTOR_IDX] as f64;
    }
    stats
}
