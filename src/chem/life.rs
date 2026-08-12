//! Teacher-forced prediction lives and behavior diagnostics.

use crate::data::BitSlice;

use super::machine::{CellTrace, Machine};

/// Deterministic pseudo-random weight for stream position `t`, in `[0, 1)`.
///
/// This is the murmur3 32-bit finalizer scaled by 2^-32. The CUDA kernel uses
/// the same integer operations so motor sketches remain parity-exact.
#[inline]
pub fn sketch_weight(t: usize) -> f64 {
    let mut x = t as u32;
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    x as f64 * (1.0 / 4_294_967_296.0)
}

#[derive(Debug, Clone, Default)]
pub struct EvalStats {
    pub nll_bits: f64,
    /// Number of stream bits scored.
    pub n_bits: usize,
    /// UTF-8 bytes covered by the scored bits.
    pub n_bytes: usize,
    pub ops_executed: usize,
    /// Per-step allowance granted over the life, capped by the hard budget.
    pub ops_granted: usize,
    pub genome_len: usize,
    /// Number of completed emissions rather than number of predicted bits.
    pub n_steps: usize,
    /// Weighted sketch of every emitted probability.
    pub motor_sketch: f64,
}

impl EvalStats {
    /// Bits per UTF-8 byte of predicted content.
    pub fn bpb(&self) -> f64 {
        if self.n_bytes == 0 {
            return f64::INFINITY;
        }
        self.nll_bits / self.n_bytes as f64
    }
}

#[inline]
pub fn binary_nll_bits(x: u8, p: f64) -> f64 {
    if x != 0 {
        -p.log2()
    } else {
        -(1.0 - p).log2()
    }
}

/// Compute allowance for one emission.
///
/// A nonzero configured value is fixed physics. Zero derives the allowance
/// from the hard budget and number of stream bits in the life.
#[inline]
pub fn ops_per_step(configured: usize, hard_ops_budget: usize, n_bits: usize) -> usize {
    if configured > 0 {
        return configured;
    }
    (hard_ops_budget / n_bits.max(1)).max(1)
}

/// Work units granted over `n_steps`, capped by the hard life budget.
#[inline]
pub fn ops_granted(share: usize, n_steps: usize, hard_ops_budget: usize) -> usize {
    share.saturating_mul(n_steps).min(hard_ops_budget)
}

/// Evaluate one genome over a raw bit-stream life.
pub fn eval_genome(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> EvalStats {
    let n_bits = w.n_bits();
    if n_bits == 0 {
        return EvalStats {
            genome_len: genome.len(),
            ..Default::default()
        };
    }
    let mut machine = Machine::from_genome(genome, hard_ops_budget);
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };
    let share = ops_per_step(ops_per_step_cfg, hard_ops_budget, n_bits);

    let mut pos = 0;
    while pos < n_bits {
        let sensor_bits = machine.sensor_bits();
        let emit_bits = machine.emit_bits();
        machine.inject_sensor_bits(w, pos, sensor_bits);
        machine.run_ops(share.min(machine.ops_left));

        let (nll, scored) = machine.score_motor_bits(w, pos, emit_bits, eps);
        if scored == 0 {
            break;
        }
        for slot in 0..scored {
            stats.motor_sketch += sketch_weight(pos + slot) * machine.motor_bit_p(slot, eps);
        }
        stats.nll_bits += nll;
        stats.n_bits += scored;
        stats.n_steps += 1;
        pos += scored;
    }

    stats.n_bytes = stats.n_bits / 8;
    stats.ops_executed = machine.ops_done;
    stats.ops_granted = ops_granted(share, stats.n_steps, hard_ops_budget);
    stats
}

pub fn eval_genome_nll_bits(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> f64 {
    eval_genome(genome, w, ops_per_step_cfg, eps, hard_ops_budget).nll_bits
}

/// One emitted-bit record from a teacher-forced run.
#[derive(Debug, Clone)]
pub struct BitPrediction {
    pub pos: usize,
    pub true_bit: u8,
    pub p: f64,
    pub nll_bits: f64,
    /// Offset within the emission and therefore the physical motor slot.
    pub slot: usize,
    pub s_bits: usize,
    pub m_bits: usize,
}

/// Variances below this threshold are numerical dust.
pub const STATIC_MOTOR_EPS: f64 = 1e-12;

/// Mean variance of emitted probabilities, grouped by physical motor slot.
pub fn context_sensitivity(trace: &[BitPrediction]) -> f64 {
    if trace.len() < 2 {
        return 0.0;
    }
    let max_slot = trace.iter().map(|record| record.slot).max().unwrap_or(0);
    let mut total = 0.0;
    let mut counted = 0;
    for slot in 0..=max_slot {
        let n = trace.iter().filter(|record| record.slot == slot).count();
        if n < 2 {
            continue;
        }
        let inv_n = 1.0 / n as f64;
        let mean = trace
            .iter()
            .filter(|record| record.slot == slot)
            .map(|record| record.p)
            .sum::<f64>()
            * inv_n;
        let variance = trace
            .iter()
            .filter(|record| record.slot == slot)
            .map(|record| {
                let delta = record.p - mean;
                delta * delta
            })
            .sum::<f64>()
            * inv_n;
        total += variance;
        counted += 1;
    }
    if counted == 0 {
        return 0.0;
    }
    let variance = total / counted as f64;
    if variance < STATIC_MOTOR_EPS {
        0.0
    } else {
        variance
    }
}

/// Mean absolute difference between two lives' emitted probabilities.
pub fn context_dependence(
    genome: &[f32],
    a: &BitSlice<'_>,
    b: &BitSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> f64 {
    let (_, trace_a) = eval_genome_trace(genome, a, ops_per_step, eps, hard_ops_budget);
    let (_, trace_b) = eval_genome_trace(genome, b, ops_per_step, eps, hard_ops_budget);
    let n = trace_a.len().min(trace_b.len());
    if n == 0 {
        return 0.0;
    }
    let distance = trace_a
        .iter()
        .zip(&trace_b)
        .take(n)
        .map(|(left, right)| (left.p - right.p).abs())
        .sum::<f64>()
        / n as f64;
    if distance < STATIC_MOTOR_EPS {
        0.0
    } else {
        distance
    }
}

/// Evaluate a life and retain its read-before-write cell trace.
pub fn eval_genome_traced(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> (EvalStats, CellTrace) {
    eval_genome_traced_with_history_mode(genome, w, ops_per_step_cfg, eps, hard_ops_budget, false)
}

/// Traced evaluation with an optional causal removal of lag-8-and-older sensor
/// history. The newest truth is preserved at byte boundaries so purely online
/// updates remain identical.
pub fn eval_genome_traced_with_history_mode(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
    ablate_cross_byte_history: bool,
) -> (EvalStats, CellTrace) {
    let mut machine = Machine::from_genome(genome, hard_ops_budget).with_trace();
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };
    let n_bits = w.n_bits();
    if n_bits == 0 {
        return (stats, machine.trace.take().unwrap_or_default());
    }
    let share = ops_per_step(ops_per_step_cfg, hard_ops_budget, n_bits);

    let mut pos = 0;
    while pos < n_bits {
        machine.note_harness_reads();
        let sensor_bits = machine.sensor_bits();
        let emit_bits = machine.emit_bits();
        if ablate_cross_byte_history {
            machine.inject_sensor_bits_cross_byte_ablated(w, pos, sensor_bits);
        } else {
            machine.inject_sensor_bits(w, pos, sensor_bits);
        }
        machine.run_ops(share.min(machine.ops_left));

        let (nll, scored) = machine.score_motor_bits(w, pos, emit_bits, eps);
        if scored == 0 {
            break;
        }
        machine.note_motor_emission(scored);
        for slot in 0..scored {
            stats.motor_sketch += sketch_weight(pos + slot) * machine.motor_bit_p(slot, eps);
        }
        stats.nll_bits += nll;
        stats.n_bits += scored;
        stats.n_steps += 1;
        pos += scored;
    }

    stats.n_bytes = stats.n_bits / 8;
    stats.ops_executed = machine.ops_done;
    stats.ops_granted = ops_granted(share, stats.n_steps, hard_ops_budget);
    (stats, machine.trace.take().unwrap_or_default())
}

/// Evaluate a life and retain one record per emitted stream bit.
pub fn eval_genome_trace(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> (EvalStats, Vec<BitPrediction>) {
    eval_genome_trace_with_history_mode(genome, w, ops_per_step_cfg, eps, hard_ops_budget, false)
}

/// Evaluate a life and retain one record per emitted stream bit, optionally
/// replacing lag-8-and-older sensor history by the absent marker.
pub fn eval_genome_trace_with_history_mode(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
    ablate_cross_byte_history: bool,
) -> (EvalStats, Vec<BitPrediction>) {
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };
    let mut trace = Vec::new();
    let n_bits = w.n_bits();
    if n_bits == 0 {
        return (stats, trace);
    }
    let mut machine = Machine::from_genome(genome, hard_ops_budget);
    let share = ops_per_step(ops_per_step_cfg, hard_ops_budget, n_bits);

    let mut pos = 0;
    while pos < n_bits {
        let sensor_bits = machine.sensor_bits();
        let emit_bits = machine.emit_bits();
        if ablate_cross_byte_history {
            machine.inject_sensor_bits_cross_byte_ablated(w, pos, sensor_bits);
        } else {
            machine.inject_sensor_bits(w, pos, sensor_bits);
        }
        machine.run_ops(share.min(machine.ops_left));

        let take = emit_bits.min(n_bits - pos);
        if take == 0 {
            break;
        }
        for slot in 0..take {
            let p = machine.motor_bit_p(slot, eps);
            let true_bit = w.bit(pos + slot);
            let nll_bits = binary_nll_bits(true_bit, p);
            stats.motor_sketch += sketch_weight(pos + slot) * p;
            stats.nll_bits += nll_bits;
            stats.n_bits += 1;
            trace.push(BitPrediction {
                pos: pos + slot,
                true_bit,
                p,
                nll_bits,
                slot,
                s_bits: sensor_bits,
                m_bits: emit_bits,
            });
        }
        stats.n_steps += 1;
        pos += take;
    }

    stats.n_bytes = stats.n_bits / 8;
    stats.ops_executed = machine.ops_done;
    stats.ops_granted = ops_granted(share, stats.n_steps, hard_ops_budget);
    (stats, trace)
}
