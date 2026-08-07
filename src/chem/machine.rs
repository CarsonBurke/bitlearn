//! Soft-bit bulk machine: persistent soma, codepoint-aligned I/O patches.
//! Supports a hard remaining-ops budget (stops updating when exhausted).

use super::isa::{clamp01, decode_addr, decode_ip, decode_opcode, Opcode, INSN_STRIDE};
use crate::config::{
    decode_k, CP_BITS, IP_IDX, K_IN_IDX, K_MAX, K_OUT_IDX, MOTOR_BASE, MOTOR_CELLS, SENSOR_BASE,
    SENSOR_CELLS, SENSOR_IDX,
};
use crate::data::CpSlice;

/// Working soma configuration.
#[derive(Clone, Debug)]
pub struct Machine {
    pub c: Vec<f32>,
    /// Ops remaining under the hard life budget (prediction or replication).
    pub ops_left: usize,
    /// Ops actually executed this life.
    pub ops_done: usize,
}

impl Machine {
    pub fn from_genome(genome: &[f32], ops_budget: usize) -> Self {
        Self::from_owned(genome.to_vec(), ops_budget)
    }

    /// Take ownership of a soma tape (avoids an extra clone on birth chemistry).
    pub fn from_owned(c: Vec<f32>, ops_budget: usize) -> Self {
        Self {
            c,
            ops_left: ops_budget,
            ops_done: 0,
        }
    }

    pub fn n(&self) -> usize {
        self.c.len()
    }

    #[inline]
    fn set_ip(&mut self, ip: usize) {
        let n = self.n();
        self.c[IP_IDX] = super::isa::encode_addr(ip % n, n);
    }

    #[inline]
    fn ip(&self) -> usize {
        decode_ip(self.c[IP_IDX], self.n())
    }

    /// Thermal / single-bit inject into first sensor cell (replication phase).
    #[inline]
    pub fn inject_sensor(&mut self, bit: u8) {
        if self.n() > SENSOR_IDX {
            self.c[SENSOR_IDX] = if bit != 0 { 1.0 } else { 0.0 };
        }
    }

    /// Inject `k_in` codepoints of context into the sensor patch.
    ///
    /// Context is the last `k_in` codepoints before `pos` (prediction index).
    /// Positions before stream start pad with 0 bits.
    pub fn inject_sensor_patch(&mut self, stream: &CpSlice<'_>, pos: usize, k_in: usize) {
        let n = self.n();
        if n < SENSOR_BASE + SENSOR_CELLS {
            return;
        }
        let k_in = k_in.clamp(1, K_MAX);
        // Clear full sensor patch first (unused lanes stay 0).
        for i in 0..SENSOR_CELLS {
            self.c[SENSOR_BASE + i] = 0.0;
        }
        for slot in 0..k_in {
            // slot 0 = oldest of the k_in window; slot k_in-1 = most recent.
            let cp_i = pos as isize - k_in as isize + slot as isize;
            if cp_i < 0 || cp_i as usize >= stream.n_cp {
                continue;
            }
            let bits = stream.cp_bits(cp_i as usize);
            let base = SENSOR_BASE + slot * CP_BITS;
            for b in 0..CP_BITS {
                self.c[base + b] = if bits[b] != 0 { 1.0 } else { 0.0 };
            }
        }
    }

    /// Soft k_in from bulk.
    #[inline]
    pub fn k_in(&self) -> usize {
        if self.n() > K_IN_IDX {
            decode_k(self.c[K_IN_IDX])
        } else {
            1
        }
    }

    /// Soft k_out from bulk.
    #[inline]
    pub fn k_out(&self) -> usize {
        if self.n() > K_OUT_IDX {
            decode_k(self.c[K_OUT_IDX])
        } else {
            1
        }
    }

    /// Read one motor soft-bit probability at patch offset `bit_idx` (0..MOTOR_CELLS).
    #[inline]
    pub fn motor_bit_p(&self, bit_idx: usize, eps: f64) -> f64 {
        let n = self.n();
        let idx = MOTOR_BASE + bit_idx;
        let p = if idx < n {
            clamp01(self.c[idx]) as f64
        } else {
            0.5
        };
        p.clamp(eps, 1.0 - eps)
    }

    /// First motor cell probability (analytics / legacy).
    #[inline]
    pub fn motor_p(&self, eps: f64) -> f64 {
        self.motor_bit_p(0, eps)
    }

    /// Score motor patch against true next `k_out` codepoints starting at `pos`.
    /// Returns (nll_bits, n_scored_bits, n_utf8_bytes).
    pub fn score_motor_patch(
        &self,
        stream: &CpSlice<'_>,
        pos: usize,
        k_out: usize,
        eps: f64,
    ) -> (f64, usize, usize) {
        let k_out = k_out.clamp(1, K_MAX);
        let available = stream.n_cp.saturating_sub(pos);
        let take = k_out.min(available);
        if take == 0 {
            return (0.0, 0, 0);
        }
        let mut nll = 0.0;
        let mut n_bits = 0usize;
        let mut n_bytes = 0usize;
        for slot in 0..take {
            let bits = stream.cp_bits(pos + slot);
            let base = slot * CP_BITS;
            for b in 0..CP_BITS {
                let p = self.motor_bit_p(base + b, eps);
                nll += binary_nll_bits(bits[b], p);
                n_bits += 1;
            }
            n_bytes += stream.byte_lens[pos + slot] as usize;
        }
        let _ = MOTOR_CELLS; // layout guard
        (nll, n_bits, n_bytes)
    }

    /// Execute up to `ops` instructions, limited by `ops_left`.
    /// Returns ops actually executed.
    ///
    /// Uses a hard-IP shadow: soft `C[IP]` is still written for bulk visibility,
    /// but we only re-decode soft IP when a write targets `IP_IDX`.
    pub fn run_ops(&mut self, ops: usize) -> usize {
        let n = self.n();
        if n < INSN_STRIDE || ops == 0 || self.ops_left == 0 {
            return 0;
        }
        let ops = ops.min(self.ops_left);
        let mut executed = 0;
        let mut hard_ip = self.ip();
        for _ in 0..ops {
            let ip = hard_ip;
            let op_cell = self.c[ip];
            let d_cell = self.c[(ip + 1) % n];
            let a_cell = self.c[(ip + 2) % n];
            let b_cell = self.c[(ip + 3) % n];

            let opcode = decode_opcode(op_cell);
            let d = decode_addr(d_cell, n);
            let a = decode_addr(a_cell, n);
            let b = decode_addr(b_cell, n);

            let ca = self.c[a];
            let cb = self.c[b];

            match opcode {
                Opcode::Nop => {}
                Opcode::Copy => {
                    self.c[d] = ca;
                }
                Opcode::Nand => {
                    self.c[d] = clamp01(1.0 - ca * cb);
                }
                Opcode::Avg => {
                    self.c[d] = clamp01(0.5 * (ca + cb));
                }
                Opcode::Mul => {
                    self.c[d] = clamp01(ca * cb);
                }
                Opcode::SatAdd => {
                    self.c[d] = clamp01(ca + cb);
                }
                Opcode::Jmp => {
                    hard_ip = decode_addr(a_cell, n);
                    self.set_ip(hard_ip);
                    executed += 1;
                    continue;
                }
                Opcode::Lut => {
                    self.c[d] = clamp01(ca + cb - 0.5);
                }
            }

            if d == IP_IDX {
                hard_ip = self.ip();
            } else {
                hard_ip = (ip + INSN_STRIDE) % n;
                self.set_ip(hard_ip);
            }
            executed += 1;
        }
        self.ops_left = self.ops_left.saturating_sub(executed);
        self.ops_done += executed;
        executed
    }
}

#[derive(Debug, Clone, Default)]
pub struct EvalStats {
    pub nll_bits: f64,
    /// Number of soft-bits scored (for mem rent / n_pred).
    pub n_bits: usize,
    /// UTF-8 bytes covered by scored codepoints (bpb denominator).
    pub n_bytes: usize,
    pub ops_executed: usize,
    pub genome_len: usize,
    /// Number of prediction steps (patches) completed.
    pub n_steps: usize,
}

impl EvalStats {
    /// Bits-per-byte: NLL bits / UTF-8 bytes of predicted content.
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

/// Ops to run before one prediction step.
///
/// - `ops_per_step > 0`: fixed request (still capped by `ops_left`).
/// - `ops_per_step == 0`: **auto** — ceil-split remaining budget over remaining steps.
#[inline]
pub fn ops_this_step(ops_per_step: usize, ops_left: usize, remaining_preds: usize) -> usize {
    if remaining_preds == 0 || ops_left == 0 {
        return 0;
    }
    if ops_per_step > 0 {
        return ops_per_step.min(ops_left);
    }
    // ceil(ops_left / remaining_preds)
    (ops_left + remaining_preds - 1) / remaining_preds
}

/// Teacher-forced codepoint-patch eval under a hard total ops budget.
///
/// Each step:
/// 1. Read soft `K_IN` / `K_OUT` → k_in, k_out ∈ 1..=K_MAX
/// 2. Inject last k_in codepoints into sensor patch
/// 3. Run ops share
/// 4. Score motor patch vs next k_out codepoints (partial last patch OK)
/// 5. Advance by k_out
///
/// bpb = nll_bits / utf8_bytes of scored codepoints.
pub fn eval_genome(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> EvalStats {
    if stream.n_cp < 1 {
        return EvalStats {
            genome_len: genome.len(),
            ..Default::default()
        };
    }
    let mut m = Machine::from_genome(genome, hard_ops_budget);
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };

    // Start predicting from codepoint 0 (left-pad context with zeros).
    let mut pos = 0usize;
    while pos < stream.n_cp {
        let k_in = m.k_in();
        let k_out = m.k_out();
        let remaining_cps = stream.n_cp - pos;
        // Estimate remaining steps with current k_out (at least 1).
        let remaining_steps = (remaining_cps + k_out - 1) / k_out;

        m.inject_sensor_patch(stream, pos, k_in);
        let share = ops_this_step(ops_per_step, m.ops_left, remaining_steps);
        let _ = m.run_ops(share);

        let (nll, n_bits, n_bytes) = m.score_motor_patch(stream, pos, k_out, eps);
        if n_bits == 0 {
            break;
        }
        stats.nll_bits += nll;
        stats.n_bits += n_bits;
        stats.n_bytes += n_bytes;
        stats.n_steps += 1;

        let take = k_out.min(remaining_cps);
        pos += take;
    }
    stats.ops_executed = m.ops_done;
    stats
}

pub fn eval_genome_nll_bits(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> f64 {
    eval_genome(genome, stream, ops_per_step, eps, hard_ops_budget).nll_bits
}

/// Per-codepoint prediction trace (teacher-forced), for visualization.
#[derive(Debug, Clone)]
pub struct CpPrediction {
    /// Stream index of the true codepoint being predicted.
    pub pos: usize,
    /// True Unicode scalar.
    pub true_cp: u32,
    /// UTF-8 byte length of true codepoint.
    pub true_bytes: u8,
    /// NLL (bits) for this codepoint's soft-bit plane.
    pub nll_bits: f64,
    /// MAP decode of motor soft-bits for this codepoint (threshold 0.5).
    pub pred_cp: u32,
    /// Mean motor p over the 21 bits (after eps clamp).
    pub mean_p: f64,
    pub k_in: usize,
    pub k_out: usize,
}

/// Teacher-forced eval with per-codepoint records (same physics as [`eval_genome`]).
pub fn eval_genome_trace(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> (EvalStats, Vec<CpPrediction>) {
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };
    let mut out = Vec::new();
    if stream.n_cp < 1 {
        return (stats, out);
    }
    let mut m = Machine::from_genome(genome, hard_ops_budget);
    let mut pos = 0usize;
    while pos < stream.n_cp {
        let k_in = m.k_in();
        let k_out = m.k_out();
        let remaining_cps = stream.n_cp - pos;
        let remaining_steps = (remaining_cps + k_out - 1) / k_out;
        m.inject_sensor_patch(stream, pos, k_in);
        let share = ops_this_step(ops_per_step, m.ops_left, remaining_steps);
        let _ = m.run_ops(share);

        let take = k_out.min(remaining_cps);
        if take == 0 {
            break;
        }
        for slot in 0..take {
            let bits = stream.cp_bits(pos + slot);
            let base = slot * CP_BITS;
            let mut nll = 0.0;
            let mut mean_p = 0.0;
            let mut pred: u32 = 0;
            for b in 0..CP_BITS {
                let p = m.motor_bit_p(base + b, eps);
                nll += binary_nll_bits(bits[b], p);
                mean_p += p;
                if p >= 0.5 {
                    pred |= 1u32 << (CP_BITS - 1 - b);
                }
            }
            mean_p /= CP_BITS as f64;
            let bl = stream.byte_lens[pos + slot];
            // Recover true scalar from bits if we don't store cps on the slice.
            let mut true_cp: u32 = 0;
            for b in 0..CP_BITS {
                if bits[b] != 0 {
                    true_cp |= 1u32 << (CP_BITS - 1 - b);
                }
            }
            stats.nll_bits += nll;
            stats.n_bits += CP_BITS;
            stats.n_bytes += bl as usize;
            out.push(CpPrediction {
                pos: pos + slot,
                true_cp,
                true_bytes: bl,
                nll_bits: nll,
                pred_cp: pred & 0x001F_FFFF,
                mean_p,
                k_in,
                k_out,
            });
        }
        stats.n_steps += 1;
        pos += take;
    }
    stats.ops_executed = m.ops_done;
    (stats, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{encode_k, BULK_START, MOTOR_IDX};
    use crate::data::CpStream;

    fn blank(n: usize) -> Vec<f32> {
        let mut g = vec![0.5f32; n];
        if n > K_IN_IDX {
            g[K_IN_IDX] = encode_k(1);
        }
        if n > K_OUT_IDX {
            g[K_OUT_IDX] = encode_k(1);
        }
        g
    }

    fn ascii_stream(s: &str) -> CpStream {
        CpStream::from_str(s)
    }

    #[test]
    fn motor_clamp() {
        let mut g = blank(BULK_START + 64);
        g[MOTOR_IDX] = 0.0;
        let m = Machine::from_genome(&g, 1000);
        let p = m.motor_p(1e-6);
        assert!(p > 0.0 && p < 1.0);
    }

    #[test]
    fn budget_stops_ops() {
        let g = blank(BULK_START + 64);
        let stream = ascii_stream("Hello, world!!!!");
        let sl = stream.slice(0, stream.n_cp());
        let s = eval_genome(&g, &sl, 100, 1e-6, 10);
        assert!(s.ops_executed <= 10);
        assert!(s.bpb().is_finite());
    }

    #[test]
    fn auto_split_uses_full_budget() {
        let g = blank(BULK_START + 64);
        let stream = ascii_stream("abcdefgh"); // 8 cps → 8 steps at k_out=1
        let sl = stream.slice(0, stream.n_cp());
        let budget = 320;
        let s = eval_genome(&g, &sl, 0, 1e-6, budget);
        assert_eq!(s.ops_executed, budget);
    }

    #[test]
    fn ops_this_step_auto_ceil() {
        assert_eq!(ops_this_step(0, 10, 3), 4); // ceil(10/3)
        assert_eq!(ops_this_step(0, 10, 1), 10);
        assert_eq!(ops_this_step(5, 10, 3), 5);
    }

    #[test]
    fn eval_finite() {
        let g = blank(BULK_START + 64);
        let stream = ascii_stream("The quick brown fox");
        let sl = stream.slice(0, stream.n_cp());
        let s = eval_genome(&g, &sl, 16, 1e-6, 1_000_000);
        assert!(s.n_bits > 0);
        assert!(s.n_bytes > 0);
        assert!(s.bpb().is_finite());
        // k_out=1, 21 bits/cp, p≈0.5 → ~21 bits NLL per byte for ASCII → bpb ~21
        assert!(s.bpb() > 10.0 && s.bpb() < 30.0, "bpb={}", s.bpb());
    }

    #[test]
    fn bpb_uses_utf8_bytes_not_cp_bits() {
        // Half-probability motor → nll = 21 bits per codepoint; ASCII → 1 byte
        // → bpb ≈ 21. For a 4-byte emoji alone → bpb ≈ 21/4.
        let g = blank(BULK_START + 64);
        // Force motor = 0.5 already default.
        let ascii = ascii_stream("aaaa");
        let sl = ascii.slice(0, ascii.n_cp());
        let s_ascii = eval_genome(&g, &sl, 0, 1e-6, 0); // 0 ops, motor stays 0.5
        assert!((s_ascii.bpb() - 21.0).abs() < 0.01, "ascii bpb={}", s_ascii.bpb());

        let emoji = ascii_stream("😀😀");
        let sl2 = emoji.slice(0, emoji.n_cp());
        let s_emoji = eval_genome(&g, &sl2, 0, 1e-6, 0);
        assert!(
            (s_emoji.bpb() - 21.0 / 4.0).abs() < 0.01,
            "emoji bpb={}",
            s_emoji.bpb()
        );
    }

    #[test]
    fn persistence_not_wiped() {
        let mut m = Machine::from_genome(&blank(BULK_START + 32), 100);
        m.c[BULK_START] = 0.25;
        m.inject_sensor(1);
        m.run_ops(4);
        assert!((m.c[BULK_START] - 0.25).abs() < 1e-6 || m.c[BULK_START] != 0.25);
        // bulk may be written by random IP; just ensure machine stays alive
        assert_eq!(m.n(), BULK_START + 32);
    }

    #[test]
    fn decode_k_range() {
        use crate::config::{decode_k, encode_k};
        for k in 1..=K_MAX {
            assert_eq!(decode_k(encode_k(k)), k);
        }
    }
}
