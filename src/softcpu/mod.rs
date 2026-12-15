//! A soft universal computer: the emergent core.
//!
//! A population of programs lives on this machine. The machine supplies
//! only what a computer has — registers, RAM, generic arithmetic/logic
//! instructions, computed (indirect) addressing, control flow, and I/O
//! ports. It supplies no layers, no gradients, no optimizer, no estimator.
//! Whatever learning happens is a program the population invents.
//!
//! Everything is continuous ("soft") so small inherited changes have small
//! behavioural effects: instruction opcode/operand/destination choices are
//! softmax mixtures the genome can sharpen toward discrete code, memory
//! addressing is a smooth kernel over a computed address, and the program
//! counter is a distribution over instruction slots. Computed addressing
//! plus loops make *symmetric* computation cheap to express — one
//! instruction block indexed over RAM is weight sharing — without imposing
//! any symmetry.
//!
//! Lives are next-bit prediction over a raw byte stream, split into
//! segments. Ports: register 0 = revealed bit, 1 = prediction value the
//! harness reads, 2 = feedback (outcome − prediction just scored),
//! 3 = constant 1 (restored each input step). Memory and registers persist
//! for the whole life; nothing is reset except at birth.

use anyhow::{ensure, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod jit;

pub const REG_IN: usize = 0;
pub const REG_PRED: usize = 1;
pub const REG_ERR: usize = 2;
pub const REG_ONE: usize = 3;

/// Opcode indices. Generic ALU/memory operations only.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    Mov = 0,
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Min,
    Max,
    Cmp,
    Load,
    Store,
    Accum,
    /// Horizontal sum across SIMD lanes broadcast to all lanes (`[sum; W]`).
    Sum,
    /// Dynamic continuous lane gather: `out[k] = lerp(a, b_val[k] mod W)`.
    /// Enables arbitrary program-computed symmetries (rotations, reflections,
    /// butterflies, broadcasts, data-dependent routing).
    Perm,
    /// Lane index vector `[0.0, 1.0, ..., (W-1) as f32]`.
    Lane,
    /// Dynamic compute halt/yield: end the current bit or study phase early.
    Yield,
    /// Random-access bit read from the life's read-only study buffer:
    /// lane `k` reads bit `floor(a[k] + b_val[k] * n_ram) mod (buf.len() * 8)`
    /// as `0.0` or `1.0` (so 1-register scans use `a` directly when `b_val=0`,
    /// while 2D `(page, offset)` addressing reaches up to `n_ram^2` bits).
    ReadBuf,
    /// Contiguous `W`-float vector load from RAM starting at scalar address `a[0]`:
    /// `dst[k] = ram_lerp(a[0] + k)` for `k = 0..W`.
    VLoad,
    /// Contiguous `W`-float vector store to RAM starting at scalar address `a[0]`:
    /// overwrites `ram[a[0] + k]` with `b_val[k]` for `k = 0..W`.
    VStore,
    /// Contiguous `W`-float vector accumulate to RAM starting at scalar address `a[0]`:
    /// adds `b_val[k]` into `ram[a[0] + k]` for `k = 0..W`.
    VAccum,
    /// Inner product of two vector registers broadcast to all lanes:
    /// `dst[0..W] = sum_k a[k] * b_val[k]`.
    Dot,
}
pub const N_OPS: usize = 22;

fn default_lanes() -> usize {
    1
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layout {
    pub regs: usize,
    pub ram: usize,
    pub prog: usize,
    pub microsteps: usize,
    /// Discrete fetch: collapse the PC distribution to its argmax after
    /// every microstep, so exactly one instruction executes at a time
    /// (data stays soft). This is what a computer does; the soft-PC mode
    /// executes a mixture of all instructions every microstep.
    #[serde(default)]
    pub hard_pc: bool,
    /// Fetch restart: PC resets to slot 0 at every input bit, like an
    /// interrupt handler. Program length then does not set a cyclic
    /// phase, so appended/duplicated code does not retime existing code.
    #[serde(default)]
    pub fetch_restart: bool,
    /// Keep opcodes and operand/destination routing as continuous softmax
    /// mixtures even when `hard_pc` is true (restoring the `abl_a1`/`abl_a2`
    /// hybrid: discrete fetch with smooth continuous instruction semantics).
    #[serde(default)]
    pub soft_ops: bool,
    /// Diagnostic A/B toggle: mask `Op::Accum` out during decode so memory
    /// writes are pure `Op::Store` overwrite only (no atomic-add primitive).
    #[serde(default)]
    pub no_accum: bool,
    /// SIMD vector width per register (`1` = scalar, `4` or `8` = SIMD vector
    /// registers with elementwise ALU, per-lane RAM gather/scatter, `Sum`,
    /// dynamic continuous `Perm`, and `Lane`).
    #[serde(default = "default_lanes")]
    pub lanes: usize,
    /// Dynamic compute per bit: stop executing early when `Op::Yield` fires
    /// (with `microsteps` acting as the per-bit step cap).
    #[serde(default)]
    pub dynamic_steps: bool,
    /// Optional free-form study phase before each life's causal scoring:
    /// run up to `study_steps` microsteps (stopping early on `Op::Yield`)
    /// with `Op::ReadBuf` reading the life's study buffer.
    #[serde(default)]
    pub study_steps: usize,
    /// Dynamic multi-bit emission on `Op::Yield`: when true, `Op::Yield`
    /// selects `k = clamp(round(|a[0]|), 1, lanes)` bits to emit/score from
    /// `regs[REG_PRED][0..k]` on the next step (1 = exact chain rule,
    /// up to `lanes` = parallel multi-bit chunking).
    #[serde(default)]
    pub dynamic_emit: bool,
    /// Optional energy-efficiency cost in bits per executed microstep
    /// (added to training loss so faster/chunked/yielding organisms win
    /// ties and Pareto-trade compute vs accuracy without blocking real gains).
    #[serde(default)]
    pub energy_cost: f64,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            regs: 12,
            ram: 32,
            prog: 16,
            microsteps: 4,
            hard_pc: false,
            fetch_restart: false,
            soft_ops: false,
            no_accum: false,
            lanes: 1,
            dynamic_steps: false,
            study_steps: 0,
            dynamic_emit: false,
            energy_cost: 0.0,
        }
    }
}

impl Layout {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.regs > REG_ONE, "need at least the port registers");
        ensure!(self.ram > 0 && self.prog > 0 && self.microsteps > 0, "empty machine");
        ensure!(
            matches!(self.lanes, 1 | 4 | 8),
            "lanes must be 1, 4, or 8 (got {})",
            self.lanes
        );
        Ok(())
    }
}

/// One soft instruction. All fields are inherited and mutable.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Instr {
    pub op: Vec<f32>,  // logits over N_OPS
    pub a: Vec<f32>,   // logits over regs (source A / address source)
    pub b: Vec<f32>,   // logits over regs (source B)
    pub dst: Vec<f32>, // logits over regs + 1 sink (no write)
    pub imm: f32,
    /// Optional per-lane SIMD vector immediate (length `lanes`; empty falls
    /// back to broadcasting scalar `imm`). Gives vector instructions distinct
    /// per-lane constants / projections without needing multi-op synthesis.
    #[serde(default)]
    pub imm_vec: Vec<f32>,
    pub imm_mix: f32, // logit: B operand = mix(reg B, imm)
    pub jump_bias: f32,
    pub jump_coef: f32, // jump gate = sigmoid(bias + coef * A value)
    /// Relative jump target in slots (soft, computed like an address):
    /// position-independent, so duplicated/inserted blocks keep meaning.
    pub jump_offset: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Genome {
    pub prog: Vec<Instr>,
    pub init_regs: Vec<f32>,
    pub init_ram: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct State {
    pub regs: Vec<f32>,
    pub ram: Vec<f32>,
    pub pc: Vec<f32>,
}

impl Genome {
    pub fn initial(&self) -> State {
        let mut pc = vec![0.0; self.prog.len()];
        pc[0] = 1.0;
        State {
            regs: self.init_regs.clone(),
            ram: self.init_ram.clone(),
            pc,
        }
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = logits.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = out.iter().sum();
    for x in &mut out {
        *x /= s;
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn gauss<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    // Box–Muller; the repo has no normal sampler and one is needed here.
    let u1: f32 = rng.gen_range(1e-9..1.0);
    let u2: f32 = rng.gen_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// Founder program length; `Layout.prog` is the capacity a genome may
/// grow to through segment duplication.
pub const FOUNDER_PROG: usize = 16;

/// Corpus-blind random program at small scale, so the mean organism is
/// benign (near-silent outputs) rather than saturated chaos.
pub fn sample_genome<R: Rng + ?Sized>(layout: &Layout, rng: &mut R) -> Genome {
    let s = |rng: &mut R| gauss(rng) * 0.5;
    let base_len = if layout.hard_pc {
        layout.microsteps.max(4).min(FOUNDER_PROG)
    } else {
        FOUNDER_PROG
    };
    let len = layout.prog.min(base_len).max(1);
    Genome {
        prog: (0..len)
            .map(|_| Instr {
                op: (0..N_OPS).map(|_| s(rng)).collect(),
                a: (0..layout.regs).map(|_| s(rng)).collect(),
                b: (0..layout.regs).map(|_| s(rng)).collect(),
                dst: (0..=layout.regs).map(|_| s(rng)).collect(),
                imm: if rng.gen::<f32>() < 0.5 { 0.0 } else { gauss(rng) * 0.25 },
                imm_vec: if layout.lanes > 1 {
                    let roll: f32 = rng.gen();
                    if roll < 0.40 {
                        vec![0.0; layout.lanes]
                    } else if roll < 0.70 {
                        (0..layout.lanes).map(|_| gauss(rng) * 0.5).collect()
                    } else {
                        (0..layout.lanes).map(|_| gauss(rng) * 32.0).collect()
                    }
                } else {
                    Vec::new()
                },
                imm_mix: s(rng),
                jump_bias: -1.5 + s(rng),
                jump_coef: s(rng),
                jump_offset: gauss(rng) * 2.0,
            })
            .collect(),
        init_regs: vec![0.0; layout.regs],
        init_ram: vec![0.0; layout.ram],
    }
}

/// Two-tap ring linear interpolation on `[0, ram_len)`: zero cross-talk at
/// integer addresses, uniform derivative everywhere around the ring, and no
/// edge saturation.
fn addr_weights(a: f32, ram_len: usize, out: &mut [f32]) {
    out.iter_mut().for_each(|w| *w = 0.0);
    if ram_len == 0 {
        return;
    }
    let (i0, i1, w0, w1) = ring_taps(a, ram_len);
    out[i0] += w0;
    out[i1] += w1;
}

/// The two ring cells (and weights) an address touches; bit-identical to
/// the kernel's `ring_lerp`.
#[inline(always)]
fn ring_taps_fast(a: f32, len: usize, inv_len: f32) -> (usize, usize, f32, f32) {
    let ac = if a.is_finite() { a.clamp(-1.0e6, 1.0e6) } else { 0.0 };
    if len.is_power_of_two() {
        let mask = len - 1;
        let base = ac.floor();
        let frac = ac - base;
        let i0 = (base as i64 as usize) & mask;
        let i1 = (i0 + 1) & mask;
        return (i0, i1, 1.0 - frac, frac);
    }
    let m = len as f32;
    let mut wrapped = ac - m * (ac * inv_len).floor();
    if wrapped >= m || wrapped < 0.0 {
        wrapped = 0.0;
    }
    let base = wrapped.floor();
    let i0 = (base as usize).min(len - 1);
    let i1 = if i0 + 1 < len { i0 + 1 } else { 0 };
    let frac = wrapped - base;
    (i0, i1, 1.0 - frac, frac)
}

#[inline]
fn ring_taps(a: f32, len: usize) -> (usize, usize, f32, f32) {
    ring_taps_fast(a, len, 1.0 / len as f32)
}

#[inline(always)]
fn wrap_reg_finite(v: f32, m: f32, two_m: f32, inv_two_m: f32) -> f32 {
    let mut w = v - two_m * ((v + m) * inv_two_m).floor();
    if w >= m || w < -m {
        w = 0.0;
    }
    w
}

#[inline]
fn wrap_reg(val: f32, ram_len: usize) -> f32 {
    let m = ram_len as f32;
    let two_m = 2.0 * m;
    let v = if val.is_finite() { val.clamp(-1.0e6, 1.0e6) } else { 0.0 };
    wrap_reg_finite(v, m, two_m, 1.0 / two_m)
}

/// Decoded instruction, cached per genome for execution speed.
struct Decoded {
    op: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    dst: Vec<f32>,
    op_idx: usize,
    a_idx: usize,
    b_idx: usize,
    dst_idx: usize,
    /// Soft distribution over slots centred at own index + jump_offset.
    jump_target: Vec<f32>,
    imm: f32,
    imm_mix: f32,
    jump_bias: f32,
    jump_coef: f32,
    jump_offset: f32,
}

fn argmax_idx(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn writable_dst_argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .filter(|&(idx, _)| idx == REG_PRED || idx >= 4)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(v.len().saturating_sub(1))
}

fn one_hot_vec(len: usize, idx: usize) -> Vec<f32> {
    (0..len).map(|i| if i == idx { 1.0 } else { 0.0 }).collect()
}

fn decode(layout: &Layout, genome: &Genome) -> Vec<Decoded> {
    let l = genome.prog.len();
    genome
        .prog
        .iter()
        .enumerate()
        .map(|(slot, i)| {
            assert_eq!(
                i.op.len(),
                N_OPS,
                "genome op length {} != N_OPS ({N_OPS}); legacy 12-op checkpoints are incompatible",
                i.op.len()
            );
            assert_eq!(i.a.len(), layout.regs, "genome a length mismatch");
            assert_eq!(i.b.len(), layout.regs, "genome b length mismatch");
            assert_eq!(i.dst.len(), layout.regs + 1, "genome dst length mismatch");
            let mut jump_target = vec![0.0f32; l];
            addr_weights(slot as f32 + i.jump_offset, l, &mut jump_target);
            let mut op_logits = i.op.clone();
            if layout.no_accum {
                op_logits[Op::Accum as usize] = f32::NEG_INFINITY;
            }
            let op_idx = argmax_idx(&op_logits);
            let a_idx = argmax_idx(&i.a);
            let b_idx = argmax_idx(&i.b);
            let dst_idx = writable_dst_argmax(&i.dst);
            let (op, a, b, dst) = if layout.hard_pc && !layout.soft_ops {
                (
                    one_hot_vec(op_logits.len(), op_idx),
                    one_hot_vec(i.a.len(), a_idx),
                    one_hot_vec(i.b.len(), b_idx),
                    one_hot_vec(i.dst.len(), dst_idx),
                )
            } else {
                (
                    softmax(&op_logits),
                    softmax(&i.a),
                    softmax(&i.b),
                    softmax(&i.dst),
                )
            };
            Decoded {
                op,
                a,
                b,
                dst,
                op_idx,
                a_idx,
                b_idx,
                dst_idx,
                jump_target,
                imm: i.imm,
                imm_mix: sigmoid(i.imm_mix),
                jump_bias: i.jump_bias,
                jump_coef: i.jump_coef,
                jump_offset: i.jump_offset,
            }
        })
        .collect()
}

const CLAMP: f32 = 1.0e4;

/// One microstep of the soft machine.
fn microstep(layout: &Layout, prog: &[Decoded], st: &mut State, addr_buf: &mut [f32]) {
    let l = prog.len();
    if layout.hard_pc && !layout.soft_ops {
        let slot = st
            .pc
            .iter()
            .position(|&w| w > 0.5)
            .unwrap_or(0)
            .min(l.saturating_sub(1));
        let ins = &prog[slot];
        let a_val = st.regs[ins.a_idx];
        let b_reg = st.regs[ins.b_idx];
        let b_val = b_reg * (1.0 - ins.imm_mix) + ins.imm * ins.imm_mix;
        let mut load_val = 0.0f32;
        if ins.op_idx == Op::Load as usize
            || ins.op_idx == Op::Store as usize
            || ins.op_idx == Op::Accum as usize
        {
            let (i0, i1, w0, w1) = ring_taps(a_val, layout.ram);
            if ins.op_idx == Op::Store as usize {
                let ram = &mut st.ram;
                ram[i0] = (ram[i0] + w0 * (b_val - ram[i0])).clamp(-CLAMP, CLAMP);
                ram[i1] = (ram[i1] + w1 * (b_val - ram[i1])).clamp(-CLAMP, CLAMP);
            } else if ins.op_idx == Op::Accum as usize {
                let ram = &mut st.ram;
                ram[i0] = (ram[i0] + w0 * b_val).clamp(-CLAMP, CLAMP);
                ram[i1] = (ram[i1] + w1 * b_val).clamp(-CLAMP, CLAMP);
            }
            load_val = w0 * st.ram[i0] + w1 * st.ram[i1];
        }
        let value = match ins.op_idx {
            0 => a_val * (1.0 - ins.imm_mix) + b_reg * ins.imm_mix,
            1 => a_val + b_val,
            2 => a_val - b_val,
            3 => a_val * b_val,
            4 => a_val / (b_val + if b_val >= 0.0 { 0.1 } else { -0.1 }),
            5 => -a_val,
            6 => a_val.abs(),
            7 => a_val.min(b_val),
            8 => a_val.max(b_val),
            9 => sigmoid((a_val - b_val) * 4.0),
            10 | 11 | 12 => load_val,
            13 | 14 => a_val, // scalar W=1: Sum(a)=a, Perm(a,b)=a
            15 | 16 | 17 => 0.0,
            _ => 0.0,
        }
        .clamp(-CLAMP, CLAMP);
        if ins.dst_idx < layout.regs {
            st.regs[ins.dst_idx] = if ins.dst_idx >= 4 {
                wrap_reg(value, layout.ram)
            } else {
                value
            };
        }
        let g = sigmoid(ins.jump_bias + ins.jump_coef * a_val).clamp(0.0, 1.0);
        let fall = (slot + 1) % l;
        let mut best = 0usize;
        let mut best_v = -1.0f32;
        for (i, &jw) in ins.jump_target.iter().enumerate() {
            let v = (if i == fall { 1.0 - g } else { 0.0 }) + g * jw;
            if v >= best_v {
                best_v = v;
                best = i;
            }
        }
        st.pc[slot] = 0.0;
        st.pc[best] = 1.0;
        return;
    }

    if layout.hard_pc && layout.soft_ops {
        let slot = st
            .pc
            .iter()
            .position(|&w| w > 0.5)
            .unwrap_or(0)
            .min(l.saturating_sub(1));
        let ins = &prog[slot];
        let a_val: f32 = ins.a.iter().zip(&st.regs).map(|(w, r)| w * r).sum();
        let b_reg: f32 = ins.b.iter().zip(&st.regs).map(|(w, r)| w * r).sum();
        let b_val = b_reg * (1.0 - ins.imm_mix) + ins.imm * ins.imm_mix;
        let w_load = ins.op[Op::Load as usize];
        let w_store = ins.op[Op::Store as usize];
        let w_accum = ins.op[Op::Accum as usize];
        let mut load_val = 0.0f32;
        if w_load > 1e-4 || w_store > 1e-4 || w_accum > 1e-4 {
            let (i0, i1, w0, w1) = ring_taps(a_val, layout.ram);
            if w_store > 1e-4 || w_accum > 1e-4 {
                let ram = &mut st.ram;
                let r0 = ram[i0];
                let r1 = ram[i1];
                ram[i0] = (r0 + w0 * (w_store * (b_val - r0) + w_accum * b_val))
                    .clamp(-CLAMP, CLAMP);
                ram[i1] = (r1 + w1 * (w_store * (b_val - r1) + w_accum * b_val))
                    .clamp(-CLAMP, CLAMP);
            }
            load_val = w0 * st.ram[i0] + w1 * st.ram[i1];
        }
        let results = [
            a_val * (1.0 - ins.imm_mix) + b_reg * ins.imm_mix,
            a_val + b_val,
            a_val - b_val,
            a_val * b_val,
            a_val / (b_val + if b_val >= 0.0 { 0.1 } else { -0.1 }),
            -a_val,
            a_val.abs(),
            a_val.min(b_val),
            a_val.max(b_val),
            sigmoid((a_val - b_val) * 4.0),
            load_val,
            load_val,
            load_val,
            a_val,
            a_val,
            0.0,
            0.0,
            0.0,
        ];
        let value: f32 = ins
            .op
            .iter()
            .zip(&results)
            .map(|(w, r)| w * r)
            .sum::<f32>()
            .clamp(-CLAMP, CLAMP);
        for r in 0..layout.regs {
            if r == REG_PRED || r >= 4 {
                let w = ins.dst[r].min(1.0);
                let next = (st.regs[r] + w * (value - st.regs[r])).clamp(-CLAMP, CLAMP);
                st.regs[r] = if r >= 4 {
                    wrap_reg(next, layout.ram)
                } else {
                    next
                };
            }
        }
        let g = sigmoid(ins.jump_bias + ins.jump_coef * a_val).clamp(0.0, 1.0);
        let fall = (slot + 1) % l;
        let mut best = 0usize;
        let mut best_v = -1.0f32;
        for (i, &jw) in ins.jump_target.iter().enumerate() {
            let v = (if i == fall { 1.0 - g } else { 0.0 }) + g * jw;
            if v >= best_v {
                best_v = v;
                best = i;
            }
        }
        st.pc[slot] = 0.0;
        st.pc[best] = 1.0;
        return;
    }

    let regs = st.regs.clone();
    let ram = st.ram.clone();
    let pc = st.pc.clone();
    let mut new_regs = regs.clone();
    let mut new_ram = ram.clone();
    let mut fall = vec![0.0f32; l];
    let mut target = vec![0.0f32; l];
    let mut gate = 0.0f32;
    for (slot, ins) in prog.iter().enumerate() {
        let w_pc = pc[slot];
        if w_pc < 1e-9 {
            continue;
        }
        fall[(slot + 1) % l] += w_pc;
        let a_val: f32 = ins.a.iter().zip(&regs).map(|(w, r)| w * r).sum();
        let b_reg: f32 = ins.b.iter().zip(&regs).map(|(w, r)| w * r).sum();
        let b_val = b_reg * (1.0 - ins.imm_mix) + ins.imm * ins.imm_mix;
        gate += w_pc * sigmoid(ins.jump_bias + ins.jump_coef * a_val);
        for (t, jw) in ins.jump_target.iter().enumerate() {
            target[t] += w_pc * jw;
        }
        // Memory ops only pay the addressing cost when actually mixed in.
        let w_load = ins.op[Op::Load as usize];
        let w_store = ins.op[Op::Store as usize];
        let w_accum = ins.op[Op::Accum as usize];
        let mut load_val = 0.0f32;
        if w_load > 1e-4 || w_store > 1e-4 || w_accum > 1e-4 {
            addr_weights(a_val, layout.ram, addr_buf);
            if w_store > 1e-4 || w_accum > 1e-4 {
                let s_store = w_pc * w_store;
                let s_accum = w_pc * w_accum;
                for (i, cell) in new_ram.iter_mut().enumerate() {
                    *cell = (*cell
                        + addr_buf[i] * (s_store * (b_val - ram[i]) + s_accum * b_val))
                        .clamp(-CLAMP, CLAMP);
                }
            }
            load_val = addr_buf.iter().zip(&new_ram).map(|(w, c)| w * c).sum();
        }
        let results = [
            a_val * (1.0 - ins.imm_mix) + b_reg * ins.imm_mix,
            a_val + b_val,
            a_val - b_val,
            a_val * b_val,
            a_val / (b_val + if b_val >= 0.0 { 1e-3 } else { -1e-3 }),
            -a_val,
            a_val.abs(),
            a_val.min(b_val),
            a_val.max(b_val),
            sigmoid((a_val - b_val) * 4.0),
            load_val,
            load_val,
            load_val,
            a_val,
            a_val,
            0.0,
            0.0,
            0.0,
        ];
        let value: f32 = ins
            .op
            .iter()
            .zip(&results)
            .map(|(w, r)| w * r)
            .sum::<f32>()
            .clamp(-CLAMP, CLAMP);
        for r in 0..layout.regs {
            let w = (w_pc * ins.dst[r]).min(1.0);
            new_regs[r] += w * (value - regs[r]);
        }
    }
    let g = gate.clamp(0.0, 1.0);
    let mut new_pc = vec![0.0f32; l];
    let mut norm = 0.0f32;
    for i in 0..l {
        new_pc[i] = (1.0 - g) * fall[i] + g * target[i];
        norm += new_pc[i];
    }
    if norm > 0.0 {
        for x in &mut new_pc {
            *x /= norm;
        }
    } else {
        new_pc[0] = 1.0;
    }
    st.regs = new_regs;
    st.ram = new_ram;
    st.pc = new_pc;
}

/// Execute `steps` microsteps directly on a state. Used by constructive
/// witnesses to pin machine semantics; lives use `segment_losses`.
pub fn run_microsteps(layout: &Layout, genome: &Genome, st: &mut State, steps: usize) {
    let prog = decode(layout, genome);
    let mut addr_buf = vec![0.0f32; layout.ram];
    for _ in 0..steps {
        microstep(layout, &prog, st, &mut addr_buf);
    }
}

/// Run one life over raw bytes (MSB-first next-bit prediction) and return
/// the loss in bits for each consecutive `segment_bytes` segment. State
/// persists across segments; only the harness's port registers are set.
pub fn segment_losses(
    layout: &Layout,
    genome: &Genome,
    bytes: &[u8],
    segment_bytes: usize,
) -> Vec<f64> {
    segment_losses_trials(layout, genome, bytes, segment_bytes, bytes.len())
}

/// Compact, L1-resident decoded instruction for the discrete `hard_pc && !soft_ops`
/// fast path: zero inner heap allocations and O(1) next-PC evaluation.
#[derive(Clone, Copy)]
pub(crate) struct HardInstr {
    op: u8,
    a: u8,
    b: u8,
    dst: u8,
    fall: u16,
    j0: u16,
    j1: u16,
    imm: f32,
    imm_mix: f32,
    imm_s: [f32; 8],
    jump_bias: f32,
    jump_coef: f32,
    jw0: f32,
    jw1: f32,
}

fn decode_hard(layout: &Layout, genome: &Genome) -> Vec<HardInstr> {
    let l = genome.prog.len();
    genome
        .prog
        .iter()
        .enumerate()
        .map(|(slot, i)| {
            assert_eq!(
                i.op.len(),
                N_OPS,
                "genome op length {} != N_OPS ({N_OPS}); legacy 12-op checkpoints are incompatible",
                i.op.len()
            );
            assert_eq!(i.a.len(), layout.regs, "genome a length mismatch");
            assert_eq!(i.b.len(), layout.regs, "genome b length mismatch");
            assert_eq!(i.dst.len(), layout.regs + 1, "genome dst length mismatch");
            let op = if layout.no_accum {
                i.op.iter()
                    .enumerate()
                    .filter(|&(idx, _)| idx != Op::Accum as usize)
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            } else {
                argmax_idx(&i.op)
            };
            let (j0, j1, jw0, jw1) = ring_taps(slot as f32 + i.jump_offset, l);
            let imm_mix = sigmoid(i.imm_mix);
            let mut imm_s = [i.imm * imm_mix; 8];
            if !i.imm_vec.is_empty() {
                for (k, &v) in i.imm_vec.iter().take(8).enumerate() {
                    imm_s[k] = v * imm_mix;
                }
            }
            HardInstr {
                op: op as u8,
                a: argmax_idx(&i.a) as u8,
                b: argmax_idx(&i.b) as u8,
                dst: writable_dst_argmax(&i.dst) as u8,
                fall: ((slot + 1) % l) as u16,
                j0: j0 as u16,
                j1: j1 as u16,
                imm: i.imm,
                imm_mix,
                imm_s,
                jump_bias: i.jump_bias,
                jump_coef: i.jump_coef,
                jw0,
                jw1,
            }
        })
        .collect()
}

#[inline(always)]
fn next_pc_hard(ins: &HardInstr, a_val: f32) -> usize {
    let z = ins.jump_bias + ins.jump_coef * a_val;
    // Since jw0 + jw1 == 1, whenever g < 0.5 (z < 0), v(fall) >= 1 - g > 0.5 > g >= v(t)
    // for all t != fall, so fallthrough wins strictly without calling exp().
    if z < -1e-6 {
        return ins.fall as usize;
    }
    let g = sigmoid(z).clamp(0.0, 1.0);
    let fall = ins.fall as usize;
    let j0 = ins.j0 as usize;
    let j1 = ins.j1 as usize;
    let mut c0 = fall;
    let mut c1 = j0;
    let mut c2 = j1;
    if c0 > c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    if c1 > c2 {
        std::mem::swap(&mut c1, &mut c2);
    }
    if c0 > c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let mut best = c0;
    let mut best_v = -1.0f32;
    for t in [c0, c1, c2] {
        let jw = (if t == j0 { ins.jw0 } else { 0.0 }) + (if t == j1 { ins.jw1 } else { 0.0 });
        let v = (if t == fall { 1.0 - g } else { 0.0 }) + g * jw;
        if v >= best_v {
            best_v = v;
            best = t;
        }
    }
    best
}

fn segment_losses_trials_hard_fast(
    layout: &Layout,
    genome: &Genome,
    bytes: &[u8],
    segment_bytes: usize,
    life_bytes: usize,
) -> Vec<f64> {
    let prog = decode_hard(layout, genome);
    let n_regs = layout.regs;
    let n_ram = layout.ram;
    let mut regs = genome.init_regs.clone();
    let mut ram = genome.init_ram.clone();
    let mut pc = 0usize;
    let mut losses = Vec::with_capacity(bytes.len().div_ceil(segment_bytes));
    let mut byte_pos = 0usize;
    let microsteps = layout.microsteps;
    let fetch_restart = layout.fetch_restart;
    for chunk in bytes.chunks(segment_bytes) {
        let mut loss = 0.0f64;
        for &byte in chunk {
            if byte_pos > 0 && life_bytes > 0 && byte_pos % life_bytes == 0 {
                regs.copy_from_slice(&genome.init_regs);
                ram.copy_from_slice(&genome.init_ram);
                pc = 0;
            }
            byte_pos += 1;
            for j in 0..8 {
                let bit = ((byte >> (7 - j)) & 1) as f32;
                let p = (sigmoid(regs[REG_PRED]) as f64).clamp(1e-6, 1.0 - 1e-6);
                loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                regs[REG_IN] = bit;
                regs[REG_ERR] = bit - p as f32;
                regs[REG_ONE] = 1.0;
                if fetch_restart {
                    pc = 0;
                }
                for _ in 0..microsteps {
                    let ins = &prog[pc];
                    let a_val = regs[ins.a as usize];
                    let b_reg = regs[ins.b as usize];
                    let b_val = b_reg * (1.0 - ins.imm_mix) + ins.imm * ins.imm_mix;
                    let value = match ins.op {
                        0 => a_val * (1.0 - ins.imm_mix) + b_reg * ins.imm_mix,
                        1 => a_val + b_val,
                        2 => a_val - b_val,
                        3 => a_val * b_val,
                        4 => a_val / (b_val + if b_val >= 0.0 { 0.1 } else { -0.1 }),
                        5 => -a_val,
                        6 => a_val.abs(),
                        7 => a_val.min(b_val),
                        8 => a_val.max(b_val),
                        9 => sigmoid((a_val - b_val) * 4.0),
                        10 => {
                            let (i0, i1, w0, w1) = ring_taps(a_val, n_ram);
                            w0 * ram[i0] + w1 * ram[i1]
                        }
                        11 => {
                            let (i0, i1, w0, w1) = ring_taps(a_val, n_ram);
                            ram[i0] = (ram[i0] + w0 * (b_val - ram[i0])).clamp(-CLAMP, CLAMP);
                            ram[i1] = (ram[i1] + w1 * (b_val - ram[i1])).clamp(-CLAMP, CLAMP);
                            w0 * ram[i0] + w1 * ram[i1]
                        }
                        12 => {
                            let (i0, i1, w0, w1) = ring_taps(a_val, n_ram);
                            ram[i0] = (ram[i0] + w0 * b_val).clamp(-CLAMP, CLAMP);
                            ram[i1] = (ram[i1] + w1 * b_val).clamp(-CLAMP, CLAMP);
                            w0 * ram[i0] + w1 * ram[i1]
                        }
                        13 | 14 => a_val,
                        15 => 0.0,
                        _ => 0.0,
                    }
                    .clamp(-CLAMP, CLAMP);
                    let dst = ins.dst as usize;
                    if dst < n_regs {
                        regs[dst] = if dst >= 4 {
                            wrap_reg(value, n_ram)
                        } else {
                            value
                        };
                    }
                    pc = next_pc_hard(ins, a_val);
                }
            }
        }
        losses.push(loss);
    }
    losses
}

#[inline(always)]
fn read_buf_bit(buf: &[u8], total_bits: usize, inv_total_bits: f32, addr: f32) -> f32 {
    if total_bits == 0 {
        return 0.5;
    }
    let ac = if addr.is_finite() { addr.clamp(-1.0e7, 1.0e7) } else { 0.0 };
    let idx = if total_bits.is_power_of_two() {
        (ac.floor() as i64 as usize) & (total_bits - 1)
    } else {
        let m = total_bits as f32;
        let mut wrapped = ac - m * (ac * inv_total_bits).floor();
        if wrapped >= m || wrapped < 0.0 {
            wrapped = 0.0;
        }
        (wrapped as usize).min(total_bits - 1)
    };
    ((buf[idx >> 3] >> (7 - (idx & 7))) & 1) as f32
}

/// Returns `Some((emit_k, ram_addr))` when `Op::Yield` fired (`emit_k` in
/// `1..=ram.len().max(W)`): when `emit_k <= W`, the next step emits from
/// `regs[REG_PRED][0..emit_k]`; when `emit_k > W`, it emits `emit_k` bits
/// directly from `ram[ram_addr..ram_addr + emit_k]` (wrapping mod `ram.len()`).
#[inline(always)]
fn simd_microstep<const W: usize>(
    prog: &[HardInstr],
    regs: &mut [[f32; W]],
    ram: &mut [f32],
    inv_ram: f32,
    buf: &[u8],
    buf_bits: usize,
    inv_buf_bits: f32,
    pc: &mut usize,
) -> Option<(usize, usize)> {
    let n_regs = regs.len();
    let n_ram = ram.len();
    let ins = &prog[*pc];
    if ins.op == Op::Yield as u8 {
        let a0 = regs[ins.a as usize][0];
        *pc = next_pc_hard(ins, a0);
        let k = if a0.is_finite() {
            (a0.abs().round() as usize).clamp(1, n_ram.max(W))
        } else {
            1
        };
        let ram_addr = if k > W {
            let b0 = regs[ins.b as usize][0] * (1.0 - ins.imm_mix) + ins.imm * ins.imm_mix;
            let (i0, _, _, _) = ring_taps_fast(b0, n_ram, inv_ram);
            i0
        } else {
            0
        };
        return Some((k, ram_addr));
    }
    let a = regs[ins.a as usize];
    let b_reg = regs[ins.b as usize];
    let one_m = 1.0 - ins.imm_mix;
    let mut b_val = [0.0f32; W];
    for k in 0..W {
        b_val[k] = b_reg[k] * one_m + ins.imm_s[k];
    }
    let mut value = [0.0f32; W];
    match ins.op {
        0 => {
            for k in 0..W {
                value[k] = a[k] * one_m + b_reg[k] * ins.imm_mix;
            }
        }
        1 => {
            for k in 0..W {
                value[k] = a[k] + b_val[k];
            }
        }
        2 => {
            for k in 0..W {
                value[k] = a[k] - b_val[k];
            }
        }
        3 => {
            for k in 0..W {
                value[k] = a[k] * b_val[k];
            }
        }
        4 => {
            for k in 0..W {
                let d = b_val[k];
                value[k] = a[k] / (d + if d >= 0.0 { 0.1 } else { -0.1 });
            }
        }
        5 => {
            for k in 0..W {
                value[k] = -a[k];
            }
        }
        6 => {
            for k in 0..W {
                value[k] = a[k].abs();
            }
        }
        7 => {
            for k in 0..W {
                value[k] = a[k].min(b_val[k]);
            }
        }
        8 => {
            for k in 0..W {
                value[k] = a[k].max(b_val[k]);
            }
        }
        9 => {
            for k in 0..W {
                value[k] = sigmoid((a[k] - b_val[k]) * 4.0);
            }
        }
        10 => {
            // Vectorized gather: each lane reads ram[a[k]] independently.
            for k in 0..W {
                let (i0, i1, w0, w1) = ring_taps_fast(a[k], n_ram, inv_ram);
                value[k] = w0 * ram[i0] + w1 * ram[i1];
            }
        }
        11 => {
            // Vectorized scatter overwrite: each lane writes b_val[k] to ram[a[k]].
            for k in 0..W {
                let (i0, i1, w0, w1) = ring_taps_fast(a[k], n_ram, inv_ram);
                ram[i0] = (ram[i0] + w0 * (b_val[k] - ram[i0])).clamp(-CLAMP, CLAMP);
                ram[i1] = (ram[i1] + w1 * (b_val[k] - ram[i1])).clamp(-CLAMP, CLAMP);
                value[k] = w0 * ram[i0] + w1 * ram[i1];
            }
        }
        12 => {
            // Vectorized scatter accumulate: each lane adds b_val[k] to ram[a[k]].
            for k in 0..W {
                let (i0, i1, w0, w1) = ring_taps_fast(a[k], n_ram, inv_ram);
                ram[i0] = (ram[i0] + w0 * b_val[k]).clamp(-CLAMP, CLAMP);
                ram[i1] = (ram[i1] + w1 * b_val[k]).clamp(-CLAMP, CLAMP);
                value[k] = w0 * ram[i0] + w1 * ram[i1];
            }
        }
        13 => {
            // Horizontal sum broadcast to all lanes.
            let mut s = 0.0f32;
            for k in 0..W {
                s += a[k];
            }
            value = [s; W];
        }
        14 => {
            // Dynamic continuous lane gather: out[k] = lerp(a, b_val[k] mod W).
            let inv_w = 1.0 / W as f32;
            for k in 0..W {
                let (i0, i1, w0, w1) = ring_taps_fast(b_val[k], W, inv_w);
                value[k] = w0 * a[i0] + w1 * a[i1];
            }
        }
        15 => {
            // Lane index vector [0, 1, ..., W-1].
            for k in 0..W {
                value[k] = k as f32;
            }
        }
        17 => {
            // Random-access bit read from the life's study buffer with 2D
            // `(page, offset)` addressing (`a + b_val * n_ram`) so scratch
            // registers wrapped to `[-n_ram, n_ram)` can address multi-KiB buffers.
            let page_stride = n_ram as f32;
            for k in 0..W {
                value[k] = read_buf_bit(buf, buf_bits, inv_buf_bits, a[k] + b_val[k] * page_stride);
            }
        }
        18 => {
            // Contiguous W-float vector load from RAM starting at scalar a[0].
            let (i0, _, w0, w1) = ring_taps_fast(a[0], n_ram, inv_ram);
            if n_ram.is_power_of_two() {
                let mask = n_ram - 1;
                for k in 0..W {
                    let c0 = (i0 + k) & mask;
                    let c1 = (c0 + 1) & mask;
                    value[k] = w0 * ram[c0] + w1 * ram[c1];
                }
            } else {
                for k in 0..W {
                    let c0 = (i0 + k) % n_ram;
                    let c1 = (c0 + 1) % n_ram;
                    value[k] = w0 * ram[c0] + w1 * ram[c1];
                }
            }
        }
        19 => {
            // Contiguous W-float vector store to RAM starting at scalar a[0].
            let (i0, _, w0, w1) = ring_taps_fast(a[0], n_ram, inv_ram);
            if n_ram.is_power_of_two() {
                let mask = n_ram - 1;
                for k in 0..W {
                    let c0 = (i0 + k) & mask;
                    let c1 = (c0 + 1) & mask;
                    ram[c0] = (ram[c0] + w0 * (b_val[k] - ram[c0])).clamp(-CLAMP, CLAMP);
                    ram[c1] = (ram[c1] + w1 * (b_val[k] - ram[c1])).clamp(-CLAMP, CLAMP);
                    value[k] = w0 * ram[c0] + w1 * ram[c1];
                }
            } else {
                for k in 0..W {
                    let c0 = (i0 + k) % n_ram;
                    let c1 = (c0 + 1) % n_ram;
                    ram[c0] = (ram[c0] + w0 * (b_val[k] - ram[c0])).clamp(-CLAMP, CLAMP);
                    ram[c1] = (ram[c1] + w1 * (b_val[k] - ram[c1])).clamp(-CLAMP, CLAMP);
                    value[k] = w0 * ram[c0] + w1 * ram[c1];
                }
            }
        }
        20 => {
            // Contiguous W-float vector accumulate to RAM starting at scalar a[0].
            let (i0, _, w0, w1) = ring_taps_fast(a[0], n_ram, inv_ram);
            if n_ram.is_power_of_two() {
                let mask = n_ram - 1;
                for k in 0..W {
                    let c0 = (i0 + k) & mask;
                    let c1 = (c0 + 1) & mask;
                    ram[c0] = (ram[c0] + w0 * b_val[k]).clamp(-CLAMP, CLAMP);
                    ram[c1] = (ram[c1] + w1 * b_val[k]).clamp(-CLAMP, CLAMP);
                    value[k] = w0 * ram[c0] + w1 * ram[c1];
                }
            } else {
                for k in 0..W {
                    let c0 = (i0 + k) % n_ram;
                    let c1 = (c0 + 1) % n_ram;
                    ram[c0] = (ram[c0] + w0 * b_val[k]).clamp(-CLAMP, CLAMP);
                    ram[c1] = (ram[c1] + w1 * b_val[k]).clamp(-CLAMP, CLAMP);
                    value[k] = w0 * ram[c0] + w1 * ram[c1];
                }
            }
        }
        21 => {
            // Inner product of vector registers `a` and `b_val`, broadcast to all lanes.
            let mut s = 0.0f32;
            for k in 0..W {
                s += a[k] * b_val[k];
            }
            value = [s; W];
        }
        _ => {}
    }
    let dst = ins.dst as usize;
    if dst < n_regs {
        if dst >= 4 {
            let m = n_ram as f32;
            let two_m = 2.0 * m;
            let inv_two_m = 0.5 * inv_ram;
            for k in 0..W {
                let v = if value[k].is_finite() {
                    value[k].clamp(-CLAMP, CLAMP)
                } else {
                    0.0
                };
                regs[dst][k] = wrap_reg_finite(v, m, two_m, inv_two_m);
            }
        } else {
            for k in 0..W {
                regs[dst][k] = if value[k].is_finite() {
                    value[k].clamp(-CLAMP, CLAMP)
                } else {
                    0.0
                };
            }
        }
    }
    *pc = next_pc_hard(ins, a[0]);
    None
}

#[inline(always)]
fn push_in_bit<const W: usize>(reg_in: &mut [f32; W], bit: f32) {
    for k in (1..W).rev() {
        reg_in[k] = reg_in[k - 1];
    }
    reg_in[0] = bit;
}

fn segment_losses_trials_simd<const W: usize>(
    layout: &Layout,
    genome: &Genome,
    bytes: &[u8],
    segment_bytes: usize,
    life_bytes: usize,
) -> Vec<f64> {
    let prog = decode_hard(layout, genome);
    let init_regs: Vec<[f32; W]> = genome.init_regs.iter().map(|&v| [v; W]).collect();
    let mut regs = init_regs.clone();
    let mut ram = genome.init_ram.clone();
    let inv_ram = 1.0 / ram.len() as f32;
    let mut pc = 0usize;
    let mut losses = Vec::with_capacity(bytes.len().div_ceil(segment_bytes));
    let mut byte_pos = 0usize;
    let microsteps = layout.microsteps;
    let fetch_restart = layout.fetch_restart;
    let dynamic_steps = layout.dynamic_steps;
    let dynamic_emit = layout.dynamic_emit;
    let study_steps = layout.study_steps;
    let energy_cost = layout.energy_cost;
    let chunk_splits_life = life_bytes > 0 && life_bytes % segment_bytes != 0;
    let mut study_buf: &[u8] = &[];
    let mut buf_bits = 0usize;
    let mut inv_buf_bits = 0.0f32;
    let mut emit_width = 1usize;
    let mut emit_addr = 0usize;
    let mut pending_study_ops = 0usize;
    let mut last_pred = f32::NAN;
    let mut last_p = 0.5f64;
    let mut last_log2_p = -1.0f64;
    let mut last_log2_1mp = -1.0f64;

    for chunk in bytes.chunks(segment_bytes) {
        let is_life_start = byte_pos == 0 || (life_bytes > 0 && byte_pos % life_bytes == 0);
        if is_life_start {
            regs.copy_from_slice(&init_regs);
            ram.copy_from_slice(&genome.init_ram);
            pc = 0;
            emit_width = 1;
            emit_addr = 0;
            pending_study_ops = 0;
            if study_steps > 0 {
                // Segment 0 of each life is the unscored free-form study buffer;
                // subsequent segments are causally scored with zero future leakage.
                study_buf = chunk;
                buf_bits = study_buf.len() * 8;
                inv_buf_bits = if buf_bits > 0 { 1.0 / buf_bits as f32 } else { 0.0 };
                regs[REG_IN] = [0.0; W];
                regs[REG_ERR] = [0.0; W];
                regs[REG_ONE] = [1.0; W];
                for _ in 0..study_steps {
                    pending_study_ops += 1;
                    if let Some((k, addr)) = simd_microstep::<W>(
                        &prog,
                        &mut regs,
                        &mut ram,
                        inv_ram,
                        study_buf,
                        buf_bits,
                        inv_buf_bits,
                        &mut pc,
                    ) {
                        if dynamic_emit {
                            emit_width = k;
                            emit_addr = addr;
                        }
                        break;
                    }
                }
                byte_pos += chunk.len();
                losses.push(0.0);
                continue;
            } else {
                study_buf = &[];
                buf_bits = 0;
                inv_buf_bits = 0.0;
            }
        }
        let mut loss = 0.0f64;
        let mut seg_ops = pending_study_ops;
        pending_study_ops = 0;
        if dynamic_emit && !chunk_splits_life {
            let chunk_bits = chunk.len() * 8;
            let n_ram = ram.len();
            let ram_pow2 = n_ram.is_power_of_two();
            let ram_mask = n_ram.wrapping_sub(1);
            let mut bit_idx = 0usize;
            while bit_idx < chunk_bits {
                let k = emit_width.min(chunk_bits - bit_idx);
                if k == 1 {
                    let bit = ((chunk[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1) as f32;
                    let pred = regs[REG_PRED][0];
                    if pred != last_pred {
                        last_pred = pred;
                        last_p = (sigmoid(pred) as f64).clamp(1e-6, 1.0 - 1e-6);
                        last_log2_p = last_p.log2();
                        last_log2_1mp = (1.0 - last_p).log2();
                    }
                    loss -= if bit == 1.0 { last_log2_p } else { last_log2_1mp };
                    push_in_bit(&mut regs[REG_IN], bit);
                    regs[REG_ERR] = [bit - last_p as f32; W];
                } else if k <= W {
                    let mut err_vec = [0.0f32; W];
                    for m in 0..k {
                        let bi = bit_idx + m;
                        let bit = ((chunk[bi >> 3] >> (7 - (bi & 7))) & 1) as f32;
                        let p = (sigmoid(regs[REG_PRED][m]) as f64).clamp(1e-6, 1.0 - 1e-6);
                        loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                        push_in_bit(&mut regs[REG_IN], bit);
                        err_vec[m] = bit - p as f32;
                    }
                    regs[REG_ERR] = err_vec;
                } else {
                    // Unbounded RAM-backed chunk emission: read `k` logits from
                    // `ram[emit_addr..emit_addr + k]` and expose the trailing `W`
                    // observed bits/errors in `REG_IN`/`REG_ERR`.
                    let mut in_vec = [0.0f32; W];
                    let mut err_vec = [0.0f32; W];
                    let tail_start = k - W;
                    for m in 0..k {
                        let bi = bit_idx + m;
                        let bit = ((chunk[bi >> 3] >> (7 - (bi & 7))) & 1) as f32;
                        let r_idx = if ram_pow2 {
                            (emit_addr + m) & ram_mask
                        } else {
                            (emit_addr + m) % n_ram
                        };
                        let p = (sigmoid(ram[r_idx]) as f64).clamp(1e-6, 1.0 - 1e-6);
                        loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                        if m >= tail_start {
                            in_vec[m - tail_start] = bit;
                            err_vec[m - tail_start] = bit - p as f32;
                        }
                    }
                    regs[REG_IN] = in_vec;
                    regs[REG_ERR] = err_vec;
                }
                regs[REG_ONE] = [1.0; W];
                bit_idx += k;
                if fetch_restart {
                    pc = 0;
                }
                for _ in 0..microsteps {
                    seg_ops += 1;
                    let yielded = simd_microstep::<W>(
                        &prog,
                        &mut regs,
                        &mut ram,
                        inv_ram,
                        study_buf,
                        buf_bits,
                        inv_buf_bits,
                        &mut pc,
                    );
                    if let Some((k_next, addr_next)) = yielded {
                        emit_width = k_next;
                        emit_addr = addr_next;
                        if dynamic_steps {
                            break;
                        }
                    }
                }
            }
            byte_pos += chunk.len();
        } else {
            for &byte in chunk {
                if chunk_splits_life && byte_pos > 0 && byte_pos % life_bytes == 0 {
                    regs.copy_from_slice(&init_regs);
                    ram.copy_from_slice(&genome.init_ram);
                    pc = 0;
                    emit_width = 1;
                    study_buf = &[];
                    buf_bits = 0;
                    inv_buf_bits = 0.0;
                }
                byte_pos += 1;
                for j in 0..8 {
                    let bit = ((byte >> (7 - j)) & 1) as f32;
                    let pred = regs[REG_PRED][0];
                    if pred != last_pred {
                        last_pred = pred;
                        last_p = (sigmoid(pred) as f64).clamp(1e-6, 1.0 - 1e-6);
                        last_log2_p = last_p.log2();
                        last_log2_1mp = (1.0 - last_p).log2();
                    }
                    loss -= if bit == 1.0 { last_log2_p } else { last_log2_1mp };
                    push_in_bit(&mut regs[REG_IN], bit);
                    regs[REG_ERR] = [bit - last_p as f32; W];
                    regs[REG_ONE] = [1.0; W];
                    if fetch_restart {
                        pc = 0;
                    }
                    for _ in 0..microsteps {
                        seg_ops += 1;
                        let yielded = simd_microstep::<W>(
                            &prog,
                            &mut regs,
                            &mut ram,
                            inv_ram,
                            study_buf,
                            buf_bits,
                            inv_buf_bits,
                            &mut pc,
                        );
                        if dynamic_steps && yielded.is_some() {
                            break;
                        }
                    }
                }
            }
        }
        if energy_cost > 0.0 {
            loss += energy_cost * seg_ops as f64;
        }
        losses.push(loss);
    }
    losses
}

fn suffix_loss_after_prefix_simd<const W: usize>(
    layout: &Layout,
    genome: &Genome,
    bytes: &[u8],
    prefix_bytes: usize,
    mode: PrefixMode,
) -> f64 {
    let prog = decode_hard(layout, genome);
    let mut regs: Vec<[f32; W]> = genome.init_regs.iter().map(|&v| [v; W]).collect();
    let mut ram = genome.init_ram.clone();
    let inv_ram = 1.0 / ram.len() as f32;
    let mut pc = 0usize;
    let mut loss = 0.0f64;
    let dynamic_steps = layout.dynamic_steps;
    let dynamic_emit = layout.dynamic_emit;
    let mut emit_width = 1usize;
    let mut emit_addr = 0usize;
    let opp_buf: Vec<u8>;
    let study_buf: &[u8] = if layout.study_steps > 0 {
        let buf: &[u8] = match mode {
            PrefixMode::Informative => &bytes[..prefix_bytes.min(bytes.len())],
            PrefixMode::Neutral => &[],
            PrefixMode::Opposite => {
                opp_buf = bytes[..prefix_bytes.min(bytes.len())]
                    .iter()
                    .map(|&b| !b)
                    .collect();
                &opp_buf
            }
        };
        if !matches!(mode, PrefixMode::Neutral) {
            let b_bits = buf.len() * 8;
            let inv_b_bits = if b_bits > 0 { 1.0 / b_bits as f32 } else { 0.0 };
            regs[REG_IN] = [0.0; W];
            regs[REG_ERR] = [0.0; W];
            regs[REG_ONE] = [1.0; W];
            for _ in 0..layout.study_steps {
                if let Some((k, addr)) = simd_microstep::<W>(
                    &prog,
                    &mut regs,
                    &mut ram,
                    inv_ram,
                    buf,
                    b_bits,
                    inv_b_bits,
                    &mut pc,
                ) {
                    if dynamic_emit {
                        emit_width = k;
                        emit_addr = addr;
                    }
                    break;
                }
            }
        }
        buf
    } else {
        &[]
    };
    let buf_bits = study_buf.len() * 8;
    let inv_buf_bits = if buf_bits > 0 { 1.0 / buf_bits as f32 } else { 0.0 };
    let start_byte = if layout.study_steps > 0 { prefix_bytes } else { 0 };
    if dynamic_emit {
        let slice = &bytes[start_byte..];
        let total_bits = slice.len() * 8;
        let prefix_bits = prefix_bytes.saturating_sub(start_byte) * 8;
        let n_ram = ram.len();
        let ram_pow2 = n_ram.is_power_of_two();
        let ram_mask = n_ram.wrapping_sub(1);
        let mut bit_idx = 0usize;
        while bit_idx < total_bits {
            let k = emit_width.min(total_bits - bit_idx);
            let mut err_vec = [0.0f32; W];
            let tail_start = k.saturating_sub(W);
            for m in 0..k {
                let bi = bit_idx + m;
                let bit = ((slice[bi >> 3] >> (7 - (bi & 7))) & 1) as f32;
                let logit = if k <= W {
                    regs[REG_PRED][m]
                } else {
                    let r_idx = if ram_pow2 {
                        (emit_addr + m) & ram_mask
                    } else {
                        (emit_addr + m) % n_ram
                    };
                    ram[r_idx]
                };
                let p = (sigmoid(logit) as f64).clamp(1e-6, 1.0 - 1e-6);
                if bi >= prefix_bits {
                    loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                }
                let (input, err) = if bi < prefix_bits {
                    match mode {
                        PrefixMode::Informative => (bit, bit - p as f32),
                        PrefixMode::Neutral => (0.0, 0.0),
                        PrefixMode::Opposite => (1.0 - bit, (1.0 - bit) - p as f32),
                    }
                } else {
                    (bit, bit - p as f32)
                };
                if m >= tail_start {
                    err_vec[m - tail_start] = err;
                }
                push_in_bit(&mut regs[REG_IN], input);
            }
            if k == 1 {
                regs[REG_ERR] = [err_vec[0]; W];
            } else {
                regs[REG_ERR] = err_vec;
            }
            regs[REG_ONE] = [1.0; W];
            bit_idx += k;
            if layout.fetch_restart {
                pc = 0;
            }
            for _ in 0..layout.microsteps {
                let yielded = simd_microstep::<W>(
                    &prog,
                    &mut regs,
                    &mut ram,
                    inv_ram,
                    study_buf,
                    buf_bits,
                    inv_buf_bits,
                    &mut pc,
                );
                if let Some((k_next, addr_next)) = yielded {
                    emit_width = k_next;
                    emit_addr = addr_next;
                    if dynamic_steps {
                        break;
                    }
                }
            }
        }
        return loss;
    }
    for (byte_i, &byte) in bytes.iter().enumerate().skip(start_byte) {
        for j in 0..8 {
            let bit = ((byte >> (7 - j)) & 1) as f32;
            let p = (sigmoid(regs[REG_PRED][0]) as f64).clamp(1e-6, 1.0 - 1e-6);
            if byte_i >= prefix_bytes {
                loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
            }
            let (input, err) = if byte_i < prefix_bytes {
                match mode {
                    PrefixMode::Informative => (bit, bit - p as f32),
                    PrefixMode::Neutral => (0.0, 0.0),
                    PrefixMode::Opposite => (1.0 - bit, (1.0 - bit) - p as f32),
                }
            } else {
                (bit, bit - p as f32)
            };
            push_in_bit(&mut regs[REG_IN], input);
            regs[REG_ERR] = [err; W];
            regs[REG_ONE] = [1.0; W];
            if layout.fetch_restart {
                pc = 0;
            }
            for _ in 0..layout.microsteps {
                let yielded = simd_microstep::<W>(
                    &prog,
                    &mut regs,
                    &mut ram,
                    inv_ram,
                    study_buf,
                    buf_bits,
                    inv_buf_bits,
                    &mut pc,
                );
                if dynamic_steps && yielded.is_some() {
                    break;
                }
            }
        }
    }
    loss
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub fn segment_losses_trials_jit8(
    layout: &Layout,
    genome: &Genome,
    bytes: &[u8],
    segment_bytes: usize,
    life_bytes: usize,
) -> Vec<f64> {
    if !jit::avx2_jit_available() || layout.lanes != 8 || !layout.hard_pc || layout.soft_ops {
        return segment_losses_trials_simd::<8>(layout, genome, bytes, segment_bytes, life_bytes);
    }
    let prog = decode_hard(layout, genome);
    let init_regs: Vec<[f32; 8]> = genome.init_regs.iter().map(|&v| [v; 8]).collect();
    let mut regs = init_regs.clone();
    let mut ram = genome.init_ram.clone();
    let inv_ram = 1.0 / ram.len() as f32;
    let microsteps = layout.microsteps;
    let fetch_restart = layout.fetch_restart;
    let dynamic_steps = layout.dynamic_steps;
    let dynamic_emit = layout.dynamic_emit;
    let study_steps = layout.study_steps;
    let energy_cost = layout.energy_cost;
    let chunk_splits_life = life_bytes > 0 && life_bytes % segment_bytes != 0;
    let jit_query = jit::JitProg::compile(&prog, regs.len(), ram.len(), dynamic_steps);
    let jit_study = if study_steps > 0 && !dynamic_steps {
        Some(jit::JitProg::compile(&prog, regs.len(), ram.len(), true))
    } else {
        None
    };

    let mut ctx = jit::JitCtx {
        regs: regs.as_mut_ptr(),
        ram: ram.as_mut_ptr(),
        ram_len: ram.len(),
        inv_ram,
        _pad0: 0,
        buf: std::ptr::null(),
        buf_bits: 0,
        inv_buf_bits: 0.0,
        _pad1: 0,
        pc: 0,
        ops_done: 0,
        yield_k: 1,
        yield_addr: 0,
        yielded: 0,
        prog: prog.as_ptr(),
        n_regs: regs.len(),
    };

    let mut losses = Vec::with_capacity(bytes.len().div_ceil(segment_bytes));
    let mut byte_pos = 0usize;
    let mut emit_width = 1usize;
    let mut emit_addr = 0usize;
    let mut pending_study_ops = 0usize;
    let mut last_pred = f32::NAN;
    let mut last_p = 0.5f64;
    let mut last_log2_p = -1.0f64;
    let mut last_log2_1mp = -1.0f64;

    for chunk in bytes.chunks(segment_bytes) {
        let is_life_start = byte_pos == 0 || (life_bytes > 0 && byte_pos % life_bytes == 0);
        if is_life_start {
            regs.copy_from_slice(&init_regs);
            ram.copy_from_slice(&genome.init_ram);
            ctx.pc = 0;
            emit_width = 1;
            emit_addr = 0;
            pending_study_ops = 0;
            if study_steps > 0 {
                let js = jit_study.as_ref().unwrap_or(&jit_query);
                let buf_bits = chunk.len() * 8;
                ctx.buf = chunk.as_ptr();
                ctx.buf_bits = buf_bits;
                ctx.inv_buf_bits = if buf_bits > 0 { 1.0 / buf_bits as f32 } else { 0.0 };
                regs[REG_IN] = [0.0; 8];
                regs[REG_ERR] = [0.0; 8];
                regs[REG_ONE] = [1.0; 8];
                js.run(&mut ctx, study_steps);
                pending_study_ops = ctx.ops_done;
                if ctx.yielded != 0 && dynamic_emit {
                    emit_width = ctx.yield_k;
                    emit_addr = ctx.yield_addr;
                }
                byte_pos += chunk.len();
                losses.push(0.0);
                continue;
            } else {
                ctx.buf = std::ptr::null();
                ctx.buf_bits = 0;
                ctx.inv_buf_bits = 0.0;
            }
        }
        let mut loss = 0.0f64;
        let mut seg_ops = pending_study_ops;
        pending_study_ops = 0;
        if dynamic_emit && !chunk_splits_life {
            let chunk_bits = chunk.len() * 8;
            let n_ram = ram.len();
            let ram_pow2 = n_ram.is_power_of_two();
            let ram_mask = n_ram.wrapping_sub(1);
            let mut bit_idx = 0usize;
            while bit_idx < chunk_bits {
                let k = emit_width.min(chunk_bits - bit_idx);
                if k == 1 {
                    let bit = ((chunk[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1) as f32;
                    let pred = regs[REG_PRED][0];
                    if pred != last_pred {
                        last_pred = pred;
                        last_p = (sigmoid(pred) as f64).clamp(1e-6, 1.0 - 1e-6);
                        last_log2_p = last_p.log2();
                        last_log2_1mp = (1.0 - last_p).log2();
                    }
                    loss -= if bit == 1.0 { last_log2_p } else { last_log2_1mp };
                    push_in_bit(&mut regs[REG_IN], bit);
                    regs[REG_ERR] = [bit - last_p as f32; 8];
                } else if k <= 8 {
                    let mut err_vec = [0.0f32; 8];
                    for m in 0..k {
                        let bi = bit_idx + m;
                        let bit = ((chunk[bi >> 3] >> (7 - (bi & 7))) & 1) as f32;
                        let p = (sigmoid(regs[REG_PRED][m]) as f64).clamp(1e-6, 1.0 - 1e-6);
                        loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                        push_in_bit(&mut regs[REG_IN], bit);
                        err_vec[m] = bit - p as f32;
                    }
                    regs[REG_ERR] = err_vec;
                } else {
                    let mut in_vec = [0.0f32; 8];
                    let mut err_vec = [0.0f32; 8];
                    let tail_start = k - 8;
                    for m in 0..k {
                        let bi = bit_idx + m;
                        let bit = ((chunk[bi >> 3] >> (7 - (bi & 7))) & 1) as f32;
                        let r_idx = if ram_pow2 {
                            (emit_addr + m) & ram_mask
                        } else {
                            (emit_addr + m) % n_ram
                        };
                        let p = (sigmoid(ram[r_idx]) as f64).clamp(1e-6, 1.0 - 1e-6);
                        loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                        if m >= tail_start {
                            in_vec[m - tail_start] = bit;
                            err_vec[m - tail_start] = bit - p as f32;
                        }
                    }
                    regs[REG_IN] = in_vec;
                    regs[REG_ERR] = err_vec;
                }
                regs[REG_ONE] = [1.0; 8];
                bit_idx += k;
                if fetch_restart {
                    ctx.pc = 0;
                }
                jit_query.run(&mut ctx, microsteps);
                seg_ops += ctx.ops_done;
                if ctx.yielded != 0 {
                    emit_width = ctx.yield_k;
                    emit_addr = ctx.yield_addr;
                }
            }
            byte_pos += chunk.len();
        } else {
            for &byte in chunk {
                if chunk_splits_life && byte_pos > 0 && byte_pos % life_bytes == 0 {
                    regs.copy_from_slice(&init_regs);
                    ram.copy_from_slice(&genome.init_ram);
                    ctx.pc = 0;
                    emit_width = 1;
                    ctx.buf = std::ptr::null();
                    ctx.buf_bits = 0;
                    ctx.inv_buf_bits = 0.0;
                }
                byte_pos += 1;
                for j in 0..8 {
                    let bit = ((byte >> (7 - j)) & 1) as f32;
                    let pred = regs[REG_PRED][0];
                    if pred != last_pred {
                        last_pred = pred;
                        last_p = (sigmoid(pred) as f64).clamp(1e-6, 1.0 - 1e-6);
                        last_log2_p = last_p.log2();
                        last_log2_1mp = (1.0 - last_p).log2();
                    }
                    loss -= if bit == 1.0 { last_log2_p } else { last_log2_1mp };
                    push_in_bit(&mut regs[REG_IN], bit);
                    regs[REG_ERR] = [bit - last_p as f32; 8];
                    regs[REG_ONE] = [1.0; 8];
                    if fetch_restart {
                        ctx.pc = 0;
                    }
                    jit_query.run(&mut ctx, microsteps);
                    seg_ops += ctx.ops_done;
                }
            }
        }
        if energy_cost > 0.0 {
            loss += energy_cost * seg_ops as f64;
        }
        losses.push(loss);
    }
    losses
}

/// Like `segment_losses`, but state resets every `life_bytes` bytes:
/// each life is an independent trial of the same genome.
pub fn segment_losses_trials_interp8(
    layout: &Layout,
    genome: &Genome,
    bytes: &[u8],
    segment_bytes: usize,
    life_bytes: usize,
) -> Vec<f64> {
    segment_losses_trials_simd::<8>(layout, genome, bytes, segment_bytes, life_bytes)
}

pub fn segment_losses_trials(
    layout: &Layout,
    genome: &Genome,
    bytes: &[u8],
    segment_bytes: usize,
    life_bytes: usize,
) -> Vec<f64> {
    if layout.hard_pc && !layout.soft_ops && !genome.prog.is_empty() {
        return match layout.lanes {
            4 => segment_losses_trials_simd::<4>(layout, genome, bytes, segment_bytes, life_bytes),
            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            8 => segment_losses_trials_jit8(layout, genome, bytes, segment_bytes, life_bytes),
            #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
            8 => segment_losses_trials_simd::<8>(layout, genome, bytes, segment_bytes, life_bytes),
            _ if layout.dynamic_steps
                || layout.dynamic_emit
                || layout.study_steps > 0
                || layout.energy_cost > 0.0 =>
            {
                segment_losses_trials_simd::<1>(layout, genome, bytes, segment_bytes, life_bytes)
            }
            _ => segment_losses_trials_hard_fast(layout, genome, bytes, segment_bytes, life_bytes),
        };
    }
    let prog = decode(layout, genome);
    let mut st = genome.initial();
    let mut addr_buf = vec![0.0f32; layout.ram];
    let mut losses = Vec::new();
    let mut byte_pos = 0usize;
    for chunk in bytes.chunks(segment_bytes) {
        let mut loss = 0.0f64;
        for &byte in chunk {
            if byte_pos > 0 && life_bytes > 0 && byte_pos % life_bytes == 0 {
                st = genome.initial();
            }
            byte_pos += 1;
            for j in 0..8 {
                let bit = ((byte >> (7 - j)) & 1) as f32;
                let p = if layout.hard_pc {
                    (sigmoid(st.regs[REG_PRED]) as f64).clamp(1e-6, 1.0 - 1e-6)
                } else {
                    (st.regs[REG_PRED] as f64).clamp(1e-6, 1.0 - 1e-6)
                };
                loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                st.regs[REG_IN] = bit;
                st.regs[REG_ERR] = bit - p as f32;
                st.regs[REG_ONE] = 1.0;
                if layout.fetch_restart {
                    for (i, x) in st.pc.iter_mut().enumerate() { *x = if i == 0 { 1.0 } else { 0.0 }; }
                }
                for _ in 0..layout.microsteps {
                    microstep(layout, &prog, &mut st, &mut addr_buf);
                }
            }
        }
        losses.push(loss);
    }
    losses
}

/// Multi-scale localized instruction mutation when `rate < 1.0` (the
/// evolutionary regime), or full-parameter Gaussian perturbation when
/// `rate >= 1.0`.
pub fn mutated<R: Rng + ?Sized>(parent: &Genome, rng: &mut R, sigma: f32, rate: f32) -> Genome {
    let mut g = parent.clone();
    // Always keep birth working memory blank so any in-life state must be
    // computed or accumulated by instructions rather than hardcoded in
    // init_regs / init_ram (identical across dense and sparse mutation arms).
    g.init_regs.fill(0.0);
    g.init_ram.fill(0.0);
    if rate >= 1.0 || g.prog.is_empty() {
        let perturb = |v: &mut Vec<f32>, rng: &mut R| {
            for x in v.iter_mut() {
                if rate >= 1.0 || rng.gen::<f32>() < rate {
                    *x += gauss(rng) * sigma;
                }
            }
        };
        for ins in &mut g.prog {
            perturb(&mut ins.op, rng);
            perturb(&mut ins.a, rng);
            perturb(&mut ins.b, rng);
            perturb(&mut ins.dst, rng);
            for x in [
                &mut ins.imm,
                &mut ins.imm_mix,
                &mut ins.jump_bias,
                &mut ins.jump_coef,
                &mut ins.jump_offset,
            ] {
                if rate >= 1.0 || rng.gen::<f32>() < rate {
                    *x += gauss(rng) * sigma;
                }
            }
        }
        return g;
    }

    let len = g.prog.len();
    // Stay well below Eigen's error threshold on multi-instruction assemblies:
    // 85% single-event births, 13% two-event births, 2% heavy-tail 3..=6 bursts.
    let roll_n: f32 = rng.gen();
    let n_events = if roll_n < 0.85 {
        1
    } else if roll_n < 0.98 {
        2
    } else {
        rng.gen_range(3..=6)
    };
    let step_sigma = sigma.max(0.05);
    for _ in 0..n_events {
        let slot = rng.gen_range(0..len);
        let roll: f32 = rng.gen();
        if roll < 0.55 {
            // Multi-scale continuous scalar step on one instruction.
            let scale = match rng.gen_range(0..3) {
                0 => 0.15,
                1 => 0.5,
                _ => 2.0,
            };
            let ins = &mut g.prog[slot];
            match rng.gen_range(0..5) {
                0 => {
                    if rng.gen::<f32>() < 0.15 {
                        ins.imm = 0.0;
                        ins.imm_vec.fill(0.0);
                    } else {
                        let vscale = if rng.gen::<f32>() < 0.08 { 16.0 } else { scale };
                        ins.imm += gauss(rng) * step_sigma * vscale;
                        if !ins.imm_vec.is_empty() {
                            if rng.gen::<f32>() < 0.65 {
                                let k = rng.gen_range(0..ins.imm_vec.len());
                                ins.imm_vec[k] += gauss(rng) * step_sigma * vscale;
                            } else {
                                for v in &mut ins.imm_vec {
                                    *v += gauss(rng) * step_sigma * vscale;
                                }
                            }
                        }
                    }
                }
                1 => {
                    if rng.gen::<f32>() < 0.15 {
                        ins.imm_mix = -ins.imm_mix + gauss(rng) * step_sigma;
                    } else {
                        ins.imm_mix += gauss(rng) * step_sigma * scale;
                    }
                }
                2 => ins.jump_bias += gauss(rng) * step_sigma * scale,
                3 => ins.jump_coef += gauss(rng) * step_sigma * scale,
                _ => ins.jump_offset += gauss(rng) * step_sigma * scale * 2.0,
            }
        } else if roll < 0.90 {
            // Single-step discrete reroute: promote a new opcode, operand
            // register, or writable destination register above the current
            // argmax so discrete routing can hop in one mutation event.
            let ins = &mut g.prog[slot];
            let margin = rng.gen_range(0.15..1.25) * step_sigma;
            match rng.gen_range(0..4) {
                0 => {
                    let cur = ins.op[argmax_idx(&ins.op)];
                    let t = rng.gen_range(0..ins.op.len());
                    ins.op[t] = cur + margin;
                }
                1 => {
                    let cur = ins.a[argmax_idx(&ins.a)];
                    let t = rng.gen_range(0..ins.a.len());
                    ins.a[t] = cur + margin;
                }
                2 => {
                    let cur = ins.b[argmax_idx(&ins.b)];
                    let t = rng.gen_range(0..ins.b.len());
                    ins.b[t] = cur + margin;
                }
                _ => {
                    let cur_idx = writable_dst_argmax(&ins.dst);
                    let cur = ins.dst[cur_idx];
                    // Writable destinations: REG_PRED (1), 4..regs, sink (regs).
                    let n_dst = ins.dst.len();
                    let mut t = rng.gen_range(0..n_dst);
                    if t == 0 || t == 2 || t == 3 {
                        t = REG_PRED;
                    }
                    ins.dst[t] = cur + margin;
                }
            }
        } else if len >= 2 && rng.gen::<f32>() < 0.5 {
            // Swap two adjacent instruction slots to allow pipeline reordering.
            let next = (slot + 1) % len;
            g.prog.swap(slot, next);
        } else {
            // Gentle logit jitter on the selected slot.
            let ins = &mut g.prog[slot];
            for x in ins
                .op
                .iter_mut()
                .chain(ins.a.iter_mut())
                .chain(ins.b.iter_mut())
                .chain(ins.dst.iter_mut())
            {
                if rng.gen::<f32>() < 0.25 {
                    *x += gauss(rng) * step_sigma * 0.5;
                }
            }
        }
    }
    g
}

/// Per-segment comparative parent weights: each segment ranks the
/// population on its own losses and contributes an equal share of the
/// reproductive budget, so specialists and generalists both earn parents
/// and no segment's raw difficulty dominates. This is the selection rule,
/// not a scalar fitness.
pub fn segment_parent_weights(seg_losses: &[Vec<f64>]) -> Vec<f64> {
    let pop = seg_losses.len();
    let n_seg = seg_losses.first().map_or(0, |v| v.len());
    let mut weights = vec![0.0f64; pop];
    if pop == 0 || n_seg == 0 {
        return weights;
    }
    let gate = ((pop as f64) * 0.25).ceil().max(1.0) as usize;
    let temp = ((gate as f64) * 0.15).max(1.0);
    for s in 0..n_seg {
        let mut order: Vec<usize> = (0..pop).collect();
        order.sort_by(|&x, &y| seg_losses[x][s].total_cmp(&seg_losses[y][s]));
        if pop <= 4 {
            let denom: f64 = (1..=pop).sum::<usize>() as f64;
            for (rank, &idx) in order.iter().enumerate() {
                weights[idx] += (pop - rank) as f64 / denom;
            }
        } else {
            let mut exploit_sum = 0.0f64;
            for rank in 0..gate {
                exploit_sum += (-(rank as f64) / temp).exp();
            }
            let viable = ((pop as f64) * 0.75).ceil().max(gate as f64) as usize;
            let explore_w = 0.05 / (viable as f64);
            for (rank, &idx) in order.iter().enumerate() {
                let exploit_w = if rank < gate {
                    0.95 * (-(rank as f64) / temp).exp() / exploit_sum
                } else {
                    0.0
                };
                let exp_w = if rank < viable { explore_w } else { 0.0 };
                weights[idx] += exploit_w + exp_w;
            }
        }
    }
    weights
}

/// Full population state at the start of `generation` (before that
/// generation is scored), sufficient to resume exactly: founder and birth
/// RNG streams are keyed by index and generation, so no RNG state is
/// stored. Resuming replays `generation`'s scoring and births.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PopulationCheckpoint {
    pub layout: Layout,
    pub generation: usize,
    /// Data cursor at the start of `generation`.
    pub cursor: usize,
    pub pop: Vec<Genome>,
    /// Heritability bookkeeping from the previous generation's births.
    pub prev_parent_of: Vec<usize>,
    pub prev_bpbs: Vec<f64>,
    pub sample_parents: Vec<Genome>,
    /// Trajectory-affecting run scalars, asserted equal on resume so a
    /// drifted retry cannot silently fork the trajectory. `generations`
    /// (the target) and `checkpoint_every` are deliberately excluded:
    /// extending a run is a legitimate resume.
    pub segment_bytes: usize,
    pub segments_per_life: usize,
    pub trials: usize,
    pub sigma: f32,
    pub mutation_rate: f32,
    pub dup_rate: f32,
    pub del_rate: f32,
    pub seed: u64,
    pub data_len: usize,
    /// Per-life byte relabeling arm (see `relabeled_window`); old
    /// checkpoints predate the field and resume as plain-text lives.
    #[serde(default)]
    pub life_relabel: bool,
    /// Antithetic complement-twin arm (see `complement_paired_window`).
    #[serde(default)]
    pub life_complement: bool,
    /// Per-life random 8-bit XOR mask arm (see `xor_masked_window`).
    #[serde(default)]
    pub life_xor: bool,
    /// Number of semi-isolated evolutionary islands (`<= 1` = single panmictic pop).
    #[serde(default)]
    pub islands: usize,
}

pub struct EvolveConfig {
    pub population: usize,
    /// Target generation count; a resumed run continues to this total.
    pub generations: usize,
    pub segment_bytes: usize,
    pub segments_per_life: usize,
    /// Independent lives scored per candidate per generation.
    pub trials: usize,
    pub sigma: f32,
    /// Per-parameter mutation probability per birth (1.0 = all).
    pub mutation_rate: f32,
    /// Probability a birth also tandem-duplicates a slot segment.
    pub dup_rate: f32,
    /// Probability a birth also deletes a slot segment.
    pub del_rate: f32,
    pub seed: u64,
    /// Relabel each independent life (trial) by a fresh byte permutation.
    pub life_relabel: bool,
    /// Pair each life with its bitwise complement (`b ^ 0xFF`) in the same
    /// generation so any static predictor mathematically scores >= 8.0 bpb
    /// with zero single-window luck variance.
    pub life_complement: bool,
    /// XOR every byte in each independent life with a fresh random 8-bit mask.
    /// Blocks both static ASCII clocks and 1-bit polarity shortcuts while
    /// preserving per-bit-position marginals as a smooth acquisition ramp.
    pub life_xor: bool,
    /// Number of semi-isolated evolutionary islands (`<= 1` = single panmictic
    /// population). Islands share the exact same generalist objective and
    /// exchange rare ring migrants every 25 generations so multiple distinct
    /// algorithmic lineages can cross multi-instruction valleys in parallel.
    pub islands: usize,
    /// Resume from this checkpoint instead of random founders.
    pub resume: Option<PopulationCheckpoint>,
    /// Invoke the checkpointer every this many generations (0 = never).
    pub checkpoint_every: usize,
}

pub struct GenerationStats {
    pub generation: usize,
    pub mean_bpb: f64,
    pub best_bpb: f64,
    pub best_segment_bpbs: Vec<f64>,
    pub mean_prog_len: f64,
    pub best_genome: Genome,
    /// Spearman parent–offspring rank correlation across this generation
    /// boundary (ranks remove rotating-window difficulty). NaN at gen 0.
    pub rank_heritability: f64,
    /// Fraction of sampled births whose same-window bpb differs from
    /// their parent's (parents rescored on the child's window).
    pub expressed_frac: f64,
    /// Median same-window offspring − parent bpb over the sample.
    pub offspring_median_delta: f64,
}

fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut out = vec![0.0; values.len()];
    for (rank, &i) in order.iter().enumerate() {
        out[i] = rank as f64;
    }
    out
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
    for (x, y) in xs.iter().zip(ys) {
        cov += (x - mx) * (y - my);
        vx += (x - mx) * (x - mx);
        vy += (y - my) * (y - my);
    }
    cov / (vx.sqrt() * vy.sqrt()).max(1e-12)
}

/// Namespaces relabel permutations away from founder and birth streams.
const RELABEL_ROOT_XOR: u64 = 0x5EED_1ABE_0000_0002;

/// The byte permutation for one independent life. A deterministic
/// function of (seed, generation, trial) only, so every candidate in the
/// life sees identical bytes and a resumed run replays the same life.
pub fn life_permutation(seed: u64, generation: usize, trial: usize) -> [u8; 256] {
    use crate::rng::stream_rng;
    crate::substrate::byte_permutation(&mut stream_rng(
        seed ^ RELABEL_ROOT_XOR,
        (generation as u64).wrapping_mul(4096).wrapping_add(trial as u64),
    ))
}

/// Relabel each `life_bytes` life in `window` by its own fresh
/// permutation. Relabeling preserves every byte-sequence statistic up to
/// isomorphism while destroying byte identity, so a predictor fitted
/// across lives cannot transfer; only state acquired within the life
/// exploits the structure. This is an environment prior aimed at
/// selecting for acquisition itself; it supplies no architecture,
/// estimator, or update rule (same disclosure as the boolean arm).
pub fn relabeled_window(seed: u64, generation: usize, window: &[u8], life_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(window.len());
    for (trial, chunk) in window.chunks(life_bytes.max(1)).enumerate() {
        let perm = life_permutation(seed, generation, trial);
        out.extend(crate::substrate::relabel_bytes(chunk, &perm));
    }
    out
}

/// Pair each `life_bytes` life in `window` with its bitwise complement
/// (`b ^ 0xFF`). Because every bit position appears with both 0 and 1 across
/// the twin pair, any static predictor (independent of `IN`/`ERR`) satisfies
/// `0.5 * (-log2(p) - log2(1 - p)) >= 1.0` bit/bit (>= 8.0 bpb) with exact
/// zero luck variance, while an online learner that adapts within each life
/// beats 8.0 on both halves.
/// XOR every byte in each `life_bytes` life with a fresh random 8-bit mask.
/// Each bit position `0..7` is independently flipped with probability 0.5 per
/// life, blocking both static clocks and 1-bit polarity shortcuts while
/// preserving per-position marginal structure on pure UTF-8.
pub fn xor_masked_window(seed: u64, generation: usize, window: &[u8], life_bytes: usize) -> Vec<u8> {
    use crate::rng::stream_rng;
    let mut out = Vec::with_capacity(window.len());
    for (trial, chunk) in window.chunks(life_bytes.max(1)).enumerate() {
        let mut rng = stream_rng(
            seed ^ 0x5EED_0F0F_0000_0003,
            (generation as u64).wrapping_mul(4096).wrapping_add(trial as u64),
        );
        let mask: u8 = rng.gen();
        out.extend(chunk.iter().map(|&b| b ^ mask));
    }
    out
}

pub fn complement_paired_window(window: &[u8], life_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(window.len() * 2);
    for chunk in window.chunks(life_bytes.max(1)) {
        out.extend_from_slice(chunk);
        out.extend(chunk.iter().map(|&b| !b));
    }
    out
}

/// Population lives on a data stream. Each generation every genome lives
/// over the same rotating window (paired segments), parents are drawn by
/// per-segment comparative weights, and children are mutated copies.
pub fn evolve(
    layout: &Layout,
    cfg: &EvolveConfig,
    data: &[u8],
    observer: &mut dyn FnMut(&GenerationStats),
    checkpointer: &mut dyn FnMut(&PopulationCheckpoint),
) -> (Vec<Genome>, Vec<GenerationStats>) {
    use rayon::prelude::*;
    evolve_with_scorer(
        layout,
        cfg,
        data,
        &mut |pop, window| {
            pop.par_iter()
                .map(|g| segment_losses_trials(layout, g, window, cfg.segment_bytes, cfg.segment_bytes * cfg.segments_per_life))
                .collect()
        },
        observer,
        checkpointer,
    )
}

/// The evolve loop with life scoring supplied by the caller (CPU reference
/// above, CUDA engine in `cuda`). Selection and births are shared exactly.
pub(crate) fn evolve_with_scorer(
    layout: &Layout,
    cfg: &EvolveConfig,
    data: &[u8],
    scorer: &mut dyn FnMut(&[Genome], &[u8]) -> Vec<Vec<f64>>,
    observer: &mut dyn FnMut(&GenerationStats),
    checkpointer: &mut dyn FnMut(&PopulationCheckpoint),
) -> (Vec<Genome>, Vec<GenerationStats>) {
    use crate::rng::stream_rng;
    use rayon::prelude::*;
    let life_bytes = cfg.segment_bytes * cfg.segments_per_life;
    let window_bytes = life_bytes * cfg.trials.max(1);
    assert!(data.len() >= window_bytes);
    // Heritability bookkeeping from the previous generation's births.
    let (mut pop, start_gen, mut cursor, mut prev_parent_of, mut prev_bpbs, mut sample_parents) =
        match &cfg.resume {
            Some(ck) => {
                assert_eq!(ck.layout, *layout, "checkpoint layout mismatch");
                assert_eq!(
                    ck.pop.len(),
                    cfg.population,
                    "checkpoint population mismatch"
                );
                assert!(
                    ck.segment_bytes == cfg.segment_bytes
                        && ck.segments_per_life == cfg.segments_per_life
                        && ck.trials == cfg.trials
                        && ck.sigma == cfg.sigma
                        && ck.mutation_rate == cfg.mutation_rate
                        && ck.dup_rate == cfg.dup_rate
                        && ck.del_rate == cfg.del_rate
                        && ck.seed == cfg.seed
                        && ck.data_len == data.len()
                        && ck.life_relabel == cfg.life_relabel
                        && ck.life_complement == cfg.life_complement
                        && ck.life_xor == cfg.life_xor
                        && ck.islands == cfg.islands,
                    "checkpoint config mismatch"
                );
                assert!(
                    ck.prev_parent_of.is_empty()
                        || (ck.prev_parent_of.len() == cfg.population
                            && ck.prev_bpbs.len() == cfg.population
                            && ck.sample_parents.len() <= cfg.population),
                    "checkpoint bookkeeping length mismatch"
                );
                assert!(
                    ck.generation <= cfg.generations,
                    "checkpoint generation {} beyond target {}",
                    ck.generation,
                    cfg.generations
                );
                assert!(
                    ck.cursor
                        .checked_add(window_bytes)
                        .is_some_and(|end| end <= data.len()),
                    "checkpoint cursor out of range"
                );
                (
                    ck.pop.clone(),
                    ck.generation,
                    ck.cursor,
                    ck.prev_parent_of.clone(),
                    ck.prev_bpbs.clone(),
                    ck.sample_parents.clone(),
                )
            }
            None => (
                (0..cfg.population)
                    .map(|i| sample_genome(layout, &mut stream_rng(cfg.seed, i as u64)))
                    .collect::<Vec<Genome>>(),
                0,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
        };
    let mut history = Vec::new();
    const HERITABILITY_SAMPLE: usize = 64;
    for gen in start_gen..cfg.generations {
        let gen_cursor = cursor;
        // When scoring multiple trials on a large corpus, sample each trial from
        // evenly spaced disjoint regions so every generation spans genuinely
        // different documents (prose, math, code, etc.) rather than one slice.
        let n_trials = cfg.trials.max(1);
        let sampled_raw: Vec<u8>;
        let raw_window: &[u8] = if n_trials > 1 && data.len() >= window_bytes * 2 {
            let stride = data.len() / n_trials;
            let max_off = data.len() - life_bytes;
            let mut buf = Vec::with_capacity(window_bytes);
            for t in 0..n_trials {
                let off = (cursor + t * stride) % (max_off + 1);
                buf.extend_from_slice(&data[off..off + life_bytes]);
            }
            sampled_raw = buf;
            &sampled_raw
        } else {
            &data[cursor..cursor + window_bytes]
        };
        cursor += window_bytes;
        if cursor + window_bytes > data.len() {
            cursor = 0;
        }
        // Host-side transforms: CPU and CUDA scorers see identical bytes,
        // so backend parity needs no kernel change.
        let owned_window;
        let window: &[u8] = if cfg.life_relabel || cfg.life_xor || cfg.life_complement {
            let base = if cfg.life_relabel && cfg.life_xor {
                // Diverse-regime mix on 100% real UTF-8: even trials get XOR
                // masking (smooth c2..c8 stepping-stone ramp), odd trials get
                // full 256B permutation relabeling (rejects XOR-only bit-phase
                // shortcuts and selects for genuine general-purpose learners).
                let xored = xor_masked_window(cfg.seed, gen, raw_window, life_bytes);
                let relab = relabeled_window(cfg.seed, gen, raw_window, life_bytes);
                let mut mixed = Vec::with_capacity(raw_window.len());
                for (t, (xc, rc)) in xored
                    .chunks(life_bytes.max(1))
                    .zip(relab.chunks(life_bytes.max(1)))
                    .enumerate()
                {
                    if t % 2 == 0 {
                        mixed.extend_from_slice(xc);
                    } else {
                        mixed.extend_from_slice(rc);
                    }
                }
                mixed
            } else if cfg.life_relabel {
                relabeled_window(cfg.seed, gen, raw_window, life_bytes)
            } else if cfg.life_xor {
                xor_masked_window(cfg.seed, gen, raw_window, life_bytes)
            } else {
                raw_window.to_vec()
            };
            owned_window = if cfg.life_complement {
                complement_paired_window(&base, life_bytes)
            } else {
                base
            };
            &owned_window
        } else {
            raw_window
        };
        let scored_bytes = if layout.study_steps > 0 && cfg.segments_per_life > 1 {
            // Segment 0 of each life is the unscored study buffer.
            window.len() * (cfg.segments_per_life - 1) / cfg.segments_per_life
        } else {
            window.len()
        };
        let effective_trials = cfg.trials.max(1) * if cfg.life_complement { 2 } else { 1 };
        let losses: Vec<Vec<f64>> = scorer(&pop, window);
        let bpbs: Vec<f64> = losses
            .iter()
            .map(|l| l.iter().sum::<f64>() / scored_bytes as f64)
            .collect();
        let (best_i, best_bpb) = bpbs
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &b)| (i, b))
            .unwrap();
        history.push(GenerationStats {
            generation: gen,
            mean_bpb: bpbs.iter().sum::<f64>() / bpbs.len() as f64,
            best_bpb,
            best_segment_bpbs: losses[best_i]
                .iter()
                .map(|l| l / cfg.segment_bytes as f64)
                .collect(),
            mean_prog_len: pop.iter().map(|g| g.prog.len() as f64).sum::<f64>()
                / pop.len() as f64,
            best_genome: pop[best_i].clone(),
            rank_heritability: if prev_parent_of.is_empty() {
                f64::NAN
            } else {
                let pr = ranks(&prev_bpbs);
                let cr = ranks(&bpbs);
                let xs: Vec<f64> = prev_parent_of.iter().map(|&p| pr[p]).collect();
                pearson(&xs, &cr)
            },
            expressed_frac: f64::NAN,
            offspring_median_delta: f64::NAN,
        });
        if !sample_parents.is_empty() {
            let parent_losses = scorer(&sample_parents, window);
            let mut deltas: Vec<f64> = parent_losses
                .iter()
                .enumerate()
                .map(|(i, l)| bpbs[i] - l.iter().sum::<f64>() / scored_bytes as f64)
                .collect();
            let stats = history.last_mut().unwrap();
            stats.expressed_frac =
                deltas.iter().filter(|d| d.abs() > 1e-9).count() as f64 / deltas.len() as f64;
            deltas.sort_by(|a, b| a.total_cmp(b));
            stats.offspring_median_delta = deltas[deltas.len() / 2];
        }
        observer(history.last().unwrap());
        if cfg.checkpoint_every > 0 && gen % cfg.checkpoint_every == 0 {
            checkpointer(&PopulationCheckpoint {
                layout: *layout,
                generation: gen,
                cursor: gen_cursor,
                pop: pop.clone(),
                prev_parent_of: prev_parent_of.clone(),
                prev_bpbs: prev_bpbs.clone(),
                sample_parents: sample_parents.clone(),
                segment_bytes: cfg.segment_bytes,
                segments_per_life: cfg.segments_per_life,
                trials: cfg.trials,
                sigma: cfg.sigma,
                mutation_rate: cfg.mutation_rate,
                dup_rate: cfg.dup_rate,
                del_rate: cfg.del_rate,
                seed: cfg.seed,
                data_len: data.len(),
                life_relabel: cfg.life_relabel,
                life_complement: cfg.life_complement,
                life_xor: cfg.life_xor,
                islands: cfg.islands,
            });
        }
        if gen + 1 == cfg.generations {
            break;
        }
        // Comparative selection columns:
        // - Under `--life-complement` with multiple disjoint-document trials,
        //   fold each trial with its own complement twin (`orig_t + comp_t`) so
        //   every column locks static predictors at >= 8.0 while preserving
        //   separate document niches, PLUS aggregate generalist columns across
        //   all trials so breakthrough generalists outcompete single-doc specialists.
        // - Otherwise, fold independent trials by segment position.
        let s_start = if layout.study_steps > 0 && cfg.segments_per_life > 1 {
            1
        } else {
            0
        };
        let s_scored = cfg.segments_per_life - s_start;
        let sel_losses: Vec<Vec<f64>> = if cfg.life_complement && n_trials > 1 {
            let s_per_life = cfg.segments_per_life;
            let n_cols = n_trials * s_scored + s_scored;
            losses
                .iter()
                .map(|row| {
                    let mut cols = vec![0.0f64; n_cols];
                    for t in 0..n_trials {
                        let base_orig = (2 * t) * s_per_life;
                        let base_comp = (2 * t + 1) * s_per_life;
                        for s in s_start..s_per_life {
                            let si = s - s_start;
                            let twin = row[base_orig + s] + row[base_comp + s];
                            cols[t * s_scored + si] = twin;
                            cols[n_trials * s_scored + si] += twin;
                        }
                    }
                    cols
                })
                .collect()
        } else if effective_trials > 1 {
            let s_per_life = cfg.segments_per_life;
            losses
                .iter()
                .map(|row| {
                    let mut folded = vec![0.0f64; s_scored];
                    for (idx, &v) in row.iter().enumerate() {
                        let s = idx % s_per_life;
                        if s >= s_start {
                            folded[s - s_start] += v;
                        }
                    }
                    folded
                })
                .collect()
        } else if s_start > 0 {
            losses.iter().map(|row| row[s_start..].to_vec()).collect()
        } else {
            losses.clone()
        };
        let n_islands = cfg.islands.max(1).min(cfg.population);
        let island_bounds: Vec<(usize, usize)> = (0..n_islands)
            .map(|isl| {
                let lo = isl * cfg.population / n_islands;
                let hi = (isl + 1) * cfg.population / n_islands;
                (lo, hi)
            })
            .collect();
        let island_weights: Vec<(Vec<f64>, f64)> = island_bounds
            .iter()
            .map(|&(lo, hi)| {
                let w = segment_parent_weights(&sel_losses[lo..hi]);
                let tot: f64 = w.iter().sum();
                (w, tot)
            })
            .collect();
        let island_best: Vec<usize> = island_bounds
            .iter()
            .map(|&(lo, hi)| {
                (lo..hi)
                    .min_by(|&a, &b| bpbs[a].total_cmp(&bpbs[b]))
                    .unwrap_or(lo)
            })
            .collect();
        let migrate_gen = n_islands > 1 && gen % 25 == 24;
        // No elite clones and asexual birth with rare biological Horizontal Gene
        // Transfer (transposon block append from a neighboring island's leader
        // without overwriting existing working instructions).
        let births: Vec<(usize, Genome, Option<Genome>)> = (0..cfg.population)
            .into_par_iter()
            .map(|child| {
                let mut rng = stream_rng(
                    cfg.seed ^ 0xB127_0000_0000_0001,
                    (gen as u64) * cfg.population as u64 + child as u64,
                );
                let mut src_isl = (child * n_islands) / cfg.population;
                if migrate_gen && rng.gen::<f32>() < 0.04 {
                    src_isl = (src_isl + 1) % n_islands;
                }
                let (lo, _) = island_bounds[src_isl];
                let (ref weights, total) = island_weights[src_isl];
                let mut draw = rng.gen_range(0.0..total);
                let mut rel_parent = 0usize;
                while rel_parent + 1 < weights.len() && draw >= weights[rel_parent] {
                    draw -= weights[rel_parent];
                    rel_parent += 1;
                }
                let parent = lo + rel_parent;
                let parent_genome = pop_ref(&pop, parent);
                let sample = if child < HERITABILITY_SAMPLE {
                    Some(parent_genome.clone())
                } else {
                    None
                };
                let mut child = mutated(&parent_genome, &mut rng, cfg.sigma, cfg.mutation_rate);
                if rng.gen::<f32>() < cfg.dup_rate {
                    duplicate_segment(&mut child, &mut rng, layout.prog);
                }
                if rng.gen::<f32>() < cfg.del_rate {
                    delete_segment(&mut child, &mut rng);
                }
                if n_islands > 1 && rng.gen::<f32>() < 0.02 {
                    let donor_isl = (src_isl + 1 + rng.gen_range(0..n_islands - 1)) % n_islands;
                    let donor = &pop[island_best[donor_isl]];
                    let dlen = donor.prog.len();
                    if dlen >= 2 && child.prog.len() + 2 <= layout.prog {
                        let max_k = (layout.prog - child.prog.len()).min(dlen).min(4);
                        let k = rng.gen_range(2..=max_k);
                        let start = rng.gen_range(0..=dlen - k);
                        child.prog.extend_from_slice(&donor.prog[start..start + k]);
                    }
                }
                (parent, child, sample)
            })
            .collect();
        prev_parent_of = births.iter().map(|(p, _, _)| *p).collect();
        prev_bpbs = bpbs;
        sample_parents = births
            .iter()
            .filter_map(|(_, _, s)| s.clone())
            .collect();
        pop = births.into_iter().map(|(_, c, _)| c).collect();
    }
    (pop, history)
}

fn pop_ref(pop: &[Genome], i: usize) -> Genome {
    pop[i].clone()
}

/// Flat decoded program encoding shared with the CUDA kernel.
/// Per instruction: op[N_OPS], a[regs], b[regs], dst[regs+1], jump[prog],
/// imm, imm_mix(decoded), jump_bias, jump_coef. Per genome: all
/// instructions, then init_regs, then init_ram.
pub fn encode_decoded(layout: &Layout, genomes: &[Genome]) -> (Vec<f32>, usize, usize, usize) {
    // Per instruction: op, a, b, dst, then imm, imm_mix, jump_bias,
    // jump_coef, jump_offset. Programs are padded to the population's
    // maximum active length (returned as `slots`), not full capacity;
    // the tail carries init_regs, init_ram, and the active slot count.
    let slots = genomes.iter().map(|g| g.prog.len()).max().unwrap_or(0);
    let instr_stride = N_OPS + layout.regs * 2 + (layout.regs + 1) + 5;
    let genome_stride = slots * instr_stride + layout.regs + layout.ram + 1;
    let mut out = vec![0.0f32; genomes.len() * genome_stride];
    for (gi, g) in genomes.iter().enumerate() {
        assert!(g.prog.len() <= layout.prog, "genome exceeds program capacity");
        let base = gi * genome_stride;
        for (i, d) in decode(layout, g).iter().enumerate() {
            let mut o = base + i * instr_stride;
            let mut put = |v: &[f32], o: &mut usize| {
                out[*o..*o + v.len()].copy_from_slice(v);
                *o += v.len();
            };
            put(&d.op, &mut o);
            put(&d.a, &mut o);
            put(&d.b, &mut o);
            put(&d.dst, &mut o);
            out[o] = d.imm;
            out[o + 1] = d.imm_mix;
            out[o + 2] = d.jump_bias;
            out[o + 3] = d.jump_coef;
            out[o + 4] = d.jump_offset;
        }
        let tail = base + slots * instr_stride;
        out[tail..tail + layout.regs].copy_from_slice(&g.init_regs);
        out[tail + layout.regs..tail + layout.regs + layout.ram].copy_from_slice(&g.init_ram);
        out[tail + layout.regs + layout.ram] = g.prog.len() as f32;
    }
    (out, instr_stride, genome_stride, slots)
}

/// How a life's prefix is presented in the acquisition diagnostic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PrefixMode {
    /// Real revealed bits and self-consistent feedback.
    Informative,
    /// No experience: input and feedback held at zero.
    Neutral,
    /// Complemented revealed bits with self-consistent feedback.
    Opposite,
}

/// Suffix loss (bits) after a `prefix_bytes` prefix presented under `mode`,
/// with the suffix always presented informatively. Comparing modes on the
/// same genome/bytes isolates what the prefix experience put into state.
pub fn suffix_loss_after_prefix(
    layout: &Layout,
    genome: &Genome,
    bytes: &[u8],
    prefix_bytes: usize,
    mode: PrefixMode,
) -> f64 {
    if layout.hard_pc && !layout.soft_ops && !genome.prog.is_empty() {
        match layout.lanes {
            4 => {
                return suffix_loss_after_prefix_simd::<4>(
                    layout,
                    genome,
                    bytes,
                    prefix_bytes,
                    mode,
                );
            }
            8 => {
                return suffix_loss_after_prefix_simd::<8>(
                    layout,
                    genome,
                    bytes,
                    prefix_bytes,
                    mode,
                );
            }
            _ if layout.dynamic_steps || layout.dynamic_emit || layout.study_steps > 0 => {
                return suffix_loss_after_prefix_simd::<1>(
                    layout,
                    genome,
                    bytes,
                    prefix_bytes,
                    mode,
                );
            }
            _ => {}
        }
    }
    let prog = decode(layout, genome);
    let mut st = genome.initial();
    let mut addr_buf = vec![0.0f32; layout.ram];
    let mut loss = 0.0f64;
    for (byte_i, &byte) in bytes.iter().enumerate() {
        for j in 0..8 {
            let bit = ((byte >> (7 - j)) & 1) as f32;
            let p = if layout.hard_pc {
                (sigmoid(st.regs[REG_PRED]) as f64).clamp(1e-6, 1.0 - 1e-6)
            } else {
                (st.regs[REG_PRED] as f64).clamp(1e-6, 1.0 - 1e-6)
            };
            if byte_i >= prefix_bytes {
                loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
            }
            let (input, err) = if byte_i < prefix_bytes {
                match mode {
                    PrefixMode::Informative => (bit, bit - p as f32),
                    PrefixMode::Neutral => (0.0, 0.0),
                    PrefixMode::Opposite => (1.0 - bit, (1.0 - bit) - p as f32),
                }
            } else {
                (bit, bit - p as f32)
            };
            st.regs[REG_IN] = input;
            st.regs[REG_ERR] = err;
            st.regs[REG_ONE] = 1.0;
            if layout.fetch_restart {
                for (i, x) in st.pc.iter_mut().enumerate() { *x = if i == 0 { 1.0 } else { 0.0 }; }
            }
            for _ in 0..layout.microsteps {
                microstep(layout, &prog, &mut st, &mut addr_buf);
            }
        }
    }
    loss
}

/// Per-bit record of a traced life.
pub struct BitRecord {
    pub byte: u8,
    pub bit: f32,
    pub p: f64,
    pub loss: f64,
    pub regs: Vec<f32>,
    pub ram: Vec<f32>,
    pub pc: Vec<f32>,
}

/// A traced life with execution census aggregates.
pub struct LifeTrace {
    pub bits: Vec<BitRecord>,
    /// Total PC mass per instruction slot over all microsteps.
    pub pc_mass: Vec<f32>,
    /// PC-weighted opcode mass, by opcode index.
    pub op_mass: Vec<f32>,
    /// Total absolute write weight per register from instruction results.
    pub reg_write_mass: Vec<f32>,
}

/// Run a life recording every bit's prediction, loss, and post-bit state,
/// plus which instructions/opcodes/registers actually executed. This is
/// the readout for *what an evolved program does*, as opposed to its bpb.
pub fn trace_life(layout: &Layout, genome: &Genome, bytes: &[u8]) -> LifeTrace {
    let prog = decode(layout, genome);
    let mut st = genome.initial();
    let mut addr_buf = vec![0.0f32; layout.ram];
    let mut trace = LifeTrace {
        bits: Vec::new(),
        pc_mass: vec![0.0; genome.prog.len()],
        op_mass: vec![0.0; N_OPS],
        reg_write_mass: vec![0.0; layout.regs],
    };
    for &byte in bytes {
        for j in 0..8 {
            let bit = ((byte >> (7 - j)) & 1) as f32;
            let p = if layout.hard_pc {
                (sigmoid(st.regs[REG_PRED]) as f64).clamp(1e-6, 1.0 - 1e-6)
            } else {
                (st.regs[REG_PRED] as f64).clamp(1e-6, 1.0 - 1e-6)
            };
            let loss = -(if bit == 1.0 { p.log2() } else { (1.0 - p).log2() });
            st.regs[REG_IN] = bit;
            st.regs[REG_ERR] = bit - p as f32;
            st.regs[REG_ONE] = 1.0;
            if layout.fetch_restart {
                for (i, x) in st.pc.iter_mut().enumerate() { *x = if i == 0 { 1.0 } else { 0.0 }; }
            }
            for _ in 0..layout.microsteps {
                for (slot, ins) in prog.iter().enumerate() {
                    let w = st.pc[slot];
                    trace.pc_mass[slot] += w;
                    for (k, ow) in ins.op.iter().enumerate() {
                        trace.op_mass[k] += w * ow;
                    }
                    for r in 0..layout.regs {
                        trace.reg_write_mass[r] += w * ins.dst[r];
                    }
                }
                microstep(layout, &prog, &mut st, &mut addr_buf);
            }
            trace.bits.push(BitRecord {
                byte,
                bit,
                p,
                loss,
                regs: st.regs.clone(),
                ram: st.ram.clone(),
                pc: st.pc.clone(),
            });
        }
    }
    trace
}

/// Human-readable effective instruction: the argmax op/sources/destination
/// and their mixture weights, i.e. what a soft slot mostly does.
pub fn describe_program(layout: &Layout, genome: &Genome) -> Vec<String> {
    const OPS: [&str; N_OPS] = [
        "MOV", "ADD", "SUB", "MUL", "DIV", "NEG", "ABS", "MIN", "MAX", "CMP", "LOAD", "STORE",
        "ACCUM", "SUM", "PERM", "LANE", "YIELD", "RDBUF", "VLOAD", "VSTORE", "VACCUM", "DOT",
    ];
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &w)| (i, w))
            .unwrap()
    };
    decode(layout, genome)
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let (op, ow) = argmax(&d.op);
            let (a, aw) = argmax(&d.a);
            let (b, bw) = argmax(&d.b);
            let (dst, dw) = argmax(&d.dst);
            let dst_s = if dst == layout.regs {
                "sink".to_string()
            } else {
                format!("R{dst}")
            };
            format!(
                "[{i:2}] {:5}({:.2}) {dst_s}({dw:.2}) <- R{a}({aw:.2}), R{b}({bw:.2}) imm {:+.3}×{:.2} jump {:+.1} gate {:+.2}{:+.2}a",
                OPS[op], ow, d.imm, d.imm_mix, d.jump_offset, d.jump_bias, d.jump_coef
            )
        })
        .collect()
}

/// Tandem-duplicate a random contiguous segment of slots in place (the
/// growth operator). Relative jumps need no fixup. Returns false if the
/// result would exceed capacity.
pub fn duplicate_segment<R: Rng + ?Sized>(g: &mut Genome, rng: &mut R, capacity: usize) -> bool {
    let l = g.prog.len();
    if l == 0 || l >= capacity {
        return false;
    }
    let start = rng.gen_range(0..l);
    let len = rng.gen_range(1..=(l - start).min(8).min(capacity - l));
    let segment: Vec<Instr> = g.prog[start..start + len].to_vec();
    for (k, ins) in segment.into_iter().enumerate() {
        g.prog.insert(start + len + k, ins);
    }
    true
}

/// Delete a random contiguous segment of slots (inverse of duplication),
/// keeping at least one slot.
pub fn delete_segment<R: Rng + ?Sized>(g: &mut Genome, rng: &mut R) -> bool {
    let l = g.prog.len();
    if l <= 1 {
        return false;
    }
    let start = rng.gen_range(0..l);
    let len = rng.gen_range(1..=(l - start).min(8).min(l - 1));
    g.prog.drain(start..start + len);
    true
}
