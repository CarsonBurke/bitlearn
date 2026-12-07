//! Zero-Bias Soft-Wired Residual $B_{24}$-Equivariant Register Machine (`TensorCPU v3`) +
//! CleanRL Online Welford Obs/Reward Normalization + Pure Biological 2D Spatial Torus Evolution
//! (ZERO `log_sigma`, ZERO annealing, ZERO ES/Islands/Seeds) on 100% Untouched `HalfCheetah-v4`.
//!
//! Design principles:
//!   - ZERO neural layers, ZERO weights-vs-activations, ZERO fast/slow split, ZERO Hebbian/Oja/BCM,
//!     ZERO softmax/cosine/attention, ZERO `p_old`/`w_en`, ZERO episode-boundary resets, ZERO discrete
//!     register-index or transpose-flag cliffs.
//!   - CleanRL-exact per-life online Welford `RunningMeanStd` normalization on `obs[0..16]` and `rew`
//!     (preserves $B_{17} \times B_6$ equivariance and exact `ZeroRam == 0.0`).
//!   - Persistent undifferentiated state (`2,672 B/life` = `167 uint4`s):
//!       `M[0..1]` (`24×24` FP16), `V[0..3]` (`24` FP16), `S[0..3]` (`f32`), plus Welford norm stats.
//!   - 9 clean single-purpose soft-wired residual opcodes (`max 20` ops, `max 8` matrix ops):
//!     `S_BILIN`, `S_DAMP`, `V_LIN`, `V_NL`, `V_DAMP`, `V_NORM`, `V_DOT`,
//!     continuous 1-pass `M_READ` (`a*M + b*M^T`), and `M_WRITE`.
//!     EVERY opcode is a BIT-EXACT IDENTITY at `w == 0`.
//!   - Complete unbiased structural mutation suite (60% continuous scale-free float mutation,
//!     12% near-identity insert, 10% uniform random delete, 10% op/matrix switch, 5% move/reorder,
//!     3% function-preserving duplicate).

use crate::hc_alg::det_gauss_weight;
use crate::hc_field::ResetNoise;
use crate::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_OBS_DIM};
use crate::hc_unifield::{
    f16_bits_to_f32, f32_to_f16_bits, participation_rank_rows, SpatialEvoConfig, SpatialEvoGenStats,
};
use crate::hip_rt::{hip_init_device, HipBuffer, HipFunction, HipModule, HipStream};
use crate::rng::stream_rng;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Arc;

pub const TCPU_W: usize = 24;
pub const TCPU_VU4: usize = 3;
pub const TCPU_MU4: usize = 72;
pub const TCPU_K: usize = 4;
pub const TCPU_NV: usize = 4;
pub const TCPU_NS: usize = 4;
pub const TCPU_MAX_OPS: usize = 48;
pub const TCPU_MAX_MAT_OPS: usize = 12;
pub const TCPU_OP_U32: usize = 16;
pub const TCPU_PROG_HDR_U32: usize = 4;
pub const TCPU_PROG_U32: usize = TCPU_MAX_OPS * TCPU_OP_U32 + TCPU_PROG_HDR_U32;
pub const TCPU_U4_PER_LIFE: usize = TCPU_K * TCPU_MU4 + TCPU_NV * TCPU_VU4 + 1 + 10; // legacy
pub const TCPU_L3_U4_PER_LIFE: usize = TCPU_K * TCPU_MU4 + 9; // 297 uint4s = 4,752 B/life (M0..M3 + Welford)
pub const TCPU_L3_CHUNK_WAVES: usize = 512; // 512 waves x 32L = 16,384L = 2 waves/SIMD on 64-CU RDNA 4 (18 MiB per touched matrix in 64 MiB L3)
pub const TCPU_INIT_SCALE: f32 = 0.20412415; // 1 / sqrt(24)
pub const TCPU_RMS_COUNT_INIT: f32 = 1e-4;
pub const TCPU_REW_COUNT_INIT: f32 = 1.0;
pub const TCPU_RMS_EPS: f32 = 1e-8;
pub const TCPU_RMS_CLIP: f32 = 10.0;

pub const OP_NOP: u8 = 0;
pub const OP_S_BILIN: u8 = 1;
pub const OP_S_DAMP: u8 = 2;
pub const OP_V_LIN: u8 = 3;
pub const OP_V_NL: u8 = 4;
pub const OP_V_DAMP: u8 = 5;
pub const OP_V_NORM: u8 = 6;
pub const OP_V_DOT: u8 = 7;
pub const OP_M_READ: u8 = 8;
pub const OP_M_WRITE: u8 = 9;
pub const N_OPCODES: u8 = 9;

#[inline]
fn q16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

#[inline]
fn pack2(a: f32, b: f32) -> u32 {
    (f32_to_f16_bits(a) as u32) | ((f32_to_f16_bits(b) as u32) << 16)
}

#[inline]
fn cauchy_damp_f32(g: f32) -> f32 {
    1.0 / (1.0 + g * g)
}

const TCPU_F16_MAX: f32 = 65504.0;

#[inline]
fn gauss_f32<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let u1 = rng.gen::<f32>().max(1e-7);
    let u2 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Fast-GA power law P(K=k) ~ k^(-2) over 1..=8.
#[inline]
fn sample_power_law_k<R: Rng + ?Sized>(rng: &mut R) -> usize {
    const K_MAX: usize = 8;
    let mut sum = 0.0f64;
    for k in 1..=K_MAX {
        sum += 1.0 / ((k * k) as f64);
    }
    let target = rng.gen::<f64>() * sum;
    let mut acc = 0.0f64;
    for k in 1..=K_MAX {
        acc += 1.0 / ((k * k) as f64);
        if acc >= target {
            return k;
        }
    }
    K_MAX
}

/// Stationary scale-free log-uniform Gaussian step (ZERO log_sigma, ZERO annealing).
/// Full range 10^[-3.0, -0.3] => sigma in [0.001, 0.50]: fine neutral-ridge drift AND valley-crossing jumps.
#[inline]
fn sample_scale_free_delta<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let log10_s = rng.gen_range(-3.0f32..-0.3f32);
    gauss_f32(rng) * 10.0f32.powf(log10_s)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic per-step O(24)-symmetric N(0, 1) synaptic excitation port Z_t (bit-exact with GPU).
#[inline]
pub fn det_step_z(life_seed: u64, step_idx: u64) -> [f32; TCPU_W] {
    let mut h = life_seed
        ^ 0x5A5A_1234_ABCD_9876u64
        ^ step_idx.wrapping_mul(0xD6E8_FEB8_6659_FD93u64);
    let mut z = [0.0f32; TCPU_W];
    for i in 0..12 {
        h = splitmix64(h);
        let u1 = (((h >> 40) as u32) as f32 + 0.5) * (1.0 / 16777216.0);
        let u2 = ((((h >> 16) & 0xFF_FFFF) as u32) as f32 + 0.5) * (1.0 / 16777216.0);
        let r = (-2.0 * u1.max(1e-7).ln()).sqrt();
        let th = std::f32::consts::TAU * u2;
        z[2 * i] = q16(r * th.cos());
        z[2 * i + 1] = q16(r * th.sin());
    }
    z
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TcpuInstr {
    pub op: u8,
    pub m_idx: u8,
    #[serde(default, alias = "flag")]
    pub m_src: u8,
    pub p: [f32; 7],
    pub q: [f32; 7],
    pub g: [f32; 7],
    pub w: [f32; 4],
}

impl TcpuInstr {
    #[inline]
    pub fn is_matrix_op(&self) -> bool {
        self.op == OP_M_READ || self.op == OP_M_WRITE
    }

    pub fn zero_effect(&mut self) {
        self.w = [0.0; 4];
    }

    pub fn effect_norm_sq(&self) -> f64 {
        self.w.iter().map(|&x| (x as f64) * (x as f64)).sum()
    }

    pub fn sanitize(&mut self) {
        self.op = self.op.min(N_OPCODES);
        self.m_idx %= TCPU_K as u8;
        self.m_src %= TCPU_K as u8;
        for x in self.p.iter_mut().chain(self.q.iter_mut()).chain(self.g.iter_mut()).chain(self.w.iter_mut()) {
            if !x.is_finite() {
                *x = 0.0;
            } else {
                *x = x.clamp(-TCPU_F16_MAX, TCPU_F16_MAX);
            }
        }
    }

    pub fn random<R: Rng + ?Sized>(rng: &mut R, allow_matrix: bool, w_std: f32) -> Self {
        let max_op = if allow_matrix { N_OPCODES } else { OP_V_DOT };
        let op = rng.gen_range(1..=max_op);
        let mut p = [0.0f32; 7];
        let mut q = [0.0f32; 7];
        let mut g = [0.0f32; 7];
        let mut w = [0.0f32; 4];
        // Symmetric 50% sparse random init across ALL ports (zero bias toward any port)
        for j in 0..7 {
            if rng.gen::<bool>() { p[j] = gauss_f32(rng) * 0.65; }
            if rng.gen::<bool>() { q[j] = gauss_f32(rng) * 0.65; }
            if rng.gen::<bool>() { g[j] = gauss_f32(rng) * 0.65; }
        }
        for j in 0..4 {
            if rng.gen::<bool>() { w[j] = gauss_f32(rng) * w_std; }
        }
        if op == OP_V_NL && g[0] == 0.0 && g[1] == 0.0 {
            let pick = if rng.gen::<bool>() { 0 } else { 1 };
            g[pick] = gauss_f32(rng) * 0.65;
        }
        if op == OP_M_READ && q[0] == 0.0 && q[1] == 0.0 {
            let pick = if rng.gen::<bool>() { 0 } else { 1 };
            q[pick] = gauss_f32(rng) * 0.65;
        }
        let mut ins = Self {
            op,
            m_idx: rng.gen_range(0..TCPU_K as u8),
            m_src: rng.gen_range(0..TCPU_K as u8),
            p,
            q,
            g,
            w,
        };
        ins.sanitize();
        ins
    }

    /// Mutate one continuous active float inside this instruction.
    pub fn mutate_one_float<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        let slot = match self.op {
            OP_S_BILIN => rng.gen_range(0..18),         // p[0..7], q[0..7], w[0..4]
            OP_S_DAMP | OP_V_DAMP => rng.gen_range(0..11), // g[0..7], w[0..4]
            OP_V_LIN => rng.gen_range(0..17),           // p[0..6], g[0..7], w[0..4]
            OP_V_NL => rng.gen_range(0..18),            // p[0..6], q[0..6], g[0..2], w[0..4]
            OP_V_DOT => rng.gen_range(0..16),           // p[0..6], q[0..6], w[0..4]
            OP_V_NORM => rng.gen_range(0..10),          // p[0..6], w[0..4]
            OP_M_READ => rng.gen_range(0..12),          // p[0..6], q[0..2] (M, M^T), w[0..4]
            OP_M_WRITE => rng.gen_range(0..24),         // p[0..6], q[0..7] (v[0..6] + a_s=q[6]), g[0..7], w[0..4]
            _ => return,
        };
        let target: &mut f32 = match self.op {
            OP_S_BILIN => {
                if slot < 7 { &mut self.p[slot] }
                else if slot < 14 { &mut self.q[slot - 7] }
                else { &mut self.w[slot - 14] }
            }
            OP_S_DAMP | OP_V_DAMP => {
                if slot < 7 { &mut self.g[slot] }
                else { &mut self.w[slot - 7] }
            }
            OP_V_LIN => {
                if slot < 6 { &mut self.p[slot] }
                else if slot < 13 { &mut self.g[slot - 6] }
                else { &mut self.w[slot - 13] }
            }
            OP_V_NL => {
                if slot < 6 { &mut self.p[slot] }
                else if slot < 12 { &mut self.q[slot - 6] }
                else if slot < 14 { &mut self.g[slot - 12] }
                else { &mut self.w[slot - 14] }
            }
            OP_V_DOT => {
                if slot < 6 { &mut self.p[slot] }
                else if slot < 12 { &mut self.q[slot - 6] }
                else { &mut self.w[slot - 12] }
            }
            OP_V_NORM => {
                if slot < 6 { &mut self.p[slot] }
                else { &mut self.w[slot - 6] }
            }
            OP_M_READ => {
                if slot < 6 { &mut self.p[slot] }
                else if slot < 8 { &mut self.q[slot - 6] }
                else { &mut self.w[slot - 8] }
            }
            OP_M_WRITE => {
                if slot < 6 { &mut self.p[slot] }
                else if slot < 13 { &mut self.q[slot - 6] }
                else if slot < 20 { &mut self.g[slot - 13] }
                else { &mut self.w[slot - 20] }
            }
            _ => return,
        };
        *target = (*target + sample_scale_free_delta(rng)).clamp(-TCPU_F16_MAX, TCPU_F16_MAX);
    }

    pub fn pack_u32x16(&self, dst: &mut [u32]) {
        debug_assert_eq!(dst.len(), TCPU_OP_U32);
        dst[0] = (self.op as u32) | ((self.m_idx as u32) << 8) | ((self.m_src as u32) << 16);
        dst[1] = pack2(self.p[0], self.p[1]);
        dst[2] = pack2(self.p[2], self.p[3]);
        dst[3] = pack2(self.p[4], self.p[5]);
        dst[4] = pack2(self.p[6], 0.0);
        dst[5] = pack2(self.q[0], self.q[1]);
        dst[6] = pack2(self.q[2], self.q[3]);
        dst[7] = pack2(self.q[4], self.q[5]);
        dst[8] = pack2(self.q[6], 0.0);
        dst[9] = pack2(self.g[0], self.g[1]);
        dst[10] = pack2(self.g[2], self.g[3]);
        dst[11] = pack2(self.g[4], self.g[5]);
        dst[12] = pack2(self.g[6], 0.0);
        dst[13] = pack2(self.w[0], self.w[1]);
        dst[14] = pack2(self.w[2], self.w[3]);
        dst[15] = 0;
    }

    fn fmt_lin(xs: &[f32], names: &[&str]) -> String {
        let mut parts = Vec::new();
        for (&v, &n) in xs.iter().zip(names.iter()) {
            let vq = q16(v);
            if vq.abs() >= 0.02 {
                parts.push(format!("{vq:+.2}*{n}"));
            }
        }
        if parts.is_empty() {
            "0".to_string()
        } else {
            format!("({})", parts.join(" "))
        }
    }

    pub fn format_asm(&self) -> String {
        const VNAMES: [&str; 6] = ["V0", "V1", "V2", "V3", "I", "Z"];
        const SNAMES: [&str; 7] = ["S0", "S1", "S2", "S3", "REW", "DONE", "1"];
        const WVN: [&str; 4] = ["V0", "V1", "V2", "V3"];
        const WSN: [&str; 4] = ["S0", "S1", "S2", "S3"];
        let wv = Self::fmt_lin(&self.w, &WVN);
        let ws = Self::fmt_lin(&self.w, &WSN);
        match self.op {
            OP_S_BILIN => format!(
                "S_BILIN {ws} += {} * {}",
                Self::fmt_lin(&self.p, &SNAMES),
                Self::fmt_lin(&self.q, &SNAMES)
            ),
            OP_S_DAMP => format!(
                "S_DAMP  {ws} *= cauchy({} * w)",
                Self::fmt_lin(&self.g, &SNAMES)
            ),
            OP_V_LIN => format!(
                "V_LIN   {wv} += {} * {}",
                Self::fmt_lin(&self.g, &SNAMES),
                Self::fmt_lin(&self.p[..6], &VNAMES)
            ),
            OP_V_NL => format!(
                "V_NL    {wv} += {} * ({:+.2}{:+.2}*y^2)/(1+y^2) | y={}",
                Self::fmt_lin(&self.p[..6], &VNAMES),
                q16(self.g[0]),
                q16(self.g[1]),
                Self::fmt_lin(&self.q[..6], &VNAMES)
            ),
            OP_V_DAMP => format!(
                "V_DAMP  {wv} *= cauchy({} * w)",
                Self::fmt_lin(&self.g, &SNAMES)
            ),
            OP_V_NORM => format!(
                "V_NORM  {wv} += norm({})",
                Self::fmt_lin(&self.p[..6], &VNAMES)
            ),
            OP_V_DOT => format!(
                "V_DOT   {ws} += dot({}, {})/24",
                Self::fmt_lin(&self.p[..6], &VNAMES),
                Self::fmt_lin(&self.q[..6], &VNAMES)
            ),
            OP_M_READ => format!(
                "M_READ  {wv} += ({:+.2}*M{} {:+.2}*M{}^T) * {}",
                q16(self.q[0]),
                self.m_idx,
                q16(self.q[1]),
                self.m_idx,
                Self::fmt_lin(&self.p[..6], &VNAMES)
            ),
            OP_M_WRITE => format!(
                "M_WRITE M{}: [out={:+.3}*g*({} (x) {}) mix={:+.3}*g*M{}] / (1+({:+.2}*M{})^2) damp=({:+.2},g*{:+.2}) | g={}",
                self.m_idx,
                q16(self.w[0]),
                Self::fmt_lin(&self.p[..6], &VNAMES),
                Self::fmt_lin(&self.q[..6], &VNAMES),
                q16(self.w[3]),
                self.m_src,
                q16(self.q[6]),
                self.m_src,
                q16(self.w[1]),
                q16(self.w[2]),
                Self::fmt_lin(&self.g, &SNAMES)
            ),
            _ => "NOP".to_string(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TcpuGenome {
    pub ops: Vec<TcpuInstr>,
    #[serde(default = "default_v_damp")]
    pub v_damp: [f32; TCPU_NV],
    #[serde(default = "default_s_damp")]
    pub s_damp: [f32; TCPU_NS],
}

fn default_v_damp() -> [f32; TCPU_NV] {
    [1.0; TCPU_NV]
}

fn default_s_damp() -> [f32; TCPU_NS] {
    [0.5; TCPU_NS]
}

impl TcpuGenome {
    pub fn empty() -> Self {
        Self {
            ops: Vec::new(),
            v_damp: [1.0; TCPU_NV],
            s_damp: [0.5; TCPU_NS],
        }
    }

    pub fn mat_op_count(&self) -> usize {
        self.ops.iter().filter(|i| i.is_matrix_op()).count()
    }

    pub fn enforce_limits(&mut self) {
        for x in self.v_damp.iter_mut().chain(self.s_damp.iter_mut()) {
            *x = if x.is_finite() { x.clamp(-TCPU_F16_MAX, TCPU_F16_MAX) } else { 1.0 };
        }
        if self.ops.len() > TCPU_MAX_OPS {
            self.ops.truncate(TCPU_MAX_OPS);
        }
        let mut mat_n = 0usize;
        self.ops.retain_mut(|ins| {
            ins.sanitize();
            if ins.op == OP_NOP {
                return false;
            }
            if ins.is_matrix_op() {
                if mat_n >= TCPU_MAX_MAT_OPS {
                    return false;
                }
                mat_n += 1;
            }
            true
        });
    }

    pub fn random_founder(seed: u64, n_ops: usize, w_std: f32) -> Self {
        let mut rng = stream_rng(seed, 0);
        let target = n_ops.clamp(1, TCPU_MAX_OPS);
        let mut ops = Vec::with_capacity(target);
        let mut mat_n = 0usize;
        for _ in 0..target {
            let allow_m = mat_n < 4;
            let ins = TcpuInstr::random(&mut rng, allow_m, w_std);
            if ins.is_matrix_op() {
                mat_n += 1;
            }
            ops.push(ins);
        }
        let mut v_damp = [0.0f32; TCPU_NV];
        let mut s_damp = [0.0f32; TCPU_NS];
        for j in 0..TCPU_NV {
            v_damp[j] = rng.gen_range(0.5f32..2.5f32);
        }
        for j in 0..TCPU_NS {
            s_damp[j] = rng.gen_range(0.1f32..1.5f32);
        }
        let mut g = Self { ops, v_damp, s_damp };
        g.enforce_limits();
        g
    }

    pub fn pack_into(&self, dst_prog: &mut [u32]) -> i32 {
        debug_assert_eq!(dst_prog.len(), TCPU_PROG_U32);
        dst_prog[0] = pack2(self.v_damp[0], self.v_damp[1]);
        dst_prog[1] = pack2(self.v_damp[2], self.v_damp[3]);
        dst_prog[2] = pack2(self.s_damp[0], self.s_damp[1]);
        dst_prog[3] = pack2(self.s_damp[2], self.s_damp[3]);
        let n = self.ops.len().min(TCPU_MAX_OPS);
        for (pc, ins) in self.ops.iter().take(n).enumerate() {
            let off = TCPU_PROG_HDR_U32 + pc * TCPU_OP_U32;
            ins.pack_u32x16(&mut dst_prog[off..off + TCPU_OP_U32]);
        }
        for v in &mut dst_prog[TCPU_PROG_HDR_U32 + n * TCPU_OP_U32..] {
            *v = 0;
        }
        n as i32
    }

    /// Balanced neutral-network & Ohno gene-duplication mutation suite (ZERO log_sigma, ZERO annealing):
    /// 72% smooth continuous scale-free floats (sigma in [0.001, 0.50], no sign-flip shocks) |
    /// 4% exact-neutral gene duplication | 6% near-identity insert (w~N(0,0.05)) |
    /// 10% uniform delete (exact 1:1 grow:delete prevents neutral dead-intron bloat while allowing growth to 48 ops!) |
    /// 6% op/matrix switch | 2% move/reorder.
    pub fn mutate_birth<R: Rng + ?Sized>(&self, rng: &mut R) -> Self {
        let mut g = self.clone();
        if g.ops.is_empty() {
            g.ops.push(TcpuInstr::random(rng, true, 0.10));
            return g;
        }
        let r = rng.gen::<f32>();
        if r < 0.72 {
            // 72%: Smooth continuous parameter evolution (Fast-GA power-law k floats across ops + persistence)
            let k = sample_power_law_k(rng);
            for _ in 0..k {
                if rng.gen_ratio(1, 14) {
                    let j = rng.gen_range(0..(TCPU_NV + TCPU_NS));
                    if j < TCPU_NV {
                        g.v_damp[j] = (g.v_damp[j] + sample_scale_free_delta(rng)).clamp(-TCPU_F16_MAX, TCPU_F16_MAX);
                    } else {
                        g.s_damp[j - TCPU_NV] =
                            (g.s_damp[j - TCPU_NV] + sample_scale_free_delta(rng)).clamp(-TCPU_F16_MAX, TCPU_F16_MAX);
                    }
                } else {
                    let idx = rng.gen_range(0..g.ops.len());
                    g.ops[idx].mutate_one_float(rng);
                }
            }
        } else if r < 0.76 {
            // 4%: Function-preserving Ohno gene duplication (buffers mutations & gives a neutral copy to drift!)
            if g.ops.len() < TCPU_MAX_OPS {
                let idx = rng.gen_range(0..g.ops.len());
                if !g.ops[idx].is_matrix_op() || g.mat_op_count() < TCPU_MAX_MAT_OPS {
                    let mut dup = g.ops[idx];
                    if dup.op == OP_M_WRITE {
                        g.ops[idx].w[0] *= 0.5;
                        g.ops[idx].w[3] *= 0.5;
                        g.ops[idx].w[1] *= 0.70710678;
                        g.ops[idx].w[2] *= 0.70710678;
                        dup.w = g.ops[idx].w;
                    } else if dup.op == OP_S_DAMP || dup.op == OP_V_DAMP {
                        for j in 0..4 {
                            g.ops[idx].w[j] *= 0.70710678;
                        }
                        dup.w = g.ops[idx].w;
                    } else {
                        for j in 0..4 {
                            g.ops[idx].w[j] *= 0.5;
                        }
                        dup.w = g.ops[idx].w;
                    }
                    g.ops.insert(idx + 1, dup);
                } else {
                    g.ops[idx].mutate_one_float(rng);
                }
            } else {
                let idx = rng.gen_range(0..g.ops.len());
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.82 {
            // 6%: Near-identity residual instruction insertion (w ~ N(0, 0.05) -> smooth entry!)
            if g.ops.len() < TCPU_MAX_OPS {
                let allow_m = g.mat_op_count() < TCPU_MAX_MAT_OPS;
                let ins = TcpuInstr::random(rng, allow_m, 0.05);
                let pos = rng.gen_range(0..=g.ops.len());
                g.ops.insert(pos, ins);
            } else {
                let idx = rng.gen_range(0..g.ops.len());
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.92 {
            // 10%: Uniform random op deletion (1:1 with grow -> prevents dead-intron bloat on flat plateaus!)
            if g.ops.len() > 2 {
                let del = rng.gen_range(0..g.ops.len());
                g.ops.remove(del);
            } else {
                let idx = rng.gen_range(0..g.ops.len());
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.98 {
            // 6%: Op-switch / matrix-slot switch (gentle w ~ N(0, 0.05))
            let idx = rng.gen_range(0..g.ops.len());
            if g.ops[idx].is_matrix_op() && rng.gen::<bool>() {
                let delta = rng.gen_range(1..TCPU_K as u8);
                if g.ops[idx].op == OP_M_WRITE && rng.gen::<bool>() {
                    g.ops[idx].m_src = (g.ops[idx].m_src + delta) % (TCPU_K as u8);
                } else {
                    g.ops[idx].m_idx = (g.ops[idx].m_idx + delta) % (TCPU_K as u8);
                }
            } else {
                let was_mat = g.ops[idx].is_matrix_op();
                let allow_m = was_mat || g.mat_op_count() < TCPU_MAX_MAT_OPS;
                let max_op = if allow_m { N_OPCODES } else { OP_V_DOT };
                let old_op = g.ops[idx].op;
                let mut new_op = rng.gen_range(1..=max_op);
                if new_op == old_op {
                    new_op = (old_op % max_op) + 1;
                }
                g.ops[idx].op = new_op;
                for j in 0..4 {
                    g.ops[idx].w[j] = if rng.gen::<bool>() {
                        gauss_f32(rng) * 0.05
                    } else {
                        0.0
                    };
                }
                if new_op == OP_V_NL && g.ops[idx].g[0] == 0.0 && g.ops[idx].g[1] == 0.0 {
                    let pick = if rng.gen::<bool>() { 0 } else { 1 };
                    g.ops[idx].g[pick] = gauss_f32(rng) * 0.65;
                }
                if new_op == OP_M_READ && g.ops[idx].q[0] == 0.0 && g.ops[idx].q[1] == 0.0 {
                    let pick = if rng.gen::<bool>() { 0 } else { 1 };
                    g.ops[idx].q[pick] = gauss_f32(rng) * 0.65;
                }
                g.ops[idx].sanitize();
            }
        } else {
            // 2%: Instruction move / reorder
            if g.ops.len() >= 2 {
                let src = rng.gen_range(0..g.ops.len());
                let mut dst = rng.gen_range(0..(g.ops.len() - 1));
                if dst >= src {
                    dst += 1;
                }
                let ins = g.ops.remove(src);
                g.ops.insert(dst, ins);
            }
        }
        g.enforce_limits();
        g
    }

    pub fn recombine_and_mutate<R: Rng + ?Sized>(p1: &Self, p2: &Self, rng: &mut R) -> Self {
        let mut ops = Vec::with_capacity(TCPU_MAX_OPS);
        if p1.ops.is_empty() || p2.ops.is_empty() {
            ops = if p1.ops.is_empty() { p2.ops.clone() } else { p1.ops.clone() };
        } else if rng.gen::<bool>() {
            // Aligned instruction recombination (blends matching opcodes smoothly!)
            let n = p1.ops.len().max(p2.ops.len());
            for i in 0..n {
                match (p1.ops.get(i), p2.ops.get(i)) {
                    (Some(a), Some(b)) if a.op == b.op && a.m_idx == b.m_idx => {
                        let mut c = *a;
                        for j in 0..7 {
                            if rng.gen::<bool>() { c.p[j] = b.p[j]; }
                            if rng.gen::<bool>() { c.q[j] = b.q[j]; }
                            if rng.gen::<bool>() { c.g[j] = b.g[j]; }
                        }
                        for j in 0..4 {
                            if rng.gen::<bool>() { c.w[j] = b.w[j]; }
                        }
                        ops.push(c);
                    }
                    (Some(&a), Some(&b)) => ops.push(if rng.gen::<bool>() { a } else { b }),
                    (Some(&a), None) => { if rng.gen::<bool>() { ops.push(a); } }
                    (None, Some(&b)) => { if rng.gen::<bool>() { ops.push(b); } }
                    (None, None) => {}
                }
            }
        } else {
            // 1-point splice crossover
            let c1 = rng.gen_range(0..=p1.ops.len());
            let c2 = rng.gen_range(0..=p2.ops.len());
            ops.extend_from_slice(&p1.ops[..c1]);
            ops.extend_from_slice(&p2.ops[c2..]);
        }
        if ops.is_empty() {
            ops = p1.ops.clone();
        }
        let mut v_damp = p1.v_damp;
        let mut s_damp = p1.s_damp;
        for j in 0..TCPU_NV {
            if rng.gen::<bool>() { v_damp[j] = p2.v_damp[j]; }
        }
        for j in 0..TCPU_NS {
            if rng.gen::<bool>() { s_damp[j] = p2.s_damp[j]; }
        }
        let mut child = Self { ops, v_damp, s_damp };
        child.enforce_limits();
        child.mutate_birth(rng)
    }

    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "TensorCPU v3 Soft-Wired B_24 Program (len={}, mat_ops={}):\n",
            self.ops.len(),
            self.mat_op_count()
        ));
        out.push_str(&format!(
            "  keep: V=[{:.2}, {:.2}, {:.2}, {:.2}] S=[{:.2}, {:.2}, {:.2}, {:.2}]\n",
            cauchy_damp_f32(q16(self.v_damp[0])),
            cauchy_damp_f32(q16(self.v_damp[1])),
            cauchy_damp_f32(q16(self.v_damp[2])),
            cauchy_damp_f32(q16(self.v_damp[3])),
            cauchy_damp_f32(q16(self.s_damp[0])),
            cauchy_damp_f32(q16(self.s_damp[1])),
            cauchy_damp_f32(q16(self.s_damp[2])),
            cauchy_damp_f32(q16(self.s_damp[3])),
        ));
        for (pc, ins) in self.ops.iter().enumerate() {
            out.push_str(&format!("  {:2}: {}\n", pc, ins.format_asm()));
        }
        out
    }
}

fn fro(xs: &[f32]) -> f64 {
    xs.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

/// Exact FP16-quantized CPU parity oracle matching `kernels/hc_tcpu.hip` (v3 + CleanRL Welford norm).
#[derive(Clone, Debug)]
pub struct TcpuState {
    pub life_seed: u64,
    pub m: [[f32; TCPU_W * TCPU_W]; TCPU_K],
    pub m0: [[f32; TCPU_W * TCPU_W]; TCPU_K],
    pub v: [[f32; TCPU_W]; TCPU_NV],
    pub s: [f32; TCPU_NS],
    pub obs_mean: [f32; HC_OBS_DIM],
    pub obs_var: [f32; HC_OBS_DIM],
    pub obs_count: f32,
    pub rew_msq: f32,
    pub rew_count: f32,
    pub steps_done: u64,
}

impl TcpuState {
    pub fn new(life_seed: u64) -> Self {
        let mut st = Self {
            life_seed,
            m: [[0.0; TCPU_W * TCPU_W]; TCPU_K],
            m0: [[0.0; TCPU_W * TCPU_W]; TCPU_K],
            v: [[0.0; TCPU_W]; TCPU_NV],
            s: [0.0; TCPU_NS],
            obs_mean: [0.0; HC_OBS_DIM],
            obs_var: [1.0; HC_OBS_DIM],
            obs_count: TCPU_RMS_COUNT_INIT,
            rew_msq: 1.0,
            rew_count: TCPU_REW_COUNT_INIT,
            steps_done: 0,
        };
        st.reset(life_seed);
        st
    }

    fn reset_norms(&mut self) {
        self.obs_mean = [0.0; HC_OBS_DIM];
        self.obs_var = [1.0; HC_OBS_DIM];
        self.obs_count = TCPU_RMS_COUNT_INIT;
        self.rew_msq = 1.0;
        self.rew_count = TCPU_REW_COUNT_INIT;
        self.steps_done = 0;
    }

    pub fn reset(&mut self, life_seed: u64) {
        self.life_seed = life_seed;
        for k in 0..TCPU_K {
            for idx in 0..(TCPU_W * TCPU_W) {
                let val = q16(det_gauss_weight(life_seed, k as u32, idx as u32, TCPU_INIT_SCALE));
                self.m[k][idx] = val;
                self.m0[k][idx] = val;
            }
        }
        self.v = [[0.0; TCPU_W]; TCPU_NV];
        self.s = [0.0; TCPU_NS];
        self.reset_norms();
    }

    pub fn zero_ram(&mut self) {
        self.m = [[0.0; TCPU_W * TCPU_W]; TCPU_K];
        self.m0 = [[0.0; TCPU_W * TCPU_W]; TCPU_K];
        self.v = [[0.0; TCPU_W]; TCPU_NV];
        self.s = [0.0; TCPU_NS];
        self.reset_norms();
    }

    /// `[||M||_F, ||M - M_0||_F, ||V||_F, ||S||_2]`
    pub fn norms(&self) -> [f64; 4] {
        let mut m2 = 0.0f64;
        let mut d2 = 0.0f64;
        for k in 0..TCPU_K {
            for i in 0..(TCPU_W * TCPU_W) {
                let a = self.m[k][i] as f64;
                let b = self.m0[k][i] as f64;
                m2 += a * a;
                d2 += (a - b) * (a - b);
            }
        }
        let v2: f64 = self.v.iter().flat_map(|r| r.iter()).map(|&x| (x as f64) * (x as f64)).sum();
        [m2.sqrt(), d2.sqrt(), v2.sqrt(), fro(&self.s)]
    }

    /// `[max_rank(M_k)/24, max_motor_rank(M_k)/6, n_changed_M/2, max_drift_M]`
    pub fn ranks(&self) -> [f64; 4] {
        let mut max_rk = 0.0f64;
        let mut max_act_rk = 0.0f64;
        let mut changed = 0usize;
        let mut max_drift = 0.0f64;
        for k in 0..TCPU_K {
            let drift: f64 = self.m[k]
                .iter()
                .zip(self.m0[k].iter())
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            if drift > 1e-2 {
                changed += 1;
                max_drift = max_drift.max(drift);
                let rk = participation_rank_rows(&self.m[k], 0, TCPU_W, TCPU_W);
                let act_rk = participation_rank_rows(&self.m[k], 17, HC_ACT_DIM, TCPU_W);
                max_rk = max_rk.max(rk);
                max_act_rk = max_act_rk.max(act_rk);
            }
        }
        if changed == 0 {
            max_rk = participation_rank_rows(&self.m[0], 0, TCPU_W, TCPU_W);
            max_act_rk = participation_rank_rows(&self.m[0], 17, HC_ACT_DIM, TCPU_W);
        }
        [max_rk, max_act_rk, changed as f64, max_drift]
    }

    #[inline]
    fn dot_s7(&self, c: &[f32; 7], rew_sq: f32, done_p: f32) -> f32 {
        q16(c[0]) * self.s[0]
            + q16(c[1]) * self.s[1]
            + q16(c[2]) * self.s[2]
            + q16(c[3]) * self.s[3]
            + q16(c[4]) * rew_sq
            + q16(c[5]) * done_p
            + q16(c[6])
    }

    #[inline]
    fn mix_v6(&self, c: &[f32; 7], i16: &[f32; TCPU_W], z16: &[f32; TCPU_W]) -> [f32; TCPU_W] {
        let k0 = q16(c[0]);
        let k1 = q16(c[1]);
        let k2 = q16(c[2]);
        let k3 = q16(c[3]);
        let k4 = q16(c[4]);
        let k5 = q16(c[5]);
        let mut out = [0.0f32; TCPU_W];
        for j in 0..TCPU_W {
            let mut acc = q16(k0 * self.v[0][j]);
            acc = q16(acc + q16(k1 * self.v[1][j]));
            acc = q16(acc + q16(k2 * self.v[2][j]));
            acc = q16(acc + q16(k3 * self.v[3][j]));
            acc = q16(acc + q16(k4 * i16[j]));
            if k5 != 0.0 {
                acc = q16(acc + q16(k5 * z16[j]));
            }
            out[j] = acc;
        }
        out
    }

    #[inline]
    fn scatter_v4(&mut self, tmp: &[f32; TCPU_W], w: &[f32; 4]) {
        for d in 0..TCPU_NV {
            if w[d] == 0.0 {
                continue;
            }
            let wd = q16(w[d]);
            for j in 0..TCPU_W {
                self.v[d][j] = q16(self.v[d][j] + q16(wd * tmp[j]));
            }
        }
    }

    #[inline]
    fn norm_obs_welford(&mut self, raw_obs: &[f32]) -> [f32; TCPU_W] {
        let count = self.obs_count;
        let total = count + 1.0;
        let mut i16 = [0.0f32; TCPU_W];
        for j in 0..HC_OBS_DIM {
            let x = raw_obs[j];
            let delta = x - self.obs_mean[j];
            let m_new = self.obs_mean[j] + delta / total;
            let v_new = ((self.obs_var[j] * count + delta * delta * count / total) / total).max(0.0);
            self.obs_mean[j] = m_new;
            self.obs_var[j] = v_new;
            let n = ((x - m_new) / (v_new + TCPU_RMS_EPS).sqrt()).clamp(-TCPU_RMS_CLIP, TCPU_RMS_CLIP);
            i16[j] = q16(n);
        }
        self.obs_count = total;
        i16[23] = 1.0;
        i16
    }

    #[inline]
    fn norm_rew_welford(&mut self, eff_rew: f32) -> f32 {
        let count = self.rew_count;
        let total = count + 1.0;
        self.rew_msq = ((self.rew_msq * count + eff_rew * eff_rew) / total).max(0.0);
        self.rew_count = total;
        (eff_rew / (self.rew_msq + TCPU_RMS_EPS).sqrt()).clamp(-TCPU_RMS_CLIP, TCPU_RMS_CLIP)
    }

    pub fn step(
        &mut self,
        genome: &TcpuGenome,
        inp: &[f32; TCPU_W],
        prev_rew: f32,
        done_pulse: f32,
    ) -> Option<[f32; HC_ACT_DIM]> {
        self.step_ex(genome, inp, prev_rew, done_pulse, false, false)
    }

    pub fn step_ex(
        &mut self,
        genome: &TcpuGenome,
        inp: &[f32; TCPU_W],
        prev_rew: f32,
        done_pulse: f32,
        freeze_ram: bool,
        zero_obs: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        let i16 = if zero_obs {
            let mut z = [0.0f32; TCPU_W];
            z[23] = 1.0;
            z
        } else {
            self.norm_obs_welford(&inp[..HC_OBS_DIM])
        };
        let rew_norm = if self.steps_done > 0 {
            self.norm_rew_welford(prev_rew)
        } else {
            0.0
        };
        let z16 = det_step_z(self.life_seed, self.steps_done);
        let out = self.step_raw_normalized(genome, &i16, &z16, rew_norm, done_pulse, freeze_ram);
        self.steps_done += 1;
        out
    }

    /// Execute one VM step on already-normalized `i16`, `z16`, and `rew_norm` (used for exact B_24 core equivariance tests).
    pub fn step_raw_normalized(
        &mut self,
        genome: &TcpuGenome,
        i16: &[f32; TCPU_W],
        z16: &[f32; TCPU_W],
        rew_norm: f32,
        done_pulse: f32,
        freeze_ram: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        for ins in genome.ops.iter().take(TCPU_MAX_OPS) {
            let w = [q16(ins.w[0]), q16(ins.w[1]), q16(ins.w[2]), q16(ins.w[3])];
            let m_idx = (ins.m_idx as usize) % TCPU_K;
            let m_src = (ins.m_src as usize) % TCPU_K;
            match ins.op {
                OP_S_BILIN => {
                    let pv = self.dot_s7(&ins.p, rew_norm, done_pulse);
                    let qv = self.dot_s7(&ins.q, rew_norm, done_pulse);
                    let pq = pv * qv;
                    for d in 0..TCPU_NS {
                        self.s[d] += w[d] * pq;
                    }
                }
                OP_S_DAMP => {
                    let gv = self.dot_s7(&ins.g, rew_norm, done_pulse);
                    for d in 0..TCPU_NS {
                        self.s[d] *= cauchy_damp_f32(w[d] * gv);
                    }
                }
                OP_V_LIN => {
                    let gv = self.dot_s7(&ins.g, rew_norm, done_pulse);
                    let x = self.mix_v6(&ins.p, i16, z16);
                    let ws = [w[0] * gv, w[1] * gv, w[2] * gv, w[3] * gv];
                    self.scatter_v4(&x, &ws);
                }
                OP_V_NL => {
                    let x = self.mix_v6(&ins.p, i16, z16);
                    let y = self.mix_v6(&ins.q, i16, z16);
                    let g0 = q16(ins.g[0]);
                    let g1 = q16(ins.g[1]);
                    let mut tmp = [0.0f32; TCPU_W];
                    for j in 0..TCPU_W {
                        let y2 = q16(y[j] * y[j]);
                        let num = q16(g0 + q16(g1 * y2));
                        let den = q16(1.0 + y2);
                        tmp[j] = q16(x[j] * q16(num / den));
                    }
                    self.scatter_v4(&tmp, &w);
                }
                OP_V_DAMP => {
                    let gv = self.dot_s7(&ins.g, rew_norm, done_pulse);
                    for d in 0..TCPU_NV {
                        if w[d] == 0.0 {
                            continue;
                        }
                        let dg = q16(cauchy_damp_f32(w[d] * gv));
                        for j in 0..TCPU_W {
                            self.v[d][j] = q16(dg * self.v[d][j]);
                        }
                    }
                }
                OP_V_NORM => {
                    let x = self.mix_v6(&ins.p, i16, z16);
                    let mut de = 0.0f32;
                    let mut do_ = 0.0f32;
                    for j in 0..12 {
                        de = q16(de + q16(x[2 * j] * x[2 * j]));
                        do_ = q16(do_ + q16(x[2 * j + 1] * x[2 * j + 1]));
                    }
                    let inv_n = q16(1.0 / (((de + do_) * (1.0 / 24.0)).max(0.0) + 0.01).sqrt());
                    let mut nx = [0.0f32; TCPU_W];
                    for j in 0..TCPU_W {
                        nx[j] = q16(inv_n * x[j]);
                    }
                    self.scatter_v4(&nx, &w);
                }
                OP_V_DOT => {
                    let x = self.mix_v6(&ins.p, i16, z16);
                    let y = self.mix_v6(&ins.q, i16, z16);
                    let mut de = 0.0f32;
                    let mut do_ = 0.0f32;
                    for j in 0..12 {
                        de = q16(de + q16(x[2 * j] * y[2 * j]));
                        do_ = q16(do_ + q16(x[2 * j + 1] * y[2 * j + 1]));
                    }
                    let dt_v = (de + do_) * (1.0 / 24.0);
                    for d in 0..TCPU_NS {
                        self.s[d] += w[d] * dt_v;
                    }
                }
                OP_M_READ => {
                    let qa = q16(ins.q[0]);
                    let qb = q16(ins.q[1]);
                    let do_f = qa != 0.0;
                    let do_t = qb != 0.0;
                    if (do_f || do_t) && (w[0] != 0.0 || w[1] != 0.0 || w[2] != 0.0 || w[3] != 0.0) {
                        let x = self.mix_v6(&ins.p, i16, z16);
                        let mk = &self.m[m_idx];
                        let mut yt = [0.0f32; TCPU_W];
                        let mut yf = [0.0f32; TCPU_W];
                        for r in 0..TCPU_W {
                            let base = r * TCPU_W;
                            if do_f {
                                let mut de = 0.0f32;
                                let mut do_ = 0.0f32;
                                for j in 0..12 {
                                    de = q16(de + q16(mk[base + 2 * j] * x[2 * j]));
                                    do_ = q16(do_ + q16(mk[base + 2 * j + 1] * x[2 * j + 1]));
                                }
                                yf[r] = q16(qa * (de + do_));
                            }
                            if do_t {
                                let sr = q16(qb * x[r]);
                                for j in 0..TCPU_W {
                                    yt[j] = q16(yt[j] + q16(sr * mk[base + j]));
                                }
                            }
                        }
                        if do_f {
                            for j in 0..TCPU_W {
                                yt[j] = q16(yt[j] + yf[j]);
                            }
                        }
                        self.scatter_v4(&yt, &w);
                    }
                }
                OP_M_WRITE => {
                    if !freeze_ram && (w[0] != 0.0 || w[1] != 0.0 || w[2] != 0.0 || w[3] != 0.0) {
                        let gv = self.dot_s7(&ins.g, rew_norm, done_pulse);
                        let dg = q16(cauchy_damp_f32(0.05 * w[1]) * cauchy_damp_f32(0.05 * w[2] * gv));
                        let sc_out = 0.05 * w[0] * gv;
                        let sc_mix = q16(0.05 * w[3] * gv);
                        let a_s = q16(ins.q[6]);
                        let do_out = w[0] != 0.0;
                        let do_mix = w[3] != 0.0;
                        let do_adapt = a_s != 0.0 && (do_out || do_mix);
                        let u = if do_out { self.mix_v6(&ins.p, i16, z16) } else { [0.0; TCPU_W] };
                        let v = if do_out { self.mix_v6(&ins.q, i16, z16) } else { [0.0; TCPU_W] };
                        let src_mat = self.m[m_src];
                        let md = &mut self.m[m_idx];
                        for r in 0..TCPU_W {
                            let sr = if do_out { q16(sc_out * u[r]) } else { 0.0 };
                            let base = r * TCPU_W;
                            for j in 0..TCPU_W {
                                let mut upd = 0.0f32;
                                if do_out {
                                    upd = q16(upd + q16(sr * v[j]));
                                }
                                if do_mix {
                                    upd = q16(upd + q16(sc_mix * src_mat[base + j]));
                                }
                                if do_adapt {
                                    let am = q16(a_s * src_mat[base + j]);
                                    let den = q16(1.0 + q16(am * am));
                                    upd = q16(upd / den);
                                }
                                md[base + j] = q16(q16(dg * md[base + j]) + upd);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if !self.s.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut act = [0.0f32; HC_ACT_DIM];
        for k in 0..HC_ACT_DIM {
            let v = self.v[0][17 + k];
            if !v.is_finite() {
                return None;
            }
            act[k] = v.clamp(-1.0, 1.0);
        }
        for d in 0..TCPU_NS {
            self.s[d] *= cauchy_damp_f32(q16(genome.s_damp[d]));
        }
        for d in 0..TCPU_NV {
            let vk = cauchy_damp_f32(q16(genome.v_damp[d]));
            if vk == 1.0 {
                continue;
            }
            let vk16 = q16(vk);
            for j in 0..TCPU_W {
                self.v[d][j] = q16(vk16 * self.v[d][j]);
            }
        }
        Some(act)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcpuEvalMode {
    Normal = 0,
    FreezeRam = 1,
    FreezeRamAfterEp1 = 2,
    ZeroRam = 3,
    ZeroReward = 4,
    NegatedReward = 5,
    ZeroObs = 6,
    ResetEachEpisode = 7,
}

thread_local! {
    static TL_TCPU_ENV: RefCell<Option<(usize, HcEnv)>> = const { RefCell::new(None) };
}

pub fn eval_tcpu_real_mujoco_seeded(
    model: &Arc<HcModel>,
    genome: &TcpuGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    ep_len: usize,
    mode: TcpuEvalMode,
) -> (Vec<f64>, [f64; 4], [f64; 4]) {
    let model_ptr = Arc::as_ptr(model) as usize;
    TL_TCPU_ENV.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().map(|(p, _)| *p) != Some(model_ptr) {
            *slot = Some((model_ptr, HcEnv::new(Arc::clone(model))));
        }
        let env = &mut slot.as_mut().unwrap().1;
        let mut st = TcpuState::new(life_seed);
        if mode == TcpuEvalMode::ZeroRam {
            st.zero_ram();
        }
        let mut diverged = false;
        let mut ep_returns = Vec::with_capacity(resets.len());
        let mut prev_rew = 0.0f64;
        for (ep, rn) in resets.iter().enumerate() {
            if ep > 0 && mode == TcpuEvalMode::ResetEachEpisode {
                st.reset(life_seed);
                prev_rew = 0.0;
                diverged = false;
            }
            if diverged {
                ep_returns.push(-100.0);
                continue;
            }
            let freeze_ram = matches!(mode, TcpuEvalMode::FreezeRam | TcpuEvalMode::ZeroRam)
                || (mode == TcpuEvalMode::FreezeRamAfterEp1 && ep >= 1);
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;
            for _ in 0..ep_len {
                let eff_rew = match mode {
                    TcpuEvalMode::ZeroReward => 0.0f32,
                    TcpuEvalMode::NegatedReward => -(prev_rew as f32),
                    _ => prev_rew as f32,
                };
                let mut inp = [0.0f32; TCPU_W];
                if mode != TcpuEvalMode::ZeroObs {
                    for i in 0..HC_OBS_DIM {
                        inp[i] = obs_d[i] as f32;
                    }
                }
                inp[23] = 1.0;
                let Some(act_f) = st.step_ex(
                    genome,
                    &inp,
                    eff_rew,
                    done_pulse,
                    freeze_ram,
                    mode == TcpuEvalMode::ZeroObs,
                ) else {
                    diverged = true;
                    ep_ret = -100.0;
                    break;
                };
                done_pulse = 0.0;
                let mut act = [0.0f64; HC_ACT_DIM];
                for k in 0..HC_ACT_DIM {
                    act[k] = act_f[k] as f64;
                }
                let (next_obs, rew) = env.step(&act);
                if !rew.is_finite() {
                    diverged = true;
                    ep_ret = -100.0;
                    break;
                }
                obs_d = next_obs;
                prev_rew = rew;
                ep_ret += rew;
            }
            ep_returns.push(ep_ret);
        }
        (ep_returns, st.norms(), st.ranks())
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TcpuAuditReport {
    pub mean_return: f64,
    pub ep1_return: f64,
    pub ep5_return: f64,
    pub ep_last_return: f64,
    pub within_life_gain: f64,
    pub freeze_ram_return: f64,
    pub freeze_ep1_return: f64,
    pub zero_ram_return: f64,
    pub ram_transfer_gain: f64,
    pub rew_ablation_gain: f64,
    pub opp_rew_gap: f64,
    pub memory_ablation_gain: f64,
    pub sensory_obs_gap: f64,
    pub final_norms: [f64; 4], // [||M||, ||M-M0||, ||V||, ||S||]
    pub final_ranks: [f64; 4], // [max_rk(M)/24, max_act_rk/6, changed_M/2, max_drift]
}

pub fn audit_tcpu_on_real_mujoco(
    model: &Arc<HcModel>,
    genome: &TcpuGenome,
    resets_per_life: &[Vec<ResetNoise>],
    life_seeds: &[u64],
    ep_len: usize,
    run_ablations: bool,
) -> TcpuAuditReport {
    let n_lives = resets_per_life.len().max(1);
    let n_eps = resets_per_life[0].len().max(1);
    let run_mode = |m: TcpuEvalMode| -> (Vec<Vec<f64>>, [f64; 4], [f64; 4]) {
        let rows: Vec<(Vec<f64>, [f64; 4], [f64; 4])> = (0..n_lives)
            .into_par_iter()
            .map(|li| {
                eval_tcpu_real_mujoco_seeded(
                    model,
                    genome,
                    &resets_per_life[li],
                    life_seeds[li],
                    ep_len,
                    m,
                )
            })
            .collect();
        let mut avg_n = [0.0; 4];
        let mut avg_r = [0.0; 4];
        for (_, n, r) in &rows {
            for k in 0..4 {
                avg_n[k] += n[k] / (n_lives as f64);
                avg_r[k] += r[k] / (n_lives as f64);
            }
        }
        (rows.into_iter().map(|(x, _, _)| x).collect(), avg_n, avg_r)
    };
    let (norm, final_norms, final_ranks) = run_mode(TcpuEvalMode::Normal);
    let mean_all = |rows: &[Vec<f64>]| -> f64 {
        rows.iter()
            .map(|r| r.iter().sum::<f64>() / (r.len() as f64))
            .sum::<f64>()
            / (rows.len() as f64)
    };
    let mean_ep = |rows: &[Vec<f64>], e: usize| -> f64 {
        rows.iter()
            .map(|r| r[e.min(r.len() - 1)])
            .sum::<f64>()
            / (rows.len() as f64)
    };
    let mean_future = |rows: &[Vec<f64>]| -> f64 {
        let start = if n_eps > 1 { 1 } else { 0 };
        rows.iter()
            .map(|r| {
                let sl = &r[start..];
                sl.iter().sum::<f64>() / (sl.len().max(1) as f64)
            })
            .sum::<f64>()
            / (rows.len() as f64)
    };

    let mean_return = mean_all(&norm);
    let ep1 = mean_ep(&norm, 0);
    let ep5 = mean_ep(&norm, 4.min(n_eps - 1));
    let ep_last = mean_ep(&norm, n_eps - 1);

    let (fr, fe1, zr, tg, ra, or, ma, og) = if run_ablations {
        let (fram, _, _) = run_mode(TcpuEvalMode::FreezeRam);
        let (fep1, _, _) = run_mode(TcpuEvalMode::FreezeRamAfterEp1);
        let (zram, _, _) = run_mode(TcpuEvalMode::ZeroRam);
        let (zrew, _, _) = run_mode(TcpuEvalMode::ZeroReward);
        let (nrew, _, _) = run_mode(TcpuEvalMode::NegatedReward);
        let (rst, _, _) = run_mode(TcpuEvalMode::ResetEachEpisode);
        let (zobs, _, _) = run_mode(TcpuEvalMode::ZeroObs);
        let fr_v = mean_all(&fram);
        let fe1_v = mean_future(&fep1);
        let zr_v = mean_future(&zram);
        (
            fr_v,
            fe1_v,
            zr_v,
            fe1_v - zr_v,
            ep_last - mean_ep(&zrew, n_eps - 1),
            ep_last - mean_ep(&nrew, n_eps - 1),
            ep_last - mean_ep(&rst, n_eps - 1),
            ep_last - mean_ep(&zobs, n_eps - 1),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    TcpuAuditReport {
        mean_return,
        ep1_return: ep1,
        ep5_return: ep5,
        ep_last_return: ep_last,
        within_life_gain: ep_last - ep1,
        freeze_ram_return: fr,
        freeze_ep1_return: fe1,
        zero_ram_return: zr,
        ram_transfer_gain: tg,
        rew_ablation_gain: ra,
        opp_rew_gap: or,
        memory_ablation_gain: ma,
        sensory_obs_gap: og,
        final_norms,
        final_ranks,
    }
}

// ============================================================================
// Bare-Metal RDNA 4 Full-SIMD L3-Resident W32-L3 Evaluator (`TensorCPU v4`)
//   1 wave32 = 32 unseen M_0 lives (1 lane/life -> 100% SIMD ART-v3 physics!)
//   Chunks of <= 512 waves (16,384L) keep M[0..1] + Welford (38.25 MiB) 100%
//   inside RX 9070 XT's 64 MiB L3 Infinity Cache; V[0..3] & S[0..3] in VGPRs!
// ============================================================================

const HC_TCPU_HIP_SRC: &str = include_str!("../kernels/hc_tcpu.hip");

pub struct HipTcpuEvaluator {
    _module: HipModule,
    stream: HipStream,
    k_evolve: HipFunction,
    k_ablation: HipFunction,
    max_orgs: usize,
    max_lives: usize,
    max_eps: usize,
    max_reset_slots: usize,
    d_prog: HipBuffer<u32>,
    d_nops: HipBuffer<i32>,
    d_life_seeds: HipBuffer<u64>,
    d_reset_qpos: HipBuffer<f32>,
    d_reset_qvel: HipBuffer<f32>,
    d_reset_stride: HipBuffer<i32>,
    d_mem_l3: HipBuffer<u32>,
    d_out: HipBuffer<f32>,
    h_prog: Vec<u32>,
    h_nops: Vec<i32>,
    h_life_seeds: Vec<u64>,
    h_reset_stride: Vec<i32>,
    h_rqpos: Vec<f32>,
    h_rqvel: Vec<f32>,
    h_out: Vec<f32>,
}

impl HipTcpuEvaluator {
    pub fn new(
        max_orgs: usize,
        max_lives: usize,
        max_eps: usize,
        max_reset_slots: usize,
        arch: &str,
    ) -> Result<Self, String> {
        hip_init_device(0)?;
        let module = HipModule::compile_and_load(HC_TCPU_HIP_SRC, "hc_tcpu.hip", arch)?;
        let k_evolve = module.get_function("hc_tcpu_evolve_kernel")?;
        let k_ablation = module.get_function("hc_tcpu_ablation_kernel")?;
        let stream = HipStream::new()?;

        let l3_waves = max_lives.div_ceil(32).max(1).min(TCPU_L3_CHUNK_WAVES);
        let mem_u32s = l3_waves * TCPU_L3_U4_PER_LIFE * 32 * 4;
        let reset_cap = max_reset_slots.max(1) * max_eps.max(1) * 9;
        let prog_u32s = max_orgs * TCPU_PROG_U32;

        Ok(Self {
            _module: module,
            stream,
            k_evolve,
            k_ablation,
            max_orgs,
            max_lives,
            max_eps,
            max_reset_slots: max_reset_slots.max(1),
            d_prog: HipBuffer::alloc(prog_u32s)?,
            d_nops: HipBuffer::alloc(max_orgs)?,
            d_life_seeds: HipBuffer::alloc(max_lives)?,
            d_reset_qpos: HipBuffer::alloc(reset_cap)?,
            d_reset_qvel: HipBuffer::alloc(reset_cap)?,
            d_reset_stride: HipBuffer::alloc(max_lives)?,
            d_mem_l3: HipBuffer::alloc(mem_u32s)?,
            d_out: HipBuffer::alloc(max_lives * max_eps)?,
            h_prog: vec![0u32; prog_u32s],
            h_nops: vec![0i32; max_orgs],
            h_life_seeds: vec![0u64; max_lives],
            h_reset_stride: vec![0i32; max_lives],
            h_rqpos: vec![0.0f32; reset_cap],
            h_rqvel: vec![0.0f32; reset_cap],
            h_out: vec![0.0f32; max_lives * max_eps],
        })
    }

    pub fn eval_population_wave_flat(
        &mut self,
        pop: &[TcpuGenome],
        resets_per_slot: &[Vec<ResetNoise>],
        life_seeds_per_slot: &[u64],
        ep_len: usize,
        pgs_iters: usize,
    ) -> Result<&[f32], String> {
        let n_orgs = pop.len();
        let lives_per_org = resets_per_slot.len();
        assert!(
            lives_per_org >= 32 && lives_per_org % 32 == 0,
            "W32-L3 wave-uniform evolve requires lives_per_org to be a positive multiple of 32, got {lives_per_org}"
        );
        let eps = resets_per_slot.first().map(|v| v.len()).unwrap_or(0);
        let b_lives = n_orgs * lives_per_org;
        assert_eq!(life_seeds_per_slot.len(), lives_per_org);
        assert!(n_orgs <= self.max_orgs && b_lives <= self.max_lives);
        assert!(eps <= self.max_eps && lives_per_org <= self.max_reset_slots);
        if b_lives == 0 || eps == 0 {
            return Ok(&self.h_out[..0]);
        }

        let stride_u32 = TCPU_PROG_U32;
        for (i, g) in pop.iter().enumerate() {
            let n = g.pack_into(&mut self.h_prog[i * stride_u32..(i + 1) * stride_u32]);
            self.h_nops[i] = n;
        }
        let mut r_idx = 0usize;
        for slot in resets_per_slot {
            assert_eq!(slot.len(), eps);
            for rn in slot {
                for k in 0..9 {
                    self.h_rqpos[r_idx] = rn.qpos[k] as f32;
                    self.h_rqvel[r_idx] = rn.qvel[k] as f32;
                    r_idx += 1;
                }
            }
        }
        for i in 0..n_orgs {
            for l in 0..lives_per_org {
                let lid = i * lives_per_org + l;
                self.h_life_seeds[lid] = life_seeds_per_slot[l];
                self.h_reset_stride[lid] = (l * eps) as i32;
            }
        }

        self.d_prog.copy_prefix_from_slice(&self.h_prog[..n_orgs * stride_u32])?;
        self.d_nops.copy_prefix_from_slice(&self.h_nops[..n_orgs])?;
        self.d_life_seeds.copy_prefix_from_slice(&self.h_life_seeds[..b_lives])?;
        self.d_reset_stride.copy_prefix_from_slice(&self.h_reset_stride[..b_lives])?;
        self.d_reset_qpos.copy_prefix_from_slice(&self.h_rqpos[..r_idx])?;
        self.d_reset_qvel.copy_prefix_from_slice(&self.h_rqvel[..r_idx])?;

        // Dispatch in L3-resident chunks of <= 512 waves (16,384 lives = 38.25 MiB << 64 MiB L3!)
        let total_waves = b_lives / 32;
        let mut p_pr = self.d_prog.as_raw();
        let mut p_no = self.d_nops.as_raw();
        let mut p_seeds = self.d_life_seeds.as_raw();
        let mut p_qp = self.d_reset_qpos.as_raw();
        let mut p_qv = self.d_reset_qvel.as_raw();
        let mut p_st = self.d_reset_stride.as_raw();
        let mut p_mem = self.d_mem_l3.as_raw();
        let mut p_out = self.d_out.as_raw();
        let mut c_b = b_lives as i32;
        let mut c_l = lives_per_org as i32;
        let mut c_e = eps as i32;
        let mut c_t = ep_len as i32;
        let mut c_p = pgs_iters as i32;

        let mut w_off = 0usize;
        while w_off < total_waves {
            let cw = (total_waves - w_off).min(TCPU_L3_CHUNK_WAVES);
            let mut c_woff = w_off as i32;
            let mut ev_params: [*mut c_void; 14] = [
                &mut p_pr as *mut _ as *mut c_void,
                &mut p_no as *mut _ as *mut c_void,
                &mut p_seeds as *mut _ as *mut c_void,
                &mut p_qp as *mut _ as *mut c_void,
                &mut p_qv as *mut _ as *mut c_void,
                &mut p_st as *mut _ as *mut c_void,
                &mut p_mem as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut c_woff as *mut _ as *mut c_void,
                &mut c_b as *mut _ as *mut c_void,
                &mut c_l as *mut _ as *mut c_void,
                &mut c_e as *mut _ as *mut c_void,
                &mut c_t as *mut _ as *mut c_void,
                &mut c_p as *mut _ as *mut c_void,
            ];
            unsafe {
                self.k_evolve.launch_on_stream(
                    (cw as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    self.stream.raw(),
                    &mut ev_params,
                )?;
            }
            w_off += cw;
        }
        self.stream.sync()?;

        let out_n = b_lives * eps;
        let raw_out = self.d_out.copy_to_vec()?;
        self.h_out[..out_n].copy_from_slice(&raw_out[..out_n]);
        Ok(&self.h_out[..out_n])
    }

    pub fn eval_population_mode(
        &mut self,
        pop: &[TcpuGenome],
        resets: &[ResetNoise],
        life_seed: u64,
        ep_len: usize,
        pgs_iters: usize,
        mode: TcpuEvalMode,
    ) -> Result<Vec<Vec<f32>>, String> {
        let n_orgs = pop.len();
        let eps = resets.len();
        assert!(n_orgs <= self.max_orgs && n_orgs <= self.max_lives && eps <= self.max_eps);
        let total_waves = n_orgs.div_ceil(32);

        let stride_u32 = TCPU_PROG_U32;
        for (i, g) in pop.iter().enumerate() {
            let n = g.pack_into(&mut self.h_prog[i * stride_u32..(i + 1) * stride_u32]);
            self.h_nops[i] = n;
            self.h_life_seeds[i] = life_seed;
            self.h_reset_stride[i] = 0;
        }
        let mut r_idx = 0usize;
        for rn in resets {
            for k in 0..9 {
                self.h_rqpos[r_idx] = rn.qpos[k] as f32;
                self.h_rqvel[r_idx] = rn.qvel[k] as f32;
                r_idx += 1;
            }
        }

        self.d_prog.copy_prefix_from_slice(&self.h_prog[..n_orgs * stride_u32])?;
        self.d_nops.copy_prefix_from_slice(&self.h_nops[..n_orgs])?;
        self.d_life_seeds.copy_prefix_from_slice(&self.h_life_seeds[..n_orgs])?;
        self.d_reset_stride.copy_prefix_from_slice(&self.h_reset_stride[..n_orgs])?;
        self.d_reset_qpos.copy_prefix_from_slice(&self.h_rqpos[..r_idx])?;
        self.d_reset_qvel.copy_prefix_from_slice(&self.h_rqvel[..r_idx])?;

        let mut p_pr = self.d_prog.as_raw();
        let mut p_no = self.d_nops.as_raw();
        let mut p_seeds = self.d_life_seeds.as_raw();
        let mut p_qp = self.d_reset_qpos.as_raw();
        let mut p_qv = self.d_reset_qvel.as_raw();
        let mut p_st = self.d_reset_stride.as_raw();
        let mut p_mem = self.d_mem_l3.as_raw();
        let mut p_out = self.d_out.as_raw();
        let mut c_b = n_orgs as i32;
        let mut c_l = 1i32;
        let mut c_e = eps as i32;
        let mut c_t = ep_len as i32;
        let mut c_p = pgs_iters as i32;
        let mut c_mode = mode as i32;

        let mut w_off = 0usize;
        while w_off < total_waves {
            let cw = (total_waves - w_off).min(TCPU_L3_CHUNK_WAVES);
            let mut c_woff = w_off as i32;
            let mut abl_params: [*mut c_void; 15] = [
                &mut p_pr as *mut _ as *mut c_void,
                &mut p_no as *mut _ as *mut c_void,
                &mut p_seeds as *mut _ as *mut c_void,
                &mut p_qp as *mut _ as *mut c_void,
                &mut p_qv as *mut _ as *mut c_void,
                &mut p_st as *mut _ as *mut c_void,
                &mut p_mem as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut c_woff as *mut _ as *mut c_void,
                &mut c_b as *mut _ as *mut c_void,
                &mut c_l as *mut _ as *mut c_void,
                &mut c_e as *mut _ as *mut c_void,
                &mut c_t as *mut _ as *mut c_void,
                &mut c_p as *mut _ as *mut c_void,
                &mut c_mode as *mut _ as *mut c_void,
            ];
            unsafe {
                self.k_ablation.launch_on_stream(
                    (cw as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    self.stream.raw(),
                    &mut abl_params,
                )?;
            }
            w_off += cw;
        }
        self.stream.sync()?;

        let raw_out = self.d_out.copy_to_vec()?;
        let mut out = Vec::with_capacity(n_orgs);
        for i in 0..n_orgs {
            out.push(raw_out[i * eps..(i + 1) * eps].to_vec());
        }
        Ok(out)
    }
}

pub fn evolve_tcpu_spatial_gen_flat(
    pop: &[TcpuGenome],
    raw_ep_returns: &[f32],
    lives_per_org: usize,
    episodes: usize,
    cfg: &SpatialEvoConfig,
    seed: u64,
    gen: usize,
) -> (Vec<TcpuGenome>, SpatialEvoGenStats) {
    let n = pop.len();
    assert_eq!(n, cfg.grid_h * cfg.grid_w);
    let stride = lives_per_org * episodes;
    assert_eq!(raw_ep_returns.len(), n * stride);

    let mut scores = vec![-1.0e9f64; n];
    let mut ep1s = vec![-1.0e9f64; n];
    let mut epls = vec![-1.0e9f64; n];
    let mut n_div = 0usize;

    for i in 0..n {
        let sl = &raw_ep_returns[i * stride..(i + 1) * stride];
        let mut any_div = false;
        let mut sum_all = 0.0f64;
        let mut sum_e1 = 0.0f64;
        let mut sum_el = 0.0f64;
        for l in 0..lives_per_org {
            let off = l * episodes;
            let e1 = sl[off];
            let el = sl[off + episodes - 1];
            sum_e1 += if e1.is_finite() && e1 > -5.0e5 { e1 as f64 } else { any_div = true; -100.0 };
            sum_el += if el.is_finite() && el > -5.0e5 { el as f64 } else { any_div = true; -100.0 };
            for e in 0..episodes {
                let v = sl[off + e];
                if !v.is_finite() || v <= -5.0e5 {
                    any_div = true;
                    sum_all += -100.0;
                } else {
                    sum_all += v as f64;
                }
            }
        }
        if any_div {
            n_div += 1;
        }
        scores[i] = sum_all / (stride as f64);
        ep1s[i] = sum_e1 / (lives_per_org as f64);
        epls[i] = sum_el / (lives_per_org as f64);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let best_idx = order[0];
    let top10_n = (n / 10).max(1);
    let top10_mean = order[..top10_n].iter().map(|&i| scores[i]).sum::<f64>() / (top10_n as f64);
    let median_mean = scores[order[n / 2]];

    let mut best_growth_idx = best_idx;
    let mut best_growth_delta = f64::NEG_INFINITY;
    for i in 0..n {
        if scores[i] > -1.0e8 {
            let d = epls[i] - ep1s[i];
            if d > best_growth_delta {
                best_growth_delta = d;
                best_growth_idx = i;
            }
        }
    }

    let r = cfg.radius as isize;
    let gh = cfg.grid_h as isize;
    let gw = cfg.grid_w as isize;
    let n_nb = ((2 * cfg.radius + 1) * (2 * cfg.radius + 1)) as usize;
    let inv_t = 1.0 / cfg.rank_temp.max(1e-6);

    let next_pop: Vec<TcpuGenome> = (0..n)
        .into_par_iter()
        .map(|cell| {
            let cy = (cell / cfg.grid_w) as isize;
            let cx = (cell % cfg.grid_w) as isize;
            let mut nbs = Vec::with_capacity(n_nb);
            for dy in -r..=r {
                let ny = (cy + dy).rem_euclid(gh) as usize;
                for dx in -r..=r {
                    let nx = (cx + dx).rem_euclid(gw) as usize;
                    nbs.push(ny * cfg.grid_w + nx);
                }
            }
            nbs.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

            let mut wts = Vec::with_capacity(n_nb);
            let mut wsum = 0.0f64;
            for rk in 0..n_nb {
                let w = (-(rk as f64) * inv_t).exp();
                wsum += w;
                wts.push(w);
            }
            let bseed = (1u64 << 63)
                ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((gen as u64) << 24)
                ^ (cell as u64);
            let mut rng = stream_rng(bseed, 0);
            let sample_nb = |u: f64| -> usize {
                let target = u * wsum;
                let mut acc = 0.0;
                for (k, &w) in wts.iter().enumerate() {
                    acc += w;
                    if acc >= target {
                        return nbs[k];
                    }
                }
                nbs[0]
            };
            let p1 = sample_nb(rng.gen::<f64>());
            if rng.gen::<f64>() < cfg.crossover_p {
                let p2 = sample_nb(rng.gen::<f64>());
                TcpuGenome::recombine_and_mutate(&pop[p1], &pop[p2], &mut rng)
            } else {
                pop[p1].mutate_birth(&mut rng)
            }
        })
        .collect();

    // Spatial structural/parameter diversity between torus neighbors
    let mut dist_sum = 0.0f64;
    let mut dist_n = 0usize;
    for y in 0..cfg.grid_h {
        for x in 0..cfg.grid_w {
            let a = y * cfg.grid_w + x;
            let b = y * cfg.grid_w + ((x + 1) % cfg.grid_w);
            let ga = &next_pop[a];
            let gb = &next_pop[b];
            let m = ga.ops.len().max(gb.ops.len()).max(1);
            let mut diff = 0.0f64;
            for k in 0..m {
                match (ga.ops.get(k), gb.ops.get(k)) {
                    (Some(ia), Some(ib)) if ia.op == ib.op && ia.m_idx == ib.m_idx => {
                        let d2: f64 = ia
                            .w
                            .iter()
                            .zip(ib.w.iter())
                            .map(|(&u, &v)| ((u - v) as f64).powi(2))
                            .sum();
                        diff += (d2.sqrt() * 2.0).min(1.0);
                    }
                    _ => diff += 1.0,
                }
            }
            dist_sum += diff / (m as f64);
            dist_n += 1;
        }
    }
    let spatial_diversity = dist_sum / (dist_n.max(1) as f64);

    let stats = SpatialEvoGenStats {
        best_idx,
        best_mean: scores[best_idx],
        best_ep1: ep1s[best_idx],
        best_ep_last: epls[best_idx],
        top10_mean,
        median_mean,
        div_frac: (n_div as f64) / (n as f64),
        spatial_diversity,
        best_growth_idx,
        best_growth_delta,
    };
    (next_pop, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn sample_resets(seed: u64, n: usize) -> Vec<ResetNoise> {
        let mut rng = stream_rng(seed, 0);
        (0..n).map(|_| ResetNoise::sample(&mut rng)).collect()
    }

    fn all_ops_program() -> TcpuGenome {
        let mut rng = stream_rng(777, 0);
        let mut ops = Vec::new();
        for op in 1..=N_OPCODES {
            let mut ins = TcpuInstr::random(&mut rng, true, 0.25);
            ins.op = op;
            ins.m_idx = (op % TCPU_K as u8) as u8;
            ins.m_src = ((op + 1) % TCPU_K as u8) as u8;
            if op == OP_V_LIN || op == OP_V_NL || op == OP_M_READ || op == OP_M_WRITE {
                ins.p[5] = 0.35; // exercise Z excitation port
            }
            if op == OP_V_NL {
                ins.g[0] = 0.8;
                ins.g[1] = -0.4;
                ins.q[5] = -0.25;
            }
            if op == OP_M_READ {
                // Exercise BOTH M and M^T simultaneously in 1 single pass!
                ins.q[0] = 0.7;
                ins.q[1] = -0.5;
            }
            if op == OP_M_WRITE {
                // Exercise outer product + M_src mixing + adaptive denominator 1/(1+(a_s*M_src)^2)!
                ins.w[0] = 0.25;
                ins.w[3] = 0.35;
                ins.q[6] = 0.9;
            }
            ins.sanitize();
            ops.push(ins);
        }
        TcpuGenome { ops, v_damp: [1.0, 0.8, 0.6, 1.2], s_damp: [0.3, 0.5, 0.2, 0.7] }
    }

    #[test]
    fn test_tcpu_b24_equivariance_and_zero_ram() {
        let g = all_ops_program();

        // 1) ZeroRAM + zero Z emits EXACT 0.000000 actions for arbitrary obs, rew, done (zero bias leak!)
        let mut zst = TcpuState::new(111);
        zst.zero_ram();
        let mut rng = stream_rng(222, 0);
        let z_zero = [0.0f32; TCPU_W];
        for step in 0..30 {
            let mut raw = [0.0f32; HC_OBS_DIM];
            for i in 0..HC_OBS_DIM {
                raw[i] = rng.gen_range(-15.0f32..15.0f32);
            }
            let i16 = zst.norm_obs_welford(&raw);
            let rew_norm = if step > 0 {
                zst.norm_rew_welford(rng.gen_range(-3.0..3.0))
            } else {
                0.0
            };
            let act = zst
                .step_raw_normalized(
                    &g,
                    &i16,
                    &z_zero,
                    rew_norm,
                    if step == 10 { 1.0 } else { 0.0 },
                    true,
                )
                .expect("finite");
            for (k, &a) in act.iter().enumerate() {
                assert_eq!(a, 0.0, "ZeroRAM+ZeroZ must emit exact 0.0 on act[{k}] at step {step}, got {a}");
            }
        }

        // 2) Exact B_24 signed-permutation equivariance on the VM core across ALL 9 opcodes (incl. K=4, Z, V_NL rational, adaptive M_WRITE)
        let mut perm: Vec<usize> = (0..TCPU_W).collect();
        for i in (1..TCPU_W).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let mut signs = [1.0f32; TCPU_W];
        for s in &mut signs {
            if rng.gen::<bool>() {
                *s = -1.0;
            }
        }
        let pi_vec = |src: &[f32; TCPU_W]| -> [f32; TCPU_W] {
            let mut dst = [0.0f32; TCPU_W];
            for j in 0..TCPU_W {
                dst[perm[j]] = signs[j] * src[j];
            }
            dst
        };
        let pi_mat = |src: &[f32; TCPU_W * TCPU_W]| -> [f32; TCPU_W * TCPU_W] {
            let mut dst = [0.0f32; TCPU_W * TCPU_W];
            for r in 0..TCPU_W {
                for c in 0..TCPU_W {
                    dst[perm[r] * TCPU_W + perm[c]] = signs[r] * signs[c] * src[r * TCPU_W + c];
                }
            }
            dst
        };

        let mut st_a = TcpuState::new(999);
        let mut st_b = st_a.clone();
        for k in 0..TCPU_K {
            st_b.m[k] = pi_mat(&st_a.m[k]);
        }
        for step in 0..5 {
            let mut inp_a = [0.0f32; TCPU_W];
            let mut z_a = [0.0f32; TCPU_W];
            for j in 0..TCPU_W {
                inp_a[j] = q16(rng.gen_range(-1.5f32..1.5f32));
                z_a[j] = q16(rng.gen_range(-1.5f32..1.5f32));
            }
            let inp_b = pi_vec(&inp_a);
            let z_b = pi_vec(&z_a);
            let rew = rng.gen_range(-2.0f32..2.0f32);
            let done = if step == 2 { 1.0 } else { 0.0 };
            st_a.step_raw_normalized(&g, &inp_a, &z_a, rew, done, false).unwrap();
            st_b.step_raw_normalized(&g, &inp_b, &z_b, rew, done, false).unwrap();
            let pv_a = pi_vec(&st_a.v[0]);
            let max_diff = pv_a
                .iter()
                .zip(st_b.v[0].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("TensorCPU v6 B_24 core equivariance step {step}: max|pi(V0_a) - V0_b| = {max_diff:.6e}");
            assert!(max_diff < 1e-2, "B_24 core equivariance violated at step {step}: {max_diff}");
        }

        // 3) End-to-end B_17 x B_6 equivariance WITH CleanRL Welford obs/reward normalization active!
        let mut perm_io: Vec<usize> = (0..TCPU_W).collect();
        for i in (1..HC_OBS_DIM).rev() {
            let j = rng.gen_range(0..=i);
            perm_io.swap(i, j);
        }
        for i in (1..HC_ACT_DIM).rev() {
            let j = rng.gen_range(0..=i);
            perm_io.swap(17 + i, 17 + j);
        }
        let mut signs_io = [1.0f32; TCPU_W];
        for j in 0..23 {
            if rng.gen::<bool>() {
                signs_io[j] = -1.0;
            }
        }
        let pi_io_vec = |src: &[f32; TCPU_W]| -> [f32; TCPU_W] {
            let mut dst = [0.0f32; TCPU_W];
            for j in 0..TCPU_W {
                dst[perm_io[j]] = signs_io[j] * src[j];
            }
            dst
        };
        let pi_io_mat = |src: &[f32; TCPU_W * TCPU_W]| -> [f32; TCPU_W * TCPU_W] {
            let mut dst = [0.0f32; TCPU_W * TCPU_W];
            for r in 0..TCPU_W {
                for c in 0..TCPU_W {
                    dst[perm_io[r] * TCPU_W + perm_io[c]] =
                        signs_io[r] * signs_io[c] * src[r * TCPU_W + c];
                }
            }
            dst
        };
        let mut ea = TcpuState::new(1234);
        let mut eb = ea.clone();
        for k in 0..TCPU_K {
            eb.m[k] = pi_io_mat(&ea.m[k]);
        }
        for step in 0..8 {
            let mut inp_a = [0.0f32; TCPU_W];
            for j in 0..HC_OBS_DIM {
                inp_a[j] = rng.gen_range(-15.0f32..15.0f32);
            }
            inp_a[23] = 1.0;
            let inp_b = pi_io_vec(&inp_a);
            let z_a = det_step_z(1234, step as u64);
            let z_b = pi_io_vec(&z_a);
            let rew = rng.gen_range(-2.0f32..5.0f32);
            let done = if step == 4 { 1.0 } else { 0.0 };
            let i16_a = ea.norm_obs_welford(&inp_a[..HC_OBS_DIM]);
            let i16_b = eb.norm_obs_welford(&inp_b[..HC_OBS_DIM]);
            let rn_a = if step > 0 { ea.norm_rew_welford(rew) } else { 0.0 };
            let rn_b = if step > 0 { eb.norm_rew_welford(rew) } else { 0.0 };
            ea.step_raw_normalized(&g, &i16_a, &z_a, rn_a, done, false).unwrap();
            eb.step_raw_normalized(&g, &i16_b, &z_b, rn_b, done, false).unwrap();
            let pv_a = pi_io_vec(&ea.v[0]);
            let max_diff = pv_a
                .iter()
                .zip(eb.v[0].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("TensorCPU v6 B_17xB_6+Welford equivariance step {step}: max_diff = {max_diff:.6e}");
            assert!(max_diff < 2e-2, "Welford B_17xB_6 equivariance violated at step {step}: {max_diff}");
        }
    }

    #[test]
    fn test_tcpu_residual_continuity() {
        let base = all_ops_program();
        let mut rng = stream_rng(555, 0);
        let mut inps = Vec::new();
        for _ in 0..10 {
            let mut v = [0.0f32; TCPU_W];
            for j in 0..HC_OBS_DIM {
                v[j] = rng.gen_range(-10.0..10.0);
            }
            v[23] = 1.0;
            inps.push(v);
        }
        let run_prog = |g: &TcpuGenome| -> [f32; HC_ACT_DIM] {
            let mut st = TcpuState::new(333);
            let mut last = [0.0f32; HC_ACT_DIM];
            for (t, inp) in inps.iter().enumerate() {
                last = st.step(g, inp, (t as f32) * 0.2 - 0.5, if t == 5 { 1.0 } else { 0.0 }).unwrap();
            }
            last
        };
        let base_act = run_prog(&base);
        for op in 1..=N_OPCODES {
            let mut ins = TcpuInstr::random(&mut rng, true, 0.0);
            ins.op = op;
            if op == OP_V_NL {
                ins.g[0] = 0.8;
                ins.g[1] = 0.4;
            }
            if op == OP_M_READ {
                ins.q[0] = 0.7;
                ins.q[1] = 0.5;
            }
            if op == OP_M_WRITE {
                ins.q[6] = 0.9;
            }
            ins.zero_effect();
            let mut g0 = base.clone();
            g0.ops.insert(4, ins);
            let act0 = run_prog(&g0);
            let diff0 = base_act
                .iter()
                .zip(act0.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(diff0, 0.0, "opcode {op} NOT exact identity at w=0: diff={diff0}");

            let mut g1 = g0.clone();
            g1.ops[4].w = [0.001, 0.001, 0.001, 0.001];
            let d1 = base_act
                .iter()
                .zip(run_prog(&g1).iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);

            let mut g2 = g0.clone();
            g2.ops[4].w = [0.01, 0.01, 0.01, 0.01];
            let d2 = base_act
                .iter()
                .zip(run_prog(&g2).iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);

            println!("TensorCPU v6 continuity op={op}: diff(0)={diff0:.1e}, diff(1e-3)={d1:.4e}, diff(1e-2)={d2:.4e}");
            assert!(d1 < 0.05, "opcode {op} cliff at 1e-3: {d1}");
            assert!(d2 < 0.30, "opcode {op} cliff at 1e-2: {d2}");
        }
    }

    #[test]
    fn test_tcpu_cpu_gpu_mujoco_parity() {
        let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
        let pop = vec![
            all_ops_program(),
            TcpuGenome::random_founder(202, 6, 0.20),
            TcpuGenome::random_founder(303, 7, 0.20),
        ];
        let resets = sample_resets(0xBEEF_7777, 2);
        let life_seed = 0x5EED_8888u64;

        let mut gpu = HipTcpuEvaluator::new(4, 4, 2, 1, "gfx1201").expect("init HipTcpuEvaluator");

        for &ep_len in &[1usize, 5usize, 10usize] {
            let gpu_rets = gpu
                .eval_population_mode(&pop, &resets, life_seed, ep_len, 8, TcpuEvalMode::Normal)
                .expect("gpu eval");
            for (i, g) in pop.iter().enumerate() {
                let (cpu_rets, _, _) = eval_tcpu_real_mujoco_seeded(
                    &model,
                    g,
                    &resets,
                    life_seed,
                    ep_len,
                    TcpuEvalMode::Normal,
                );
                for ep in 0..2 {
                    let diff = (gpu_rets[i][ep] as f64 - cpu_rets[ep]).abs();
                    println!(
                        "TensorCPU v2 parity len={ep_len:2} org={i} ep={ep}: gpu={:+9.4} mj={:+9.4} diff={:.4}",
                        gpu_rets[i][ep], cpu_rets[ep], diff
                    );
                    let tol = if ep_len <= 1 { 0.01 } else if ep_len <= 5 { 0.02 } else { 0.12 };
                    assert!(diff < tol, "parity mismatch len={ep_len} org={i} ep={ep}: diff={diff}");
                }
            }
        }

        let gpu_z = gpu
            .eval_population_mode(&pop, &resets, life_seed, 20, 8, TcpuEvalMode::ZeroRam)
            .expect("gpu zero");
        let (cpu_z, _, _) = eval_tcpu_real_mujoco_seeded(
            &model,
            &pop[0],
            &resets,
            life_seed,
            20,
            TcpuEvalMode::ZeroRam,
        );
        let zdiff = (gpu_z[0][0] as f64 - cpu_z[0]).abs();
        println!("TensorCPU v2 ZeroRam 20-step parity: gpu={:+.5} mj={:+.5} diff={:.5}", gpu_z[0][0], cpu_z[0], zdiff);
        assert!(zdiff < 0.05);
    }

    #[test]
    fn test_tcpu_gen0_liftoff_and_sps() {
        // CRITICAL: Verify pure random Gen-0 founders (ZERO seeds, ZERO bias!) immediately break
        // out of the -0.2 dead-program trap AND verify Full-SIMD L3-Resident W32-L3 throughput even on
        // MAX-COMPLEXITY 20-op / 8-matrix-op genomes!
        let n_orgs = 512usize;
        let lives_per_org = 32usize;
        let eps = 8usize;
        let ep_len = 1000usize;
        let w_stds = [0.08f32, 0.16, 0.28, 0.45];
        let pop: Vec<TcpuGenome> = (0..n_orgs)
            .map(|i| {
                let n_ops = 3 + (i % 4); // 3..=6 ops
                let ws = w_stds[(i / 4) % w_stds.len()];
                TcpuGenome::random_founder(0x9000 + i as u64, n_ops, ws)
            })
            .collect();
        let resets: Vec<Vec<ResetNoise>> = (0..lives_per_org)
            .map(|l| sample_resets(0xA100 + l as u64, eps))
            .collect();
        let seeds: Vec<u64> = (0..lives_per_org).map(|l| 0xB200 + l as u64).collect();

        let mut gpu =
            HipTcpuEvaluator::new(n_orgs, n_orgs * lives_per_org, eps, lives_per_org, "gfx1201")
                .expect("init gpu");
        let t0 = Instant::now();
        let flat = gpu
            .eval_population_wave_flat(&pop, &resets, &seeds, ep_len, 8)
            .expect("eval");
        let dt = t0.elapsed().as_secs_f64();
        let sps = ((n_orgs * lives_per_org * eps * ep_len) as f64) / dt;

        let stride = lives_per_org * eps;
        let mut org_means: Vec<(usize, f64)> = (0..n_orgs)
            .map(|i| {
                let sl = &flat[i * stride..(i + 1) * stride];
                if sl.iter().any(|&x| !x.is_finite() || x <= -5.0e5) {
                    (i, -1.0e9)
                } else {
                    (i, sl.iter().map(|&x| x as f64).sum::<f64>() / (stride as f64))
                }
            })
            .collect();
        org_means.sort_by(|a, b| b.1.total_cmp(&a.1));
        let n_positive = org_means.iter().filter(|x| x.1 > 1.0).count();
        let n_above_10 = org_means.iter().filter(|x| x.1 > 10.0).count();
        println!(
            "TensorCPU v4 W32-L3 Gen-0 liftoff ({n_orgs} orgs x {lives_per_org}L = {}L, {dt:.3}s/g = {:.1}M SPS): best={:+.1}, top5={:+.1}, top20={:+.1}, >+1={n_positive}, >+10={n_above_10}",
            n_orgs * lives_per_org,
            sps / 1e6,
            org_means[0].1,
            org_means[4].1,
            org_means[19].1,
        );
        println!("Gen-0 best founder:\n{}", pop[org_means[0].0].disassemble());
        assert!(org_means[0].1 > 2.0, "Gen-0 random founders did not break dead-program barrier: best={}", org_means[0].1);

        // Stress benchmark: ALL orgs packed with MAX 20 ops (4 M_READ + 4 M_WRITE + 12 V_NORM)
        let mut heavy = TcpuGenome::empty();
        let mut rng = stream_rng(0xDEAD_BEEF, 0);
        for k in 0..4 {
            let mut r = TcpuInstr::random(&mut rng, true, 0.1);
            r.op = OP_M_READ; r.m_idx = (k % TCPU_K) as u8; r.q[0] = 0.5; r.q[1] = -0.3; r.w = [0.1, 0.1, 0.0, 0.0];
            heavy.ops.push(r);
            let mut w = TcpuInstr::random(&mut rng, true, 0.1);
            w.op = OP_M_WRITE; w.m_idx = (k % TCPU_K) as u8; w.m_src = ((k + 1) % TCPU_K) as u8; w.q[6] = 0.5; w.w = [0.2, 0.1, 0.1, 0.1];
            heavy.ops.push(w);
        }
        for _ in 0..12 {
            let mut v = TcpuInstr::random(&mut rng, false, 0.1);
            v.op = OP_V_NORM; v.w = [0.05, 0.05, 0.05, 0.05];
            heavy.ops.push(v);
        }
        let heavy_pop = vec![heavy; n_orgs];
        let th = Instant::now();
        let hflat = gpu
            .eval_population_wave_flat(&heavy_pop, &resets, &seeds, ep_len, 8)
            .expect("heavy eval");
        let dt_heavy = th.elapsed().as_secs_f64();
        let h_div = hflat.iter().filter(|&&x| !x.is_finite() || x <= -5.0e5).count();
        println!(
            "TensorCPU v6 W32-L3 MAX-LOAD (K=4, 20 ops, 8 mat ops, {n_orgs} orgs x {lives_per_org}L, div_eps={h_div}/{}): {dt_heavy:.3}s/gen ({:.1}M SPS, {:.1} gen/min)",
            hflat.len(),
            ((n_orgs * lives_per_org * eps * ep_len) as f64) / dt_heavy / 1e6,
            60.0 / dt_heavy
        );
        assert!(dt_heavy < 3.0, "W32-L3 v6 MAX-LOAD regressed: {dt_heavy:.3}s/gen");
    }

    #[test]
    fn test_tcpu_structural_mutation_coverage() {
        let mut rng = stream_rng(0xCAFE_1234, 0);
        let base = all_ops_program();
        let mut saw_grow = 0usize;
        let mut saw_shrink = 0usize;
        let mut saw_switch_op = 0usize;
        let mut saw_switch_m = 0usize;
        let mut saw_reorder = 0usize;
        for _ in 0..1000 {
            let child = base.mutate_birth(&mut rng);
            if child.ops.len() > base.ops.len() {
                saw_grow += 1;
            } else if child.ops.len() < base.ops.len() {
                saw_shrink += 1;
            } else {
                let ops_b: Vec<u8> = base.ops.iter().map(|i| i.op).collect();
                let ops_c: Vec<u8> = child.ops.iter().map(|i| i.op).collect();
                if ops_b != ops_c {
                    let mut sb = ops_b.clone();
                    let mut sc = ops_c.clone();
                    sb.sort();
                    sc.sort();
                    if sb == sc {
                        saw_reorder += 1;
                    } else {
                        saw_switch_op += 1;
                    }
                } else if base
                    .ops
                    .iter()
                    .zip(child.ops.iter())
                    .any(|(a, b)| a.m_idx != b.m_idx || a.m_src != b.m_src)
                {
                    saw_switch_m += 1;
                }
            }
        }
        println!(
            "TensorCPU v5.3 structural mutations (1000 births): grow={saw_grow} shrink={saw_shrink} op_switch={saw_switch_op} m_switch={saw_switch_m} reorder={saw_reorder}"
        );
        assert!(saw_grow >= 60 && saw_shrink >= 20 && saw_switch_op >= 15 && saw_switch_m >= 3 && saw_reorder >= 8);
    }

    #[test]
    fn test_tcpu_spatial_evolution_and_stability() {
        let cfg = SpatialEvoConfig {
            grid_h: 8,
            grid_w: 8,
            radius: 1,
            rank_temp: 1.5,
            crossover_p: 0.25,
        };
        let n_orgs = cfg.grid_h * cfg.grid_w;
        let lives_per_org = 32;
        let eps = 2;
        let mut pop: Vec<TcpuGenome> = (0..n_orgs)
            .map(|i| TcpuGenome::random_founder(1000 + i as u64, 4 + (i % 5), 0.20))
            .collect();
        let mut gpu =
            HipTcpuEvaluator::new(n_orgs, n_orgs * lives_per_org, eps, lives_per_org, "gfx1201")
                .expect("init gpu");
        for gen in 0..3 {
            let resets: Vec<Vec<ResetNoise>> = (0..lives_per_org)
                .map(|l| sample_resets(700 + (gen * 37 + l) as u64, eps))
                .collect();
            let seeds: Vec<u64> = (0..lives_per_org)
                .map(|l| 0x5555_0000 + (gen * 37 + l) as u64)
                .collect();
            let flat = gpu
                .eval_population_wave_flat(&pop, &resets, &seeds, 100, 8)
                .expect("eval");
            let (next_pop, st) =
                evolve_tcpu_spatial_gen_flat(&pop, flat, lives_per_org, eps, &cfg, 42, gen);
            println!(
                "TensorCPU v2 stability gen {gen}: best={:+.1} top10={:+.1} med={:+.1} div={:.2}% sdiv={:.2}",
                st.best_mean,
                st.top10_mean,
                st.median_mean,
                st.div_frac * 100.0,
                st.spatial_diversity
            );
            assert!(st.div_frac < 0.35, "excessive divergence: {}", st.div_frac);
            assert!(st.best_mean.is_finite());
            pop = next_pop;
        }
    }
}
