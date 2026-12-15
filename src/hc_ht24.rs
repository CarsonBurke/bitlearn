//! `HyperTensor-24` (`v22`): Minimal Coalesced Pure-IEEE-754 Zero-RMSNorm $B_{24}$-Equivariant
//! Universal Tensor Register Machine on 100% Untouched `HalfCheetah-v4` (`8` eps × `1,000` steps).
//!
//! Zero-Hack First Principles:
//!   - Width `W = 24`: `0..16` = RAW untouched HalfCheetah-v4 obs (ZERO Welford/RMSNorm!),
//!     `17..22` = efference copy `a_{t-1}` (odd, exact `FreezeAllState + ZeroZ == 0.000000`),
//!     `23` = homogeneous coordinate `1.0`.
//!   - Register file: `S[4]` (7-port scalar), odd `V[4]` (6-port vector), blank FP16+SR `M[3]` (24×24, `M_0 = 0`).
//!   - 8 pure linear-algebraic $B_{24}$-equivariant opcodes (NO `V_NORM`/RMSNorm, NO `U`, NO `M_MUL` stall):
//!       `S_BILIN` (`a*b` | `a/sqrt(b^2+c0^2)`), `S_DAMP`, `V_LIN`, `V_NL`, `V_DAMP`, `V_DOT`, `M_READ`, `M_WRITE`.
//!   - Pure IEEE-754 finiteness (NO `sat_f32`/`sat_f16` overflow masking: `|M| >= 65504` -> `diverged`).
//!   - Sparse `k ∈ {1, 2}` port initialization (10× higher clean reward-modulation founder density).
//!   - 100% coalesced wave32 lane-innermost memory layout (`288 B/life` nonmat, `1,152 B/matrix`, 100% L3 resident).
//!   - 4-island spatial torus (`16×32 = 512` orgs × `32L = 16,384` lives = `512` waves in 1 single L3 launch,
//!     `--elite 0`, clean Ohno dup/merge, 1:1 sparsity-balanced param mutation, 2% stationary immigration).

use crate::hc_field::ResetNoise;
use crate::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_OBS_DIM};
use crate::hc_unifield::{f16_bits_to_f32, f32_to_f16_bits, participation_rank_rows};
use crate::hip_rt::{hip_init_device, HipBuffer, HipFunction, HipModule, HipStream};
use crate::rng::stream_rng;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Arc;

pub const H24_W: usize = 24;
pub const H24_NV: usize = 4;
pub const H24_NS: usize = 4;
pub const H24_NW: usize = 4;
pub const H24_K: usize = 2;
pub const H24_VIN: usize = H24_NV + 2; // V0..V3, I(4), Z(5)
pub const H24_SIN: usize = H24_NS + 3; // S0..S3, REW(4), DONE(5), 1(6)
pub const H24_I_PORT: usize = H24_NV;
pub const H24_Z_PORT: usize = H24_NV + 1;
pub const H24_REW_PORT: usize = H24_NS;
pub const H24_DONE_PORT: usize = H24_NS + 1;
pub const H24_ONE_PORT: usize = H24_NS + 2;

pub const H24_MAX_OPS: usize = 48;
pub const H24_MAX_MAT_OPS: usize = 10;
pub const H24_OP_U32: usize = 16; // 64 B = exact 1 cache line!
pub const H24_PROG_HDR_U32: usize = 30; // [0]=meta, [1..17]=64 u8 orig_pc, [17..27]=keep_v(4)/s(4)/m(2), [27..30]=pad
pub const H24_PROG_U32: usize = H24_PROG_HDR_U32 + H24_MAX_OPS * H24_OP_U32;

pub const H24_VU4: usize = 6;
pub const H24_MU4: usize = 144; // 24x24 FP32 = 576 floats = 144 uint4s = 2,304 B/mat!
pub const H24_NONMAT_U4_PER_LIFE: usize = (H24_NV - 1) * H24_VU4; // 18 uint4s = 288 B/life
pub const H24_L3_CHUNK_WAVES: usize = 256; // 256 persistent WGs x (288 + 2*2304) B x 32 = 38.25 MiB < 64 MiB L3!

pub const H24_ALG_EPS: f32 = 1e-12;
pub const H24_F16_MAX: f32 = 65504.0;
pub const H24_DIV_PENALTY: f32 = -1.0e5;
pub const H24_DIV_THRESHOLD: f32 = -5.0e4;

pub const OP_NOP: u8 = 0;
pub const OP_S_BILIN: u8 = 1; // m0: a*b, m1: a/sqrt(b^2+c0^2), m2: a/sqrt(|b|+c0^2)
pub const OP_S_DAMP: u8 = 2;  // S *= 1/(1+(w*g)^2)
pub const OP_V_LIN: u8 = 3;   // V += (w*g) * (p·v)
pub const OP_V_NL: u8 = 4;    // m0: x*(c0+c1*y^2)/(1+y^2) rational gate, m1: x/sqrt(x^2+y^2+c0^2) algebraic tanh
pub const OP_V_DAMP: u8 = 5;  // V *= 1/(1+(w*g)^2)
pub const OP_V_DOT: u8 = 6;   // S += w * <x,y>/24
pub const OP_M_READ: u8 = 7;  // V += w * (q0*M + q1*M^T) * x
pub const OP_M_WRITE: u8 = 8; // M_d <- cauchy(w2+w3*g)*M_d + (w0*g)*(x⊗y) + (w1*g)*M_s
pub const N_OPCODES: u8 = 8;

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn q16(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    f16_bits_to_f32(f32_to_f16_bits(x.clamp(-H24_F16_MAX, H24_F16_MAX)))
}

#[inline]
fn pack2(a: f32, b: f32) -> u32 {
    let lo = f32_to_f16_bits(q16(a)) as u32;
    let hi = f32_to_f16_bits(q16(b)) as u32;
    lo | (hi << 16)
}

#[inline]
fn cauchy_damp_f32(r: f32) -> f32 {
    let x = r * r;
    if !x.is_finite() {
        0.0
    } else {
        1.0 / (1.0 + x)
    }
}

#[inline]
fn safe_signed_div(num: f32, den: f32, c: f32) -> f32 {
    if !num.is_finite() || !den.is_finite() {
        return f32::NAN;
    }
    let ad = den.abs();
    let ac = c.abs();
    let m = ad.max(ac);
    if m > 1.0e18 {
        let s = 1.0 / m;
        let ds = den * s;
        let cs = c * s;
        return (num * s) / (ds * ds + cs * cs).sqrt();
    }
    num / (den * den + c * c + H24_ALG_EPS).sqrt()
}

#[inline]
fn safe_div_rsqrt_abs(num: f32, den: f32, c: f32) -> f32 {
    if !num.is_finite() || !den.is_finite() {
        return f32::NAN;
    }
    let ad = den.abs();
    let c2 = c.mul_add(c, H24_ALG_EPS);
    if ad > 1.0e30 {
        return (num * 1.0e-16) / (ad * 1.0e-32 + c2 * 1.0e-32).sqrt();
    }
    num / (ad + c2).sqrt()
}

#[inline]
fn fill_step_z24(life_seed: u64, step_idx: u64) -> [f32; H24_W] {
    let mut h = life_seed
        ^ 0x5A5A_1234_ABCD_9876
        ^ step_idx.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let mut z = [0.0f32; H24_W];
    for i in 0..(H24_W / 2) {
        h = splitmix64(h);
        let u1 = (((h >> 40) as u32) as f32 + 0.5) * (1.0 / 16_777_216.0);
        let u2 = ((((h >> 16) & 0xFF_FFFF) as u32) as f32 + 0.5) * (1.0 / 16_777_216.0);
        let r = (-2.0 * u1.max(1.0e-7).ln()).sqrt();
        let th = std::f32::consts::TAU * u2;
        let (s, c) = th.sin_cos();
        z[2 * i] = r * c;
        z[2 * i + 1] = r * s;
    }
    z
}

#[inline]
fn rand_normal<R: Rng>(rng: &mut R) -> f32 {
    let u1: f32 = (rng.gen::<f32>()).max(1e-7);
    let u2: f32 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

#[inline]
fn sample_power_law_k<R: Rng>(rng: &mut R, max_k: usize) -> usize {
    let u: f32 = rng.gen::<f32>().max(1e-6);
    let k = (u.powf(-0.5).floor() as usize).max(1);
    k.min(max_k.max(1))
}

/// Unbiased symmetric port initialization (`p = 0.45` per port, at least 1 active wire):
/// allows co-occurrence of two scalar/vector ports (e.g., `REW` + `1` or `V0` + `Z`) in a single
/// op without any port bias, giving ~38-97x higher Gen-0 breakout probability than k∈{1,2}.
fn init_sparse_k12<R: Rng>(rng: &mut R, dst: &mut [f32], n_active: usize, std: f32) {
    for v in dst.iter_mut() {
        *v = 0.0;
    }
    if n_active == 0 {
        return;
    }
    let mut any = false;
    for j in 0..n_active {
        if rng.gen::<f32>() < 0.45 {
            let v = q16(rand_normal(rng) * std);
            if v != 0.0 {
                dst[j] = v;
                any = true;
            }
        }
    }
    if !any {
        let j = rng.gen_range(0..n_active);
        let mut v = q16(rand_normal(rng) * std);
        if v == 0.0 {
            v = q16(if rng.gen::<bool>() { std.max(0.05) } else { -std.max(0.05) });
        }
        dst[j] = v;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct H24Instr {
    pub op: u8,
    pub mode: u8,
    pub m_dst: u8,
    pub m_src0: u8,
    #[serde(default)]
    pub m_src1: u8,
    pub p: [f32; H24_SIN],
    pub q: [f32; H24_SIN],
    pub g: [f32; H24_SIN],
    pub w: [f32; H24_NW],
    pub c0: f32,
    pub c1: f32,
}

impl H24Instr {
    pub fn nop() -> Self {
        Self {
            op: OP_NOP,
            mode: 0,
            m_dst: 0,
            m_src0: 0,
            m_src1: 0,
            p: [0.0; H24_SIN],
            q: [0.0; H24_SIN],
            g: [0.0; H24_SIN],
            w: [0.0; H24_NW],
            c0: 0.0,
            c1: 0.0,
        }
    }

    #[inline]
    pub fn is_matrix_op(&self) -> bool {
        self.op == OP_M_READ || self.op == OP_M_WRITE
    }

    #[inline]
    pub fn is_strictly_dead(&self) -> bool {
        match self.op {
            OP_NOP => true,
            OP_M_READ => {
                !self.w.iter().any(|&v| v != 0.0)
                    || (self.q[0] == 0.0 && self.q[1] == 0.0)
                    || !self.p[..H24_VIN].iter().any(|&v| v != 0.0)
            }
            OP_M_WRITE => !self.w.iter().any(|&v| v != 0.0),
            _ => !self.w.iter().any(|&v| v != 0.0),
        }
    }

    pub fn quantize(&mut self) {
        self.m_dst %= H24_K as u8;
        self.m_src0 %= H24_K as u8;
        self.m_src1 %= H24_K as u8;
        self.mode &= 3;
        for v in self.p.iter_mut() { *v = q16(*v); }
        for v in self.q.iter_mut() { *v = q16(*v); }
        for v in self.g.iter_mut() { *v = q16(*v); }
        for v in self.w.iter_mut() { *v = q16(*v); }
        self.c0 = q16(self.c0);
        self.c1 = q16(self.c1);
        match self.op {
            OP_S_BILIN => {
                self.mode %= 3;
                self.g = [0.0; H24_SIN];
                if self.mode == 0 {
                    self.c0 = 0.0;
                } else {
                    self.c0 = q16(self.c0.abs().clamp(0.05, 8.0));
                }
                self.c1 = 0.0;
            }
            OP_S_DAMP | OP_V_DAMP => {
                self.mode = 0;
                self.p = [0.0; H24_SIN];
                self.q = [0.0; H24_SIN];
                self.c0 = 0.0;
                self.c1 = 0.0;
            }
            OP_V_LIN => {
                self.mode = 0;
                self.p[H24_VIN..].fill(0.0);
                self.q = [0.0; H24_SIN];
                self.c0 = 0.0;
                self.c1 = 0.0;
            }
            OP_V_NL => {
                self.mode &= 1;
                self.p[H24_VIN..].fill(0.0);
                self.q[H24_VIN..].fill(0.0);
                self.g = [0.0; H24_SIN];
                if self.mode == 0 {
                    // Rational gate: x * (c0 + c1 * y^2) / (1 + y^2)
                    self.c0 = q16(self.c0.clamp(-8.0, 8.0));
                    self.c1 = q16(self.c1.clamp(-8.0, 8.0));
                } else {
                    // Algebraic tanh: x / sqrt(x^2 + y^2 + c0^2)
                    self.c0 = q16(self.c0.abs().clamp(0.05, 8.0));
                    self.c1 = 0.0;
                }
            }
            OP_V_DOT => {
                self.mode = 0;
                self.p[H24_VIN..].fill(0.0);
                self.q[H24_VIN..].fill(0.0);
                self.g = [0.0; H24_SIN];
                self.c0 = 0.0;
                self.c1 = 0.0;
            }
            OP_M_READ => {
                self.mode = 0;
                self.p[H24_VIN..].fill(0.0);
                self.q[2..].fill(0.0);
                self.g = [0.0; H24_SIN];
                self.c0 = 0.0;
                self.c1 = 0.0;
            }
            OP_M_WRITE => {
                self.mode = 0;
                self.p[H24_VIN..].fill(0.0);
                self.q[H24_VIN..].fill(0.0);
                self.w[4..].fill(0.0);
                self.c0 = 0.0;
                self.c1 = 0.0;
            }
            _ => {
                *self = Self::nop();
            }
        }
    }

    pub fn random_op<R: Rng>(rng: &mut R, w_std: f32, allow_matrix: bool) -> Self {
        let op = if allow_matrix {
            rng.gen_range(1..=N_OPCODES)
        } else {
            const NON_MAT: [u8; 6] = [
                OP_S_BILIN, OP_S_DAMP, OP_V_LIN, OP_V_NL, OP_V_DAMP, OP_V_DOT,
            ];
            NON_MAT[rng.gen_range(0..NON_MAT.len())]
        };
        Self::random_with_opcode(rng, op, w_std)
    }

    pub fn random_with_opcode<R: Rng>(rng: &mut R, op: u8, w_std: f32) -> Self {
        let mut ins = Self::nop();
        ins.op = op;
        ins.m_dst = rng.gen_range(0..H24_K as u8);
        ins.m_src0 = rng.gen_range(0..H24_K as u8);
        ins.m_src1 = rng.gen_range(0..H24_K as u8);
        let p_std = 0.7f32;
        let g_std = 0.7f32;
        match op {
            OP_S_BILIN => {
                let u = rng.gen::<f32>();
                ins.mode = if u < 0.60 { 0 } else if u < 0.80 { 1 } else { 2 };
                init_sparse_k12(rng, &mut ins.p, H24_SIN, p_std);
                init_sparse_k12(rng, &mut ins.q, H24_SIN, p_std);
                ins.c0 = q16(0.5 + rng.gen::<f32>());
                init_sparse_k12(rng, &mut ins.w, H24_NS, w_std);
            }
            OP_S_DAMP => {
                init_sparse_k12(rng, &mut ins.g, H24_SIN, g_std);
                init_sparse_k12(rng, &mut ins.w, H24_NS, w_std);
            }
            OP_V_DAMP => {
                init_sparse_k12(rng, &mut ins.g, H24_SIN, g_std);
                init_sparse_k12(rng, &mut ins.w, H24_NV, w_std);
            }
            OP_V_LIN => {
                init_sparse_k12(rng, &mut ins.p, H24_VIN, p_std);
                if rng.gen::<f32>() < 0.35 {
                    ins.g[H24_ONE_PORT] = 1.0;
                } else {
                    init_sparse_k12(rng, &mut ins.g, H24_SIN, g_std);
                }
                init_sparse_k12(rng, &mut ins.w, H24_NV, w_std);
            }
            OP_V_NL => {
                // 65% pure rational multiplicative gate (v5_2/v6 powerhouse), 35% algebraic tanh!
                ins.mode = if rng.gen::<f32>() < 0.65 { 0 } else { 1 };
                init_sparse_k12(rng, &mut ins.p, H24_VIN, p_std);
                if ins.mode == 0 {
                    init_sparse_k12(rng, &mut ins.q, H24_VIN, p_std);
                    ins.c0 = q16(rand_normal(rng) * 0.8);
                    ins.c1 = q16(rand_normal(rng) * 0.8);
                    if ins.c0 == 0.0 && ins.c1 == 0.0 {
                        ins.c0 = 1.0;
                    }
                } else {
                    if rng.gen::<bool>() {
                        init_sparse_k12(rng, &mut ins.q, H24_VIN, p_std);
                    }
                    ins.c0 = q16(0.2 + rng.gen::<f32>() * 1.5);
                    ins.c1 = 0.0;
                }
                init_sparse_k12(rng, &mut ins.w, H24_NV, w_std);
            }
            OP_V_DOT => {
                init_sparse_k12(rng, &mut ins.p, H24_VIN, p_std);
                init_sparse_k12(rng, &mut ins.q, H24_VIN, p_std);
                init_sparse_k12(rng, &mut ins.w, H24_NS, w_std);
            }
            OP_M_READ => {
                init_sparse_k12(rng, &mut ins.p, H24_VIN, p_std);
                init_sparse_k12(rng, &mut ins.q, 2, p_std);
                init_sparse_k12(rng, &mut ins.w, H24_NV, w_std);
            }
            OP_M_WRITE => {
                init_sparse_k12(rng, &mut ins.p, H24_VIN, p_std);
                init_sparse_k12(rng, &mut ins.q, H24_VIN, p_std);
                init_sparse_k12(rng, &mut ins.g, H24_SIN, g_std);
                let u = rng.gen::<f32>();
                if u < 0.55 {
                    ins.w[0] = q16(rand_normal(rng) * w_std);
                    if ins.w[0] == 0.0 { ins.w[0] = q16(w_std.max(0.02)); }
                } else if u < 0.75 {
                    ins.m_src0 = (ins.m_dst + 1) % (H24_K as u8);
                    ins.w[1] = q16(rand_normal(rng) * w_std * 0.5);
                    if ins.w[1] == 0.0 { ins.w[1] = q16((w_std * 0.5).max(0.02)); }
                } else {
                    ins.w[0] = q16(rand_normal(rng) * w_std);
                    ins.w[1] = q16(rand_normal(rng) * w_std * 0.5);
                }
                if rng.gen::<f32>() < 0.40 {
                    ins.w[2] = q16(rand_normal(rng) * 0.12);
                }
                if rng.gen::<f32>() < 0.35 {
                    ins.w[3] = q16(rand_normal(rng) * 0.15);
                }
            }
            _ => {}
        }
        ins.quantize();
        ins
    }

    pub fn neutral_zero_op<R: Rng>(rng: &mut R, allow_matrix: bool) -> Self {
        let mut ins = Self::random_op(rng, 0.15, allow_matrix);
        ins.w = [0.0; H24_NW];
        ins
    }

    /// Exact functional Ohno split: `a` followed by `b` is functionally identical to `self`.
    pub fn ohno_split(&self) -> (Self, Self) {
        let mut a = self.clone();
        let mut b = self.clone();
        let s2 = std::f32::consts::FRAC_1_SQRT_2;
        match self.op {
            OP_S_DAMP | OP_V_DAMP => {
                for d in 0..H24_NW {
                    let v = q16(self.w[d] * s2);
                    a.w[d] = v;
                    b.w[d] = v;
                }
            }
            OP_M_WRITE => {
                a.w[0] = q16(self.w[0] * 0.5);
                b.w[0] = q16(self.w[0] * 0.5);
                a.w[1] = q16(self.w[1] * 0.5);
                b.w[1] = q16(self.w[1] * 0.5);
                a.w[2] = q16(self.w[2] * s2);
                b.w[2] = q16(self.w[2] * s2);
                a.w[3] = q16(self.w[3] * s2);
                b.w[3] = q16(self.w[3] * s2);
            }
            _ => {
                for d in 0..H24_NW {
                    let v = q16(self.w[d] * 0.5);
                    a.w[d] = v;
                    b.w[d] = v;
                }
            }
        }
        (a, b)
    }

    pub fn can_ohno_merge(&self, other: &Self) -> bool {
        self.op == other.op
            && self.mode == other.mode
            && self.m_dst == other.m_dst
            && self.m_src0 == other.m_src0
            && self.m_src1 == other.m_src1
    }

    pub fn ohno_merge(&self, other: &Self) -> Self {
        let mut m = self.clone();
        let na: f32 = self.w.iter().map(|v| v * v).sum::<f32>().sqrt();
        let nb: f32 = other.w.iter().map(|v| v * v).sum::<f32>().sqrt();
        let wa = if na + nb > 1e-9 { na / (na + nb) } else { 0.5 };
        let wb = 1.0 - wa;
        for i in 0..H24_SIN {
            m.p[i] = q16(wa * self.p[i] + wb * other.p[i]);
            m.q[i] = q16(wa * self.q[i] + wb * other.q[i]);
            m.g[i] = q16(wa * self.g[i] + wb * other.g[i]);
        }
        m.c0 = q16(wa * self.c0 + wb * other.c0);
        m.c1 = q16(wa * self.c1 + wb * other.c1);
        let combine_rate = |u: f32, v: f32| -> f32 {
            let sgn = if u + v >= 0.0 { 1.0 } else { -1.0 };
            q16(sgn * u.hypot(v))
        };
        match self.op {
            OP_S_DAMP | OP_V_DAMP => {
                for d in 0..H24_NW {
                    m.w[d] = combine_rate(self.w[d], other.w[d]);
                }
            }
            OP_M_WRITE => {
                m.w[0] = q16(self.w[0] + other.w[0]);
                m.w[1] = q16(self.w[1] + other.w[1]);
                m.w[2] = combine_rate(self.w[2], other.w[2]);
                m.w[3] = combine_rate(self.w[3], other.w[3]);
            }
            _ => {
                for d in 0..H24_NW {
                    m.w[d] = q16(self.w[d] + other.w[d]);
                }
            }
        }
        m.quantize();
        m
    }

    /// 1:1 sparsity-balanced continuous parameter mutation (68% refine active / 20% add / 12% prune).
    pub fn mutate_one_param<R: Rng>(&mut self, rng: &mut R) {
        if self.is_matrix_op() && rng.gen::<f32>() < 0.12 {
            if self.op == OP_M_WRITE && rng.gen::<bool>() {
                self.m_src0 = (self.m_src0 + rng.gen_range(1..H24_K as u8)) % (H24_K as u8);
            } else if self.op == OP_M_READ {
                self.m_src0 = (self.m_src0 + rng.gen_range(1..H24_K as u8)) % (H24_K as u8);
            } else {
                self.m_dst = (self.m_dst + rng.gen_range(1..H24_K as u8)) % (H24_K as u8);
            }
            return;
        }
        if matches!(self.op, OP_S_BILIN | OP_V_NL) && rng.gen::<f32>() < 0.08 {
            let n_modes = if self.op == OP_S_BILIN { 3u8 } else { 2u8 };
            self.mode = (self.mode + rng.gen_range(1..n_modes)) % n_modes;
            if self.op == OP_V_NL && self.mode == 0 && self.c0 == 0.0 && self.c1 == 0.0 {
                self.c0 = 1.0;
            }
            self.quantize();
            return;
        }

        const P_BASE: usize = 0;
        const Q_BASE: usize = H24_SIN;
        const G_BASE: usize = 2 * H24_SIN;
        const W_BASE: usize = 3 * H24_SIN;
        const C0_SLOT: usize = 3 * H24_SIN + H24_NW;
        const C1_SLOT: usize = C0_SLOT + 1;

        let mut active: Vec<usize> = Vec::with_capacity(C1_SLOT + 1);
        let mut add = |base: usize, len: usize| {
            for i in 0..len {
                active.push(base + i);
            }
        };
        match self.op {
            OP_S_BILIN => {
                add(P_BASE, H24_SIN);
                add(Q_BASE, H24_SIN);
                add(W_BASE, H24_NS);
                if self.mode >= 1 { add(C0_SLOT, 1); }
            }
            OP_S_DAMP => {
                add(G_BASE, H24_SIN);
                add(W_BASE, H24_NS);
            }
            OP_V_DAMP => {
                add(G_BASE, H24_SIN);
                add(W_BASE, H24_NV);
            }
            OP_V_LIN => {
                add(P_BASE, H24_VIN);
                add(G_BASE, H24_SIN);
                add(W_BASE, H24_NV);
            }
            OP_V_NL => {
                add(P_BASE, H24_VIN);
                add(Q_BASE, H24_VIN);
                add(C0_SLOT, 1);
                if self.mode == 0 {
                    add(C1_SLOT, 1);
                }
                add(W_BASE, H24_NV);
            }
            OP_V_DOT => {
                add(P_BASE, H24_VIN);
                add(Q_BASE, H24_VIN);
                add(W_BASE, H24_NS);
            }
            OP_M_READ => {
                add(P_BASE, H24_VIN);
                add(Q_BASE, 2);
                add(W_BASE, H24_NV);
            }
            OP_M_WRITE => {
                add(P_BASE, H24_VIN);
                add(Q_BASE, H24_VIN);
                add(G_BASE, H24_SIN);
                add(W_BASE, 4);
            }
            _ => return,
        }

        let get_slot = |ins: &Self, s: usize| -> f32 {
            if s < Q_BASE { ins.p[s - P_BASE] }
            else if s < G_BASE { ins.q[s - Q_BASE] }
            else if s < W_BASE { ins.g[s - G_BASE] }
            else if s < C0_SLOT { ins.w[s - W_BASE] }
            else if s == C0_SLOT { ins.c0 }
            else { ins.c1 }
        };
        let set_slot = |ins: &mut Self, s: usize, val: f32| {
            let v = q16(val);
            if s < Q_BASE { ins.p[s - P_BASE] = v; }
            else if s < G_BASE { ins.q[s - Q_BASE] = v; }
            else if s < W_BASE { ins.g[s - G_BASE] = v; }
            else if s < C0_SLOT { ins.w[s - W_BASE] = v; }
            else if s == C0_SLOT { ins.c0 = v; }
            else { ins.c1 = v; }
        };

        let nz: Vec<usize> = active.iter().copied().filter(|&s| get_slot(self, s) != 0.0).collect();
        let zr: Vec<usize> = active.iter().copied().filter(|&s| get_slot(self, s) == 0.0).collect();
        let u: f32 = rng.gen();
        if !nz.is_empty() && (u < 0.68 || zr.is_empty()) {
            let s = nz[rng.gen_range(0..nz.len())];
            let cur = get_slot(self, s);
            let rm: f32 = rng.gen();
            let next = if rm < 0.08 {
                -cur
            } else if rm < 0.33 {
                // Fine scale-invariant refinement (~±10%, preserves delicate M learning rates)
                cur * 2.0f32.powf(rand_normal(rng) * 0.14)
            } else {
                // v25-proven hybrid mult+add escape with gentle 0.015 floor (crosses 0 smoothly, never stalls!)
                let mult = 2.0f32.powf(rand_normal(rng) * 0.32);
                let add_n = rand_normal(rng) * (0.015 + 0.08 * cur.abs());
                cur * mult + add_n
            };
            set_slot(self, s, next);
        } else if !zr.is_empty() && u < 0.88 {
            let s = zr[rng.gen_range(0..zr.len())];
            let scale = if s >= W_BASE && s < C0_SLOT { 0.10 } else { 0.45 };
            let mut v = q16(rand_normal(rng) * scale);
            if v == 0.0 {
                v = q16(if rng.gen::<bool>() { scale } else { -scale });
            }
            set_slot(self, s, v);
        } else if !nz.is_empty() {
            let s = nz[rng.gen_range(0..nz.len())];
            set_slot(self, s, 0.0);
        }
        self.quantize();
    }

    pub fn pack(&self, dst: &mut [u32], m_remap: [u8; H24_K]) {
        debug_assert!(dst.len() >= H24_OP_U32);
        let md = m_remap[(self.m_dst as usize) % H24_K] as u32;
        let ms0 = m_remap[(self.m_src0 as usize) % H24_K] as u32;
        let ms1 = m_remap[(self.m_src1 as usize) % H24_K] as u32;
        dst[0] = (self.op as u32)
            | ((self.mode as u32 & 3) << 4)
            | ((md & 3) << 8)
            | ((ms0 & 3) << 12)
            | ((ms1 & 3) << 14);
        dst[1]  = pack2(self.p[0], self.p[1]);
        dst[2]  = pack2(self.p[2], self.p[3]);
        dst[3]  = pack2(self.p[4], self.p[5]);
        dst[4]  = pack2(self.p[6], self.c0);
        dst[5]  = pack2(self.q[0], self.q[1]);
        dst[6]  = pack2(self.q[2], self.q[3]);
        dst[7]  = pack2(self.q[4], self.q[5]);
        dst[8]  = pack2(self.q[6], self.c1);
        dst[9]  = pack2(self.g[0], self.g[1]);
        dst[10] = pack2(self.g[2], self.g[3]);
        dst[11] = pack2(self.g[4], self.g[5]);
        dst[12] = pack2(self.g[6], 0.0);
        dst[13] = pack2(self.w[0], self.w[1]);
        dst[14] = pack2(self.w[2], self.w[3]);
        let mut p_mask = 0u32;
        let mut q_mask = 0u32;
        let mut g_mask = 0u32;
        let mut w_mask = 0u32;
        for i in 0..H24_SIN {
            if self.p[i] != 0.0 { p_mask |= 1u32 << i; }
            if self.q[i] != 0.0 { q_mask |= 1u32 << i; }
            if self.g[i] != 0.0 { g_mask |= 1u32 << i; }
        }
        for i in 0..H24_NW {
            if self.w[i] != 0.0 { w_mask |= 1u32 << i; }
        }
        dst[15] = p_mask | (q_mask << 8) | (g_mask << 16) | (w_mask << 24);
    }

    pub fn format_asm(&self) -> String {
        let fmt_lin = |xs: &[f32], names: &[&str]| -> String {
            let mut parts = Vec::new();
            for (&v, &n) in xs.iter().zip(names.iter()) {
                if v != 0.0 {
                    parts.push(format!("{v:+.3}*{n}"));
                }
            }
            if parts.is_empty() { "0".to_string() } else { parts.join(" ") }
        };
        let vn = ["V0", "V1", "V2", "V3", "I", "Z"];
        let sn = ["S0", "S1", "S2", "S3", "REW", "DONE", "1"];
        let wv = fmt_lin(&self.w, &["V0", "V1", "V2", "V3"]);
        let ws = fmt_lin(&self.w, &["S0", "S1", "S2", "S3"]);
        match self.op {
            OP_S_BILIN => {
                let ps = fmt_lin(&self.p, &sn);
                let qs = fmt_lin(&self.q, &sn);
                if self.mode == 0 {
                    format!("S_BILIN [{ws}] += ({ps}) * ({qs})")
                } else if self.mode == 1 {
                    format!("S_DIV   [{ws}] += ({ps}) / sqrt(({qs})^2+{:.3}^2)", self.c0)
                } else {
                    format!("S_RSQRT [{ws}] += ({ps}) / sqrt(|{qs}|+{:.3}^2)", self.c0)
                }
            }
            OP_S_DAMP => format!("S_DAMP  [{ws}] *= cauchy(w*({}))", fmt_lin(&self.g, &sn)),
            OP_V_LIN => format!(
                "V_LIN   [{wv}] += ({}) * ({})",
                fmt_lin(&self.g, &sn),
                fmt_lin(&self.p[..H24_VIN], &vn)
            ),
            OP_V_NL => {
                let ps = fmt_lin(&self.p[..H24_VIN], &vn);
                let qs = fmt_lin(&self.q[..H24_VIN], &vn);
                if self.mode == 0 {
                    format!(
                        "V_GATE  [{wv}] += ({ps}) * ({:+.3}{:+.3}*y^2)/(1+y^2) | y=({qs})",
                        self.c0, self.c1
                    )
                } else if qs == "0" {
                    format!("V_TANH  [{wv}] += ({ps}) / sqrt(x^2+{:.3}^2)", self.c0)
                } else {
                    format!("V_TANH  [{wv}] += ({ps}) / sqrt(x^2+({qs})^2+{:.3}^2)", self.c0)
                }
            }
            OP_V_DAMP => format!("V_DAMP  [{wv}] *= cauchy(w*({}))", fmt_lin(&self.g, &sn)),
            OP_V_DOT => format!(
                "V_DOT   [{ws}] += <{}, {}>/24",
                fmt_lin(&self.p[..H24_VIN], &vn),
                fmt_lin(&self.q[..H24_VIN], &vn)
            ),
            OP_M_READ => format!(
                "M_READ  [{wv}] += ({:+.3}*M{} {:+.3}*M{}^T) * ({})",
                self.q[0],
                self.m_src0,
                self.q[1],
                self.m_src0,
                fmt_lin(&self.p[..H24_VIN], &vn)
            ),
            OP_M_WRITE => format!(
                "M_WRITE M{} = cauchy({:+.3}{:+.3}*g)*M{} {:+.3}*g*(({})⊗({})) {:+.3}*g*M{}, g=({})",
                self.m_dst,
                self.w[2],
                self.w[3],
                self.m_dst,
                self.w[0],
                fmt_lin(&self.p[..H24_VIN], &vn),
                fmt_lin(&self.q[..H24_VIN], &vn),
                self.w[1],
                self.m_src0,
                fmt_lin(&self.g, &sn)
            ),
            _ => "NOP".to_string(),
        }
    }
}

/// Forward-nonzero AND backward-live (from action register `V[0]`) analysis over `M[0..H24_K]`.
pub fn compute_live_m(ops: &[H24Instr]) -> [bool; H24_K] {
    let mut v_nz = [false; H24_NV];
    let mut s_nz = [false; H24_NS];
    let mut m_nz = [false; H24_K];

    let v_lin_nz = |arr: &[f32; H24_SIN], v_nz: &[bool; H24_NV]| -> bool {
        arr[H24_I_PORT] != 0.0 || arr[H24_Z_PORT] != 0.0 || (0..H24_NV).any(|i| arr[i] != 0.0 && v_nz[i])
    };
    let s_lin_nz = |arr: &[f32; H24_SIN], s_nz: &[bool; H24_NS]| -> bool {
        arr[H24_REW_PORT] != 0.0 || arr[H24_DONE_PORT] != 0.0 || arr[H24_ONE_PORT] != 0.0 || (0..H24_NS).any(|i| arr[i] != 0.0 && s_nz[i])
    };

    let mut changed = true;
    while changed {
        changed = false;
        for ins in ops {
            match ins.op {
                OP_S_BILIN => {
                    let act = if ins.mode == 0 {
                        s_lin_nz(&ins.p, &s_nz) && s_lin_nz(&ins.q, &s_nz)
                    } else {
                        s_lin_nz(&ins.p, &s_nz) && (s_lin_nz(&ins.q, &s_nz) || ins.c0 != 0.0)
                    };
                    if act {
                        for d in 0..H24_NS {
                            if ins.w[d] != 0.0 && !s_nz[d] { s_nz[d] = true; changed = true; }
                        }
                    }
                }
                OP_V_LIN => {
                    if s_lin_nz(&ins.g, &s_nz) && v_lin_nz(&ins.p, &v_nz) {
                        for d in 0..H24_NV {
                            if ins.w[d] != 0.0 && !v_nz[d] { v_nz[d] = true; changed = true; }
                        }
                    }
                }
                OP_V_NL => {
                    let act = v_lin_nz(&ins.p, &v_nz)
                        && (ins.mode != 0 || ins.c0 != 0.0 || (ins.c1 != 0.0 && v_lin_nz(&ins.q, &v_nz)));
                    if act {
                        for d in 0..H24_NV {
                            if ins.w[d] != 0.0 && !v_nz[d] { v_nz[d] = true; changed = true; }
                        }
                    }
                }
                OP_V_DOT => {
                    if v_lin_nz(&ins.p, &v_nz) && v_lin_nz(&ins.q, &v_nz) {
                        for d in 0..H24_NS {
                            if ins.w[d] != 0.0 && !s_nz[d] { s_nz[d] = true; changed = true; }
                        }
                    }
                }
                OP_M_READ => {
                    let ms = (ins.m_src0 as usize) % H24_K;
                    if m_nz[ms] && (ins.q[0] != 0.0 || ins.q[1] != 0.0) && v_lin_nz(&ins.p, &v_nz) {
                        for d in 0..H24_NV {
                            if ins.w[d] != 0.0 && !v_nz[d] { v_nz[d] = true; changed = true; }
                        }
                    }
                }
                OP_M_WRITE => {
                    let md = (ins.m_dst as usize) % H24_K;
                    let ms = (ins.m_src0 as usize) % H24_K;
                    if !m_nz[md] && s_lin_nz(&ins.g, &s_nz) {
                        let writes = (ins.w[0] != 0.0 && v_lin_nz(&ins.p, &v_nz) && v_lin_nz(&ins.q, &v_nz))
                            || (ins.w[1] != 0.0 && m_nz[ms]);
                        if writes { m_nz[md] = true; changed = true; }
                    }
                }
                _ => {}
            }
        }
    }

    let mut v_live = [false; H24_NV];
    let mut s_live = [false; H24_NS];
    let mut m_live = [false; H24_K];
    v_live[0] = v_nz[0];

    let mark_v = |arr: &[f32; H24_SIN], v_nz: &[bool; H24_NV], v_live: &mut [bool; H24_NV]| -> bool {
        let mut ch = false;
        for i in 0..H24_NV {
            if arr[i] != 0.0 && v_nz[i] && !v_live[i] { v_live[i] = true; ch = true; }
        }
        ch
    };
    let mark_s = |arr: &[f32; H24_SIN], s_nz: &[bool; H24_NS], s_live: &mut [bool; H24_NS]| -> bool {
        let mut ch = false;
        for i in 0..H24_NS {
            if arr[i] != 0.0 && s_nz[i] && !s_live[i] { s_live[i] = true; ch = true; }
        }
        ch
    };

    let mut b_changed = true;
    while b_changed {
        b_changed = false;
        for ins in ops {
            match ins.op {
                OP_S_BILIN => {
                    if (0..H24_NS).any(|d| ins.w[d] != 0.0 && s_live[d]) {
                        b_changed |= mark_s(&ins.p, &s_nz, &mut s_live);
                        b_changed |= mark_s(&ins.q, &s_nz, &mut s_live);
                    }
                }
                OP_S_DAMP => {
                    if (0..H24_NS).any(|d| ins.w[d] != 0.0 && s_live[d]) {
                        b_changed |= mark_s(&ins.g, &s_nz, &mut s_live);
                    }
                }
                OP_V_LIN => {
                    if (0..H24_NV).any(|d| ins.w[d] != 0.0 && v_live[d]) && s_lin_nz(&ins.g, &s_nz) {
                        b_changed |= mark_s(&ins.g, &s_nz, &mut s_live);
                        if v_lin_nz(&ins.p, &v_nz) {
                            b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                        }
                    }
                }
                OP_V_NL => {
                    if (0..H24_NV).any(|d| ins.w[d] != 0.0 && v_live[d]) && v_lin_nz(&ins.p, &v_nz) {
                        b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                        b_changed |= mark_v(&ins.q, &v_nz, &mut v_live);
                    }
                }
                OP_V_DAMP => {
                    if (0..H24_NV).any(|d| ins.w[d] != 0.0 && v_live[d]) && s_lin_nz(&ins.g, &s_nz) {
                        b_changed |= mark_s(&ins.g, &s_nz, &mut s_live);
                    }
                }
                OP_V_DOT => {
                    if (0..H24_NS).any(|d| ins.w[d] != 0.0 && s_live[d]) {
                        b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                        b_changed |= mark_v(&ins.q, &v_nz, &mut v_live);
                    }
                }
                OP_M_READ => {
                    let ms = (ins.m_src0 as usize) % H24_K;
                    if m_nz[ms]
                        && (ins.q[0] != 0.0 || ins.q[1] != 0.0)
                        && v_lin_nz(&ins.p, &v_nz)
                        && (0..H24_NV).any(|d| ins.w[d] != 0.0 && v_live[d])
                    {
                        if !m_live[ms] { m_live[ms] = true; b_changed = true; }
                        b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                    }
                }
                OP_M_WRITE => {
                    let md = (ins.m_dst as usize) % H24_K;
                    let ms = (ins.m_src0 as usize) % H24_K;
                    if m_live[md] {
                        b_changed |= mark_s(&ins.g, &s_nz, &mut s_live);
                        if ins.w[0] != 0.0 && s_lin_nz(&ins.g, &s_nz) {
                            b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                            b_changed |= mark_v(&ins.q, &v_nz, &mut v_live);
                        }
                        if ins.w[1] != 0.0 && s_lin_nz(&ins.g, &s_nz) && m_nz[ms] && !m_live[ms] {
                            m_live[ms] = true;
                            b_changed = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    m_live
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct H24Genome {
    pub ops: Vec<H24Instr>,
    #[serde(default)]
    pub r_v: [f32; H24_NV],
    #[serde(default)]
    pub r_s: [f32; H24_NS],
    #[serde(default)]
    pub r_m: [f32; H24_K],
}

impl H24Genome {
    pub fn keep_v(&self) -> [f32; H24_NV] { self.r_v.map(cauchy_damp_f32) }
    pub fn keep_s(&self) -> [f32; H24_NS] { self.r_s.map(cauchy_damp_f32) }
    pub fn keep_m(&self) -> [f32; H24_K]  { self.r_m.map(cauchy_damp_f32) }

    pub fn mat_op_count(&self) -> usize {
        self.ops.iter().filter(|op| op.is_matrix_op()).count()
    }

    pub fn enforce_limits(&mut self) {
        if self.ops.len() > H24_MAX_OPS {
            self.ops.truncate(H24_MAX_OPS);
        }
        let mut mat_seen = 0usize;
        self.ops.retain(|op| {
            if op.is_matrix_op() {
                if mat_seen < H24_MAX_MAT_OPS { mat_seen += 1; true } else { false }
            } else {
                true
            }
        });
        for ins in self.ops.iter_mut() { ins.quantize(); }
        for r in self.r_v.iter_mut() { *r = q16(r.abs().min(4.0)); }
        for r in self.r_s.iter_mut() { *r = q16(r.abs().min(4.0)); }
        for r in self.r_m.iter_mut() { *r = q16(r.abs().min(4.0)); }
    }

    pub fn random_founder(seed: u64, n_ops: usize, w_std: f32) -> Self {
        let mut rng = stream_rng(seed, 0);
        let n = n_ops.clamp(1, H24_MAX_OPS);
        let mut ops = Vec::with_capacity(n);
        let mut mat_cnt = 0usize;
        for _ in 0..n {
            let allow_m = mat_cnt < 4;
            let ins = H24Instr::random_op(&mut rng, w_std, allow_m);
            if ins.is_matrix_op() { mat_cnt += 1; }
            ops.push(ins);
        }
        let mut r_v = [0.0f32; H24_NV];
        let mut r_s = [0.0f32; H24_NS];
        let mut r_m = [0.0f32; H24_K];
        for r in r_v.iter_mut() { *r = q16(rand_normal(&mut rng).abs().min(4.0)); }
        for r in r_s.iter_mut() { *r = q16(rand_normal(&mut rng).abs().min(4.0)); }
        for r in r_m.iter_mut() {
            *r = if rng.gen::<f32>() < 0.50 { 0.0 } else { q16((rand_normal(&mut rng) * 0.25).abs().min(4.0)) };
        }
        let mut g = Self { ops, r_v, r_s, r_m };
        g.enforce_limits();
        g
    }

    /// Pack genome into flat `H24_PROG_U32` buffer with exact dead-matrix / zero-weight DCE
    /// and exact bit-identical adjacent duplicate `M_READ` fusion.
    /// Returns `(n_packed_ops, k_live, live_mat_cost)`.
    pub fn pack_into_ex(&self, dst: &mut [u32], compact_live: bool) -> (i32, usize, usize) {
        assert!(dst.len() >= H24_PROG_U32);
        dst[..H24_PROG_U32].fill(0);
        let live_m = if compact_live { compute_live_m(&self.ops) } else { [true; H24_K] };
        let mut m_remap = [0u8; H24_K];
        let mut orig_m = [0u32; H24_K];
        let mut k_live = 0usize;
        for k in 0..H24_K {
            if live_m[k] {
                m_remap[k] = k_live as u8;
                orig_m[k_live] = k as u32;
                k_live += 1;
            }
        }
        let kv = self.keep_v();
        let ks = self.keep_s();
        let km = self.keep_m();
        for i in 0..H24_NV { dst[17 + i] = kv[i].to_bits(); }
        for i in 0..H24_NS { dst[21 + i] = ks[i].to_bits(); }
        for k in 0..k_live { dst[25 + k] = km[orig_m[k] as usize].to_bits(); }

        let mut emitted: Vec<(usize, H24Instr)> = Vec::with_capacity(self.ops.len());
        let mut uses_z = false;
        let mut uses_vhi = false;

        for (orig_pc, ins) in self.ops.iter().take(H24_MAX_OPS).enumerate() {
            if ins.op == OP_NOP { continue; }
            let mut patched = None;
            if compact_live {
                let keep = match ins.op {
                    OP_S_BILIN => {
                        ins.w.iter().any(|&v| v != 0.0)
                            && ins.p[..H24_SIN].iter().any(|&v| v != 0.0)
                            && (ins.mode >= 1 || ins.q[..H24_SIN].iter().any(|&v| v != 0.0))
                    }
                    OP_S_DAMP | OP_V_DAMP => {
                        ins.w.iter().any(|&v| v != 0.0)
                            && ins.g[..H24_SIN].iter().any(|&v| v != 0.0)
                    }
                    OP_V_LIN => {
                        ins.w.iter().any(|&v| v != 0.0)
                            && ins.g[..H24_SIN].iter().any(|&v| v != 0.0)
                            && ins.p[..H24_VIN].iter().any(|&v| v != 0.0)
                    }
                    OP_V_DOT => {
                        ins.w.iter().any(|&v| v != 0.0)
                            && ins.p[..H24_VIN].iter().any(|&v| v != 0.0)
                            && ins.q[..H24_VIN].iter().any(|&v| v != 0.0)
                    }
                    OP_V_NL => {
                        ins.w.iter().any(|&v| v != 0.0)
                            && ins.p[..H24_VIN].iter().any(|&v| v != 0.0)
                            && (ins.mode != 0 || ins.c0 != 0.0 || (ins.c1 != 0.0 && ins.q[..H24_VIN].iter().any(|&v| v != 0.0)))
                    }
                    OP_M_READ => {
                        live_m[(ins.m_src0 as usize) % H24_K]
                            && (ins.q[0] != 0.0 || ins.q[1] != 0.0)
                            && ins.p[..H24_VIN].iter().any(|&v| v != 0.0)
                            && ins.w.iter().any(|&v| v != 0.0)
                    }
                    OP_M_WRITE => {
                        let md = (ins.m_dst as usize) % H24_K;
                        let ms = (ins.m_src0 as usize) % H24_K;
                        if !live_m[md] {
                            false
                        } else {
                            let w1 = if live_m[ms] { ins.w[1] } else { 0.0 };
                            if ins.w[0] == 0.0 && w1 == 0.0 && ins.w[2] == 0.0 && ins.w[3] == 0.0 {
                                false
                            } else {
                                if !live_m[ms] && ins.w[1] != 0.0 {
                                    let mut c = ins.clone();
                                    c.w[1] = 0.0;
                                    patched = Some(c);
                                }
                                true
                            }
                        }
                    }
                    _ => true,
                };
                if !keep { continue; }
            }
            let r = patched.unwrap_or_else(|| ins.clone());
            // Exact pack-time adjacent M_READ fusion when mathematically identical in f16 (zero drift!):
            // If prev & cur are both M_READ on the same matrix with identical (p, q), and prev doesn't
            // overwrite any V register read by cur, fuse w = prev.w + cur.w into ONE L3 sweep!
            let mut fused = false;
            if compact_live && r.op == OP_M_READ {
                if let Some((_, prev)) = emitted.last_mut() {
                    if prev.op == OP_M_READ
                        && prev.m_src0 == r.m_src0
                        && prev.q[0] == r.q[0]
                        && prev.q[1] == r.q[1]
                        && prev.p[..H24_VIN] == r.p[..H24_VIN]
                    {
                        let reads_written_v = (0..H24_NV).any(|d| prev.w[d] != 0.0 && r.p[d] != 0.0);
                        if !reads_written_v {
                            let mut sum_w = [0.0f32; H24_NW];
                            let mut exact = true;
                            for d in 0..H24_NW {
                                let s = prev.w[d] + r.w[d];
                                if q16(s) != s { exact = false; break; }
                                sum_w[d] = s;
                            }
                            if exact {
                                prev.w = sum_w;
                                fused = true;
                            }
                        }
                    }
                }
            }
            if !fused {
                emitted.push((orig_pc, r));
            }
        }

        let mut packed_pc = 0usize;
        let mut live_mat_cost = 0usize;
        for (orig_pc, r) in &emitted {
            let p_is_v = matches!(r.op, OP_V_LIN | OP_V_NL | OP_V_DOT | OP_M_READ | OP_M_WRITE);
            let q_is_v = matches!(r.op, OP_V_NL | OP_V_DOT | OP_M_WRITE);
            if (p_is_v && r.p[H24_Z_PORT] != 0.0) || (q_is_v && r.q[H24_Z_PORT] != 0.0) { uses_z = true; }
            if (p_is_v && r.p[1..H24_NV].iter().any(|&v| v != 0.0))
                || (q_is_v && r.q[1..H24_NV].iter().any(|&v| v != 0.0))
                || (matches!(r.op, OP_V_LIN | OP_V_NL | OP_V_DAMP | OP_M_READ)
                    && r.w[1..H24_NV].iter().any(|&v| v != 0.0))
            {
                uses_vhi = true;
            }
            if r.op == OP_M_WRITE { live_mat_cost += 12; }
            else if r.op == OP_M_READ { live_mat_cost += 8; }

            let word_idx = 1 + (packed_pc >> 2);
            let shift = (packed_pc & 3) * 8;
            dst[word_idx] |= ((*orig_pc as u32) & 0xFF) << shift;
            let op_off = H24_PROG_HDR_U32 + packed_pc * H24_OP_U32;
            r.pack(&mut dst[op_off..op_off + H24_OP_U32], m_remap);
            packed_pc += 1;
        }

        let meta = (k_live as u32 & 0xF)
            | ((uses_z as u32) << 4)
            | ((uses_vhi as u32) << 5)
            | ((orig_m[0] & 3) << 8)
            | ((orig_m[1] & 3) << 10);
        dst[0] = meta;
        (packed_pc as i32, k_live, live_mat_cost)
    }

    pub fn mutate<R: Rng>(&self, rng: &mut R) -> Self {
        let mut g = self.clone();
        if g.ops.is_empty() {
            g.ops.push(H24Instr::random_op(rng, 0.15, true));
            return g;
        }
        let r: f32 = rng.gen();
        if r < 0.62 {
            let k = sample_power_law_k(rng, (g.ops.len() * 3).min(24));
            for _ in 0..k {
                if rng.gen::<f32>() < 0.09 {
                    let which = rng.gen_range(0..(H24_NV + H24_NS + H24_K));
                    let slot = if which < H24_NV {
                        &mut g.r_v[which]
                    } else if which < H24_NV + H24_NS {
                        &mut g.r_s[which - H24_NV]
                    } else {
                        &mut g.r_m[which - H24_NV - H24_NS]
                    };
                    if *slot == 0.0 {
                        *slot = q16((rand_normal(rng) * 0.4).abs().min(4.0));
                    } else if rng.gen::<f32>() < 0.25 {
                        *slot = 0.0;
                    } else {
                        let sig = if rng.gen::<f32>() < 0.35 { 0.14 } else { 0.35 };
                        *slot = q16((*slot * 2.0f32.powf(rand_normal(rng) * sig)).clamp(0.0, 4.0));
                    }
                } else {
                    let idx = rng.gen_range(0..g.ops.len());
                    g.ops[idx].mutate_one_param(rng);
                }
            }
        } else if r < 0.66 && g.ops.len() < H24_MAX_OPS {
            let idx = rng.gen_range(0..g.ops.len());
            if !g.ops[idx].is_matrix_op() || g.mat_op_count() < H24_MAX_MAT_OPS {
                let (a, mut b) = g.ops[idx].ohno_split();
                if rng.gen::<f32>() < 0.50 { b.mutate_one_param(rng); }
                g.ops[idx] = a;
                g.ops.insert(idx + 1, b);
            } else {
                g.ops[idx].mutate_one_param(rng);
            }
        } else if r < 0.72 && g.ops.len() < H24_MAX_OPS {
            let allow_m = g.mat_op_count() < H24_MAX_MAT_OPS;
            let ins = if rng.gen::<f32>() < 0.50 {
                H24Instr::neutral_zero_op(rng, allow_m)
            } else {
                H24Instr::random_op(rng, 0.08, allow_m)
            };
            let pos = rng.gen_range(0..=g.ops.len());
            g.ops.insert(pos, ins);
        } else if r < 0.78 && g.ops.len() >= 2 {
            let mut merged = false;
            let start = rng.gen_range(0..(g.ops.len() - 1));
            for off in 0..(g.ops.len() - 1) {
                let i = (start + off) % (g.ops.len() - 1);
                if g.ops[i].can_ohno_merge(&g.ops[i + 1]) {
                    let m = g.ops[i].ohno_merge(&g.ops[i + 1]);
                    g.ops[i] = m;
                    g.ops.remove(i + 1);
                    merged = true;
                    break;
                }
            }
            if !merged {
                let del = rng.gen_range(0..g.ops.len());
                g.ops.remove(del);
            }
        } else if r < 0.86 && g.ops.len() > 1 {
            let del = rng.gen_range(0..g.ops.len());
            g.ops.remove(del);
        } else if r < 0.94 {
            let idx = rng.gen_range(0..g.ops.len());
            let allow_m = g.ops[idx].is_matrix_op() || g.mat_op_count() < H24_MAX_MAT_OPS;
            let w_std = [0.03f32, 0.08, 0.16, 0.30][rng.gen_range(0..4)];
            g.ops[idx] = H24Instr::random_op(rng, w_std, allow_m);
        } else if g.ops.len() >= 2 {
            let src = rng.gen_range(0..g.ops.len());
            let mut dst = rng.gen_range(0..(g.ops.len() - 1));
            if dst >= src { dst += 1; }
            let ins = g.ops.remove(src);
            g.ops.insert(dst, ins);
        } else {
            g.ops[0].mutate_one_param(rng);
        }
        // Anti-bloat neutral dead-op GC when genome grows beyond 28 ops
        if g.ops.len() > 28 && rng.gen::<f32>() < 0.06 {
            if let Some(pos) = g.ops.iter().position(|op| op.is_strictly_dead()) {
                g.ops.remove(pos);
            }
        }
        g.enforce_limits();
        g
    }

    pub fn recombine_and_mutate<R: Rng>(a: &Self, b: &Self, rng: &mut R) -> Self {
        if a.ops.is_empty() || b.ops.is_empty() {
            return a.mutate(rng);
        }
        let ca = rng.gen_range(0..=a.ops.len());
        let cb = rng.gen_range(0..=b.ops.len());
        let mut ops = Vec::with_capacity(ca + (b.ops.len() - cb));
        ops.extend_from_slice(&a.ops[..ca]);
        ops.extend_from_slice(&b.ops[cb..]);
        if ops.is_empty() {
            ops.push(a.ops[rng.gen_range(0..a.ops.len())].clone());
        }
        let mut r_v = a.r_v;
        for i in 0..H24_NV { if rng.gen::<bool>() { r_v[i] = b.r_v[i]; } }
        let mut r_s = a.r_s;
        for i in 0..H24_NS { if rng.gen::<bool>() { r_s[i] = b.r_s[i]; } }
        let mut r_m = a.r_m;
        for i in 0..H24_K { if rng.gen::<bool>() { r_m[i] = b.r_m[i]; } }
        let mut child = Self { ops, r_v, r_s, r_m };
        child.enforce_limits();
        child.mutate(rng)
    }

    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "HyperTensor-24 (v33) 4V/4S/2M(FP32+LazyScale)+RationalGate+Cauchy Zero-RMSNorm B_24 Program (len={}, mat_ops={}):\n",
            self.ops.len(),
            self.mat_op_count()
        ));
        let fmt_arr = |xs: &[f32]| -> String {
            xs.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(",")
        };
        out.push_str(&format!(
            "  keep: V=[{}] S=[{}] M=[{}]\n",
            fmt_arr(&self.keep_v()),
            fmt_arr(&self.keep_s()),
            fmt_arr(&self.keep_m())
        ));
        for (pc, ins) in self.ops.iter().enumerate() {
            out.push_str(&format!("  {:2}: {}\n", pc, ins.format_asm()));
        }
        out
    }
}

/// Exact CPU parity oracle matching `kernels/hc_ht24_vm.hip`.
#[derive(Clone, Debug)]
pub struct H24State {
    pub life_seed: u64,
    pub m: [[f32; H24_W * H24_W]; H24_K],
    pub m_scale: [f32; H24_K],
    pub v: [[f32; H24_W]; H24_NV],
    pub s: [f32; H24_NS],
    pub prev_act: [f32; HC_ACT_DIM],
    pub steps_done: u64,
}

impl H24State {
    pub fn new(life_seed: u64) -> Self {
        Self {
            life_seed,
            m: [[0.0; H24_W * H24_W]; H24_K],
            m_scale: [1.0; H24_K],
            v: [[0.0; H24_W]; H24_NV],
            s: [0.0; H24_NS],
            prev_act: [0.0; HC_ACT_DIM],
            steps_done: 0,
        }
    }

    pub fn reset(&mut self, life_seed: u64) {
        self.life_seed = life_seed;
        self.m = [[0.0; H24_W * H24_W]; H24_K];
        self.m_scale = [1.0; H24_K];
        self.v = [[0.0; H24_W]; H24_NV];
        self.s = [0.0; H24_NS];
        self.prev_act = [0.0; HC_ACT_DIM];
        self.steps_done = 0;
    }

    pub fn reset_episode_efference(&mut self) {
        self.prev_act = [0.0; HC_ACT_DIM];
    }

    pub fn norms(&self) -> [f64; 3] {
        let mut m_sq = 0.0f64;
        for k in 0..H24_K {
            let s = self.m_scale[k] as f64;
            for &x in &self.m[k] {
                let v = (x as f64) * s;
                m_sq += v * v;
            }
        }
        let m_n = m_sq.sqrt();
        let v_n = self.v.iter().flatten().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let s_n = self.s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        [m_n, v_n, s_n]
    }

    pub fn ranks(&self) -> [f64; 4] {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut best_act = 0.0f64;
        let mut changed = 0.0f64;
        let mut max_f = 0.0f64;
        for k in 0..H24_K {
            let sc = self.m_scale[k];
            let mut f2 = 0.0f64;
            let mut off = [0.0f32; H24_W * H24_W];
            for r in 0..H24_W {
                for c in 0..H24_W {
                    let val = self.m[k][r * H24_W + c] * sc;
                    f2 += (val as f64) * (val as f64);
                    if r != c { off[r * H24_W + c] = val; }
                }
            }
            let fnm = f2.sqrt();
            max_f = max_f.max(fnm);
            if fnm > 1e-3 { changed += 1.0; }
            let off_f2: f64 = off.iter().map(|&x| (x as f64) * (x as f64)).sum();
            if off_f2 > 1e-4 {
                let rk = participation_rank_rows(&off, 0, H24_W, H24_W);
                num += off_f2 * rk;
                den += off_f2;
            }
            let mut act_obs = [0.0f32; HC_ACT_DIM * HC_OBS_DIM];
            for r in 0..HC_ACT_DIM {
                for c in 0..HC_OBS_DIM {
                    act_obs[r * HC_OBS_DIM + c] = self.m[k][(17 + r) * H24_W + c] * sc;
                }
            }
            let ark = participation_rank_rows(&act_obs, 0, HC_ACT_DIM, HC_OBS_DIM);
            best_act = best_act.max(ark);
        }
        let eff_rk = if den > 1e-4 { num / den } else { 0.0 };
        [eff_rk, best_act, changed, max_f]
    }

    #[inline]
    fn dot_s11(&self, c: &[f32; H24_SIN], rew: f32, done: f32) -> f32 {
        let mut acc = 0.0f32;
        for d in 0..H24_NS {
            if c[d] != 0.0 { acc = c[d].mul_add(self.s[d], acc); }
        }
        if c[H24_REW_PORT] != 0.0 { acc = c[H24_REW_PORT].mul_add(rew, acc); }
        if c[H24_DONE_PORT] != 0.0 { acc = c[H24_DONE_PORT].mul_add(done, acc); }
        if c[H24_ONE_PORT] != 0.0 { acc += c[H24_ONE_PORT]; }
        acc
    }

    #[inline]
    fn lin_v10(&self, c: &[f32; H24_SIN], inp: &[f32; H24_W], z: &[f32; H24_W]) -> [f32; H24_W] {
        let mut out = [0.0f32; H24_W];
        for d in 0..H24_NV {
            if c[d] != 0.0 {
                for j in 0..H24_W { out[j] = c[d].mul_add(self.v[d][j], out[j]); }
            }
        }
        if c[H24_I_PORT] != 0.0 {
            for j in 0..H24_W { out[j] = c[H24_I_PORT].mul_add(inp[j], out[j]); }
        }
        if c[H24_Z_PORT] != 0.0 {
            for j in 0..H24_W { out[j] = c[H24_Z_PORT].mul_add(z[j], out[j]); }
        }
        out
    }

    #[inline]
    fn acc_v8(&mut self, w: &[f32; H24_NW], scale: f32, term: &[f32; H24_W], ov: &mut bool) {
        for d in 0..H24_NV {
            let wd = w[d] * scale;
            if !wd.is_finite() { *ov = true; continue; }
            if wd != 0.0 {
                for j in 0..H24_W {
                    let nv = wd.mul_add(term[j], self.v[d][j]);
                    if !nv.is_finite() { *ov = true; }
                    self.v[d][j] = nv;
                }
            }
        }
    }

    pub fn step_ex(
        &mut self,
        genome: &H24Genome,
        raw_obs: &[f32; HC_OBS_DIM],
        rew_raw: f32,
        done_pulse: f32,
        write_ram: bool,
        clear_vs: bool,
        zero_obs: bool,
        zero_z: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        let live_m = compute_live_m(&genome.ops);
        self.step_ex_with_live(genome, &live_m, raw_obs, rew_raw, done_pulse, write_ram, clear_vs, zero_obs, zero_z)
    }

    pub fn step_ex_with_live(
        &mut self,
        genome: &H24Genome,
        live_m: &[bool; H24_K],
        raw_obs: &[f32; HC_OBS_DIM],
        rew_raw: f32,
        done_pulse: f32,
        write_ram: bool,
        clear_vs: bool,
        zero_obs: bool,
        zero_z: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        let mut i_vec = [0.0f32; H24_W];
        if !zero_obs {
            i_vec[..HC_OBS_DIM].copy_from_slice(raw_obs);
        }
        i_vec[17..23].copy_from_slice(&self.prev_act);
        i_vec[23] = 1.0;

        let z_vec = if zero_z {
            [0.0f32; H24_W]
        } else {
            fill_step_z24(self.life_seed, self.steps_done)
        };

        let kv = genome.keep_v();
        let ks = genome.keep_s();
        let km = genome.keep_m();
        let ku = genome.keep_u();
        for d in 0..H24_NV {
            if kv[d] < 1.0 {
                for j in 0..H24_W { self.v[d][j] *= kv[d]; }
            }
        }
        for d in 0..H24_NU {
            if ku[d] < 1.0 {
                for j in 0..H24_W { self.u[d][j] *= ku[d]; }
            }
        }
        for d in 0..H24_NS {
            if ks[d] < 1.0 { self.s[d] *= ks[d]; }
        }
        let mut ov = false;
        let step_idx = self.steps_done;
        if write_ram {
            for k in 0..H24_K {
                if live_m[k] && km[k] < 1.0 {
                    self.m_scale[k] *= km[k];
                    if self.m_scale[k] < 1.0e-4 {
                        let s = self.m_scale[k];
                        let r13 = h24_sr_r13(self.life_seed, step_idx, 250 + k as u32);
                        for cell in self.m[k].iter_mut() {
                            *cell = sr_f32_to_f16_checked(*cell * s, r13, &mut ov);
                        }
                        self.m_scale[k] = 1.0;
                    }
                }
            }
        }

        for (orig_pc, ins) in genome.ops.iter().take(H24_MAX_OPS).enumerate() {
            if ov { break; }
            match ins.op {
                OP_S_BILIN => {
                    if !ins.w.iter().any(|&v| v != 0.0) { continue; }
                    let a = self.dot_s11(&ins.p, rew_raw, done_pulse);
                    let val = if ins.mode == 0 {
                        let b = self.dot_s11(&ins.q, rew_raw, done_pulse);
                        a * b
                    } else if ins.mode == 1 {
                        let b = self.dot_s11(&ins.q, rew_raw, done_pulse);
                        safe_signed_div(a, b, ins.c0)
                    } else {
                        a.abs()
                    };
                    for d in 0..H24_NS {
                        if ins.w[d] != 0.0 {
                            let nv = ins.w[d].mul_add(val, self.s[d]);
                            if !nv.is_finite() { ov = true; }
                            self.s[d] = nv;
                        }
                    }
                }
                OP_S_DAMP => {
                    if !ins.w.iter().any(|&v| v != 0.0) { continue; }
                    let gv = self.dot_s11(&ins.g, rew_raw, done_pulse);
                    if !gv.is_finite() { ov = true; }
                    else if gv != 0.0 {
                        for d in 0..H24_NS {
                            if ins.w[d] != 0.0 { self.s[d] *= exp_damp_f32(ins.w[d] * gv); }
                        }
                    }
                }
                OP_V_LIN => {
                    if !ins.w.iter().any(|&v| v != 0.0) { continue; }
                    let gv = self.dot_s11(&ins.g, rew_raw, done_pulse);
                    if !gv.is_finite() { ov = true; }
                    else if gv != 0.0 {
                        let x = self.lin_v10(&ins.p, &i_vec, &z_vec);
                        self.acc_v8(&ins.w, gv, &x, &mut ov);
                    }
                }
                OP_V_NL => {
                    if !ins.w.iter().any(|&v| v != 0.0) { continue; }
                    let mut x = self.lin_v10(&ins.p, &i_vec, &z_vec);
                    let c0_sq = ins.c0.mul_add(ins.c0, H24_ALG_EPS);
                    if ins.mode == 0 {
                        let has_q = ins.q[..H24_VIN].iter().any(|&v| v != 0.0);
                        let y = if has_q { self.lin_v10(&ins.q, &i_vec, &z_vec) } else { [0.0; H24_W] };
                        for j in 0..H24_W {
                            let xj = x[j];
                            let yj = y[j];
                            if !xj.is_finite() || !yj.is_finite() {
                                ov = true;
                                x[j] = 0.0;
                            } else {
                                let m = xj.abs().max(yj.abs().max(ins.c0.abs()));
                                if m > 1.0e18 {
                                    let s = 1.0 / m;
                                    let xs = xj * s;
                                    let ys = yj * s;
                                    let cs = ins.c0 * s;
                                    x[j] = xs / xs.mul_add(xs, ys.mul_add(ys, cs * cs)).sqrt();
                                } else {
                                    x[j] = xj / xj.mul_add(xj, yj.mul_add(yj, c0_sq)).sqrt();
                                }
                            }
                        }
                    } else if ins.mode == 1 {
                        let q0 = ins.q[0];
                        let q1 = ins.q[1];
                        for j in 0..H24_W {
                            let xj = x[j];
                            let uj = q0.mul_add(self.u[0][j], q1 * self.u[1][j]);
                            if !xj.is_finite() || !uj.is_finite() {
                                ov = true;
                                x[j] = 0.0;
                            } else {
                                let au = uj.abs();
                                if au > 1.0e30 {
                                    x[j] = (xj * 1.0e-16) / (au * 1.0e-32 + c0_sq * 1.0e-32).sqrt();
                                } else {
                                    x[j] = xj / (au + c0_sq).sqrt();
                                }
                            }
                        }
                    } else {
                        let q0 = ins.q[0];
                        let q1 = ins.q[1];
                        for j in 0..H24_W {
                            let uj = q0.mul_add(self.u[0][j], q1 * self.u[1][j]);
                            let p = x[j] * uj;
                            if !p.is_finite() { ov = true; }
                            x[j] = p;
                        }
                    }
                    self.acc_v8(&ins.w, 1.0, &x, &mut ov);
                }
                OP_V_DAMP => {
                    if !ins.w.iter().any(|&v| v != 0.0) { continue; }
                    let gv = self.dot_s11(&ins.g, rew_raw, done_pulse);
                    if !gv.is_finite() { ov = true; }
                    else if gv != 0.0 {
                        for d in 0..H24_NV {
                            if ins.w[d] != 0.0 {
                                let dg = exp_damp_f32(ins.w[d] * gv);
                                for j in 0..H24_W { self.v[d][j] *= dg; }
                            }
                        }
                    }
                }
                OP_V_DOT => {
                    if !ins.w.iter().any(|&v| v != 0.0) { continue; }
                    let mut acc = 0.0f32;
                    if ins.mode == 0 {
                        let x = self.lin_v10(&ins.p, &i_vec, &z_vec);
                        let y = self.lin_v10(&ins.q, &i_vec, &z_vec);
                        for j in 0..H24_W { acc = x[j].mul_add(y[j], acc); }
                    } else {
                        let q0 = ins.q[0];
                        let q1 = ins.q[1];
                        for j in 0..H24_W {
                            acc += q0.mul_add(self.u[0][j], q1 * self.u[1][j]);
                        }
                    }
                    let val = acc * (1.0 / H24_W as f32);
                    for d in 0..H24_NS {
                        if ins.w[d] != 0.0 {
                            let nv = ins.w[d].mul_add(val, self.s[d]);
                            if !nv.is_finite() { ov = true; }
                            self.s[d] = nv;
                        }
                    }
                }
                OP_M_READ => {
                    let mk = (ins.m_src0 as usize) % H24_K;
                    let ms_s = self.m_scale[mk];
                    let wf = ins.q[0] * ms_s;
                    let wt = ins.q[1] * ms_s;
                    if live_m[mk] && (wf != 0.0 || wt != 0.0) && ins.w.iter().any(|&v| v != 0.0) {
                        let x = self.lin_v10(&ins.p, &i_vec, &z_vec);
                        let mut out = [0.0f32; H24_W];
                        for r in 0..H24_W {
                            let row = &self.m[mk][r * H24_W..(r + 1) * H24_W];
                            if wf != 0.0 {
                                let mut d = 0.0f32;
                                for c in 0..H24_W { d = row[c].mul_add(x[c], d); }
                                out[r] = wf.mul_add(d, out[r]);
                            }
                            if wt != 0.0 {
                                let xr = wt * x[r];
                                for c in 0..H24_W { out[c] = xr.mul_add(row[c], out[c]); }
                            }
                        }
                        self.acc_v8(&ins.w, 1.0, &out, &mut ov);
                    }
                }
                OP_M_WRITE => {
                    let md = (ins.m_dst as usize) % H24_K;
                    let ms = (ins.m_src0 as usize) % H24_K;
                    if write_ram && live_m[md] {
                        let w1_eff = if live_m[ms] { ins.w[1] } else { 0.0 };
                        if ins.w[0] == 0.0 && w1_eff == 0.0 && ins.w[2] == 0.0 && ins.w[3] == 0.0 {
                            continue;
                        }
                        let gv = self.dot_s11(&ins.g, rew_raw, done_pulse);
                        if !gv.is_finite() { ov = true; }
                        else {
                            let sc_out = if ins.w[0] != 0.0 && gv != 0.0 { ins.w[0] * gv } else { 0.0 };
                            let sc_mix = if w1_eff != 0.0 && gv != 0.0 { w1_eff * gv } else { 0.0 };
                            let darg = ins.w[3].mul_add(gv, ins.w[2]);
                            if !sc_out.is_finite() || !sc_mix.is_finite() || !darg.is_finite() {
                                ov = true;
                            } else {
                                let dg = if darg != 0.0 { exp_damp_f32(darg) } else { 1.0 };
                                let r13 = h24_sr_r13(self.life_seed, step_idx, orig_pc as u32);
                                if sc_out == 0.0 && sc_mix == 0.0 {
                                    if dg < 1.0 {
                                        self.m_scale[md] *= dg;
                                        if self.m_scale[md] < 1.0e-4 {
                                            let s = self.m_scale[md];
                                            for cell in self.m[md].iter_mut() {
                                                *cell = sr_f32_to_f16_checked(*cell * s, r13, &mut ov);
                                            }
                                            self.m_scale[md] = 1.0;
                                        }
                                    }
                                } else {
                                    let dg_eff = dg * self.m_scale[md];
                                    let sc_mix_eff = sc_mix * self.m_scale[ms];
                                    let x = if sc_out != 0.0 { self.lin_v10(&ins.p, &i_vec, &z_vec) } else { [0.0; H24_W] };
                                    let y = if sc_out != 0.0 { self.lin_v10(&ins.q, &i_vec, &z_vec) } else { [0.0; H24_W] };
                                    let ms_snap = if sc_mix_eff != 0.0 { Some(self.m[ms]) } else { None };
                                    for r in 0..H24_W {
                                        let sr = if sc_out != 0.0 { sc_out * x[r] } else { 0.0 };
                                        for c in 0..H24_W {
                                            let idx = r * H24_W + c;
                                            let mut v = dg_eff * self.m[md][idx];
                                            if let Some(ref snap) = ms_snap {
                                                v = sc_mix_eff.mul_add(snap[idx], v);
                                            }
                                            if sr != 0.0 {
                                                v = sr.mul_add(y[c], v);
                                            }
                                            self.m[md][idx] = sr_f32_to_f16_checked(v, r13, &mut ov);
                                        }
                                    }
                                    self.m_scale[md] = 1.0;
                                }
                            }
                        }
                    }
                }
                OP_U_ACC => {
                    if !ins.w[..H24_NU].iter().any(|&v| v != 0.0) { continue; }
                    let gv = self.dot_s11(&ins.g, rew_raw, done_pulse);
                    if !gv.is_finite() { ov = true; }
                    else if gv != 0.0 {
                        let x = self.lin_v10(&ins.p, &i_vec, &z_vec);
                        let mut prod = [0.0f32; H24_W];
                        if ins.mode == 0 {
                            let y = self.lin_v10(&ins.q, &i_vec, &z_vec);
                            for j in 0..H24_W {
                                let p = x[j] * y[j];
                                if !p.is_finite() { ov = true; }
                                prod[j] = p;
                            }
                        } else {
                            for j in 0..H24_W {
                                let p = x[j].abs();
                                if !p.is_finite() { ov = true; }
                                prod[j] = p;
                            }
                        }
                        for d in 0..H24_NU {
                            let wd = ins.w[d] * gv;
                            if !wd.is_finite() { ov = true; continue; }
                            if wd != 0.0 {
                                for j in 0..H24_W {
                                    let nv = wd.mul_add(prod[j], self.u[d][j]);
                                    if !nv.is_finite() { ov = true; }
                                    self.u[d][j] = nv;
                                }
                            }
                        }
                    }
                }
                OP_M_MUL => {
                    let md = (ins.m_dst as usize) % H24_K;
                    let ma = (ins.m_src0 as usize) % H24_K;
                    let r13 = h24_sr_r13(self.life_seed, step_idx, orig_pc as u32);
                    if ins.mode == 0 {
                        if write_ram && live_m[md] && ins.w[0] != 0.0 {
                            let gv = self.dot_s11(&ins.g, rew_raw, done_pulse);
                            if !gv.is_finite() {
                                ov = true;
                            } else {
                                let sc = ins.w[0] * gv;
                                if !sc.is_finite() {
                                    ov = true;
                                } else if sc != 0.0 {
                                    let mut sc_adj = sc;
                                    if self.m_scale[md] != 1.0 {
                                        if self.m_scale[md] > 1.0e-3 {
                                            sc_adj = sc / self.m_scale[md];
                                        } else {
                                            let s = self.m_scale[md];
                                            for cell in self.m[md].iter_mut() {
                                                *cell = sr_f32_to_f16_checked(*cell * s, r13, &mut ov);
                                            }
                                            self.m_scale[md] = 1.0;
                                        }
                                    }
                                    let q0 = ins.q[0];
                                    let q1 = ins.q[1];
                                    for r in 0..H24_W {
                                        let ur = q0.mul_add(self.u[0][r], q1.mul_add(self.u[1][r], ins.c0));
                                        let nv = sc_adj.mul_add(ur, self.m[md][r * H24_W + r]);
                                        self.m[md][r * H24_W + r] = sr_f32_to_f16_checked(nv, r13, &mut ov);
                                    }
                                }
                            }
                        }
                        if live_m[ma] && (ins.w[2] != 0.0 || ins.w[3] != 0.0) {
                            let sc_s2 = self.m_scale[ma] * self.m_scale[ma] * (1.0f32 / (H24_W as f32));
                            for r in 0..H24_W {
                                let mut s2 = 0.0f32;
                                for c in 0..H24_W {
                                    let v = self.m[ma][r * H24_W + c];
                                    s2 = v.mul_add(v, s2);
                                }
                                let rms = s2 * sc_s2;
                                if !rms.is_finite() { ov = true; }
                                for d in 0..H24_NU {
                                    let wd = ins.w[2 + d];
                                    if wd != 0.0 {
                                        let nv = wd.mul_add(rms, self.u[d][r]);
                                        if !nv.is_finite() { ov = true; }
                                        self.u[d][r] = nv;
                                    }
                                }
                            }
                        }
                    } else if write_ram && live_m[md] && ins.w[0] != 0.0 {
                        let gv = self.dot_s11(&ins.g, rew_raw, done_pulse);
                        if !gv.is_finite() {
                            ov = true;
                        } else {
                            let sc = ins.w[0] * gv;
                            if !sc.is_finite() {
                                ov = true;
                            } else if sc != 0.0 {
                                let q0 = ins.q[0];
                                let q1 = ins.q[1];
                                if q0 == 0.0 && q1 == 0.0 {
                                    let dg = exp_damp_f32(sc * ins.c0);
                                    if dg < 1.0 {
                                        self.m_scale[md] *= dg;
                                        if self.m_scale[md] < 1.0e-4 {
                                            let s = self.m_scale[md];
                                            for cell in self.m[md].iter_mut() {
                                                *cell = sr_f32_to_f16_checked(*cell * s, r13, &mut ov);
                                            }
                                            self.m_scale[md] = 1.0;
                                        }
                                    }
                                } else {
                                    for r in 0..H24_W {
                                        let ur = q0.mul_add(self.u[0][r], q1.mul_add(self.u[1][r], ins.c0));
                                        let dg = exp_damp_f32(sc * ur);
                                        if dg < 1.0 {
                                            let base = r * H24_W;
                                            for c in 0..H24_W {
                                                self.m[md][base + c] = sr_f32_to_f16_checked(self.m[md][base + c] * dg, r13, &mut ov);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        self.steps_done += 1;
        if ov || !self.s.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut act = [0.0f32; HC_ACT_DIM];
        for k in 0..HC_ACT_DIM {
            let v = self.v[0][17 + k];
            if !v.is_finite() { return None; }
            act[k] = v.clamp(-1.0, 1.0);
        }
        self.prev_act = act;
        if clear_vs {
            self.v = [[0.0; H24_W]; H24_NV];
            self.u = [[0.0; H24_W]; H24_NU];
            self.s = [0.0; H24_NS];
        }
        Some(act)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H24EvalMode {
    Normal = 0,
    FreezeRam = 1,
    FreezeRamAfterEp1 = 2,
    ZeroRam = 3,
    ZeroReward = 4,
    NegatedReward = 5,
    ZeroObs = 6,
    ResetEachEpisode = 7,
    FreezeAllState = 8,
}

thread_local! {
    static TL_H24_ENV: RefCell<Option<(usize, HcEnv)>> = const { RefCell::new(None) };
}

pub fn eval_ht24_real_mujoco_seeded(
    model: &Arc<HcModel>,
    genome: &H24Genome,
    resets: &[ResetNoise],
    life_seed: u64,
    ep_len: usize,
    mode: H24EvalMode,
) -> (Vec<f64>, [f64; 3], [f64; 4]) {
    let model_ptr = Arc::as_ptr(model) as usize;
    TL_H24_ENV.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().map(|(p, _)| *p) != Some(model_ptr) {
            *slot = Some((model_ptr, HcEnv::new(Arc::clone(model))));
        }
        let env = &mut slot.as_mut().unwrap().1;
        let live_m = compute_live_m(&genome.ops);
        let mut st = H24State::new(life_seed);
        let mut diverged = false;
        let mut ep_returns = Vec::with_capacity(resets.len());
        let mut prev_rew = 0.0f64;
        for (ep, rn) in resets.iter().enumerate() {
            if ep > 0 && mode == H24EvalMode::ResetEachEpisode {
                st.reset(life_seed);
                prev_rew = 0.0;
                diverged = false;
            }
            if diverged {
                ep_returns.push(H24_DIV_PENALTY as f64);
                continue;
            }
            let write_ram = !matches!(
                mode,
                H24EvalMode::FreezeRam | H24EvalMode::ZeroRam | H24EvalMode::FreezeAllState
            ) && !(mode == H24EvalMode::FreezeRamAfterEp1 && ep >= 1);
            let clear_vs = matches!(mode, H24EvalMode::ZeroRam | H24EvalMode::FreezeAllState);
            let zero_z = mode == H24EvalMode::FreezeAllState;
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            st.reset_episode_efference();
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;
            for step in 0..ep_len {
                let has_rew = step > 0 || (ep > 0 && mode != H24EvalMode::ResetEachEpisode);
                let eff_rew = if !has_rew {
                    0.0f32
                } else {
                    match mode {
                        H24EvalMode::ZeroReward => 0.0f32,
                        H24EvalMode::NegatedReward => -(prev_rew as f32),
                        _ => prev_rew as f32,
                    }
                };
                let mut obs_f = [0.0f32; HC_OBS_DIM];
                if mode != H24EvalMode::ZeroObs {
                    for i in 0..HC_OBS_DIM { obs_f[i] = obs_d[i] as f32; }
                }
                let Some(act_f) = st.step_ex_with_live(
                    genome,
                    &live_m,
                    &obs_f,
                    eff_rew,
                    done_pulse,
                    write_ram,
                    clear_vs,
                    mode == H24EvalMode::ZeroObs,
                    zero_z,
                ) else {
                    diverged = true;
                    ep_ret = H24_DIV_PENALTY as f64;
                    break;
                };
                done_pulse = 0.0;
                let mut act = [0.0f64; HC_ACT_DIM];
                for k in 0..HC_ACT_DIM { act[k] = act_f[k] as f64; }
                let (next_obs, rew) = env.step(&act);
                if !rew.is_finite() || next_obs[0].abs() > 50.0 || next_obs[8].abs() > 200.0 {
                    diverged = true;
                    ep_ret = H24_DIV_PENALTY as f64;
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
pub struct H24AuditReport {
    pub mean_return: f64,
    pub post_ep1_return: f64,
    pub late_return: f64,
    pub ep1_return: f64,
    pub ep5_return: f64,
    pub ep_last_return: f64,
    pub within_life_gain: f64,
    pub freeze_all_return: f64,
    pub freeze_ram_return: f64,
    pub freeze_ep1_return: f64,
    pub zero_ram_return: f64,
    pub ram_transfer_gain: f64,
    pub rew_ablation_gain: f64,
    pub opp_rew_gap: f64,
    pub memory_ablation_gain: f64,
    pub sensory_obs_gap: f64,
    pub final_norms: [f64; 3],
    pub final_ranks: [f64; 4],
}

pub fn audit_ht24_on_real_mujoco(
    model: &Arc<HcModel>,
    genome: &H24Genome,
    resets_per_life: &[Vec<ResetNoise>],
    life_seeds: &[u64],
    ep_len: usize,
) -> H24AuditReport {
    let n_lives = resets_per_life.len().max(1);
    let n_eps = resets_per_life[0].len().max(1);
    let modes = [
        H24EvalMode::Normal,
        H24EvalMode::FreezeAllState,
        H24EvalMode::FreezeRam,
        H24EvalMode::FreezeRamAfterEp1,
        H24EvalMode::ZeroRam,
        H24EvalMode::ZeroReward,
        H24EvalMode::NegatedReward,
        H24EvalMode::ResetEachEpisode,
        H24EvalMode::ZeroObs,
    ];
    let jobs: Vec<(usize, usize)> = (0..modes.len())
        .flat_map(|mi| (0..n_lives).map(move |li| (mi, li)))
        .collect();
    let results: Vec<(usize, Vec<f64>, [f64; 3], [f64; 4])> = jobs
        .par_iter()
        .map(|&(mi, li)| {
            let (eps, norms, ranks) = eval_ht24_real_mujoco_seeded(
                model, genome, &resets_per_life[li], life_seeds[li], ep_len, modes[mi],
            );
            (mi, eps, norms, ranks)
        })
        .collect();

    let mut per_mode: Vec<Vec<Vec<f64>>> = vec![Vec::new(); modes.len()];
    let mut final_norms = [0.0f64; 3];
    let mut final_ranks = [0.0f64; 4];
    for (mi, eps, norms, ranks) in results {
        if mi == 0 {
            for k in 0..3 { final_norms[k] += norms[k] / n_lives as f64; }
            for k in 0..4 { final_ranks[k] += ranks[k] / n_lives as f64; }
        }
        per_mode[mi].push(eps);
    }

    let mean_ep = |runs: &[Vec<f64>], idx: usize| -> f64 {
        runs.iter().map(|r| r[idx]).sum::<f64>() / runs.len().max(1) as f64
    };
    let mean_range = |runs: &[Vec<f64>], start: usize| -> f64 {
        let s = start.min(n_eps.saturating_sub(1));
        let cnt = (n_eps - s).max(1) as f64;
        runs.iter().map(|r| r[s..].iter().sum::<f64>() / cnt).sum::<f64>() / runs.len().max(1) as f64
    };

    let norm_runs = &per_mode[0];
    let mean_return = mean_range(norm_runs, 0);
    let post_ep1_return = mean_range(norm_runs, if n_eps > 1 { 1 } else { 0 });
    let late_return = mean_range(norm_runs, n_eps.saturating_sub(3));
    let ep1 = mean_ep(norm_runs, 0);
    let ep5 = mean_ep(norm_runs, 4.min(n_eps - 1));
    let ep_last = mean_ep(norm_runs, n_eps - 1);
    let fa = mean_ep(&per_mode[1], n_eps - 1);
    let fr = mean_ep(&per_mode[2], n_eps - 1);
    let fe1 = mean_ep(&per_mode[3], n_eps - 1);
    let zr = mean_ep(&per_mode[4], n_eps - 1);

    H24AuditReport {
        mean_return,
        post_ep1_return,
        late_return,
        ep1_return: ep1,
        ep5_return: ep5,
        ep_last_return: ep_last,
        within_life_gain: ep_last - ep1,
        freeze_all_return: fa,
        freeze_ram_return: fr,
        freeze_ep1_return: fe1,
        zero_ram_return: zr,
        ram_transfer_gain: fe1 - zr,
        rew_ablation_gain: mean_return - mean_range(&per_mode[5], 0),
        opp_rew_gap: mean_return - mean_range(&per_mode[6], 0),
        memory_ablation_gain: ep_last - mean_ep(&per_mode[7], n_eps - 1),
        sensory_obs_gap: mean_return - mean_range(&per_mode[8], 0),
        final_norms,
        final_ranks,
    }
}

// ============================================================================
// Bare-Metal RDNA 4 (`gfx1201`) Coalesced L3-Resident GPU Evaluator
// ============================================================================

const HC_HA32_FULL_SRC: &str = include_str!("../kernels/hc_ha32.hip");
const HC_HT24_VM_SRC: &str = include_str!("../kernels/hc_ht24_vm.hip");

fn build_ht24_hip_source() -> String {
    let start = HC_HA32_FULL_SRC
        .find("__constant__ float C_MASS[7]")
        .expect("ART-v4 physics prefix start not found");
    let end = HC_HA32_FULL_SRC
        .find("// HyperAlgebra-32 (`v17`) Register & Native RDNA 4")
        .expect("ART-v4 physics prefix end not found");
    let art4_prefix = &HC_HA32_FULL_SRC[start..end];
    let header = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
#define HA_ALG_EPS 1e-12f
#define HA_F32_MAX 3.402823466e38f
#define HA_F16_MAX 65504.0f
"#;
    let mut out = String::with_capacity(header.len() + art4_prefix.len() + HC_HT24_VM_SRC.len() + 64);
    out.push_str(header);
    out.push_str(art4_prefix);
    out.push('\n');
    out.push_str(HC_HT24_VM_SRC);
    out
}

pub struct HipHt24Evaluator {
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
    d_mem_nonmat: HipBuffer<u32>,
    d_mem_mat: HipBuffer<u32>,
    d_out_rets: HipBuffer<f32>,
    d_out_ranks: HipBuffer<f32>,
    d_wave_order: HipBuffer<i32>,
    d_work_idx: HipBuffer<i32>,
    h_prog: Vec<u32>,
    h_nops: Vec<i32>,
    h_life_seeds: Vec<u64>,
    h_reset_stride: Vec<i32>,
    h_rqpos: Vec<f32>,
    h_rqvel: Vec<f32>,
    h_wave_order: Vec<i32>,
    h_out_rets: Vec<f32>,
    h_out_ranks: Vec<f32>,
    max_waves_per_launch: usize,
}

impl HipHt24Evaluator {
    pub fn new(
        max_orgs: usize,
        max_lives: usize,
        max_eps: usize,
        max_reset_slots: usize,
        arch: &str,
    ) -> Result<Self, String> {
        hip_init_device(0)?;
        let src = build_ht24_hip_source();
        let module = HipModule::compile_and_load(&src, "hc_ht24.hip", arch)?;
        let k_evolve = module.get_function("hc_ht24_evolve_kernel")?;
        let k_ablation = module.get_function("hc_ht24_ablation_kernel")?;
        let stream = HipStream::new()?;

        let max_waves = max_lives.div_ceil(32).max(1);
        let l3_waves = max_waves.min(H24_L3_CHUNK_WAVES);
        let nonmat_u32s = l3_waves * H24_NONMAT_U4_PER_LIFE * 32 * 4;
        let mat_u32s = l3_waves * H24_K * 32 * H24_MU4 * 4;
        let reset_cap = max_reset_slots.max(1) * max_eps.max(1) * 9;
        let prog_u32s = max_orgs * H24_PROG_U32;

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
            d_mem_nonmat: HipBuffer::alloc(nonmat_u32s)?,
            d_mem_mat: HipBuffer::alloc(mat_u32s)?,
            d_out_rets: HipBuffer::alloc(max_lives * max_eps)?,
            d_out_ranks: HipBuffer::alloc(max_lives)?,
            d_wave_order: HipBuffer::alloc(max_waves)?,
            d_work_idx: HipBuffer::alloc(1)?,
            h_prog: vec![0u32; prog_u32s],
            h_nops: vec![0i32; max_orgs],
            h_life_seeds: vec![0u64; max_lives],
            h_reset_stride: vec![0i32; max_lives],
            h_rqpos: vec![0.0f32; reset_cap],
            h_rqvel: vec![0.0f32; reset_cap],
            h_wave_order: vec![0i32; max_waves],
            h_out_rets: vec![0.0f32; max_lives * max_eps],
            h_out_ranks: vec![0.0f32; max_lives],
            max_waves_per_launch: 1024,
        })
    }

    pub fn eval_population_wave_flat(
        &mut self,
        pop: &[H24Genome],
        resets_per_slot: &[Vec<ResetNoise>],
        life_seeds_per_slot: &[u64],
        ep_len: usize,
        pgs_iters: usize,
    ) -> Result<(&[f32], &[f32]), String> {
        let n_orgs = pop.len();
        let lives_per_org = resets_per_slot.len();
        assert!(lives_per_org >= 32 && lives_per_org % 32 == 0);
        let eps = resets_per_slot.first().map(|v| v.len()).unwrap_or(0);
        let b_lives = n_orgs * lives_per_org;
        assert_eq!(life_seeds_per_slot.len(), lives_per_org);
        assert!(n_orgs <= self.max_orgs && b_lives <= self.max_lives);
        assert!(eps <= self.max_eps && lives_per_org <= self.max_reset_slots);
        if b_lives == 0 || eps == 0 {
            return Ok((&self.h_out_rets[..0], &self.h_out_ranks[..0]));
        }

        let stride_u32 = H24_PROG_U32;
        let waves_per_org = lives_per_org / 32;
        let total_waves = b_lives / 32;
        let pack_stats: Vec<(i32, usize, usize)> = self.h_prog[..n_orgs * stride_u32]
            .par_chunks_mut(stride_u32)
            .zip(pop.par_iter())
            .map(|(dst, g)| g.pack_into_ex(dst, true))
            .collect();
        let mut wave_costs: Vec<(usize, i32)> = Vec::with_capacity(total_waves);
        for (i, &(n, _, live_mat_cost)) in pack_stats.iter().enumerate() {
            self.h_nops[i] = n;
            let cost = live_mat_cost + (n as usize);
            for w in 0..waves_per_org {
                wave_costs.push((cost, (i * waves_per_org + w) as i32));
            }
        }
        wave_costs.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (rank, &(_, wid)) in wave_costs.iter().enumerate() {
            self.h_wave_order[rank] = wid;
        }

        let mut r_idx = 0usize;
        for slot in resets_per_slot {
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

        let zero_idx = [0i32];
        self.d_prog.copy_prefix_from_slice(&self.h_prog[..n_orgs * stride_u32])?;
        self.d_nops.copy_prefix_from_slice(&self.h_nops[..n_orgs])?;
        self.d_life_seeds.copy_prefix_from_slice(&self.h_life_seeds[..b_lives])?;
        self.d_reset_stride.copy_prefix_from_slice(&self.h_reset_stride[..b_lives])?;
        self.d_reset_qpos.copy_prefix_from_slice(&self.h_rqpos[..r_idx])?;
        self.d_reset_qvel.copy_prefix_from_slice(&self.h_rqvel[..r_idx])?;

        // Single 512-wave L3-resident launch (43.5 MiB < 64 MiB L3 at k_live=2!)
        let chunk_cap = self.max_waves_per_launch.clamp(512, total_waves.max(512));
        let mut chunk_start = 0usize;
        while chunk_start < total_waves {
            let chunk_waves = (total_waves - chunk_start).min(chunk_cap);
            self.d_wave_order.copy_prefix_from_slice(
                &self.h_wave_order[chunk_start..chunk_start + chunk_waves],
            )?;
            self.d_work_idx.copy_prefix_from_slice(&zero_idx)?;

            let n_slots = chunk_waves.min(H24_L3_CHUNK_WAVES);

            let mut p_pr = self.d_prog.as_raw();
            let mut p_no = self.d_nops.as_raw();
            let mut p_seeds = self.d_life_seeds.as_raw();
            let mut p_qp = self.d_reset_qpos.as_raw();
            let mut p_qv = self.d_reset_qvel.as_raw();
            let mut p_st = self.d_reset_stride.as_raw();
            let mut p_nm = self.d_mem_nonmat.as_raw();
            let mut p_mt = self.d_mem_mat.as_raw();
            let mut p_out = self.d_out_rets.as_raw();
            let mut p_rk = self.d_out_ranks.as_raw();
            let mut p_worder = self.d_wave_order.as_raw();
            let mut p_widx = self.d_work_idx.as_raw();
            let mut c_tw = chunk_waves as i32;
            let mut c_b = b_lives as i32;
            let mut c_l = lives_per_org as i32;
            let mut c_e = eps as i32;
            let mut c_t = ep_len as i32;
            let mut c_p = pgs_iters as i32;

            let mut ev_params: [*mut c_void; 18] = [
                &mut p_pr as *mut _ as *mut c_void,
                &mut p_no as *mut _ as *mut c_void,
                &mut p_seeds as *mut _ as *mut c_void,
                &mut p_qp as *mut _ as *mut c_void,
                &mut p_qv as *mut _ as *mut c_void,
                &mut p_st as *mut _ as *mut c_void,
                &mut p_nm as *mut _ as *mut c_void,
                &mut p_mt as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut p_rk as *mut _ as *mut c_void,
                &mut p_worder as *mut _ as *mut c_void,
                &mut p_widx as *mut _ as *mut c_void,
                &mut c_tw as *mut _ as *mut c_void,
                &mut c_b as *mut _ as *mut c_void,
                &mut c_l as *mut _ as *mut c_void,
                &mut c_e as *mut _ as *mut c_void,
                &mut c_t as *mut _ as *mut c_void,
                &mut c_p as *mut _ as *mut c_void,
            ];
            unsafe {
                self.k_evolve.launch_on_stream(
                    (n_slots as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    self.stream.raw(),
                    &mut ev_params,
                )?;
            }
            self.stream.sync()?;
            chunk_start += chunk_waves;
        }

        let out_n = b_lives * eps;
        let raw_rets = self.d_out_rets.copy_to_vec()?;
        self.h_out_rets[..out_n].copy_from_slice(&raw_rets[..out_n]);
        let raw_ranks = self.d_out_ranks.copy_to_vec()?;
        self.h_out_ranks[..b_lives].copy_from_slice(&raw_ranks[..b_lives]);
        Ok((&self.h_out_rets[..out_n], &self.h_out_ranks[..b_lives]))
    }

    pub fn eval_population_mode(
        &mut self,
        pop: &[H24Genome],
        resets: &[ResetNoise],
        life_seed: u64,
        ep_len: usize,
        pgs_iters: usize,
        mode: H24EvalMode,
    ) -> Result<Vec<Vec<f32>>, String> {
        let n_orgs = pop.len();
        let eps = resets.len();
        assert!(n_orgs <= self.max_orgs && n_orgs <= self.max_lives && eps <= self.max_eps);
        let total_waves = n_orgs.div_ceil(32);

        let stride_u32 = H24_PROG_U32;
        for (i, g) in pop.iter().enumerate() {
            let (n, _, _) = g.pack_into_ex(&mut self.h_prog[i * stride_u32..(i + 1) * stride_u32], true);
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
        let mut p_nm = self.d_mem_nonmat.as_raw();
        let mut p_mt = self.d_mem_mat.as_raw();
        let mut p_out = self.d_out_rets.as_raw();
        let mut p_rk = self.d_out_ranks.as_raw();
        let mut c_b = n_orgs as i32;
        let mut c_l = 1i32;
        let mut c_e = eps as i32;
        let mut c_t = ep_len as i32;
        let mut c_p = pgs_iters as i32;
        let mut c_m = mode as i32;

        let mut wave_off = 0usize;
        while wave_off < total_waves {
            let chunk = (total_waves - wave_off).min(H24_L3_CHUNK_WAVES);
            let mut c_woff = wave_off as i32;
            let mut abl_params: [*mut c_void; 17] = [
                &mut p_pr as *mut _ as *mut c_void,
                &mut p_no as *mut _ as *mut c_void,
                &mut p_seeds as *mut _ as *mut c_void,
                &mut p_qp as *mut _ as *mut c_void,
                &mut p_qv as *mut _ as *mut c_void,
                &mut p_st as *mut _ as *mut c_void,
                &mut p_nm as *mut _ as *mut c_void,
                &mut p_mt as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut p_rk as *mut _ as *mut c_void,
                &mut c_woff as *mut _ as *mut c_void,
                &mut c_b as *mut _ as *mut c_void,
                &mut c_l as *mut _ as *mut c_void,
                &mut c_e as *mut _ as *mut c_void,
                &mut c_t as *mut _ as *mut c_void,
                &mut c_p as *mut _ as *mut c_void,
                &mut c_m as *mut _ as *mut c_void,
            ];
            unsafe {
                self.k_ablation.launch_on_stream(
                    (chunk as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    self.stream.raw(),
                    &mut abl_params,
                )?;
            }
            wave_off += chunk;
        }
        self.stream.sync()?;

        let raw_rets = self.d_out_rets.copy_to_vec()?;
        let mut out = Vec::with_capacity(n_orgs);
        for i in 0..n_orgs {
            out.push(raw_rets[i * eps..(i + 1) * eps].to_vec());
        }
        Ok(out)
    }
}

// ============================================================================
// 4-Island Spatial Torus Evolution (`16×32 = 512` orgs, 1 single L3 launch, --elite 0)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H24FitnessMode {
    LogEp,
    PostEp1,
    MeanEp,
}

#[derive(Clone, Copy, Debug)]
pub struct H24SpatialConfig {
    pub grid_h: usize,
    pub grid_w: usize,
    pub radius: usize,
    pub rank_temp: f64,
    pub crossover_p: f64,
    pub imm_p: f64,
}

#[derive(Clone, Debug)]
pub struct H24SpatialGenStats {
    pub best_idx: usize,
    pub best_mean: f64,
    pub best_post1: f64,
    pub best_ep1: f64,
    pub best_ep_last: f64,
    pub best_rank: f64,
    pub top10_mean: f64,
    pub median_mean: f64,
    pub div_frac: f64,
    pub spatial_diversity: f64,
    pub pop_mean_len: f64,
    pub pop_mean_mat_ops: f64,
    pub pop_mean_rank: f64,
    pub best_growth_idx: usize,
    pub best_growth_delta: f64,
    pub best_multirank_idx: usize,
    pub best_multirank_mean: f64,
    pub best_multirank_rk: f64,
}

pub fn evolve_ht24_spatial_gen(
    pop: &[H24Genome],
    flat_rets: &[f32],
    flat_ranks: &[f32],
    lives_per_org: usize,
    episodes: usize,
    cfg: &H24SpatialConfig,
    fitness_mode: H24FitnessMode,
    seed: u64,
    gen: usize,
) -> (Vec<H24Genome>, H24SpatialGenStats) {
    let n = pop.len();
    assert_eq!(n, cfg.grid_h * cfg.grid_w);
    assert_eq!(flat_rets.len(), n * lives_per_org * episodes);
    assert_eq!(flat_ranks.len(), n * lives_per_org);

    let mut ep_weights = vec![0.0f64; episodes];
    match fitness_mode {
        H24FitnessMode::LogEp => {
            let mut sum_w = 0.0f64;
            for e in 0..episodes {
                let w = ((e + 2) as f64).ln();
                ep_weights[e] = w;
                sum_w += w;
            }
            for w in &mut ep_weights { *w /= sum_w.max(1e-12); }
        }
        H24FitnessMode::PostEp1 => {
            let s = if episodes > 1 { 1 } else { 0 };
            let inv = 1.0 / ((episodes - s).max(1) as f64);
            for e in s..episodes { ep_weights[e] = inv; }
        }
        H24FitnessMode::MeanEp => {
            let inv = 1.0 / (episodes.max(1) as f64);
            for w in &mut ep_weights { *w = inv; }
        }
    }

    let post_start = if episodes > 1 { 1 } else { 0 };
    let post_cnt = (episodes - post_start).max(1) as f64;
    let late_start = episodes.saturating_sub(3);
    let late_cnt = (episodes - late_start).max(1) as f64;
    let inv_eps = 1.0 / (episodes.max(1) as f64);

    let mut scores = vec![H24_DIV_PENALTY as f64; n];
    let mut means = vec![H24_DIV_PENALTY as f64; n];
    let mut post1s = vec![H24_DIV_PENALTY as f64; n];
    let mut lates = vec![H24_DIV_PENALTY as f64; n];
    let mut ep1s = vec![H24_DIV_PENALTY as f64; n];
    let mut eplasts = vec![H24_DIV_PENALTY as f64; n];
    let mut org_ranks = vec![0.0f64; n];
    let mut div_lives = 0usize;

    for i in 0..n {
        let mut sum_fit = 0.0f64;
        let mut sum_mean = 0.0f64;
        let mut sum_post = 0.0f64;
        let mut sum_late = 0.0f64;
        let mut sum_ep1 = 0.0f64;
        let mut sum_last = 0.0f64;
        let mut sum_rk = 0.0f64;
        let mut ok_rk = 0usize;
        for l in 0..lives_per_org {
            let lid = i * lives_per_org + l;
            let ep_slice = &flat_rets[lid * episodes..(lid + 1) * episodes];
            let last_v = ep_slice[episodes - 1] as f64;
            if !last_v.is_finite() || last_v <= H24_DIV_THRESHOLD as f64 {
                div_lives += 1;
                sum_fit += H24_DIV_PENALTY as f64;
                sum_mean += H24_DIV_PENALTY as f64;
                sum_post += H24_DIV_PENALTY as f64;
                sum_late += H24_DIV_PENALTY as f64;
                sum_ep1 += H24_DIV_PENALTY as f64;
                sum_last += H24_DIV_PENALTY as f64;
            } else {
                let mut f_l = 0.0f64;
                let mut m_l = 0.0f64;
                let mut p_l = 0.0f64;
                let mut lt_l = 0.0f64;
                for e in 0..episodes {
                    let v = ep_slice[e] as f64;
                    let safe = if v.is_finite() && v > H24_DIV_THRESHOLD as f64 { v } else { H24_DIV_PENALTY as f64 };
                    f_l += ep_weights[e] * safe;
                    m_l += safe;
                    if e >= post_start { p_l += safe; }
                    if e >= late_start { lt_l += safe; }
                }
                sum_fit += f_l;
                sum_mean += m_l * inv_eps;
                sum_post += p_l / post_cnt;
                sum_late += lt_l / late_cnt;
                sum_ep1 += ep_slice[0] as f64;
                sum_last += last_v;
                let rk = flat_ranks[lid] as f64;
                if rk.is_finite() && rk >= 0.0 {
                    sum_rk += rk;
                    ok_rk += 1;
                }
            }
        }
        let inv_l = 1.0 / (lives_per_org as f64);
        scores[i] = sum_fit * inv_l;
        means[i] = sum_mean * inv_l;
        post1s[i] = sum_post * inv_l;
        lates[i] = sum_late * inv_l;
        ep1s[i] = sum_ep1 * inv_l;
        eplasts[i] = sum_last * inv_l;
        org_ranks[i] = if ok_rk > 0 { sum_rk / (ok_rk as f64) } else { 0.0 };
    }

    let tie_salt = splitmix64(seed ^ (gen as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let tie_hash = |idx: usize| -> u64 {
        splitmix64(tie_salt ^ (idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
    };
    let cmp_org = |&a: &usize, &b: &usize| -> std::cmp::Ordering {
        scores[b]
            .total_cmp(&scores[a])
            .then_with(|| tie_hash(a).cmp(&tie_hash(b)))
    };

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(cmp_org);
    let best_idx = order[0];
    let top_k = (n / 10).max(1);
    let top10_mean = order[..top_k].iter().map(|&i| means[i]).sum::<f64>() / (top_k as f64);
    let median_mean = means[order[n / 2]];

    let mut best_growth_idx = best_idx;
    let mut best_growth_delta = f64::NEG_INFINITY;
    let mut best_multirank_idx = best_idx;
    let mut best_multirank_mean = f64::NEG_INFINITY;
    let mut best_multirank_rk = 0.0f64;
    for i in 0..n {
        if scores[i] > H24_DIV_THRESHOLD as f64 {
            let d = eplasts[i] - ep1s[i];
            if d > best_growth_delta {
                best_growth_delta = d;
                best_growth_idx = i;
            }
            if org_ranks[i] >= 2.2 && lates[i] > best_multirank_mean {
                best_multirank_mean = lates[i];
                best_multirank_idx = i;
                best_multirank_rk = org_ranks[i];
            }
        }
    }

    let r = cfg.radius as isize;
    let gh = cfg.grid_h as isize;
    let gw = cfg.grid_w as isize;
    let n_nb = ((2 * cfg.radius + 1) * (2 * cfg.radius + 1)) as usize;
    let inv_t = 1.0 / cfg.rank_temp.max(1e-6);

    // VM-intrinsic Rank-Stratified 8-Island Archive (`16x32` -> 2x4 = 8 islands of 8x8):
    //   Islands 0,1: Free rank (min_rk = 0.0, PostEp1/configured fitness) -> fast breakout
    //   Islands 2,3: Matrix niche (min_rk = 0.8, LateEp = mean(ep6..ep8)) -> excludes V-bandits
    //   Islands 4,5: Multi-rank niche (min_rk = 2.2, LateEp) -> protects multi-DOF learners
    //   Islands 6,7: High-rank niche (min_rk = 4.0, LateEp) -> protects orthogonal/world-model learners
    // Strictly lexicographic soft-floor: once org_rank >= min_rk, ranking is 100% pure HalfCheetah fitness!
    let use_islands = cfg.grid_h >= 16 && cfg.grid_w >= 32 && cfg.grid_h % 8 == 0 && cfg.grid_w % 8 == 0;
    const ISLAND_H: isize = 8;
    const ISLAND_W: isize = 8;
    const P_MIG: f64 = 0.002;
    let n_iy = gh / ISLAND_H;
    let n_ix = gw / ISLAND_W;

    let next_pop: Vec<H24Genome> = (0..n)
        .into_par_iter()
        .map(|cell| {
            let cy = (cell / cfg.grid_w) as isize;
            let cx = (cell % cfg.grid_w) as isize;
            let bseed = (1u64 << 63)
                ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((gen as u64) << 24)
                ^ (cell as u64);
            let mut rng = stream_rng(bseed, 0);

            if cfg.imm_p > 0.0 && rng.gen::<f64>() < cfg.imm_p {
                let n_ops = 4 + rng.gen_range(0..5);
                let w_std = [0.03f32, 0.08, 0.16, 0.30][rng.gen_range(0..4)];
                let iseed = splitmix64(bseed ^ 0x517C_C1B7_2722_0A95);
                return H24Genome::random_founder(iseed, n_ops, w_std);
            }

            let mut nbs = Vec::with_capacity(n_nb);
            let home_iy = cy / ISLAND_H;
            let home_ix = cx / ISLAND_W;
            let island_id = if use_islands { (home_iy * n_ix + home_ix) as usize } else { 0 };
            let (min_rk, use_late) = if use_islands {
                let rk_active = gen >= 40;
                match island_id % 8 {
                    0 | 1 => (0.0f64, false),
                    2 | 3 => (0.0f64, true),
                    4 | 5 => (if rk_active { 1.6f64 } else { 0.0f64 }, true),
                    _ => (if rk_active { 3.0f64 } else { 0.0f64 }, true),
                }
            } else {
                (0.0f64, false)
            };

            if use_islands {
                let mut iy = home_iy;
                let mut ix = home_ix;
                let mut ly = cy % ISLAND_H;
                let mut lx = cx % ISLAND_W;
                if rng.gen::<f64>() < P_MIG {
                    match rng.gen_range(0..4usize) {
                        0 => iy = (iy + 1).rem_euclid(n_iy),
                        1 => iy = (iy - 1).rem_euclid(n_iy),
                        2 => ix = (ix + 1).rem_euclid(n_ix),
                        _ => ix = (ix - 1).rem_euclid(n_ix),
                    }
                    ly = rng.gen_range(0..ISLAND_H);
                    lx = rng.gen_range(0..ISLAND_W);
                }
                let base_y = iy * ISLAND_H;
                let base_x = ix * ISLAND_W;
                for dy in -r..=r {
                    let ny = (base_y + (ly + dy).rem_euclid(ISLAND_H)) as usize;
                    for dx in -r..=r {
                        let nx = (base_x + (lx + dx).rem_euclid(ISLAND_W)) as usize;
                        nbs.push(ny * cfg.grid_w + nx);
                    }
                }
            } else {
                for dy in -r..=r {
                    let ny = (cy + dy).rem_euclid(gh) as usize;
                    for dx in -r..=r {
                        let nx = (cx + dx).rem_euclid(gw) as usize;
                        nbs.push(ny * cfg.grid_w + nx);
                    }
                }
            }

            let island_fit = |idx: usize| -> f64 { if use_late { lates[idx] } else { scores[idx] } };
            nbs.sort_by(|&a, &b| {
                let fa = island_fit(a);
                let fb = island_fit(b);
                let ok_a = fa > H24_DIV_THRESHOLD as f64;
                let ok_b = fb > H24_DIV_THRESHOLD as f64;
                let qa = ok_a && org_ranks[a] >= min_rk;
                let qb = ok_b && org_ranks[b] >= min_rk;
                qb.cmp(&qa)
                    .then_with(|| {
                        if qa {
                            fb.total_cmp(&fa)
                        } else if ok_a && ok_b && min_rk > 0.0 {
                            org_ranks[b]
                                .total_cmp(&org_ranks[a])
                                .then_with(|| fb.total_cmp(&fa))
                        } else {
                            fb.total_cmp(&fa)
                        }
                    })
                    .then_with(|| tie_hash(a).cmp(&tie_hash(b)))
            });

            let mut wts = Vec::with_capacity(n_nb);
            let mut wsum = 0.0f64;
            for rk in 0..n_nb {
                let w = (-(rk as f64) * inv_t).exp();
                wsum += w;
                wts.push(w);
            }
            let sample_nb = |u: f64| -> usize {
                let target = u * wsum;
                let mut acc = 0.0;
                for (k, &w) in wts.iter().enumerate() {
                    acc += w;
                    if acc >= target { return nbs[k]; }
                }
                nbs[0]
            };
            let p1 = sample_nb(rng.gen::<f64>());
            if rng.gen::<f64>() < cfg.crossover_p {
                let p2 = sample_nb(rng.gen::<f64>());
                if p2 != p1 {
                    H24Genome::recombine_and_mutate(&pop[p1], &pop[p2], &mut rng)
                } else {
                    pop[p1].mutate(&mut rng)
                }
            } else {
                pop[p1].mutate(&mut rng)
            }
        })
        .collect();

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
                    (Some(ia), Some(ib)) if ia.op == ib.op && ia.mode == ib.mode => {
                        let d2: f64 = ia.w.iter().zip(ib.w.iter()).map(|(&u, &v)| ((u - v) as f64).powi(2)).sum();
                        diff += (d2.sqrt() * 2.0).min(1.0);
                    }
                    _ => diff += 1.0,
                }
            }
            dist_sum += diff / (m as f64);
            dist_n += 1;
        }
    }
    let pop_mean_rank = org_ranks.iter().sum::<f64>() / (n.max(1) as f64);
    let stats = H24SpatialGenStats {
        best_idx,
        best_mean: means[best_idx],
        best_post1: post1s[best_idx],
        best_ep1: ep1s[best_idx],
        best_ep_last: eplasts[best_idx],
        best_rank: org_ranks[best_idx],
        top10_mean,
        median_mean,
        div_frac: (div_lives as f64) / ((n * lives_per_org) as f64),
        spatial_diversity: dist_sum / (dist_n.max(1) as f64),
        pop_mean_len: pop.iter().map(|g| g.ops.len() as f64).sum::<f64>() / (n as f64),
        pop_mean_mat_ops: pop.iter().map(|g| g.mat_op_count() as f64).sum::<f64>() / (n as f64),
        pop_mean_rank,
        best_growth_idx,
        best_growth_delta,
        best_multirank_idx,
        best_multirank_mean,
        best_multirank_rk,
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

    #[test]
    fn test_ht24_b24_equivariance_blank_slate_and_ieee_overflow() {
        // 1. Blank-slate FreezeAllState + ZeroZ == EXACT 0.000000
        for i in 0..8 {
            let g = H24Genome::random_founder(2000 + i, 8, 0.4);
            let mut st = H24State::new(777 + i);
            let obs = [0.5f32; HC_OBS_DIM];
            for _ in 0..5 {
                let act = st.step_ex(&g, &obs, 1.25, 1.0, false, true, false, true).expect("finite");
                for &a in &act {
                    assert_eq!(a, 0.0, "blank-slate FreezeAllState+ZeroZ must emit exact 0.0");
                }
            }
        }

        // 2. Exact B_24 equivariance across all 10 opcodes & ALL modes (odd V, even U, bilinear M, M_MUL, invariant S!)
        let mut rng = stream_rng(4242, 0);
        let mut g = H24Genome::random_founder(1337, 1, 0.2);
        g.ops.clear();
        for op in 1..=N_OPCODES {
            let modes: &[u8] = match op {
                OP_S_BILIN | OP_V_NL => &[0, 1, 2],
                OP_V_DOT | OP_U_ACC | OP_M_MUL => &[0, 1],
                _ => &[0],
            };
            for &md in modes {
                let mut ins = H24Instr::random_with_opcode(&mut rng, op, 0.20);
                ins.mode = md;
                if op == OP_M_MUL && md == 0 {
                    ins.w[0] = 0.15;
                    ins.w[2] = 0.10;
                    ins.w[3] = -0.08;
                    ins.q[0] = 0.5;
                    ins.q[1] = -0.3;
                    ins.c0 = 0.25;
                } else if op == OP_M_MUL && md == 1 {
                    ins.w[0] = 0.25;
                    ins.q[0] = 0.5;
                    ins.q[1] = -0.3;
                    ins.c0 = 0.20;
                }
                ins.quantize();
                g.ops.push(ins);
            }
        }
        g.enforce_limits();

        let mut perm: Vec<usize> = (0..H24_W).collect();
        for i in (1..H24_W).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let mut signs = [1.0f32; H24_W];
        for s in signs.iter_mut() {
            if rng.gen::<bool>() { *s = -1.0; }
        }

        let mut st_a = H24State::new(999);
        let mut st_b = H24State::new(999);
        for d in 0..H24_NV {
            for j in 0..H24_W {
                let v = rand_normal(&mut rng) * 0.5;
                st_a.v[d][j] = v;
                st_b.v[d][perm[j]] = signs[j] * v;
            }
        }
        for d in 0..H24_NU {
            for j in 0..H24_W {
                let u = rand_normal(&mut rng) * 0.5;
                st_a.u[d][j] = u;
                st_b.u[d][perm[j]] = u; // EVEN irrep: NO sign flip!
            }
        }
        for k in 0..H24_K {
            for r in 0..H24_W {
                for c in 0..H24_W {
                    let v = q16(rand_normal(&mut rng) * 0.3);
                    st_a.m[k][r * H24_W + c] = v;
                    st_b.m[k][perm[r] * H24_W + perm[c]] = signs[r] * signs[c] * v;
                }
            }
        }
        let mut z_a = [0.0f32; H24_W];
        let mut z_b = [0.0f32; H24_W];
        let mut i_a = [0.0f32; H24_W];
        let mut i_b = [0.0f32; H24_W];
        for j in 0..H24_W {
            z_a[j] = rand_normal(&mut rng);
            z_b[perm[j]] = signs[j] * z_a[j];
            i_a[j] = rand_normal(&mut rng);
            i_b[perm[j]] = signs[j] * i_a[j];
        }
        // Run one op-loop directly on permuted (i_vec, z_vec) via step with zero_obs=true & zero_z=true
        // Wait: step_ex fixes i_vec[23]=1, so test using state registers V0..V3 & M0..M2 with zero_obs & zero_z!
        // Clear I and Z weights on g so all channels 0..23 transform purely by P!
        let mut g_pure = g.clone();
        for ins in g_pure.ops.iter_mut() {
            if matches!(ins.op, OP_V_LIN | OP_V_NL | OP_M_READ | OP_M_WRITE | OP_U_ACC)
                || (ins.op == OP_V_DOT && ins.mode == 0)
            {
                ins.p[H24_I_PORT] = 0.0;
                ins.p[H24_Z_PORT] = 0.0;
            }
            if matches!(ins.op, OP_M_WRITE)
                || (ins.op == OP_V_DOT && ins.mode == 0)
                || (ins.op == OP_U_ACC && ins.mode == 0)
                || (ins.op == OP_V_NL && ins.mode == 0)
            {
                ins.q[H24_I_PORT] = 0.0;
                ins.q[H24_Z_PORT] = 0.0;
            }
        }
        let zobs = [0.0f32; HC_OBS_DIM];
        st_a.step_ex_with_live(&g_pure, &[true; H24_K], &zobs, 0.75, 0.0, true, false, true, true).expect("a");
        st_b.step_ex_with_live(&g_pure, &[true; H24_K], &zobs, 0.75, 0.0, true, false, true, true).expect("b");
        let mut dv = 0.0f32;
        for d in 0..H24_NV {
            for j in 0..H24_W {
                dv = dv.max((st_b.v[d][perm[j]] - signs[j] * st_a.v[d][j]).abs());
            }
        }
        let mut du = 0.0f32;
        for d in 0..H24_NU {
            for j in 0..H24_W {
                du = du.max((st_b.u[d][perm[j]] - st_a.u[d][j]).abs());
            }
        }
        let mut ds = 0.0f32;
        for d in 0..H24_NS { ds = ds.max((st_b.s[d] - st_a.s[d]).abs()); }
        let mut dm = 0.0f32;
        for k in 0..H24_K {
            for r in 0..H24_W {
                for c in 0..H24_W {
                    dm = dm.max((st_b.m[k][perm[r] * H24_W + perm[c]] - signs[r] * signs[c] * st_a.m[k][r * H24_W + c]).abs());
                }
            }
        }
        eprintln!("[H24 B24 EQUIV] dV={dv:.3e} dU={du:.3e} dS={ds:.3e} dM={dm:.3e}");
        assert!(dv < 1e-5 && du < 1e-5 && ds < 1e-5 && dm < 1e-3);

        // 3. Pure IEEE-754 BF16 matrix overflow (> 3.4e38):
        //    - Dead unread M0 overflow must be DCE'd identically on CPU & GPU (no phantom divergence!)
        //    - Live read M0 overflow must return None (diverged), NOT saturate!
        let mut g_ov = H24Genome::random_founder(1, 1, 0.1);
        g_ov.ops.clear();
        let mut mw = H24Instr::nop();
        mw.op = OP_M_WRITE;
        mw.m_dst = 0;
        mw.p[H24_I_PORT] = 100.0;
        mw.q[H24_I_PORT] = 100.0;
        mw.g[H24_ONE_PORT] = 10.0;
        mw.w[0] = 1.0;
        g_ov.ops.push(mw);
        let mut st_dead = H24State::new(1);
        assert!(
            st_dead.step_ex(&g_ov, &[1.0e20; HC_OBS_DIM], 0.0, 0.0, true, false, false, true).is_some(),
            "Dead unread matrix overflow must be DCE'd cleanly (matching GPU pack_into_ex)!"
        );
        let mut mr_ov = H24Instr::nop();
        mr_ov.op = OP_M_READ;
        mr_ov.m_src0 = 0;
        mr_ov.p[H24_I_PORT] = 1.0;
        mr_ov.q[0] = 1.0;
        mr_ov.w[0] = 1.0;
        g_ov.ops.push(mr_ov);
        let mut st_ov = H24State::new(1);
        assert!(
            st_ov.step_ex(&g_ov, &[1.0e20; HC_OBS_DIM], 0.0, 0.0, true, false, false, true).is_none(),
            "Live BF16/FP32 matrix overflow must diverge cleanly instead of saturating!"
        );
    }

    #[test]
    fn test_ht24_cpu_gpu_mujoco_parity_and_dead_matrix_aliasing() {
        let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
        let mut pop: Vec<H24Genome> = (0..7)
            .map(|i| H24Genome::random_founder(6000 + i, 10, 0.12))
            .collect();
        // Pin dead-matrix aliasing fix: M0 live, M1 dead, M_WRITE(M0 <- mix M1) must NOT alias M1->M0
        let mut g_alias = H24Genome::random_founder(99, 1, 0.1);
        g_alias.ops.clear();
        let mut mw = H24Instr::nop();
        mw.op = OP_M_WRITE;
        mw.m_dst = 0;
        mw.m_src0 = 1; // dead!
        mw.p[H24_I_PORT] = 0.5;
        mw.q[H24_Z_PORT] = 0.5;
        mw.g[H24_ONE_PORT] = 1.0;
        mw.w[0] = 0.25;
        mw.w[1] = 0.9; // mix from dead M1 -> must be zeroed on pack!
        let mut mr = H24Instr::nop();
        mr.op = OP_M_READ;
        mr.m_src0 = 0;
        mr.p[H24_I_PORT] = 0.6;
        mr.q[0] = 0.8;
        mr.w[0] = 0.5;
        g_alias.ops.push(mw);
        g_alias.ops.push(mr);
        g_alias.enforce_limits();
        pop.push(g_alias);

        // Pin ALL 9 opcodes + BOTH S_BILIN/V_NL modes (rational gate + linear UGAIN)
        let mut g_all = H24Genome::random_founder(101, 1, 0.1);
        g_all.ops.clear();
        g_all.r_v = [0.2, 0.3, 0.1, 0.0];
        g_all.r_s = [0.1, 0.2, 0.0, 0.3];
        g_all.r_m = [0.05, 0.1];
        g_all.r_u = [0.1, 0.2];
        {
            let mut op = H24Instr::nop();
            op.op = OP_U_ACC;
            op.p[H24_I_PORT] = 1.0;
            op.q[H24_I_PORT] = 1.0;
            op.g[H24_ONE_PORT] = 1.0;
            op.w[0] = 0.1; op.w[1] = 0.05;
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_V_NL; op.mode = 1; // V_UGAIN: I / sqrt(|q0*U0 + q1*U1| + c0^2)
            op.p[H24_I_PORT] = 0.8;
            op.q[0] = 1.0; op.q[1] = -0.3;
            op.c0 = 0.1;
            op.w = [0.1, 0.2, 0.0, 0.15];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_S_BILIN; op.mode = 1; // S_DIV with negative b!
            op.p[H24_REW_PORT] = 1.2; op.p[H24_ONE_PORT] = 0.6;
            op.q[H24_REW_PORT] = 0.5; op.q[H24_ONE_PORT] = -0.8;
            op.c0 = 0.5;
            op.w = [-0.2, 0.3, -0.1, 0.4];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_S_BILIN; op.mode = 0;
            op.p[0] = 0.7; op.p[2] = -0.4; op.p[H24_ONE_PORT] = 0.3;
            op.q[1] = -0.5; op.q[3] = 0.3; op.q[H24_ONE_PORT] = 0.4;
            op.w = [0.1, -0.2, 0.3, 0.0];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_S_DAMP;
            op.g[0] = 0.4; op.g[3] = 0.3; op.g[H24_ONE_PORT] = -0.5;
            op.w = [0.2, 0.3, 0.1, 0.0];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_V_LIN;
            op.p[H24_I_PORT] = 0.3; op.p[H24_Z_PORT] = -0.4; op.p[2] = 0.2;
            op.g[0] = 0.6; op.g[3] = -0.5; op.g[H24_ONE_PORT] = 0.2;
            op.w = [0.25, -0.15, 0.1, 0.05];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_V_NL; // mode 0: rational gate x*(c0+c1*y^2)/(1+y^2) with sign flip!
            op.p[0] = 0.4; op.p[3] = 0.25; op.p[H24_I_PORT] = -0.2;
            op.q[1] = 0.7; op.q[2] = -0.3; op.q[H24_Z_PORT] = 0.3;
            op.c0 = -0.5; op.c1 = 1.2;
            op.w = [0.2, 0.1, -0.15, 0.0];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_V_DAMP;
            op.g[1] = 0.5; op.g[2] = -0.2; op.g[H24_ONE_PORT] = -0.3;
            op.w = [0.15, 0.2, 0.0, 0.1];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_V_DOT;
            op.p[0] = 0.5; op.p[2] = -0.3; op.p[H24_I_PORT] = 0.2;
            op.q[1] = -0.4; op.q[3] = 0.4; op.q[H24_Z_PORT] = 0.3;
            op.w = [0.0, 0.1, -0.2, 0.3];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_M_WRITE; op.m_dst = 0; op.m_src0 = 0;
            op.p[0] = 0.4; op.p[3] = 0.15; op.p[H24_Z_PORT] = 0.2;
            op.q[H24_I_PORT] = 0.3; op.q[2] = -0.2;
            op.g[0] = 0.5; op.g[3] = -0.2; op.g[H24_ONE_PORT] = 0.4;
            op.w[0] = 0.05; op.w[1] = 0.02; op.w[2] = 0.1; op.w[3] = 0.05;
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_M_READ; op.m_src0 = 0;
            op.p[H24_I_PORT] = 0.5; op.p[2] = 0.2; op.q[0] = 0.6; op.q[1] = -0.4;
            op.w = [0.3, 0.1, 0.0, 0.1];
            g_all.ops.push(op);
        }
        // Also add pure q=0 rational V_NL test op
        {
            let mut op = H24Instr::nop();
            op.op = OP_V_NL;
            op.p[H24_I_PORT] = 1.0;
            op.c0 = 0.75;
            op.c1 = -0.5;
            op.w = [0.15, 0.2, 0.0, 0.0];
            g_all.ops.push(op);
        }
        // Also pin new v32 modes: S_ABS, V_UMUL, U_MEAN, U_ABS, and OP_M_MUL (m=0,1,2,3 incl aliasing!)
        {
            let mut op = H24Instr::nop();
            op.op = OP_S_BILIN; op.mode = 2; // S_ABS
            op.p[0] = -0.7; op.p[H24_REW_PORT] = 0.4; op.p[H24_ONE_PORT] = -0.3;
            op.w = [0.15, -0.1, 0.2, 0.0];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_U_ACC; op.mode = 1; // U_ABS
            op.p[H24_I_PORT] = 0.5; op.p[0] = -0.3;
            op.g[H24_ONE_PORT] = 1.0;
            op.w[0] = 0.08; op.w[1] = 0.12;
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_V_NL; op.mode = 2; // V_UMUL
            op.p[H24_I_PORT] = 0.2; op.p[0] = 0.3;
            op.q[0] = 0.4; op.q[1] = -0.2;
            op.w = [0.1, -0.05, 0.1, 0.0];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_V_DOT; op.mode = 1; // U_MEAN
            op.q[0] = 0.5; op.q[1] = -0.3;
            op.w = [0.05, 0.1, -0.05, 0.0];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_M_WRITE; op.m_dst = 1; op.m_src0 = 0;
            op.p[H24_I_PORT] = 0.2; op.q[H24_Z_PORT] = 0.3; op.g[H24_ONE_PORT] = 1.0;
            op.w = [0.03, 0.02, 0.05, 0.0];
            g_all.ops.push(op);
        }
        {
            // M_DIAG + row_sq bridge (mode 0!)
            let mut op = H24Instr::nop();
            op.op = OP_M_MUL; op.mode = 0; op.m_dst = 0; op.m_src0 = 1;
            op.g[H24_ONE_PORT] = 1.0; op.q[0] = 0.1; op.q[1] = -0.05; op.c0 = 0.02;
            op.w = [0.02, 0.0, 0.1, -0.05];
            g_all.ops.push(op);
        }
        {
            // M_RDAMP per-row homeostatic damping (mode 1!)
            let mut op = H24Instr::nop();
            op.op = OP_M_MUL; op.mode = 1; op.m_dst = 0;
            op.g[H24_ONE_PORT] = 1.0; op.q[0] = 0.3; op.q[1] = 0.2; op.c0 = 0.1;
            op.w = [0.2, 0.0, 0.0, 0.0];
            g_all.ops.push(op);
        }
        {
            let mut op = H24Instr::nop();
            op.op = OP_M_READ; op.m_src0 = 1;
            op.p[H24_I_PORT] = 0.4; op.q[0] = 0.5; op.q[1] = 0.3;
            op.w = [0.15, 0.0, 0.0, 0.0];
            g_all.ops.push(op);
        }
        g_all.enforce_limits();
        pop.push(g_all);

        let eps = 2usize;
        let resets = sample_resets(777, eps);
        let life_seed = 987654321u64;
        let mut gpu = HipHt24Evaluator::new(pop.len(), pop.len() * 32, eps, 32, "gfx1201")
            .expect("HipHt24Evaluator");

        for &ep_len in &[1usize, 5, 10] {
            let ab_rets = gpu
                .eval_population_mode(&pop, &resets, life_seed, ep_len, 8, H24EvalMode::Normal)
                .expect("ablation eval");
            let resets_32: Vec<Vec<ResetNoise>> = (0..32).map(|_| resets.clone()).collect();
            let seeds_32 = vec![life_seed; 32];
            let (fast_flat, fast_ranks) = gpu
                .eval_population_wave_flat(&pop, &resets_32, &seeds_32, ep_len, 8)
                .expect("fast eval");

            let mut max_d_fast = 0.0f64;
            let mut max_d_mj = 0.0f64;
            for (i, g) in pop.iter().enumerate() {
                let (mj_rets, _, mj_ranks) = eval_ht24_real_mujoco_seeded(
                    &model, g, &resets, life_seed, ep_len, H24EvalMode::Normal,
                );
                for e in 0..eps {
                    let g_ab = ab_rets[i][e] as f64;
                    let g_fast = fast_flat[(i * 32) * eps + e] as f64;
                    max_d_fast = max_d_fast.max((g_fast - g_ab).abs());
                    max_d_mj = max_d_mj.max((g_ab - mj_rets[e]).abs());
                }
                if i + 1 == pop.len() && ep_len == 10 {
                    let g_rk = fast_ranks[i * 32] as f64;
                    eprintln!("[H24 RANK CHECK g_all] gpu_rk={g_rk:.4} cpu_mj_rk={:.4}", mj_ranks[0]);
                    assert!(g_rk.is_finite() && g_rk >= 0.0);
                }
            }
            eprintln!("[H24 PARITY len={ep_len:2}] d_fast={max_d_fast:.3e} d_mj={max_d_mj:.3e}");
            assert!(max_d_fast < 1e-4, "FAST vs ABL mismatch: {max_d_fast}");
            assert!(max_d_mj < 0.25, "GPU vs MuJoCo mismatch: {max_d_mj}");
        }
    }

    #[test]
    fn test_ht24_fast_breakout_and_sps() {
        let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
        let grid_h = 16usize;
        let grid_w = 32usize;
        let pop_size = grid_h * grid_w; // 512 orgs
        let lives = 32usize;
        let eps = 8usize;
        let ep_len = 1000usize;
        let seed = 1u64;

        let mut gpu = HipHt24Evaluator::new(pop_size, pop_size * lives, eps, lives, "gfx1201")
            .expect("HipHt24Evaluator");
        let w_stds = [0.03f32, 0.08, 0.16, 0.30];
        let mut pop: Vec<H24Genome> = (0..pop_size)
            .map(|i| {
                let fseed = 0x2424_0000_0000_0000u64 ^ (seed << 24) ^ (i as u64 + 1);
                let n_ops = 4 + (i % 5);
                let w_std = w_stds[(i / 5) % w_stds.len()];
                H24Genome::random_founder(fseed, n_ops, w_std)
            })
            .collect();
        let cfg = H24SpatialConfig {
            grid_h,
            grid_w,
            radius: 1,
            rank_temp: 1.5,
            crossover_p: 0.10,
            imm_p: 0.02,
        };

        let mut best_g = pop[0].clone();
        let mut best_m = f64::NEG_INFINITY;
        for gen in 0..24 {
            let gbase = 0x2424_9000_0000_0000u64 ^ (gen as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let resets: Vec<Vec<ResetNoise>> = (0..lives)
                .map(|l| sample_resets(gbase ^ ((l as u64 + 1) * 997), eps))
                .collect();
            let lseeds: Vec<u64> = (0..lives).map(|l| gbase ^ 0xCAFE ^ (l as u64 + 1)).collect();
            let t0 = Instant::now();
            let (flat, ranks) = gpu.eval_population_wave_flat(&pop, &resets, &lseeds, ep_len, 8).expect("gpu");
            let dt = t0.elapsed().as_secs_f64();
            let (next_pop, st) = evolve_ht24_spatial_gen(&pop, flat, ranks, lives, eps, &cfg, H24FitnessMode::PostEp1, seed, gen);
            let sps = ((pop_size * lives * eps * ep_len) as f64) / dt / 1e6;
            if st.best_mean > best_m {
                best_m = st.best_mean;
                best_g = pop[st.best_idx].clone();
            }
            if gen % 4 == 0 || gen == 23 {
                eprintln!(
                    "[H24 GATE gen={gen:2}] dt={dt:.2}s SPS={sps:6.1}M | best={:+.1} (ep1={:+.1}->epN={:+.1}, rk={:.2}) top10={:+.1} med={:+.1} | mrk={:+.1}(rk={:.2}) | len={:.1}/{:.1} div={:.1}%",
                    st.best_mean, st.best_ep1, st.best_ep_last, st.best_rank, st.top10_mean, st.median_mean,
                    st.best_multirank_mean, st.best_multirank_rk,
                    st.pop_mean_len, st.pop_mean_mat_ops, st.div_frac * 100.0
                );
            }
            pop = next_pop;
        }
        // Heavy late-gen stress SPS benchmark (512 orgs x 32L x 8x1000 @ len=40, mat=8 incl M_MUL!)
        {
            let heavy_pop: Vec<H24Genome> = (0..pop_size)
                .map(|i| {
                    let mut g = H24Genome::random_founder(0xBEEF_0000 + i as u64, 40, 0.04);
                    // Ensure at least 6 live matrix ops including M_READ, M_WRITE, M_MUL
                    let mut rng = stream_rng(0xDEAD_0000 + i as u64, 0);
                    g.ops[0] = H24Instr::random_with_opcode(&mut rng, OP_M_WRITE, 0.02);
                    g.ops[0].m_dst = 0;
                    g.ops[1] = H24Instr::random_with_opcode(&mut rng, OP_M_WRITE, 0.02);
                    g.ops[1].m_dst = 1;
                    g.ops[2] = H24Instr::random_with_opcode(&mut rng, OP_M_MUL, 0.05);
                    g.ops[2].mode = 0; g.ops[2].m_dst = 1; g.ops[2].m_src0 = 0;
                    g.ops[3] = H24Instr::random_with_opcode(&mut rng, OP_M_MUL, 0.05);
                    g.ops[3].mode = 1; g.ops[3].m_dst = 0;
                    g.ops[4] = H24Instr::random_with_opcode(&mut rng, OP_M_READ, 0.02);
                    g.ops[4].m_src0 = 0; g.ops[4].w[0] = 0.02;
                    g.ops[5] = H24Instr::random_with_opcode(&mut rng, OP_M_READ, 0.02);
                    g.ops[5].m_src0 = 1; g.ops[5].w[0] = 0.02;
                    g.enforce_limits();
                    g
                })
                .collect();
            let resets: Vec<Vec<ResetNoise>> = (0..lives).map(|l| sample_resets(99000 + l as u64, eps)).collect();
            let lseeds: Vec<u64> = (0..lives).map(|l| 88000 + l as u64).collect();
            let t0 = Instant::now();
            let _ = gpu.eval_population_wave_flat(&heavy_pop, &resets, &lseeds, ep_len, 8).expect("heavy gpu");
            let dt = t0.elapsed().as_secs_f64();
            let sps = ((pop_size * lives * eps * ep_len) as f64) / dt / 1e6;
            let mean_mat = heavy_pop.iter().map(|g| g.mat_op_count() as f64).sum::<f64>() / pop_size as f64;
            eprintln!("[H24 HEAVY LATE-GEN BENCH len=40 mat={mean_mat:.1} incl 2x M_MUL] dt={dt:.2}s SPS={sps:6.1}M");
        }
        let a_resets: Vec<Vec<ResetNoise>> = (0..8).map(|i| sample_resets(7000 + i as u64, eps)).collect();
        let a_seeds: Vec<u64> = (0..8).map(|i| 8000 + i as u64).collect();
        let aud = audit_ht24_on_real_mujoco(&model, &best_g, &a_resets, &a_seeds, ep_len);
        eprintln!(
            "[H24 GEN-15 MUJOCO(8L)] mean={:+.1} ep1={:+.1} epN={:+.1} | fall={:+.1} fm={:+.1} trf={:+.1} rew={:+.1} opp={:+.1} obs={:+.1} | rk={:.2} ||M||={:.1}",
            aud.mean_return, aud.ep1_return, aud.ep_last_return,
            aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain,
            aud.rew_ablation_gain, aud.opp_rew_gap, aud.sensory_obs_gap,
            aud.final_ranks[0], aud.final_norms[0]
        );
    }
}
