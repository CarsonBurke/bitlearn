//! `HyperAlgebra-32` (`TensorCPU v17`): Complete Minimal $B_{32}$-Equivariant Tensor Register Machine +
//! Pure Linear-Algebra `4×4` Archive (`offdiag r_eff(M) × parsimony`) on 100% Untouched `HalfCheetah-v4`.
//!
//! Zero-Hack First-Principles Architecture:
//!   - Width `W = 32`: `0..16` = parameter-free cumulative Welford obs (zero `tau`, zero clip),
//!     `17..22` = efference copy `a_{t-1}` (strictly odd, exact `FreezeAllState == 0.0`),
//!     `23` = bias `1.0`, `24..31` = 8 free hidden latent channels.
//!   - All 4 irreducible/elementary degree-<=2 representations of the hyperoctahedral group $B_{32}$:
//!       * `S[0..7]`  (Rank-0 invariant scalars; read ports: `8=REW`, `9=DONE`, `10=1.0`)
//!       * `V[0..7]`  (Rank-1 odd vectors $Pv$; read ports: `8=I_t`, `9=Z_t ~ N(0, I_32)`)
//!       * `U[0..3]`  (Rank-1 even vectors $\Pi u$, sign-flip invariant; read port: `4=1_32`)
//!       * `M[0..2]`  (Rank-2 $32\times 32$ FP16 operators $PMP^T$ with hash-seeded unbiased SR, blank `M_0=0`)
//!   - Fixed 16-byte (`4 x u32`) single-`dst`, 2-term sparse instructions (`4` ops / 64B cache line):
//!     `S_ALG` (mul, safe div, abs, exp damp), `V_LIN`, `U_ALG` (Hadamard, |x|, even mul, damp),
//!     `V_MOD` (u*x, safe inv-sqrt, safe div, unit-RMS), `V_DOT` (dot, mean), `M_READ` (Mx, M^Tx, diag, row_msq),
//!     `M_WRITE` (outer, damp, add/trans, diag/row-damp), `M_MUL` (RDNA 4 native FP16 WMMA), and bounded `REPEAT`.
//!   - 4×4 VM-Intrinsic Archive (`offdiag r_eff(M) × parsimony`, `--elite 0`, `LateEp = mean(ep6..8)`):
//!     structurally quarantines rank-0 V-bandits into Row 0 while protecting multi-rank matrix learners
//!     and compact circuits, with register-remapped attenuated HGT (`w *= 0.1`) and dead-op GC.

#[cfg(test)]
use crate::hc_alg::det_gauss_weight;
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

pub const HA_W: usize = 32;
pub const HA_NV: usize = 8;
pub const HA_NU: usize = 4;
pub const HA_NS: usize = 8;
pub const HA_K: usize = 3;
pub const HA_VIN: usize = HA_NV + 2; // V0..V7, I(8), Z(9) = 10
pub const HA_UIN: usize = HA_NU + 1; // U0..U3, 1_32(4) = 5
pub const HA_SIN: usize = HA_NS + 3; // S0..S7, REW(8), DONE(9), 1(10) = 11

pub const HA_MAX_OPS: usize = 64;
pub const HA_MAX_MAT_OPS: usize = 16;
pub const HA_MAX_DYN_OPS: usize = 96;
pub const HA_MAX_DYN_MAT_OPS: usize = 16;
pub const HA_OP_U32: usize = 5; // 20-byte instruction with 2-term scalar gate (w*S_g0 + w1*S_g1)
pub const HA_PROG_HDR_U32: usize = 40; // [0]=meta, [1..17]=64 packed u8 orig_pc, [17..40]=23 f32 keep rates
pub const HA_PROG_U32: usize = HA_PROG_HDR_U32 + HA_MAX_OPS * HA_OP_U32; // 360 u32s = 1,440 B/org

pub const HA_VU4: usize = 8; // 32 FP32 floats = 8 uint4s = 128 B/register
pub const HA_MU4: usize = 128; // 32x32 FP16 = 128 uint4s = 2,048 B/matrix (AoS per life)
pub const HA_NONMAT_U4_PER_LIFE: usize = 9 + 7 * HA_VU4 + HA_NU * HA_VU4; // 97 uint4s = 1,552 B/life
pub const HA_L3_CHUNK_WAVES: usize = 512;

pub const HA_RMS_COUNT_INIT: f32 = 1e-4;
pub const HA_RMS_EPS: f32 = 1e-8;
pub const HA_ALG_EPS: f32 = 1e-12;
pub const HA_F32_MAX: f32 = f32::MAX;
pub const HA_F16_MAX: f32 = 65504.0;
pub const HA_DIV_PENALTY: f32 = -1.0e5;
pub const HA_DIV_THRESHOLD: f32 = -5.0e4;

pub const OP_NOP: u8 = 0;
pub const OP_S_ALG: u8 = 1;
pub const OP_V_LIN: u8 = 2;
pub const OP_U_ALG: u8 = 3;
pub const OP_V_MOD: u8 = 4;
pub const OP_V_DOT: u8 = 5;
pub const OP_M_READ: u8 = 6;
pub const OP_M_WRITE: u8 = 7;
pub const OP_M_MUL: u8 = 8;
pub const OP_REPEAT: u8 = 9;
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
fn sat_f32(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else if x.is_nan() {
        0.0
    } else if x > 0.0 {
        HA_F32_MAX
    } else {
        -HA_F32_MAX
    }
}

#[inline]
fn sat_f16_range(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-HA_F16_MAX, HA_F16_MAX)
    } else if x.is_nan() {
        0.0
    } else if x > 0.0 {
        HA_F16_MAX
    } else {
        -HA_F16_MAX
    }
}

#[inline]
fn exp_damp(x: f32) -> f32 {
    let neg_x2 = -(x * x);
    if !neg_x2.is_finite() {
        0.0
    } else {
        neg_x2.exp()
    }
}

/// Overflow-safe signed division `a * b / (b^2 + c^2 + eps)` (exact `a/b` when `c=0`, pole-free, odd in `a` and `b`).
#[inline]
fn safe_signed_div(a: f32, b: f32, c: f32) -> f32 {
    let af = sat_f32(a);
    let bf = sat_f32(b);
    let cf = sat_f32(c);
    let m = bf.abs().max(cf.abs());
    if m > 1.0e16 {
        let bs = bf * 1.0e-25;
        let cs = cf * 1.0e-25;
        let den = bs * bs + cs * cs;
        if den == 0.0 {
            0.0
        } else {
            sat_f32((af * 1.0e-25) * bs / den)
        }
    } else {
        let den = bf * bf + cf * cf + HA_ALG_EPS;
        sat_f32((af * bf) / den)
    }
}

/// Overflow-safe unsigned inv-sqrt `x / sqrt(|u| + c^2 + eps)`.
#[inline]
fn safe_inv_sqrt(x: f32, u: f32, c: f32) -> f32 {
    let xf = sat_f32(x);
    let au = sat_f32(u).abs();
    let cf = sat_f32(c);
    if au > 1.0e30 || cf.abs() > 1.0e15 {
        let us = au * 1.0e-32;
        let cs = cf * 1.0e-16;
        let den = (us + cs * cs).sqrt();
        if den == 0.0 {
            0.0
        } else {
            sat_f32((xf * 1.0e-16) / den)
        }
    } else {
        sat_f32(xf / (au + cf * cf + HA_ALG_EPS).sqrt())
    }
}

/// Overflow-safe unsigned division `x / (|u| + c^2 + eps)`.
#[inline]
fn safe_u_div(x: f32, u: f32, c: f32) -> f32 {
    let xf = sat_f32(x);
    let au = sat_f32(u).abs();
    let cf = sat_f32(c);
    if au > 1.0e30 || cf.abs() > 1.0e15 {
        let us = au * 1.0e-32;
        let cs = cf * 1.0e-16;
        let den = us + cs * cs;
        if den == 0.0 {
            0.0
        } else {
            sat_f32((xf * 1.0e-32) / den)
        }
    } else {
        sat_f32(xf / (au + cf * cf + HA_ALG_EPS))
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn ha_sr_r13(life_seed: u64, step_idx: u64, orig_pc: u32, rep_iter: u32) -> u32 {
    let h = splitmix64(
        life_seed
            ^ 0x9E37_79B9_7F4A_7C15u64
            ^ step_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9u64)
            ^ ((orig_pc as u64) | ((rep_iter as u64) << 8)).wrapping_mul(0x94D0_49BB_1331_11EBu64),
    );
    ((h >> 32) as u32) & 0x1FFFu32
}

#[inline]
fn sr_f32_to_f16(x: f32, r13: u32) -> f32 {
    let xs = sat_f16_range(x);
    let u = xs.to_bits();
    let u_abs = u & 0x7FFF_FFFFu32;
    if u_abs >= 0x3880_0000u32 {
        let u_sr = u.wrapping_add(r13) & !0x1FFFu32;
        q16(f32::from_bits(u_sr))
    } else {
        let ax = xs.abs() * 16777216.0f32 + (r13 as f32) * (1.0f32 / 8192.0f32);
        let q = ax.floor() * (1.0f32 / 16777216.0f32);
        q16(if (u & 0x8000_0000u32) != 0 { -q } else { q })
    }
}

/// Deterministic O(32)-symmetric N(0, 1) FP32 excitation vector Z_t (bit-exact CPU/GPU).
#[inline]
pub fn det_step_z32(life_seed: u64, step_idx: u64) -> [f32; HA_W] {
    let mut h = life_seed
        ^ 0x5A5A_1234_ABCD_9876u64
        ^ step_idx.wrapping_mul(0xD6E8_FEB8_6659_FD93u64);
    let mut z = [0.0f32; HA_W];
    for i in 0..16 {
        h = splitmix64(h);
        let u1 = (((h >> 40) as u32) as f32 + 0.5) * (1.0 / 16777216.0);
        let u2 = ((((h >> 16) & 0xFF_FFFF) as u32) as f32 + 0.5) * (1.0 / 16777216.0);
        let r = (-2.0 * u1.max(1e-7).ln()).sqrt();
        let th = std::f32::consts::TAU * u2;
        z[2 * i] = r * th.cos();
        z[2 * i + 1] = r * th.sin();
    }
    z
}

#[inline]
fn gauss_f32<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let u1 = rng.gen::<f32>().max(1e-7);
    let u2 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

#[inline]
fn sample_power_law_k<R: Rng + ?Sized>(rng: &mut R, k_max: usize) -> usize {
    let k_max = k_max.max(1);
    let mut sum = 0.0f64;
    for k in 1..=k_max {
        sum += 1.0 / ((k * k) as f64);
    }
    let target = rng.gen::<f64>() * sum;
    let mut acc = 0.0f64;
    for k in 1..=k_max {
        acc += 1.0 / ((k * k) as f64);
        if acc >= target {
            return k;
        }
    }
    k_max
}

#[inline]
fn sample_scale_free_delta<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let log10_s = rng.gen_range(-3.5f32..-0.3f32);
    gauss_f32(rng) * 10.0f32.powf(log10_s)
}

#[inline]
fn sample_rate_w<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let log10_w = rng.gen_range(-2.0f32..0.3f32);
    let mag = 10.0f32.powf(log10_w);
    if rng.gen::<bool>() { mag } else { -mag }
}

#[inline]
fn sample_add_w<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let log10_w = rng.gen_range(-2.5f32..0.0f32);
    let mag = 10.0f32.powf(log10_w);
    if rng.gen::<bool>() { mag } else { -mag }
}

#[inline]
fn tune_active_scalar<R: Rng + ?Sized>(x: &mut f32, is_even_rate: bool, rng: &mut R) {
    let u = rng.gen::<f32>();
    if u < 0.65 {
        *x *= (gauss_f32(rng) * 0.25).exp();
    } else if u < 0.90 {
        *x += sample_scale_free_delta(rng);
    } else if is_even_rate {
        *x = sample_rate_w(rng);
    } else {
        *x = -*x;
    }
    *x = if x.is_finite() { x.clamp(-HA_F16_MAX, HA_F16_MAX) } else { 0.0 };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegDom {
    None,
    Scalar,
    OddVec,
    EvenVec,
    Matrix,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct HaInstr {
    pub op: u8,
    pub mode: u8,
    pub dst: u8,
    pub g_idx: u8,
    #[serde(default)]
    pub g_idx1: u8,
    pub i0: u8,
    pub i1: u8,
    pub j0: u8,
    pub j1: u8,
    pub a0: f32,
    pub a1: f32,
    pub b0: f32,
    pub b1: f32,
    pub w: f32,
    #[serde(default)]
    pub w1: f32,
    pub c: f32,
}

impl HaInstr {
    #[inline]
    pub fn is_matrix_op(&self) -> bool {
        matches!(self.op, OP_M_READ | OP_M_WRITE | OP_M_MUL)
    }

    #[inline]
    pub fn is_damp_mode(&self) -> bool {
        matches!(
            (self.op, self.mode & 3),
            (OP_S_ALG, 3) | (OP_V_LIN, 1) | (OP_V_LIN, 3) | (OP_U_ALG, 3) | (OP_M_WRITE, 1)
        ) || (self.op == OP_M_WRITE && (self.mode & 3) == 3 && q16(self.c) < 0.0)
    }

    #[inline]
    fn dst_domain(&self) -> RegDom {
        match (self.op, self.mode & 3) {
            (OP_S_ALG, _) | (OP_V_DOT, _) => RegDom::Scalar,
            (OP_V_LIN, _) | (OP_V_MOD, _) => RegDom::OddVec,
            (OP_U_ALG, _) => RegDom::EvenVec,
            (OP_M_READ, 0 | 1) => RegDom::OddVec,
            (OP_M_READ, 2 | 3) => RegDom::EvenVec,
            (OP_M_WRITE, _) | (OP_M_MUL, _) => RegDom::Matrix,
            _ => RegDom::None,
        }
    }

    #[inline]
    fn a_domain(&self) -> RegDom {
        match (self.op, self.mode & 3) {
            (OP_S_ALG, _) => RegDom::Scalar,
            (OP_V_LIN, 0 | 2) => RegDom::OddVec,
            (OP_U_ALG, 0 | 1) => RegDom::OddVec,
            (OP_U_ALG, 2) => RegDom::EvenVec,
            (OP_V_MOD, _) => RegDom::OddVec,
            (OP_V_DOT, 0 | 2) => RegDom::OddVec,
            (OP_V_DOT, 1 | 3) => RegDom::EvenVec,
            (OP_M_READ, 0 | 1) => RegDom::OddVec,
            (OP_M_WRITE, 0) => RegDom::OddVec,
            (OP_M_WRITE, 2) => RegDom::Matrix,
            (OP_M_WRITE, 3) => RegDom::EvenVec,
            (OP_M_MUL, _) => RegDom::Matrix,
            _ => RegDom::None,
        }
    }

    #[inline]
    fn b_domain(&self) -> RegDom {
        match (self.op, self.mode & 3) {
            (OP_S_ALG, 0 | 1) => RegDom::Scalar,
            (OP_U_ALG, 0) => RegDom::OddVec,
            (OP_U_ALG, 2) => RegDom::EvenVec,
            (OP_V_MOD, 0 | 1 | 2) => RegDom::EvenVec,
            (OP_V_DOT, 0 | 2) => RegDom::OddVec,
            (OP_M_WRITE, 0) => RegDom::OddVec,
            (OP_M_MUL, _) => RegDom::Matrix,
            _ => RegDom::None,
        }
    }

    #[inline]
    fn uses_g_scalar(&self) -> bool {
        matches!(self.op, OP_V_LIN | OP_M_WRITE | OP_M_MUL)
            || (self.op == OP_U_ALG && (self.mode & 3) == 3)
    }

    #[inline]
    fn uses_c(&self) -> bool {
        matches!(
            (self.op, self.mode & 3),
            (OP_S_ALG, 1) | (OP_V_MOD, 1 | 2 | 3) | (OP_M_WRITE, 2 | 3)
        )
    }

    pub fn zero_effect(&mut self) {
        self.w = 0.0;
        self.w1 = 0.0;
    }

    fn clamp_idx(idx: u8, dom: RegDom, is_dst: bool) -> u8 {
        match dom {
            RegDom::None => 0,
            RegDom::Scalar => idx % (if is_dst { HA_NS } else { HA_SIN }) as u8,
            RegDom::OddVec => idx % (if is_dst { HA_NV } else { HA_VIN }) as u8,
            RegDom::EvenVec => idx % (if is_dst { HA_NU } else { HA_UIN }) as u8,
            RegDom::Matrix => idx % (HA_K as u8),
        }
    }

    pub fn sanitize(&mut self) {
        self.op = self.op.min(N_OPCODES);
        if self.op == OP_REPEAT {
            self.mode = self.mode % 3; // count = 2 + mode in {2, 3, 4}
            self.dst = self.dst & 7;   // span = 1 + dst in {1..8}
            self.g_idx = 0;
            self.g_idx1 = 10;
            self.i0 = 0; self.i1 = 0; self.j0 = 0; self.j1 = 0;
            self.a0 = 0.0; self.a1 = 0.0; self.b0 = 0.0; self.b1 = 0.0;
            self.w = 1.0; self.w1 = 0.0; self.c = 0.0;
            return;
        }
        self.mode &= 3;
        self.dst = Self::clamp_idx(self.dst, self.dst_domain(), true);
        self.g_idx = if self.op == OP_M_READ {
            self.g_idx % (HA_K as u8)
        } else if self.uses_g_scalar() {
            self.g_idx % (HA_SIN as u8)
        } else {
            10 // constant 1.0
        };
        self.g_idx1 = if self.uses_g_scalar() {
            self.g_idx1 % (HA_SIN as u8)
        } else {
            10
        };
        let ad = self.a_domain();
        let bd = self.b_domain();
        self.i0 = Self::clamp_idx(self.i0, ad, false);
        self.i1 = Self::clamp_idx(self.i1, ad, false);
        self.j0 = Self::clamp_idx(self.j0, bd, false);
        self.j1 = Self::clamp_idx(self.j1, bd, false);

        for x in [&mut self.a0, &mut self.a1, &mut self.b0, &mut self.b1, &mut self.w, &mut self.w1, &mut self.c] {
            *x = if x.is_finite() { x.clamp(-HA_F16_MAX, HA_F16_MAX) } else { 0.0 };
        }
        if !self.uses_g_scalar() {
            self.w1 = 0.0;
        }
        if matches!(ad, RegDom::None | RegDom::Matrix) {
            self.a0 = 0.0;
            self.a1 = 0.0;
        }
        if matches!(bd, RegDom::None | RegDom::Matrix) {
            self.b0 = 0.0;
            self.b1 = 0.0;
        }
        if !self.uses_c() {
            self.c = 0.0;
        }
    }

    pub fn random<R: Rng + ?Sized>(rng: &mut R, allow_matrix: bool, allow_repeat: bool, w_scale: f32) -> Self {
        let def = HaDefUse { def_v: 0xFF, def_u: 0x0F, def_s: 0xFF, def_m: 0x07 };
        Self::random_with_def(rng, &def, allow_matrix, allow_repeat, w_scale)
    }

    /// Pure compiler def-use & register-renaming symmetry-reduced instruction sampler:
    /// - Sources are drawn uniformly from `{currently defined registers} U {input ports}` (zero dead reads of uninitialized 0s).
    /// - Destinations are drawn uniformly from `{currently defined registers} U {first unused scratch}` (breaks `7! * 8! * 4! * 3!` scratch-index permutation redundancy without restricting expressivity).
    /// - `OP_M_READ`/`OP_M_MUL` are only sampled if at least one matrix is defined (`def.def_m != 0`).
    pub fn random_with_def<R: Rng + ?Sized>(
        rng: &mut R,
        def: &HaDefUse,
        allow_matrix: bool,
        allow_repeat: bool,
        w_scale: f32,
    ) -> Self {
        let op = loop {
            let max_op = if allow_repeat { N_OPCODES } else if allow_matrix { OP_M_MUL } else { OP_V_DOT };
            let cand = rng.gen_range(1..=max_op);
            if !allow_matrix && matches!(cand, OP_M_READ | OP_M_WRITE | OP_M_MUL) {
                continue;
            }
            if def.def_m == 0 && matches!(cand, OP_M_READ | OP_M_MUL) {
                continue;
            }
            if cand == OP_REPEAT && rng.gen::<f32>() > 0.25 {
                continue;
            }
            if cand == OP_M_MUL && rng.gen::<f32>() > 0.50 {
                continue;
            }
            break cand;
        };
        let mode = if op == OP_REPEAT {
            rng.gen_range(0..3u8)
        } else {
            rng.gen_range(0..4u8)
        };
        let mut ins = Self {
            op,
            mode,
            dst: 0,
            g_idx: 10,
            g_idx1: 10,
            i0: 0,
            i1: 0,
            j0: 0,
            j1: 0,
            a0: gauss_f32(rng) * 0.70,
            a1: if rng.gen::<f32>() < 0.45 { gauss_f32(rng) * 0.50 } else { 0.0 },
            b0: gauss_f32(rng) * 0.70,
            b1: if rng.gen::<f32>() < 0.45 { gauss_f32(rng) * 0.50 } else { 0.0 },
            w: 0.0,
            w1: 0.0,
            c: 0.0,
        };
        if op == OP_REPEAT {
            ins.dst = rng.gen_range(0..8u8);
            ins.sanitize();
            return ins;
        }
        ins.dst = def.sample_dst(rng, ins.dst_domain());
        ins.g_idx = if op == OP_M_READ {
            def.sample_src(rng, RegDom::Matrix, false)
        } else if ins.uses_g_scalar() {
            def.sample_src(rng, RegDom::Scalar, true)
        } else {
            10
        };
        ins.g_idx1 = if ins.uses_g_scalar() {
            def.sample_src(rng, RegDom::Scalar, false)
        } else {
            10
        };
        let ad = ins.a_domain();
        let bd = ins.b_domain();
        ins.i0 = def.sample_src(rng, ad, false);
        ins.i1 = def.sample_src(rng, ad, false);
        ins.j0 = def.sample_src(rng, bd, false);
        ins.j1 = def.sample_src(rng, bd, false);
        if ins.uses_c() {
            ins.c = if rng.gen::<f32>() < 0.35 {
                0.0
            } else {
                gauss_f32(rng) * 0.75
            };
        }
        let eff_w_scale = if w_scale > 0.0 { w_scale } else { 0.05 };
        ins.w = if ins.is_damp_mode() {
            sample_rate_w(rng)
        } else {
            gauss_f32(rng) * eff_w_scale
        };
        ins.w1 = if ins.uses_g_scalar() && rng.gen::<f32>() < 0.50 {
            if ins.is_damp_mode() {
                sample_rate_w(rng)
            } else {
                gauss_f32(rng) * eff_w_scale
            }
        } else {
            0.0
        };
        ins.sanitize();
        ins
    }

    /// 1:1 sparsity-balanced continuous float mutation on active float slots (`a0, a1, b0, b1, w, w1, c`).
    pub fn mutate_one_float<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        if self.op == OP_REPEAT || self.op == OP_NOP {
            return;
        }
        let ad = self.a_domain();
        let bd = self.b_domain();
        let has_a = !matches!(ad, RegDom::None | RegDom::Matrix);
        let has_b = !matches!(bd, RegDom::None | RegDom::Matrix);
        let has_c = self.uses_c();
        let has_w1 = self.uses_g_scalar();

        let mut slots = [0u8; 7];
        let mut n = 0usize;
        if has_a { slots[n] = 0; n += 1; slots[n] = 1; n += 1; }
        if has_b { slots[n] = 2; n += 1; slots[n] = 3; n += 1; }
        slots[n] = 4; n += 1; // w always active
        if has_w1 { slots[n] = 6; n += 1; }
        if has_c { slots[n] = 5; n += 1; }

        let get = |s: u8, me: &Self| -> f32 {
            match s { 0 => me.a0, 1 => me.a1, 2 => me.b0, 3 => me.b1, 4 => me.w, 6 => me.w1, _ => me.c }
        };
        let mut nz = [0u8; 7];
        let mut z = [0u8; 7];
        let mut n_nz = 0usize;
        let mut n_z = 0usize;
        for &s in &slots[..n] {
            if get(s, self) != 0.0 { nz[n_nz] = s; n_nz += 1; }
            else { z[n_z] = s; n_z += 1; }
        }
        let is_damp = self.is_damp_mode();
        let u = rng.gen::<f32>();
        if (u < 0.25 && n_z > 0) || n_nz == 0 {
            let s = z[rng.gen_range(0..n_z)];
            let val = if s == 4 || s == 6 {
                if is_damp { sample_rate_w(rng) } else { sample_add_w(rng) }
            } else {
                sample_scale_free_delta(rng)
            };
            match s {
                0 => self.a0 = val, 1 => self.a1 = val, 2 => self.b0 = val,
                3 => self.b1 = val, 4 => self.w = val, 6 => self.w1 = val, _ => self.c = val,
            }
        } else if u < 0.50 && n_nz > 1 {
            let s = nz[rng.gen_range(0..n_nz)];
            match s {
                0 => self.a0 = 0.0, 1 => self.a1 = 0.0, 2 => self.b0 = 0.0,
                3 => self.b1 = 0.0, 4 => self.w = 0.0, 6 => self.w1 = 0.0, _ => self.c = 0.0,
            }
        } else {
            let s = nz[rng.gen_range(0..n_nz)];
            let is_even = (s == 4 || s == 6) && is_damp;
            match s {
                0 => tune_active_scalar(&mut self.a0, false, rng),
                1 => tune_active_scalar(&mut self.a1, false, rng),
                2 => tune_active_scalar(&mut self.b0, false, rng),
                3 => tune_active_scalar(&mut self.b1, false, rng),
                4 => tune_active_scalar(&mut self.w, is_even, rng),
                6 => tune_active_scalar(&mut self.w1, is_even, rng),
                _ => tune_active_scalar(&mut self.c, false, rng),
            }
        }
        self.sanitize();
    }

    /// Mutate one discrete register index or mode cleanly using program def-use sets.
    pub fn mutate_one_wire_with_def<R: Rng + ?Sized>(&mut self, def: &HaDefUse, rng: &mut R) {
        if self.op == OP_REPEAT {
            if rng.gen::<bool>() {
                self.mode = rng.gen_range(0..3u8);
            } else {
                self.dst = rng.gen_range(0..8u8);
            }
            return;
        }
        let pick = rng.gen_range(0..8usize);
        match pick {
            0 => {
                let d = self.dst_domain();
                if d != RegDom::None {
                    self.dst = def.sample_dst(rng, d);
                }
            }
            1 => {
                if self.op == OP_M_READ {
                    self.g_idx = def.sample_src(rng, RegDom::Matrix, false);
                } else if self.uses_g_scalar() {
                    self.g_idx = def.sample_src(rng, RegDom::Scalar, true);
                }
            }
            2 => {
                if self.uses_g_scalar() {
                    self.g_idx1 = def.sample_src(rng, RegDom::Scalar, false);
                } else {
                    let d = self.a_domain();
                    if d != RegDom::None {
                        self.i0 = def.sample_src(rng, d, false);
                    }
                }
            }
            3 => {
                let d = self.a_domain();
                if d != RegDom::None {
                    self.i0 = def.sample_src(rng, d, false);
                }
            }
            4 => {
                let d = self.a_domain();
                if !matches!(d, RegDom::None | RegDom::Matrix) {
                    self.i1 = def.sample_src(rng, d, false);
                }
            }
            5 => {
                let d = self.b_domain();
                if d != RegDom::None {
                    self.j0 = def.sample_src(rng, d, false);
                }
            }
            6 => {
                let d = self.b_domain();
                if !matches!(d, RegDom::None | RegDom::Matrix) {
                    self.j1 = def.sample_src(rng, d, false);
                }
            }
            _ => {
                let old_a = self.a_domain();
                let old_b = self.b_domain();
                self.mode = (self.mode + rng.gen_range(1..4)) & 3;
                if self.a_domain() != old_a {
                    self.i0 = def.sample_src(rng, self.a_domain(), false);
                    self.i1 = def.sample_src(rng, self.a_domain(), false);
                    if !matches!(self.a_domain(), RegDom::None | RegDom::Matrix) && self.a0 == 0.0 {
                        self.a0 = gauss_f32(rng) * 0.6;
                    }
                }
                if self.b_domain() != old_b {
                    self.j0 = def.sample_src(rng, self.b_domain(), false);
                    self.j1 = def.sample_src(rng, self.b_domain(), false);
                    if !matches!(self.b_domain(), RegDom::None | RegDom::Matrix) && self.b0 == 0.0 {
                        self.b0 = gauss_f32(rng) * 0.6;
                    }
                }
            }
        }
        self.sanitize();
    }

    pub fn pack_u32x5(&self, dst: &mut [u32]) {
        debug_assert_eq!(dst.len(), HA_OP_U32);
        dst[0] = (self.op as u32 & 0xF)
            | (((self.mode as u32) & 0xF) << 4)
            | (((self.dst as u32) & 0xF) << 8)
            | (((self.g_idx as u32) & 0xF) << 12)
            | (((self.i0 as u32) & 0xF) << 16)
            | (((self.i1 as u32) & 0xF) << 20)
            | (((self.j0 as u32) & 0xF) << 24)
            | (((self.j1 as u32) & 0xF) << 28);
        dst[1] = pack2(self.a0, self.a1);
        dst[2] = pack2(self.b0, self.b1);
        dst[3] = pack2(self.w, self.c);
        dst[4] = (f32_to_f16_bits(self.w1) as u32) | (((self.g_idx1 as u32) & 0xF) << 16);
    }

    pub fn format_asm(&self) -> String {
        const SN: [&str; HA_SIN] = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "REW", "DONE", "1"];
        const VN: [&str; HA_VIN] = ["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "I", "Z"];
        const UN: [&str; HA_UIN] = ["U0", "U1", "U2", "U3", "1_32"];
        let lin = |c0: f32, i0: u8, c1: f32, i1: u8, names: &[&str]| -> String {
            let mut parts = Vec::new();
            let q0 = q16(c0);
            let q1 = q16(c1);
            if q0 != 0.0 { parts.push(format!("{q0:+.2}*{}", names[i0 as usize % names.len()])); }
            if q1 != 0.0 { parts.push(format!("{q1:+.2}*{}", names[i1 as usize % names.len()])); }
            if parts.is_empty() { "0".into() } else { format!("({})", parts.join(" ")) }
        };
        let wq = q16(self.w);
        let cq = q16(self.c);
        let gate_str = || -> String {
            let mut parts = Vec::new();
            let q0 = q16(self.w);
            let q1 = q16(self.w1);
            if q0 != 0.0 {
                parts.push(format!("{q0:+.3}*{}", SN[(self.g_idx as usize) % HA_SIN]));
            }
            if q1 != 0.0 {
                parts.push(format!("{q1:+.3}*{}", SN[(self.g_idx1 as usize) % HA_SIN]));
            }
            if parts.is_empty() { "0".into() } else { format!("({})", parts.join(" ")) }
        };
        match self.op {
            OP_S_ALG => {
                let a = lin(self.a0, self.i0, self.a1, self.i1, &SN);
                let b = lin(self.b0, self.j0, self.b1, self.j1, &SN);
                match self.mode & 3 {
                    0 => format!("S_MUL   S{} += {wq:+.3} * {a} * {b}", self.dst),
                    1 => format!("S_DIV   S{} += {wq:+.3} * ({a}*{b})/({b}^2+{cq:.2}^2)", self.dst),
                    2 => format!("S_ABS   S{} += {wq:+.3} * |{a}|", self.dst),
                    _ => format!("S_DAMP  S{} *= exp(-({wq:+.3}*{a})^2)", self.dst),
                }
            }
            OP_V_LIN => {
                let x = lin(self.a0, self.i0, self.a1, self.i1, &VN);
                let g = gate_str();
                if (self.mode & 1) == 0 {
                    format!("V_ADD   V{} += {g} * {x}", self.dst)
                } else {
                    format!("V_DAMP  V{} *= exp(-{g}^2)", self.dst)
                }
            }
            OP_U_ALG => match self.mode & 3 {
                0 => format!(
                    "U_HAD   U{} += {wq:+.3} * ({} o {})",
                    self.dst,
                    lin(self.a0, self.i0, self.a1, self.i1, &VN),
                    lin(self.b0, self.j0, self.b1, self.j1, &VN),
                ),
                1 => format!(
                    "U_ABS   U{} += {wq:+.3} * |{}|",
                    self.dst,
                    lin(self.a0, self.i0, self.a1, self.i1, &VN),
                ),
                2 => format!(
                    "U_MUL   U{} += {wq:+.3} * ({} o {})",
                    self.dst,
                    lin(self.a0, self.i0, self.a1, self.i1, &UN),
                    lin(self.b0, self.j0, self.b1, self.j1, &UN),
                ),
                _ => format!("U_DAMP  U{} *= exp(-{}^2)", self.dst, gate_str()),
            },
            OP_V_MOD => {
                let x = lin(self.a0, self.i0, self.a1, self.i1, &VN);
                let u = lin(self.b0, self.j0, self.b1, self.j1, &UN);
                match self.mode & 3 {
                    0 => format!("V_MOD   V{} += {wq:+.3} * ({u} o {x})", self.dst),
                    1 => format!("V_RSQRT V{} += {wq:+.3} * {x}/sqrt(|{u}|+{cq:.2}^2)", self.dst),
                    2 => format!("V_DIV   V{} += {wq:+.3} * {x}/(|{u}|+{cq:.2}^2)", self.dst),
                    _ => format!("V_NORM  V{} += {wq:+.3} * norm({x}; c={cq:.2})", self.dst),
                }
            }
            OP_V_DOT => {
                if (self.mode & 1) == 0 {
                    format!(
                        "V_DOT   S{} += {wq:+.3} * dot({}, {})/32",
                        self.dst,
                        lin(self.a0, self.i0, self.a1, self.i1, &VN),
                        lin(self.b0, self.j0, self.b1, self.j1, &VN),
                    )
                } else {
                    format!(
                        "U_MEAN  S{} += {wq:+.3} * mean({})",
                        self.dst,
                        lin(self.a0, self.i0, self.a1, self.i1, &UN),
                    )
                }
            }
            OP_M_READ => {
                let mk = self.g_idx % (HA_K as u8);
                let x = lin(self.a0, self.i0, self.a1, self.i1, &VN);
                match self.mode & 3 {
                    0 => format!("M_READ  V{} += {wq:+.3} * M{mk} * {x}", self.dst),
                    1 => format!("M_READT V{} += {wq:+.3} * M{mk}^T * {x}", self.dst),
                    2 => format!("M_DIAG  U{} += {wq:+.3} * diag(M{mk})", self.dst),
                    _ => format!("M_RMSQ  U{} += {wq:+.3} * row_msq(M{mk})", self.dst),
                }
            }
            OP_M_WRITE => {
                let g = gate_str();
                match self.mode & 3 {
                    0 => format!(
                        "M_OUT   M{} += {g} * ({} (x) {})",
                        self.dst,
                        lin(self.a0, self.i0, self.a1, self.i1, &VN),
                        lin(self.b0, self.j0, self.b1, self.j1, &VN),
                    ),
                    1 => format!("M_DAMP  M{} *= exp(-{g}^2)", self.dst),
                    2 => format!(
                        "M_ADD   M{} += {g} * M{}{}",
                        self.dst,
                        self.i0 % (HA_K as u8),
                        if cq < 0.0 { "^T" } else { "" }
                    ),
                    _ => {
                        let u = lin(self.a0, self.i0, self.a1, self.i1, &UN);
                        if cq >= 0.0 {
                            format!("M_DADD  M{} += {g} * diag({u})", self.dst)
                        } else {
                            format!("M_RDAMP M{} *= exp(-({g}*{u}_row)^2)", self.dst)
                        }
                    }
                }
            }
            OP_M_MUL => {
                let ta = if (self.mode & 1) != 0 { "^T" } else { "" };
                let tb = if (self.mode & 2) != 0 { "^T" } else { "" };
                format!(
                    "M_MUL   M{} += {} * (M{}{ta} @ M{}{tb})",
                    self.dst,
                    gate_str(),
                    self.i0 % (HA_K as u8),
                    self.j0 % (HA_K as u8),
                )
            }
            OP_REPEAT => format!("REPEAT  x{} next {} ops", 2 + (self.mode % 3), 1 + (self.dst & 7)),
            _ => "NOP".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HaDefUse {
    pub def_v: u8, // bitmask of written V0..V7
    pub def_u: u8, // bitmask of written U0..U3
    pub def_s: u8, // bitmask of written S0..S7
    pub def_m: u8, // bitmask of written M0..M2
}

impl HaDefUse {
    pub fn from_ops(ops: &[HaInstr]) -> Self {
        let mut d = Self::default();
        for ins in ops {
            d.record_write(ins);
        }
        d
    }

    pub fn record_write(&mut self, ins: &HaInstr) {
        if ins.op == OP_NOP || ins.op == OP_REPEAT || (q16(ins.w) == 0.0 && q16(ins.w1) == 0.0) {
            return;
        }
        match ins.dst_domain() {
            RegDom::OddVec => self.def_v |= 1u8 << ((ins.dst as usize) % HA_NV),
            RegDom::EvenVec => self.def_u |= 1u8 << ((ins.dst as usize) % HA_NU),
            RegDom::Scalar => self.def_s |= 1u8 << ((ins.dst as usize) % HA_NS),
            RegDom::Matrix => {
                let m = (ins.dst as usize) % HA_K;
                // Only ops that can actually write non-zero from M=0 define a matrix
                if ins.op == OP_M_MUL
                    || (ins.op == OP_M_WRITE && ((ins.mode & 3) == 0 || (ins.mode & 3) == 2 || ((ins.mode & 3) == 3 && q16(ins.c) >= 0.0)))
                {
                    self.def_m |= 1u8 << m;
                }
            }
            RegDom::None => {}
        }
    }

    pub fn sample_src<R: Rng + ?Sized>(&self, rng: &mut R, dom: RegDom, prefer_const_gate: bool) -> u8 {
        let mut pool = [0u8; 12];
        let mut n = 0usize;
        match dom {
            RegDom::None => return 0,
            RegDom::Scalar => {
                if prefer_const_gate && rng.gen::<f32>() < 0.30 {
                    return 10;
                }
                for s in 0..HA_NS as u8 {
                    if (self.def_s >> s) & 1 != 0 {
                        pool[n] = s;
                        n += 1;
                    }
                }
                pool[n] = 8; n += 1;  // REW
                pool[n] = 9; n += 1;  // DONE
                pool[n] = 10; n += 1; // 1.0
            }
            RegDom::OddVec => {
                for v in 0..HA_NV as u8 {
                    if (self.def_v >> v) & 1 != 0 {
                        pool[n] = v;
                        n += 1;
                    }
                }
                pool[n] = 8; n += 1; // I
                pool[n] = 9; n += 1; // Z
            }
            RegDom::EvenVec => {
                for u in 0..HA_NU as u8 {
                    if (self.def_u >> u) & 1 != 0 {
                        pool[n] = u;
                        n += 1;
                    }
                }
                pool[n] = 4; n += 1; // 1_32
            }
            RegDom::Matrix => {
                for m in 0..HA_K as u8 {
                    if (self.def_m >> m) & 1 != 0 {
                        pool[n] = m;
                        n += 1;
                    }
                }
                if n == 0 {
                    return 0;
                }
            }
        }
        pool[rng.gen_range(0..n)]
    }

    pub fn sample_dst<R: Rng + ?Sized>(&self, rng: &mut R, dom: RegDom) -> u8 {
        let mut pool = [0u8; 8];
        let mut n = 0usize;
        match dom {
            RegDom::None => return 0,
            RegDom::OddVec => {
                // V0 is the output port; V1..V7 are symmetric scratch registers -> allocate first unused!
                let mask = self.def_v | 1u8;
                let mut added_fresh = false;
                for v in 0..HA_NV as u8 {
                    if (mask >> v) & 1 != 0 {
                        pool[n] = v;
                        n += 1;
                    } else if !added_fresh {
                        pool[n] = v;
                        n += 1;
                        added_fresh = true;
                    }
                }
            }
            RegDom::Scalar => {
                let mut added_fresh = false;
                for s in 0..HA_NS as u8 {
                    if (self.def_s >> s) & 1 != 0 {
                        pool[n] = s;
                        n += 1;
                    } else if !added_fresh {
                        pool[n] = s;
                        n += 1;
                        added_fresh = true;
                    }
                }
            }
            RegDom::EvenVec => {
                let mut added_fresh = false;
                for u in 0..HA_NU as u8 {
                    if (self.def_u >> u) & 1 != 0 {
                        pool[n] = u;
                        n += 1;
                    } else if !added_fresh {
                        pool[n] = u;
                        n += 1;
                        added_fresh = true;
                    }
                }
            }
            RegDom::Matrix => {
                let mut added_fresh = false;
                for m in 0..HA_K as u8 {
                    if (self.def_m >> m) & 1 != 0 {
                        pool[n] = m;
                        n += 1;
                    } else if !added_fresh {
                        pool[n] = m;
                        n += 1;
                        added_fresh = true;
                    }
                }
            }
        }
        pool[rng.gen_range(0..n)]
    }
}

/// Pure compiler liveness: `live_m[k]` is true iff matrix `M_k` is BOTH
/// (1) forward-written with a provably non-zero op from blank `M_0=0` (tracking forward nonzero reachability
///     from inputs `I, Z, 1_32, REW, DONE, 1` so dead reads like `M0 * 0` or `M0 * V0` when `V0 == 0` are caught!), AND
/// (2) backward-reachable from the output port `V0` (through any V/U/S/M dataflow chain!).
pub fn compute_live_m(raw_ops: &[HaInstr]) -> [bool; HA_K] {
    let mut nz_v = [false; HA_NV];
    let mut nz_u = [false; HA_NU];
    let mut nz_s = [false; HA_NS];
    let mut written_m = [false; HA_K];

    let src_nz = |idx: u8, dom: RegDom, nv: &[bool; HA_NV], nu: &[bool; HA_NU], ns: &[bool; HA_NS], nm: &[bool; HA_K]| -> bool {
        match dom {
            RegDom::OddVec => if (idx as usize) < HA_NV { nv[idx as usize] } else { idx == 8 || idx == 9 },
            RegDom::EvenVec => if (idx as usize) < HA_NU { nu[idx as usize] } else { idx == 4 },
            RegDom::Scalar => if (idx as usize) < HA_NS { ns[idx as usize] } else { (8..=10).contains(&idx) },
            RegDom::Matrix => nm[(idx as usize) % HA_K],
            RegDom::None => false,
        }
    };
    let lin_nz = |c0: f32, i0: u8, c1: f32, i1: u8, dom: RegDom, nv: &[bool; HA_NV], nu: &[bool; HA_NU], ns: &[bool; HA_NS], nm: &[bool; HA_K]| -> bool {
        (q16(c0) != 0.0 && src_nz(i0, dom, nv, nu, ns, nm)) || (q16(c1) != 0.0 && src_nz(i1, dom, nv, nu, ns, nm))
    };

    for _ in 0..16 {
        let mut changed = false;
        for ins in raw_ops {
            if ins.op == OP_NOP || ins.op == OP_REPEAT {
                continue;
            }
            let gate_nz = if ins.uses_g_scalar() {
                lin_nz(ins.w, ins.g_idx, ins.w1, ins.g_idx1, RegDom::Scalar, &nz_v, &nz_u, &nz_s, &written_m)
            } else {
                q16(ins.w) != 0.0
            };
            if !gate_nz {
                continue;
            }
            let m = ins.mode & 3;
            match ins.op {
                OP_S_ALG => {
                    let d = (ins.dst as usize) % HA_NS;
                    let a = lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::Scalar, &nz_v, &nz_u, &nz_s, &written_m);
                    let b = lin_nz(ins.b0, ins.j0, ins.b1, ins.j1, RegDom::Scalar, &nz_v, &nz_u, &nz_s, &written_m);
                    let ok = match m { 0 | 1 => a && b, 2 => a, _ => false };
                    if ok && !nz_s[d] { nz_s[d] = true; changed = true; }
                }
                OP_V_LIN => {
                    if (m & 1) == 0 {
                        let d = (ins.dst as usize) % HA_NV;
                        if lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m) && !nz_v[d] {
                            nz_v[d] = true; changed = true;
                        }
                    }
                }
                OP_U_ALG => {
                    let d = (ins.dst as usize) % HA_NU;
                    let ok = match m {
                        0 => lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m)
                          && lin_nz(ins.b0, ins.j0, ins.b1, ins.j1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m),
                        1 => lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m),
                        2 => lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::EvenVec, &nz_v, &nz_u, &nz_s, &written_m)
                          && lin_nz(ins.b0, ins.j0, ins.b1, ins.j1, RegDom::EvenVec, &nz_v, &nz_u, &nz_s, &written_m),
                        _ => false,
                    };
                    if ok && !nz_u[d] { nz_u[d] = true; changed = true; }
                }
                OP_V_MOD => {
                    let d = (ins.dst as usize) % HA_NV;
                    let a = lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m);
                    let ok = if m == 0 {
                        a && lin_nz(ins.b0, ins.j0, ins.b1, ins.j1, RegDom::EvenVec, &nz_v, &nz_u, &nz_s, &written_m)
                    } else {
                        a
                    };
                    if ok && !nz_v[d] { nz_v[d] = true; changed = true; }
                }
                OP_V_DOT => {
                    let d = (ins.dst as usize) % HA_NS;
                    let ok = if (m & 1) == 0 {
                        lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m)
                            && lin_nz(ins.b0, ins.j0, ins.b1, ins.j1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m)
                    } else {
                        lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::EvenVec, &nz_v, &nz_u, &nz_s, &written_m)
                    };
                    if ok && !nz_s[d] { nz_s[d] = true; changed = true; }
                }
                OP_M_READ => {
                    let mk = (ins.g_idx as usize) % HA_K;
                    if written_m[mk] {
                        if m <= 1 {
                            let d = (ins.dst as usize) % HA_NV;
                            if lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m) && !nz_v[d] {
                                nz_v[d] = true; changed = true;
                            }
                        } else {
                            let d = (ins.dst as usize) % HA_NU;
                            if !nz_u[d] { nz_u[d] = true; changed = true; }
                        }
                    }
                }
                OP_M_WRITE => {
                    let d = (ins.dst as usize) % HA_K;
                    let ok = match m {
                        0 => lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m)
                          && lin_nz(ins.b0, ins.j0, ins.b1, ins.j1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m),
                        2 => written_m[(ins.i0 as usize) % HA_K],
                        3 => q16(ins.c) >= 0.0 && lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::EvenVec, &nz_v, &nz_u, &nz_s, &written_m),
                        _ => false,
                    };
                    if ok && !written_m[d] { written_m[d] = true; changed = true; }
                }
                OP_M_MUL => {
                    let d = (ins.dst as usize) % HA_K;
                    let a = (ins.i0 as usize) % HA_K;
                    let b = (ins.j0 as usize) % HA_K;
                    if written_m[a] && written_m[b] && !written_m[d] {
                        written_m[d] = true; changed = true;
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }

    // Backward liveness from output port V0 (only through provably non-zero ops!)
    let mut live_v = [false; HA_NV];
    let mut live_u = [false; HA_NU];
    let mut live_s = [false; HA_NS];
    let mut reach_m = [false; HA_K];
    live_v[0] = true;

    for _ in 0..16 {
        let mut changed = false;
        let mark_src = |idx: u8, dom: RegDom, lv: &mut [bool; HA_NV], lu: &mut [bool; HA_NU], ls: &mut [bool; HA_NS], lm: &mut [bool; HA_K], ch: &mut bool| {
            match dom {
                RegDom::OddVec if (idx as usize) < HA_NV => {
                    if !lv[idx as usize] { lv[idx as usize] = true; *ch = true; }
                }
                RegDom::EvenVec if (idx as usize) < HA_NU => {
                    if !lu[idx as usize] { lu[idx as usize] = true; *ch = true; }
                }
                RegDom::Scalar if (idx as usize) < HA_NS => {
                    if !ls[idx as usize] { ls[idx as usize] = true; *ch = true; }
                }
                RegDom::Matrix if (idx as usize) < HA_K => {
                    if !lm[idx as usize] { lm[idx as usize] = true; *ch = true; }
                }
                _ => {}
            }
        };
        for ins in raw_ops {
            if ins.op == OP_NOP || ins.op == OP_REPEAT {
                continue;
            }
            let gate_nz = if ins.uses_g_scalar() {
                lin_nz(ins.w, ins.g_idx, ins.w1, ins.g_idx1, RegDom::Scalar, &nz_v, &nz_u, &nz_s, &written_m)
            } else {
                q16(ins.w) != 0.0
            };
            if !gate_nz {
                continue;
            }
            let dst_live = match ins.dst_domain() {
                RegDom::OddVec => live_v[(ins.dst as usize) % HA_NV],
                RegDom::EvenVec => live_u[(ins.dst as usize) % HA_NU],
                RegDom::Scalar => live_s[(ins.dst as usize) % HA_NS],
                RegDom::Matrix => reach_m[(ins.dst as usize) % HA_K],
                RegDom::None => false,
            };
            if !dst_live {
                continue;
            }
            let m = ins.mode & 3;
            if ins.op == OP_M_READ {
                // Modes 0/1 (M*x, M^T*x) ONLY read M_k if x is provably non-zero!
                if m <= 1 && !lin_nz(ins.a0, ins.i0, ins.a1, ins.i1, RegDom::OddVec, &nz_v, &nz_u, &nz_s, &written_m) {
                    continue;
                }
                mark_src(ins.g_idx % (HA_K as u8), RegDom::Matrix, &mut live_v, &mut live_u, &mut live_s, &mut reach_m, &mut changed);
            } else if ins.uses_g_scalar() {
                if q16(ins.w) != 0.0 {
                    mark_src(ins.g_idx, RegDom::Scalar, &mut live_v, &mut live_u, &mut live_s, &mut reach_m, &mut changed);
                }
                if q16(ins.w1) != 0.0 {
                    mark_src(ins.g_idx1, RegDom::Scalar, &mut live_v, &mut live_u, &mut live_s, &mut reach_m, &mut changed);
                }
            }
            let ad = ins.a_domain();
            let bd = ins.b_domain();
            if ad == RegDom::Matrix {
                mark_src(ins.i0 % (HA_K as u8), RegDom::Matrix, &mut live_v, &mut live_u, &mut live_s, &mut reach_m, &mut changed);
            } else {
                if q16(ins.a0) != 0.0 { mark_src(ins.i0, ad, &mut live_v, &mut live_u, &mut live_s, &mut reach_m, &mut changed); }
                if q16(ins.a1) != 0.0 { mark_src(ins.i1, ad, &mut live_v, &mut live_u, &mut live_s, &mut reach_m, &mut changed); }
            }
            if bd == RegDom::Matrix {
                mark_src(ins.j0 % (HA_K as u8), RegDom::Matrix, &mut live_v, &mut live_u, &mut live_s, &mut reach_m, &mut changed);
            } else {
                if q16(ins.b0) != 0.0 { mark_src(ins.j0, bd, &mut live_v, &mut live_u, &mut live_s, &mut reach_m, &mut changed); }
                if q16(ins.b1) != 0.0 { mark_src(ins.j1, bd, &mut live_v, &mut live_u, &mut live_s, &mut reach_m, &mut changed); }
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = [false; HA_K];
    for k in 0..HA_K {
        out[k] = written_m[k] && reach_m[k];
    }
    out
}

#[inline]
fn sample_init_keep_r<R: Rng + ?Sized>(rng: &mut R, is_mat: bool) -> f32 {
    let u = rng.gen::<f32>();
    if is_mat {
        if u < 0.50 {
            0.0 // lossless persistent episodic memory (keep = 1.0, 0 GPU overhead)
        } else {
            rng.gen_range(-4.5f32..-1.5f32).exp() // keep in [0.95, 0.9999]
        }
    } else if u < 0.20 {
        0.0 // exact integrator (keep = 1.0)
    } else if u < 0.40 {
        4.0 // stateless combinational scratch (keep ~ 1e-7)
    } else {
        sample_rate_w(rng) // smooth timescale across (0.02, 0.999)
    }
}

#[inline]
fn mutate_keep_r<R: Rng + ?Sized>(r: &mut f32, is_mat: bool, rng: &mut R) {
    let u = rng.gen::<f32>();
    if *r == 0.0 {
        *r = if is_mat { rng.gen_range(-4.5f32..-1.5f32).exp() } else { sample_rate_w(rng) };
    } else if u < 0.20 {
        *r = 0.0; // exact lossless persistent memory
    } else if !is_mat && u < 0.30 {
        *r = 4.0; // stateless scratch wire
    } else if u < 0.70 {
        *r = (*r * (gauss_f32(rng) * 0.35).exp()).clamp(0.0, 6.0);
    } else {
        *r = (*r + sample_scale_free_delta(rng) * 0.25).abs().clamp(0.0, 6.0);
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HaGenome {
    pub ops: Vec<HaInstr>,
    #[serde(default)]
    pub r_v: [f32; HA_NV],
    #[serde(default)]
    pub r_s: [f32; HA_NS],
    #[serde(default)]
    pub r_u: [f32; HA_NU],
    #[serde(default)]
    pub r_m: [f32; HA_K],
}

impl HaGenome {
    pub fn empty() -> Self {
        Self {
            ops: Vec::new(),
            r_v: [0.0; HA_NV],
            r_s: [0.0; HA_NS],
            r_u: [0.0; HA_NU],
            r_m: [0.0; HA_K],
        }
    }

    #[inline]
    pub fn keep_v(&self) -> [f32; HA_NV] {
        let mut out = [1.0f32; HA_NV];
        for i in 0..HA_NV { out[i] = exp_damp(q16(self.r_v[i])); }
        out
    }

    #[inline]
    pub fn keep_s(&self) -> [f32; HA_NS] {
        let mut out = [1.0f32; HA_NS];
        for i in 0..HA_NS { out[i] = exp_damp(q16(self.r_s[i])); }
        out
    }

    #[inline]
    pub fn keep_u(&self) -> [f32; HA_NU] {
        let mut out = [1.0f32; HA_NU];
        for i in 0..HA_NU { out[i] = exp_damp(q16(self.r_u[i])); }
        out
    }

    #[inline]
    pub fn keep_m(&self) -> [f32; HA_K] {
        let mut out = [1.0f32; HA_K];
        for i in 0..HA_K { out[i] = exp_damp(q16(self.r_m[i])); }
        out
    }

    pub fn mat_op_count(&self) -> usize {
        self.ops.iter().filter(|i| i.is_matrix_op()).count()
    }

    pub fn enforce_limits(&mut self) {
        if self.ops.len() > HA_MAX_OPS {
            self.ops.truncate(HA_MAX_OPS);
        }
        let mut mat_n = 0usize;
        self.ops.retain_mut(|ins| {
            ins.sanitize();
            if ins.op == OP_NOP {
                return false;
            }
            if ins.is_matrix_op() {
                if mat_n >= HA_MAX_MAT_OPS {
                    return false;
                }
                mat_n += 1;
            }
            true
        });
        for x in self.r_v.iter_mut().chain(self.r_s.iter_mut()).chain(self.r_u.iter_mut()).chain(self.r_m.iter_mut()) {
            *x = if x.is_finite() { x.abs().clamp(0.0, 6.0) } else { 0.0 };
        }
    }

    pub fn random_founder(seed: u64, n_ops: usize, w_scale: f32) -> Self {
        let mut rng = stream_rng(seed, 0);
        let target = n_ops.clamp(2, HA_MAX_OPS);
        let mut ops = Vec::with_capacity(target);
        let mut mat_n = 0usize;
        let mut def = HaDefUse::default();
        for _ in 0..target {
            let allow_m = mat_n < 4;
            let ins = HaInstr::random_with_def(&mut rng, &def, allow_m, false, w_scale);
            if ins.is_matrix_op() {
                mat_n += 1;
            }
            def.record_write(&ins);
            ops.push(ins);
        }
        let mut r_v = [0.0f32; HA_NV];
        let mut r_s = [0.0f32; HA_NS];
        let mut r_u = [0.0f32; HA_NU];
        let mut r_m = [0.0f32; HA_K];
        for x in &mut r_v { *x = sample_init_keep_r(&mut rng, false); }
        for x in &mut r_s { *x = sample_init_keep_r(&mut rng, false); }
        for x in &mut r_u { *x = sample_init_keep_r(&mut rng, false); }
        for x in &mut r_m { *x = sample_init_keep_r(&mut rng, true); }
        let mut g = Self { ops, r_v, r_s, r_u, r_m };
        g.enforce_limits();
        g
    }

    /// Pack program into GPU u32 buffer. Returns `(n_emitted_ops, k_live, live_mat_ops)`.
    /// When `compact_evolve == true`, performs 100% bit-exact matrix liveness remapping (from blank `M_0=0`)
    /// and preserves `orig_pc` for every emitted op in `dst_prog[1..17]` so SR is bit-exact!
    /// Note: if the genome contains `OP_REPEAT`, skips dead-op deletion to preserve exact relative `span` offsets
    /// while STILL compacting `k_live`, `uses_z`, `uses_vhi`, and `uses_u`!
    pub fn pack_into_ex(&self, dst_prog: &mut [u32], compact_evolve: bool) -> (i32, usize, usize) {
        debug_assert_eq!(dst_prog.len(), HA_PROG_U32);
        let raw_ops = &self.ops[..self.ops.len().min(HA_MAX_OPS)];
        let has_repeat = raw_ops.iter().any(|i| i.op == OP_REPEAT);

        let live_m = if compact_evolve {
            compute_live_m(raw_ops)
        } else {
            [true; HA_K]
        };

        let mut slot_of = [0u8; HA_K];
        let mut orig_m_of_slot = [0u8; HA_K];
        let mut k_live = 0usize;
        for m in 0..HA_K {
            if live_m[m] {
                slot_of[m] = k_live as u8;
                orig_m_of_slot[k_live] = m as u8;
                k_live += 1;
            }
        }

        let mut n_emit = 0usize;
        let mut live_mat_ops = 0usize;
        let mut uses_z = false;
        let mut uses_vhi = false;
        let mut uses_u = false;
        let mut orig_pcs = [0u8; HA_MAX_OPS];

        for (orig_pc, ins) in raw_ops.iter().enumerate() {
            let mut pi = *ins;
            let w_both_zero = q16(pi.w) == 0.0 && (!pi.uses_g_scalar() || q16(pi.w1) == 0.0);
            let is_dead = compact_evolve && match pi.op {
                OP_NOP => true,
                OP_REPEAT => false,
                OP_M_READ => w_both_zero || !live_m[(pi.g_idx as usize) % HA_K],
                OP_M_WRITE => w_both_zero || !live_m[(pi.dst as usize) % HA_K],
                OP_M_MUL => {
                    w_both_zero
                        || !live_m[(pi.dst as usize) % HA_K]
                        || !live_m[(pi.i0 as usize) % HA_K]
                        || !live_m[(pi.j0 as usize) % HA_K]
                }
                _ => w_both_zero,
            };
            if is_dead && !has_repeat {
                continue;
            }
            if is_dead && has_repeat {
                // Keep instruction count identical for REPEAT spans, turning dead op into fast w=0 NOP!
                pi.op = OP_NOP;
                pi.w = 0.0;
                pi.w1 = 0.0;
            } else if pi.is_matrix_op() {
                live_mat_ops += 1;
                if compact_evolve {
                    match pi.op {
                        OP_M_READ => pi.g_idx = slot_of[(pi.g_idx as usize) % HA_K],
                        OP_M_WRITE => {
                            pi.dst = slot_of[(pi.dst as usize) % HA_K];
                            if (pi.mode & 3) == 2 {
                                let s = (pi.i0 as usize) % HA_K;
                                if live_m[s] {
                                    pi.i0 = slot_of[s];
                                } else {
                                    pi.w = 0.0;
                                    pi.w1 = 0.0;
                                    pi.i0 = 0;
                                }
                            }
                        }
                        OP_M_MUL => {
                            pi.dst = slot_of[(pi.dst as usize) % HA_K];
                            pi.i0 = slot_of[(pi.i0 as usize) % HA_K];
                            pi.j0 = slot_of[(pi.j0 as usize) % HA_K];
                        }
                        _ => {}
                    }
                }
            }

            // Track uses_z, uses_vhi (V1..V7), uses_u (U0..U3)
            let check_v_read = |c0: f32, i0: u8, c1: f32, i1: u8, uz: &mut bool, uv: &mut bool| {
                if q16(c0) != 0.0 {
                    if i0 == 9 { *uz = true; }
                    if (1..HA_NV as u8).contains(&i0) { *uv = true; }
                }
                if q16(c1) != 0.0 {
                    if i1 == 9 { *uz = true; }
                    if (1..HA_NV as u8).contains(&i1) { *uv = true; }
                }
            };
            let check_u_read = |c0: f32, i0: u8, c1: f32, i1: u8, uu: &mut bool| {
                if (q16(c0) != 0.0 && i0 < HA_NU as u8) || (q16(c1) != 0.0 && i1 < HA_NU as u8) {
                    *uu = true;
                }
            };
            if pi.op != OP_NOP && pi.op != OP_REPEAT {
                if pi.dst_domain() == RegDom::OddVec && pi.dst >= 1 {
                    uses_vhi = true;
                }
                if pi.dst_domain() == RegDom::EvenVec {
                    uses_u = true;
                }
                if pi.a_domain() == RegDom::OddVec {
                    check_v_read(pi.a0, pi.i0, pi.a1, pi.i1, &mut uses_z, &mut uses_vhi);
                } else if pi.a_domain() == RegDom::EvenVec {
                    check_u_read(pi.a0, pi.i0, pi.a1, pi.i1, &mut uses_u);
                }
                if pi.b_domain() == RegDom::OddVec {
                    check_v_read(pi.b0, pi.j0, pi.b1, pi.j1, &mut uses_z, &mut uses_vhi);
                } else if pi.b_domain() == RegDom::EvenVec {
                    check_u_read(pi.b0, pi.j0, pi.b1, pi.j1, &mut uses_u);
                }
            }

            orig_pcs[n_emit] = orig_pc as u8;
            let off = HA_PROG_HDR_U32 + n_emit * HA_OP_U32;
            pi.pack_u32x5(&mut dst_prog[off..off + HA_OP_U32]);
            n_emit += 1;
        }

        let meta: u32 = (k_live as u32)
            | ((uses_z as u32) << 4)
            | ((uses_vhi as u32) << 5)
            | ((uses_u as u32) << 6)
            | (((orig_m_of_slot[0] as u32) & 3) << 8)
            | (((orig_m_of_slot[1] as u32) & 3) << 10)
            | (((orig_m_of_slot[2] as u32) & 3) << 12);
        dst_prog[0] = meta;
        for blk in 0..16 {
            dst_prog[1 + blk] = (orig_pcs[blk * 4] as u32)
                | ((orig_pcs[blk * 4 + 1] as u32) << 8)
                | ((orig_pcs[blk * 4 + 2] as u32) << 16)
                | ((orig_pcs[blk * 4 + 3] as u32) << 24);
        }
        let kv = self.keep_v();
        let ks = self.keep_s();
        let ku = self.keep_u();
        let km = self.keep_m();
        for i in 0..HA_NV { dst_prog[17 + i] = kv[i].to_bits(); }
        for i in 0..HA_NS { dst_prog[25 + i] = ks[i].to_bits(); }
        for i in 0..HA_NU { dst_prog[33 + i] = ku[i].to_bits(); }
        for k in 0..HA_K {
            let keep_val = if k < k_live { km[orig_m_of_slot[k] as usize] } else { 1.0f32 };
            dst_prog[37 + k] = keep_val.to_bits();
        }
        for v in &mut dst_prog[HA_PROG_HDR_U32 + n_emit * HA_OP_U32..] {
            *v = 0;
        }
        (n_emit as i32, k_live, live_mat_ops)
    }

    pub fn pack_into(&self, dst_prog: &mut [u32]) -> i32 {
        self.pack_into_ex(dst_prog, false).0
    }

    /// Exact Ohno gene duplication (`w *= 0.5` for additive ops; `w *= 1/sqrt(2)` for exp damp ops).
    pub fn ohno_dup_at(&mut self, idx: usize) -> bool {
        if self.ops.len() >= HA_MAX_OPS || idx >= self.ops.len() {
            return false;
        }
        if self.ops[idx].op == OP_REPEAT {
            return false;
        }
        if self.ops[idx].is_matrix_op() && self.mat_op_count() >= HA_MAX_MAT_OPS {
            return false;
        }
        if self.ops[idx].is_damp_mode() {
            self.ops[idx].w *= std::f32::consts::FRAC_1_SQRT_2;
            self.ops[idx].w1 *= std::f32::consts::FRAC_1_SQRT_2;
        } else {
            self.ops[idx].w *= 0.5;
            self.ops[idx].w1 *= 0.5;
        }
        let dup = self.ops[idx];
        self.ops.insert(idx + 1, dup);
        true
    }

    /// Exact algebraic inverse of Ohno duplication: merges matching `(op, mode, dst, g_idx, g_idx1, i0, i1, j0, j1)`.
    pub fn try_ohno_merge(&mut self) -> bool {
        if self.ops.len() <= 2 {
            return false;
        }
        let mut best: Option<(usize, usize, f32)> = None;
        for i in 0..self.ops.len() {
            let a = &self.ops[i];
            if a.op == OP_REPEAT {
                continue;
            }
            for j in (i + 1)..self.ops.len() {
                let b = &self.ops[j];
                if a.op != b.op || a.mode != b.mode || a.dst != b.dst || a.g_idx != b.g_idx || a.g_idx1 != b.g_idx1 {
                    continue;
                }
                if a.i0 != b.i0 || a.i1 != b.i1 || a.j0 != b.j0 || a.j1 != b.j1 {
                    continue;
                }
                let d2 = (a.a0 - b.a0).powi(2)
                    + (a.a1 - b.a1).powi(2)
                    + (a.b0 - b.b0).powi(2)
                    + (a.b1 - b.b1).powi(2)
                    + (a.c - b.c).powi(2);
                if best.map_or(true, |(_, _, bd)| d2 < bd) {
                    best = Some((i, j, d2));
                }
            }
        }
        let Some((i, j, _)) = best else {
            return false;
        };
        let a = self.ops[i];
        let b = self.ops[j];
        let wa = a.w.abs() + a.w1.abs();
        let wb = b.w.abs() + b.w1.abs();
        let (fa, fb) = if wa + wb > 1e-12 { (wa / (wa + wb), wb / (wa + wb)) } else { (0.5, 0.5) };
        let mut m = a;
        m.a0 = fa * a.a0 + fb * b.a0;
        m.a1 = fa * a.a1 + fb * b.a1;
        m.b0 = fa * a.b0 + fb * b.b0;
        m.b1 = fa * a.b1 + fb * b.b1;
        m.c = fa * a.c + fb * b.c;
        if m.is_damp_mode() {
            let sgn = if a.w + b.w >= 0.0 { 1.0 } else { -1.0 };
            m.w = sgn * a.w.hypot(b.w);
            let sgn1 = if a.w1 + b.w1 >= 0.0 { 1.0 } else { -1.0 };
            m.w1 = sgn1 * a.w1.hypot(b.w1);
        } else {
            m.w = a.w + b.w;
            m.w1 = a.w1 + b.w1;
        }
        m.sanitize();
        self.ops[i] = m;
        self.ops.remove(j);
        true
    }

    /// Register-remapped attenuated HGT (transposon grafting):
    /// copies a contiguous `2..=6` op slice from `donor`, remaps its scratch `dst` registers onto
    /// a random host register, attenuates `w *= 0.1` (near-neutral graft!), and inserts cleanly.
    pub fn graft_from<R: Rng + ?Sized>(&self, donor: &Self, rng: &mut R) -> Self {
        let mut g = self.clone();
        if donor.ops.is_empty() || g.ops.len() + 2 > HA_MAX_OPS {
            return g.mutate_birth(rng);
        }
        let max_slice = (HA_MAX_OPS - g.ops.len()).min(donor.ops.len()).min(4);
        let len = rng.gen_range(1..=max_slice.max(1)).min(donor.ops.len());
        let start = rng.gen_range(0..=(donor.ops.len() - len));
        let mut slice: Vec<HaInstr> = donor.ops[start..start + len].to_vec();

        // Pick a random cyclic register shift for V (keeping V0 reachable) and S/U so donor scratch doesn't clobber host
        let v_shift = rng.gen_range(0..HA_NV as u8);
        let s_shift = rng.gen_range(0..HA_NS as u8);
        let u_shift = rng.gen_range(0..HA_NU as u8);
        let m_shift = rng.gen_range(0..HA_K as u8);
        let remap = |idx: u8, dom: RegDom| -> u8 {
            match dom {
                RegDom::OddVec if idx < HA_NV as u8 => (idx + v_shift) % (HA_NV as u8),
                RegDom::Scalar if idx < HA_NS as u8 => (idx + s_shift) % (HA_NS as u8),
                RegDom::EvenVec if idx < HA_NU as u8 => (idx + u_shift) % (HA_NU as u8),
                RegDom::Matrix if idx < HA_K as u8 => (idx + m_shift) % (HA_K as u8),
                _ => idx,
            }
        };
        let mut cur_mat = g.mat_op_count();
        slice.retain_mut(|ins| {
            if ins.is_matrix_op() {
                if cur_mat >= HA_MAX_MAT_OPS {
                    return false;
                }
                cur_mat += 1;
            }
            if ins.op != OP_REPEAT {
                ins.dst = remap(ins.dst, ins.dst_domain());
                if ins.op == OP_M_READ {
                    ins.g_idx = remap(ins.g_idx, RegDom::Matrix);
                } else if ins.uses_g_scalar() {
                    ins.g_idx = remap(ins.g_idx, RegDom::Scalar);
                    ins.g_idx1 = remap(ins.g_idx1, RegDom::Scalar);
                }
                let ad = ins.a_domain();
                let bd = ins.b_domain();
                ins.i0 = remap(ins.i0, ad);
                ins.i1 = remap(ins.i1, ad);
                ins.j0 = remap(ins.j0, bd);
                ins.j1 = remap(ins.j1, bd);
                ins.w *= 0.1; // near-neutral attenuated graft!
                ins.w1 *= 0.1;
                ins.sanitize();
            }
            true
        });
        if slice.is_empty() {
            return g.mutate_birth(rng);
        }
        let pos = rng.gen_range(0..=g.ops.len());
        g.ops.splice(pos..pos, slice);
        g.enforce_limits();
        g
    }

    /// Clean unbiased structural + continuous mutation suite (ZERO log_sigma, ZERO annealing).
    pub fn mutate_birth<R: Rng + ?Sized>(&self, rng: &mut R) -> Self {
        let mut g = self.clone();
        if g.ops.is_empty() {
            let def = HaDefUse::default();
            g.ops.push(HaInstr::random_with_def(rng, &def, true, false, 0.10));
            return g;
        }
        let r = rng.gen::<f32>();
        if r < 0.60 {
            // Fast-GA power-law continuous float mutations (P(k=1) > 60%) covering op floats + register relaxation rates
            let k_max = g.ops.len().clamp(6, 16);
            let k = sample_power_law_k(rng, k_max);
            for _ in 0..k {
                if rng.gen::<f32>() < 0.18 {
                    let slot = rng.gen_range(0..(HA_NV + HA_NS + HA_NU + HA_K));
                    if slot < HA_NV {
                        mutate_keep_r(&mut g.r_v[slot], false, rng);
                    } else if slot < HA_NV + HA_NS {
                        mutate_keep_r(&mut g.r_s[slot - HA_NV], false, rng);
                    } else if slot < HA_NV + HA_NS + HA_NU {
                        mutate_keep_r(&mut g.r_u[slot - HA_NV - HA_NS], false, rng);
                    } else {
                        mutate_keep_r(&mut g.r_m[slot - HA_NV - HA_NS - HA_NU], true, rng);
                    }
                } else {
                    let idx = rng.gen_range(0..g.ops.len());
                    g.ops[idx].mutate_one_float(rng);
                }
            }
        } else if r < 0.74 {
            // Discrete wire / mode re-targeting using live def-use sets
            let def = HaDefUse::from_ops(&g.ops);
            let idx = rng.gen_range(0..g.ops.len());
            g.ops[idx].mutate_one_wire_with_def(&def, rng);
        } else if r < 0.78 {
            // Exact Ohno duplication (0.04)
            let idx = rng.gen_range(0..g.ops.len());
            if !g.ohno_dup_at(idx) {
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.82 {
            // Exact Ohno merge (0.04)
            if !g.try_ohno_merge() {
                let idx = rng.gen_range(0..g.ops.len());
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.89 {
            // Def-use connected op insertion (0.07; balanced 0.11 growth vs 0.11 shrink)
            // 50% exact-neutral (w=0) for safe high-return extension, 50% small-w (0.05) for 1-step discovery
            if g.ops.len() < HA_MAX_OPS {
                let def = HaDefUse::from_ops(&g.ops);
                let allow_m = g.mat_op_count() < HA_MAX_MAT_OPS;
                let mut ins = HaInstr::random_with_def(rng, &def, allow_m, true, 0.05);
                if !ins.is_damp_mode() && ins.op != OP_REPEAT && rng.gen::<bool>() {
                    ins.w = 0.0;
                    ins.w1 = 0.0;
                }
                let pos = rng.gen_range(0..=g.ops.len());
                g.ops.insert(pos, ins);
            } else {
                let idx = rng.gen_range(0..g.ops.len());
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.96 {
            // Uniform op deletion (0.07; or dead-op GC when bloated)
            if g.ops.len() > 20 && rng.gen::<f32>() < 0.35 {
                if let Some(pos) = g.ops.iter().position(|i| i.op != OP_REPEAT && q16(i.w) == 0.0 && q16(i.w1) == 0.0) {
                    g.ops.remove(pos);
                } else {
                    let del = rng.gen_range(0..g.ops.len());
                    g.ops.remove(del);
                }
            } else if g.ops.len() > 2 {
                let del = rng.gen_range(0..g.ops.len());
                g.ops.remove(del);
            } else {
                let idx = rng.gen_range(0..g.ops.len());
                g.ops[idx].mutate_one_float(rng);
            }
        } else if g.ops.len() >= 2 {
            // Instruction move / reorder
            let src = rng.gen_range(0..g.ops.len());
            let mut dst = rng.gen_range(0..(g.ops.len() - 1));
            if dst >= src {
                dst += 1;
            }
            let ins = g.ops.remove(src);
            g.ops.insert(dst, ins);
        }
        g.enforce_limits();
        g
    }

    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "HyperAlgebra-32 (v18) B_32 Program (len={}, mat_ops={}):\n",
            self.ops.len(),
            self.mat_op_count()
        ));
        let kv = self.keep_v();
        let ks = self.keep_s();
        let ku = self.keep_u();
        let km = self.keep_m();
        let fmt_arr = |xs: &[f32]| -> String {
            xs.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(",")
        };
        out.push_str(&format!(
            "  keep: V=[{}] S=[{}] U=[{}] M=[{}]\n",
            fmt_arr(&kv),
            fmt_arr(&ks),
            fmt_arr(&ku),
            fmt_arr(&km)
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

/// Exact CPU parity oracle matching `kernels/hc_ha32.hip`.
#[derive(Clone, Debug)]
pub struct HaState {
    pub life_seed: u64,
    pub m: [[f32; HA_W * HA_W]; HA_K],
    pub m0: [[f32; HA_W * HA_W]; HA_K],
    pub v: [[f32; HA_W]; HA_NV],
    pub u: [[f32; HA_W]; HA_NU],
    pub s: [f32; HA_NS],
    pub prev_act: [f32; HC_ACT_DIM],
    pub obs_mean: [f32; HC_OBS_DIM],
    pub obs_var: [f32; HC_OBS_DIM],
    pub obs_count: f32,
    pub steps_done: u64,
}

impl HaState {
    pub fn new(life_seed: u64) -> Self {
        let mut st = Self {
            life_seed,
            m: [[0.0; HA_W * HA_W]; HA_K],
            m0: [[0.0; HA_W * HA_W]; HA_K],
            v: [[0.0; HA_W]; HA_NV],
            u: [[0.0; HA_W]; HA_NU],
            s: [0.0; HA_NS],
            prev_act: [0.0; HC_ACT_DIM],
            obs_mean: [0.0; HC_OBS_DIM],
            obs_var: [1.0; HC_OBS_DIM],
            obs_count: HA_RMS_COUNT_INIT,
            steps_done: 0,
        };
        st.reset(life_seed);
        st
    }

    pub fn reset(&mut self, life_seed: u64) {
        self.life_seed = life_seed;
        self.m = [[0.0; HA_W * HA_W]; HA_K];
        self.m0 = [[0.0; HA_W * HA_W]; HA_K];
        self.v = [[0.0; HA_W]; HA_NV];
        self.u = [[0.0; HA_W]; HA_NU];
        self.s = [0.0; HA_NS];
        self.prev_act = [0.0; HC_ACT_DIM];
        self.obs_mean = [0.0; HC_OBS_DIM];
        self.obs_var = [1.0; HC_OBS_DIM];
        self.obs_count = HA_RMS_COUNT_INIT;
        self.steps_done = 0;
    }

    pub fn zero_ram(&mut self) {
        self.reset(self.life_seed);
    }

    /// `[||M||_F, ||M - M0||_F, ||V||_F, ||S||_2]`
    pub fn norms(&self) -> [f64; 4] {
        let mut m2 = 0.0f64;
        let mut d2 = 0.0f64;
        for k in 0..HA_K {
            for i in 0..(HA_W * HA_W) {
                let a = self.m[k][i] as f64;
                let b = self.m0[k][i] as f64;
                m2 += a * a;
                d2 += (a - b) * (a - b);
            }
        }
        let v2: f64 = self.v.iter().flat_map(|r| r.iter()).map(|&x| (x as f64) * (x as f64)).sum();
        [m2.sqrt(), d2.sqrt(), v2.sqrt(), fro(&self.s)]
    }

    /// Exact off-diagonal participation effective rank `max_k ||M_off||_F^4 / ||M_off^T M_off||_F^2`
    /// (immune to `diag(1_32)` spoofing, 100% $B_{32}$-invariant, bit-exact match with GPU WMMA rank!).
    pub fn offdiag_eff_rank_max(&self) -> f32 {
        self.offdiag_eff_rank_max_masked([true; HA_K])
    }

    pub fn offdiag_eff_rank_max_masked(&self, mask: [bool; HA_K]) -> f32 {
        let mut best = 0.0f64;
        for k in 0..HA_K {
            if !mask[k] {
                continue;
            }
            let mk = &self.m[k];
            let mut moff = [0.0f64; HA_W * HA_W];
            let mut f2 = 0.0f64;
            for r in 0..HA_W {
                for c in 0..HA_W {
                    if r != c {
                        let v = mk[r * HA_W + c] as f64;
                        moff[r * HA_W + c] = v;
                        f2 += v * v;
                    }
                }
            }
            if f2 <= 1e-4 {
                continue;
            }
            let mut g2 = 0.0f64;
            for i in 0..HA_W {
                for j in 0..HA_W {
                    let mut acc = 0.0f64;
                    for r in 0..HA_W {
                        acc += moff[r * HA_W + i] * moff[r * HA_W + j];
                    }
                    g2 += acc * acc;
                }
            }
            if g2 > 1e-30 {
                best = best.max((f2 * f2) / g2);
            }
        }
        best as f32
    }

    /// `[dom_offdiag_rk(M)/32, dom_act_obs_rk(M)/6, n_changed_M/K, max_drift_M]`
    pub fn ranks(&self) -> [f64; 4] {
        let mut dom_k = 0usize;
        let mut max_drift = -1.0f64;
        let mut changed = 0usize;
        for k in 0..HA_K {
            let drift: f64 = self.m[k]
                .iter()
                .zip(self.m0[k].iter())
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            if drift > 1e-2 {
                changed += 1;
            }
            if drift > max_drift {
                max_drift = drift;
                dom_k = k;
            }
        }
        let mk = &self.m[dom_k];
        let mut m_off = [0.0f32; HA_W * HA_W];
        for r in 0..HA_W {
            for c in 0..HA_W {
                if r != c {
                    m_off[r * HA_W + c] = mk[r * HA_W + c];
                }
            }
        }
        let mut act_obs = [0.0f32; HC_ACT_DIM * HC_OBS_DIM];
        for r in 0..HC_ACT_DIM {
            for c in 0..HC_OBS_DIM {
                act_obs[r * HC_OBS_DIM + c] = mk[(17 + r) * HA_W + c];
            }
        }
        let rk_m = participation_rank_rows(&m_off, 0, HA_W, HA_W);
        let act_rk = participation_rank_rows(&act_obs, 0, HC_ACT_DIM, HC_OBS_DIM);
        [rk_m, act_rk, changed as f64, max_drift.max(0.0)]
    }

    #[inline]
    fn read_s(&self, idx: u8, rew_raw: f32, done_p: f32) -> f32 {
        match idx {
            0..=7 => self.s[idx as usize],
            8 => rew_raw,
            9 => done_p,
            10 => 1.0,
            _ => 0.0,
        }
    }

    #[inline]
    fn lin_s(&self, a0: f32, i0: u8, a1: f32, i1: u8, rew_raw: f32, done_p: f32) -> f32 {
        let mut acc = 0.0f32;
        if a0 != 0.0 { acc += a0 * self.read_s(i0, rew_raw, done_p); }
        if a1 != 0.0 { acc += a1 * self.read_s(i1, rew_raw, done_p); }
        acc
    }

    #[inline]
    fn lin_v(&self, a0: f32, i0: u8, a1: f32, i1: u8, i_vec: &[f32; HA_W], z_vec: &[f32; HA_W]) -> [f32; HA_W] {
        let mut out = [0.0f32; HA_W];
        let mut add = |c: f32, idx: u8| {
            if c == 0.0 { return; }
            let src: &[f32; HA_W] = match idx {
                0..=7 => &self.v[idx as usize],
                8 => i_vec,
                9 => z_vec,
                _ => return,
            };
            for j in 0..HA_W {
                out[j] += c * src[j];
            }
        };
        add(a0, i0);
        add(a1, i1);
        out
    }

    #[inline]
    fn lin_u(&self, a0: f32, i0: u8, a1: f32, i1: u8) -> [f32; HA_W] {
        let mut out = [0.0f32; HA_W];
        let mut add = |c: f32, idx: u8| {
            if c == 0.0 { return; }
            if idx < HA_NU as u8 {
                let src = &self.u[idx as usize];
                for j in 0..HA_W { out[j] += c * src[j]; }
            } else if idx == HA_NU as u8 {
                for j in 0..HA_W { out[j] += c; }
            }
        };
        add(a0, i0);
        add(a1, i1);
        out
    }

    /// Parameter-free cumulative Welford observation normalization (ZERO `tau` knob, ZERO arbitrary clip!).
    #[inline]
    pub fn norm_obs_welford(&mut self, raw_obs: &[f32]) -> [f32; HA_W] {
        let n_prev = self.obs_count;
        let n_new = n_prev + 1.0;
        let inv_n = 1.0 / n_new;
        let mut out = [0.0f32; HA_W];
        for j in 0..HC_OBS_DIM {
            let x = raw_obs[j];
            let delta = x - self.obs_mean[j];
            let m_new = self.obs_mean[j] + delta * inv_n;
            let delta2 = x - m_new;
            let v_new = ((self.obs_var[j] * n_prev + delta * delta2) * inv_n).max(0.0);
            self.obs_mean[j] = m_new;
            self.obs_var[j] = v_new;
            out[j] = (x - m_new) / (v_new + HA_RMS_EPS).sqrt();
        }
        self.obs_count = n_new;
        for k in 0..HC_ACT_DIM {
            out[17 + k] = self.prev_act[k];
        }
        out[23] = 1.0;
        out
    }

    fn exec_one_op(
        &mut self,
        ins: &HaInstr,
        orig_pc: usize,
        rep_iter: u32,
        i_vec: &[f32; HA_W],
        z_vec: &[f32; HA_W],
        rew_raw: f32,
        done_p: f32,
        freeze_ram: bool,
    ) {
        let w = q16(ins.w);
        let w1 = if ins.uses_g_scalar() { q16(ins.w1) } else { 0.0 };
        if (w == 0.0 && w1 == 0.0) || ins.op == OP_NOP || ins.op == OP_REPEAT {
            return;
        }
        let a0 = q16(ins.a0);
        let a1 = q16(ins.a1);
        let b0 = q16(ins.b0);
        let b1 = q16(ins.b1);
        let c = q16(ins.c);
        let m = ins.mode & 3;

        match ins.op {
            OP_S_ALG => {
                let d = (ins.dst as usize) % HA_NS;
                let av = self.lin_s(a0, ins.i0, a1, ins.i1, rew_raw, done_p);
                match m {
                    0 => {
                        let bv = self.lin_s(b0, ins.j0, b1, ins.j1, rew_raw, done_p);
                        self.s[d] = sat_f32(self.s[d] + w * sat_f32(av * bv));
                    }
                    1 => {
                        let bv = self.lin_s(b0, ins.j0, b1, ins.j1, rew_raw, done_p);
                        self.s[d] = sat_f32(self.s[d] + w * safe_signed_div(av, bv, c));
                    }
                    2 => {
                        self.s[d] = sat_f32(self.s[d] + w * sat_f32(av).abs());
                    }
                    _ => {
                        self.s[d] *= exp_damp(w * av);
                    }
                }
            }
            OP_V_LIN => {
                let d = (ins.dst as usize) % HA_NV;
                let sc = sat_f32(self.lin_s(w, ins.g_idx, w1, ins.g_idx1, rew_raw, done_p));
                if sc == 0.0 { return; }
                if (m & 1) == 0 {
                    let x = self.lin_v(a0, ins.i0, a1, ins.i1, i_vec, z_vec);
                    for j in 0..HA_W {
                        self.v[d][j] = sat_f32(self.v[d][j] + sc * sat_f32(x[j]));
                    }
                } else {
                    let dg = exp_damp(sc);
                    for j in 0..HA_W {
                        self.v[d][j] *= dg;
                    }
                }
            }
            OP_U_ALG => {
                let d = (ins.dst as usize) % HA_NU;
                match m {
                    0 => {
                        let x = self.lin_v(a0, ins.i0, a1, ins.i1, i_vec, z_vec);
                        let y = self.lin_v(b0, ins.j0, b1, ins.j1, i_vec, z_vec);
                        for j in 0..HA_W {
                            self.u[d][j] = sat_f32(self.u[d][j] + w * sat_f32(x[j] * y[j]));
                        }
                    }
                    1 => {
                        let x = self.lin_v(a0, ins.i0, a1, ins.i1, i_vec, z_vec);
                        for j in 0..HA_W {
                            self.u[d][j] = sat_f32(self.u[d][j] + w * sat_f32(x[j]).abs());
                        }
                    }
                    2 => {
                        let ua = self.lin_u(a0, ins.i0, a1, ins.i1);
                        let ub = self.lin_u(b0, ins.j0, b1, ins.j1);
                        for j in 0..HA_W {
                            self.u[d][j] = sat_f32(self.u[d][j] + w * sat_f32(ua[j] * ub[j]));
                        }
                    }
                    _ => {
                        let sc = sat_f32(self.lin_s(w, ins.g_idx, w1, ins.g_idx1, rew_raw, done_p));
                        if sc != 0.0 {
                            let dg = exp_damp(sc);
                            for j in 0..HA_W {
                                self.u[d][j] *= dg;
                            }
                        }
                    }
                }
            }
            OP_V_MOD => {
                let d = (ins.dst as usize) % HA_NV;
                let mut x = self.lin_v(a0, ins.i0, a1, ins.i1, i_vec, z_vec);
                match m {
                    0 => {
                        let u = self.lin_u(b0, ins.j0, b1, ins.j1);
                        for j in 0..HA_W {
                            self.v[d][j] = sat_f32(self.v[d][j] + w * sat_f32(u[j] * x[j]));
                        }
                    }
                    1 => {
                        let u = self.lin_u(b0, ins.j0, b1, ins.j1);
                        for j in 0..HA_W {
                            self.v[d][j] = sat_f32(self.v[d][j] + w * safe_inv_sqrt(x[j], u[j], c));
                        }
                    }
                    2 => {
                        let u = self.lin_u(b0, ins.j0, b1, ins.j1);
                        for j in 0..HA_W {
                            self.v[d][j] = sat_f32(self.v[d][j] + w * safe_u_div(x[j], u[j], c));
                        }
                    }
                    _ => {
                        let mut mx = 0.0f32;
                        for j in 0..HA_W {
                            x[j] = sat_f32(x[j]);
                            mx = mx.max(x[j].abs());
                        }
                        if mx > 1.0e16 {
                            let mut ss = 0.0f32;
                            for j in 0..HA_W {
                                let s = x[j] * 1.0e-25;
                                ss += s * s;
                            }
                            let cs = c * 1.0e-25;
                            let sc = w / (ss * (1.0 / 32.0) + cs * cs).sqrt();
                            for j in 0..HA_W {
                                self.v[d][j] = sat_f32(self.v[d][j] + sc * (x[j] * 1.0e-25));
                            }
                        } else if mx > 0.0 {
                            let mut ss = 0.0f32;
                            for j in 0..HA_W {
                                ss += x[j] * x[j];
                            }
                            let sc = w / (ss * (1.0 / 32.0) + c * c + HA_ALG_EPS).sqrt();
                            for j in 0..HA_W {
                                self.v[d][j] = sat_f32(self.v[d][j] + sc * x[j]);
                            }
                        }
                    }
                }
            }
            OP_V_DOT => {
                let d = (ins.dst as usize) % HA_NS;
                if (m & 1) == 0 {
                    let x = self.lin_v(a0, ins.i0, a1, ins.i1, i_vec, z_vec);
                    let y = self.lin_v(b0, ins.j0, b1, ins.j1, i_vec, z_vec);
                    let mut acc = 0.0f32;
                    for j in 0..HA_W {
                        acc += x[j] * y[j];
                    }
                    self.s[d] = sat_f32(self.s[d] + w * sat_f32(acc * (1.0 / 32.0)));
                } else {
                    let u = self.lin_u(a0, ins.i0, a1, ins.i1);
                    let mut acc = 0.0f32;
                    for j in 0..HA_W {
                        acc += u[j];
                    }
                    self.s[d] = sat_f32(self.s[d] + w * sat_f32(acc * (1.0 / 32.0)));
                }
            }
            OP_M_READ => {
                let mk_idx = (ins.g_idx as usize) % HA_K;
                let mk = &self.m[mk_idx];
                match m {
                    0 => {
                        let d = (ins.dst as usize) % HA_NV;
                        let x = self.lin_v(a0, ins.i0, a1, ins.i1, i_vec, z_vec);
                        for r in 0..HA_W {
                            let base = r * HA_W;
                            let mut acc = 0.0f32;
                            for col in 0..HA_W {
                                acc += mk[base + col] * x[col];
                            }
                            self.v[d][r] = sat_f32(self.v[d][r] + w * sat_f32(acc));
                        }
                    }
                    1 => {
                        let d = (ins.dst as usize) % HA_NV;
                        let x = self.lin_v(a0, ins.i0, a1, ins.i1, i_vec, z_vec);
                        let mut out = [0.0f32; HA_W];
                        for r in 0..HA_W {
                            let xr = x[r];
                            let base = r * HA_W;
                            for col in 0..HA_W {
                                out[col] += xr * mk[base + col];
                            }
                        }
                        for col in 0..HA_W {
                            self.v[d][col] = sat_f32(self.v[d][col] + w * sat_f32(out[col]));
                        }
                    }
                    2 => {
                        let d = (ins.dst as usize) % HA_NU;
                        for r in 0..HA_W {
                            self.u[d][r] = sat_f32(self.u[d][r] + w * mk[r * HA_W + r]);
                        }
                    }
                    _ => {
                        let d = (ins.dst as usize) % HA_NU;
                        for r in 0..HA_W {
                            let base = r * HA_W;
                            let mut ss = 0.0f32;
                            for col in 0..HA_W {
                                let v = mk[base + col];
                                ss += v * v;
                            }
                            self.u[d][r] = sat_f32(self.u[d][r] + w * sat_f32(ss * (1.0 / 32.0)));
                        }
                    }
                }
            }
            OP_M_WRITE => {
                if freeze_ram { return; }
                let sc = sat_f32(self.lin_s(w, ins.g_idx, w1, ins.g_idx1, rew_raw, done_p));
                if sc == 0.0 { return; }
                let md_idx = (ins.dst as usize) % HA_K;
                let r13 = ha_sr_r13(self.life_seed, self.steps_done, orig_pc as u32, rep_iter);
                match m {
                    0 => {
                        let x = self.lin_v(a0, ins.i0, a1, ins.i1, i_vec, z_vec);
                        let y = self.lin_v(b0, ins.j0, b1, ins.j1, i_vec, z_vec);
                        let md = &mut self.m[md_idx];
                        for r in 0..HA_W {
                            let sr = sat_f32(sc * sat_f32(x[r]));
                            let base = r * HA_W;
                            for col in 0..HA_W {
                                let val = md[base + col] + sr * sat_f32(y[col]);
                                md[base + col] = sr_f32_to_f16(val, r13);
                            }
                        }
                    }
                    1 => {
                        let dg = exp_damp(sc);
                        let md = &mut self.m[md_idx];
                        for cell in md.iter_mut() {
                            *cell = sr_f32_to_f16(dg * (*cell), r13);
                        }
                    }
                    2 => {
                        let ms_idx = (ins.i0 as usize) % HA_K;
                        let src = self.m[ms_idx];
                        let md = &mut self.m[md_idx];
                        if c >= 0.0 {
                            for idx in 0..(HA_W * HA_W) {
                                md[idx] = sr_f32_to_f16(md[idx] + sc * src[idx], r13);
                            }
                        } else {
                            for r in 0..HA_W {
                                for col in 0..HA_W {
                                    let idx = r * HA_W + col;
                                    md[idx] = sr_f32_to_f16(md[idx] + sc * src[col * HA_W + r], r13);
                                }
                            }
                        }
                    }
                    _ => {
                        let u = self.lin_u(a0, ins.i0, a1, ins.i1);
                        let md = &mut self.m[md_idx];
                        if c >= 0.0 {
                            for r in 0..HA_W {
                                let idx = r * HA_W + r;
                                md[idx] = sr_f32_to_f16(md[idx] + sc * sat_f32(u[r]), r13);
                            }
                        } else {
                            for r in 0..HA_W {
                                let dg = exp_damp(sc * sat_f32(u[r]));
                                let base = r * HA_W;
                                for col in 0..HA_W {
                                    md[base + col] = sr_f32_to_f16(dg * md[base + col], r13);
                                }
                            }
                        }
                    }
                }
            }
            OP_M_MUL => {
                if freeze_ram { return; }
                let sc = sat_f32(self.lin_s(w, ins.g_idx, w1, ins.g_idx1, rew_raw, done_p));
                if sc == 0.0 { return; }
                let md_idx = (ins.dst as usize) % HA_K;
                let ma_idx = (ins.i0 as usize) % HA_K;
                let mb_idx = (ins.j0 as usize) % HA_K;
                let ta = (m & 1) != 0;
                let tb = (m & 2) != 0;
                let ma = self.m[ma_idx];
                let mb = self.m[mb_idx];
                let r13 = ha_sr_r13(self.life_seed, self.steps_done, orig_pc as u32, rep_iter);
                let mut prod = [0.0f32; HA_W * HA_W];
                for r in 0..HA_W {
                    for col in 0..HA_W {
                        let mut acc = 0.0f32;
                        for k in 0..HA_W {
                            let av = if ta { ma[k * HA_W + r] } else { ma[r * HA_W + k] };
                            let bv = if tb { mb[col * HA_W + k] } else { mb[k * HA_W + col] };
                            acc += av * bv;
                        }
                        prod[r * HA_W + col] = acc;
                    }
                }
                let md = &mut self.m[md_idx];
                for idx in 0..(HA_W * HA_W) {
                    md[idx] = sr_f32_to_f16(md[idx] + sc * prod[idx], r13);
                }
            }
            _ => {}
        }
    }

    pub fn step_ex(
        &mut self,
        genome: &HaGenome,
        inp_obs: &[f32; HC_OBS_DIM],
        prev_rew: f32,
        done_pulse: f32,
        freeze_ram: bool,
        clear_vs_after_step: bool,
        zero_obs: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        let i_vec = if zero_obs {
            let mut z = [0.0f32; HA_W];
            for k in 0..HC_ACT_DIM {
                z[17 + k] = self.prev_act[k];
            }
            z[23] = 1.0;
            z
        } else {
            self.norm_obs_welford(inp_obs)
        };
        let rew_raw = if self.steps_done > 0 { prev_rew } else { 0.0 };
        let z_vec = det_step_z32(self.life_seed, self.steps_done);
        let out = self.step_raw_normalized(
            genome,
            &i_vec,
            &z_vec,
            rew_raw,
            done_pulse,
            freeze_ram,
            clear_vs_after_step,
        );
        if let Some(act) = out {
            self.prev_act = if clear_vs_after_step { [0.0; HC_ACT_DIM] } else { act };
        }
        self.steps_done += 1;
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_raw_normalized(
        &mut self,
        genome: &HaGenome,
        i_vec: &[f32; HA_W],
        z_vec: &[f32; HA_W],
        rew_raw: f32,
        done_pulse: f32,
        freeze_ram: bool,
        clear_vs_after_step: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        // Autonomous continuous-time register relaxation: x_k *= keep_k
        let kv = genome.keep_v();
        let ks = genome.keep_s();
        let ku = genome.keep_u();
        let km = genome.keep_m();
        for d in 0..HA_NV {
            if kv[d] < 1.0 {
                for j in 0..HA_W { self.v[d][j] *= kv[d]; }
            }
        }
        for d in 0..HA_NS {
            if ks[d] < 1.0 {
                self.s[d] *= ks[d];
            }
        }
        for d in 0..HA_NU {
            if ku[d] < 1.0 {
                for j in 0..HA_W { self.u[d][j] *= ku[d]; }
            }
        }
        if !freeze_ram {
            for k in 0..HA_K {
                if km[k] < 1.0 {
                    let r13 = ha_sr_r13(self.life_seed, self.steps_done, 250 + k as u32, 0);
                    for cell in self.m[k].iter_mut() {
                        *cell = sr_f32_to_f16(km[k] * (*cell), r13);
                    }
                }
            }
        }

        let n_ops = genome.ops.len().min(HA_MAX_OPS);
        let mut pc = 0usize;
        let mut dyn_ops = 0usize;
        let mut dyn_mat = 0usize;
        let mut rep_left = 0usize;
        let mut rep_start = 0usize;
        let mut rep_end = 0usize;
        let mut rep_iter = 0u32;

        while pc < n_ops && dyn_ops < HA_MAX_DYN_OPS {
            let ins = &genome.ops[pc];
            if ins.op == OP_REPEAT {
                if rep_left == 0 && pc + 1 < n_ops {
                    let count = 2 + ((ins.mode % 3) as usize);
                    let span = 1 + ((ins.dst & 7) as usize);
                    rep_start = pc + 1;
                    rep_end = (rep_start + span).min(n_ops);
                    rep_left = count - 1;
                    rep_iter = 0;
                }
                pc += 1;
                continue;
            }
            if ins.is_matrix_op() {
                if dyn_mat >= HA_MAX_DYN_MAT_OPS {
                    pc += 1;
                    if rep_left > 0 && pc >= rep_end {
                        rep_left -= 1;
                        rep_iter += 1;
                        pc = rep_start;
                    }
                    continue;
                }
                dyn_mat += 1;
            }
            self.exec_one_op(ins, pc, rep_iter, i_vec, z_vec, rew_raw, done_pulse, freeze_ram);
            dyn_ops += 1;
            pc += 1;
            if rep_left > 0 && pc >= rep_end {
                rep_left -= 1;
                rep_iter += 1;
                pc = rep_start;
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
        if clear_vs_after_step {
            self.v = [[0.0; HA_W]; HA_NV];
            self.u = [[0.0; HA_W]; HA_NU];
            self.s = [0.0; HA_NS];
        }
        Some(act)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaEvalMode {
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
    static TL_HA_ENV: RefCell<Option<(usize, HcEnv)>> = const { RefCell::new(None) };
}

pub fn eval_ha32_real_mujoco_seeded(
    model: &Arc<HcModel>,
    genome: &HaGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    ep_len: usize,
    mode: HaEvalMode,
) -> (Vec<f64>, [f64; 4], [f64; 4], f32) {
    let model_ptr = Arc::as_ptr(model) as usize;
    TL_HA_ENV.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().map(|(p, _)| *p) != Some(model_ptr) {
            *slot = Some((model_ptr, HcEnv::new(Arc::clone(model))));
        }
        let env = &mut slot.as_mut().unwrap().1;
        let mut st = HaState::new(life_seed);
        if mode == HaEvalMode::ZeroRam {
            st.zero_ram();
        }
        let mut diverged = false;
        let mut ep_returns = Vec::with_capacity(resets.len());
        let mut prev_rew = 0.0f64;
        for (ep, rn) in resets.iter().enumerate() {
            if ep > 0 && mode == HaEvalMode::ResetEachEpisode {
                st.reset(life_seed);
                prev_rew = 0.0;
                diverged = false;
            }
            if diverged {
                ep_returns.push(HA_DIV_PENALTY as f64);
                continue;
            }
            let freeze_ram = matches!(
                mode,
                HaEvalMode::FreezeRam | HaEvalMode::ZeroRam | HaEvalMode::FreezeAllState
            ) || (mode == HaEvalMode::FreezeRamAfterEp1 && ep >= 1);
            let clear_vs = matches!(mode, HaEvalMode::ZeroRam | HaEvalMode::FreezeAllState);
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;
            for _ in 0..ep_len {
                let eff_rew = match mode {
                    HaEvalMode::ZeroReward => 0.0f32,
                    HaEvalMode::NegatedReward => -(prev_rew as f32),
                    _ => prev_rew as f32,
                };
                let mut obs_f = [0.0f32; HC_OBS_DIM];
                if mode != HaEvalMode::ZeroObs {
                    for i in 0..HC_OBS_DIM {
                        obs_f[i] = obs_d[i] as f32;
                    }
                }
                let Some(act_f) = st.step_ex(
                    genome,
                    &obs_f,
                    eff_rew,
                    done_pulse,
                    freeze_ram,
                    clear_vs,
                    mode == HaEvalMode::ZeroObs,
                ) else {
                    diverged = true;
                    ep_ret = HA_DIV_PENALTY as f64;
                    break;
                };
                done_pulse = 0.0;
                let mut act = [0.0f64; HC_ACT_DIM];
                for k in 0..HC_ACT_DIM {
                    act[k] = act_f[k] as f64;
                }
                let (next_obs, rew) = env.step(&act);
                if !rew.is_finite() || next_obs[0].abs() > 50.0 || next_obs[8].abs() > 200.0 {
                    diverged = true;
                    ep_ret = HA_DIV_PENALTY as f64;
                    break;
                }
                obs_d = next_obs;
                prev_rew = rew;
                ep_ret += rew;
            }
            ep_returns.push(ep_ret);
        }
        let eff_rk = st.offdiag_eff_rank_max_masked(compute_live_m(&genome.ops));
        (ep_returns, st.norms(), st.ranks(), eff_rk)
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HaAuditReport {
    pub mean_return: f64,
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
    pub final_norms: [f64; 4],
    pub final_ranks: [f64; 4],
}

pub fn audit_ha32_on_real_mujoco(
    model: &Arc<HcModel>,
    genome: &HaGenome,
    resets_per_life: &[Vec<ResetNoise>],
    life_seeds: &[u64],
    ep_len: usize,
    run_ablations: bool,
) -> HaAuditReport {
    let n_lives = resets_per_life.len().max(1);
    let n_eps = resets_per_life[0].len().max(1);
    let modes: &[HaEvalMode] = if run_ablations {
        &[
            HaEvalMode::Normal,
            HaEvalMode::FreezeAllState,
            HaEvalMode::FreezeRam,
            HaEvalMode::FreezeRamAfterEp1,
            HaEvalMode::ZeroRam,
            HaEvalMode::ZeroReward,
            HaEvalMode::NegatedReward,
            HaEvalMode::ResetEachEpisode,
            HaEvalMode::ZeroObs,
        ]
    } else {
        &[HaEvalMode::Normal]
    };

    let jobs: Vec<(usize, usize)> = (0..modes.len())
        .flat_map(|mi| (0..n_lives).map(move |li| (mi, li)))
        .collect();
    let results: Vec<(usize, usize, Vec<f64>, [f64; 4], [f64; 4])> = jobs
        .into_par_iter()
        .map(|(mi, li)| {
            let (rets, norms, ranks, _) = eval_ha32_real_mujoco_seeded(
                model,
                genome,
                &resets_per_life[li],
                life_seeds[li],
                ep_len,
                modes[mi],
            );
            (mi, li, rets, norms, ranks)
        })
        .collect();

    let mut per_mode: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); n_lives]; modes.len()];
    let mut final_norms = [0.0f64; 4];
    let mut final_ranks = [0.0f64; 4];
    for (mi, li, rets, norms, ranks) in results {
        per_mode[mi][li] = rets;
        if mi == 0 {
            for k in 0..4 {
                final_norms[k] += norms[k] / (n_lives as f64);
                final_ranks[k] += ranks[k] / (n_lives as f64);
            }
        }
    }

    let mean_all = |rs: &[Vec<f64>]| -> f64 {
        rs.iter().flat_map(|v| v.iter()).sum::<f64>() / ((n_lives * n_eps) as f64)
    };
    let mean_ep = |rs: &[Vec<f64>], ep: usize| -> f64 {
        rs.iter().map(|v| v[ep.min(v.len() - 1)]).sum::<f64>() / (n_lives as f64)
    };
    let mean_late = |rs: &[Vec<f64>]| -> f64 {
        let s = n_eps.saturating_sub(3);
        let cnt = (n_eps - s).max(1);
        rs.iter()
            .map(|v| v[s..n_eps].iter().sum::<f64>() / (cnt as f64))
            .sum::<f64>()
            / (n_lives as f64)
    };

    let norm = &per_mode[0];
    let mean_return = mean_all(norm);
    let late_return = mean_late(norm);
    let ep1 = mean_ep(norm, 0);
    let ep5 = mean_ep(norm, 4.min(n_eps - 1));
    let ep_last = mean_ep(norm, n_eps - 1);

    let (fa, fr, fe1, zr, tg, ra, or, ma, og) = if run_ablations {
        let fa_v = mean_late(&per_mode[1]);
        let fr_v = mean_late(&per_mode[2]);
        let fe1_v = mean_ep(&per_mode[3], n_eps - 1);
        let zr_v = mean_ep(&per_mode[4], n_eps - 1);
        (
            fa_v,
            fr_v,
            fe1_v,
            zr_v,
            fe1_v - zr_v,
            ep_last - mean_ep(&per_mode[5], n_eps - 1),
            ep_last - mean_ep(&per_mode[6], n_eps - 1),
            ep_last - mean_ep(&per_mode[7], n_eps - 1),
            ep_last - mean_ep(&per_mode[8], n_eps - 1),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    HaAuditReport {
        mean_return,
        late_return,
        ep1_return: ep1,
        ep5_return: ep5,
        ep_last_return: ep_last,
        within_life_gain: ep_last - ep1,
        freeze_all_return: fa,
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
// Bare-Metal RDNA 4 (`gfx1201`) Native-WMMA L3-Resident Evaluator (`HyperAlgebra-32`)
// ============================================================================

const HC_HA32_HIP_SRC: &str = include_str!("../kernels/hc_ha32.hip");

pub struct HipHa32Evaluator {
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
}

impl HipHa32Evaluator {
    pub fn new(
        max_orgs: usize,
        max_lives: usize,
        max_eps: usize,
        max_reset_slots: usize,
        arch: &str,
    ) -> Result<Self, String> {
        hip_init_device(0)?;
        let module = HipModule::compile_and_load(HC_HA32_HIP_SRC, "hc_ha32.hip", arch)?;
        let k_evolve = module.get_function("hc_ha32_evolve_kernel")?;
        let k_ablation = module.get_function("hc_ha32_ablation_kernel")?;
        let stream = HipStream::new()?;

        let max_waves = max_lives.div_ceil(32).max(1);
        let l3_waves = max_waves.min(HA_L3_CHUNK_WAVES);
        let nonmat_u32s = l3_waves * HA_NONMAT_U4_PER_LIFE * 32 * 4;
        let mat_u32s = l3_waves * HA_K * 32 * HA_MU4 * 4;
        let reset_cap = max_reset_slots.max(1) * max_eps.max(1) * 9;
        let prog_u32s = max_orgs * HA_PROG_U32;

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
        })
    }

    pub fn eval_population_wave_flat(
        &mut self,
        pop: &[HaGenome],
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

        let stride_u32 = HA_PROG_U32;
        let waves_per_org = lives_per_org / 32;
        let total_waves = b_lives / 32;
        let pack_stats: Vec<(i32, usize, usize)> = self.h_prog[..n_orgs * stride_u32]
            .par_chunks_mut(stride_u32)
            .zip(pop.par_iter())
            .map(|(dst, g)| g.pack_into_ex(dst, true))
            .collect();
        let mut wave_costs: Vec<(usize, i32)> = Vec::with_capacity(total_waves);
        let mut sum_k_live = 0usize;
        for (i, &(n, k_live, live_mat_ops)) in pack_stats.iter().enumerate() {
            self.h_nops[i] = n;
            sum_k_live += k_live * waves_per_org;
            let cost = live_mat_ops * 16 + (n as usize);
            for w in 0..waves_per_org {
                wave_costs.push((cost, (i * waves_per_org + w) as i32));
            }
        }
        wave_costs.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (qi, &(_, wid)) in wave_costs.iter().enumerate() {
            self.h_wave_order[qi] = wid;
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

        let zero_idx = [0i32];
        self.d_prog.copy_prefix_from_slice(&self.h_prog[..n_orgs * stride_u32])?;
        self.d_nops.copy_prefix_from_slice(&self.h_nops[..n_orgs])?;
        self.d_life_seeds.copy_prefix_from_slice(&self.h_life_seeds[..b_lives])?;
        self.d_reset_stride.copy_prefix_from_slice(&self.h_reset_stride[..b_lives])?;
        self.d_reset_qpos.copy_prefix_from_slice(&self.h_rqpos[..r_idx])?;
        self.d_reset_qvel.copy_prefix_from_slice(&self.h_rqvel[..r_idx])?;
        self.d_wave_order.copy_prefix_from_slice(&self.h_wave_order[..total_waves])?;
        self.d_work_idx.copy_prefix_from_slice(&zero_idx)?;

        // Dynamic L3 slot sizing on RX 9070 XT (64 MiB Infinity Cache)
        let avg_k = sum_k_live as f64 / total_waves.max(1) as f64;
        let bytes_per_wave = (HA_NONMAT_U4_PER_LIFE as f64) * 512.0 + avg_k * 65536.0;
        let l3_budget = 58.0 * 1024.0 * 1024.0;
        let max_l3_slots = ((l3_budget / bytes_per_wave).floor() as usize).clamp(256, HA_L3_CHUNK_WAVES);
        let n_slots = total_waves.min(((max_l3_slots / 64).max(4) * 64).min(HA_L3_CHUNK_WAVES));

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
        let mut c_tw = total_waves as i32;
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

        let out_n = b_lives * eps;
        let raw_rets = self.d_out_rets.copy_to_vec()?;
        let raw_rks = self.d_out_ranks.copy_to_vec()?;
        self.h_out_rets[..out_n].copy_from_slice(&raw_rets[..out_n]);
        self.h_out_ranks[..b_lives].copy_from_slice(&raw_rks[..b_lives]);
        Ok((&self.h_out_rets[..out_n], &self.h_out_ranks[..b_lives]))
    }

    pub fn eval_population_mode(
        &mut self,
        pop: &[HaGenome],
        resets: &[ResetNoise],
        life_seed: u64,
        ep_len: usize,
        pgs_iters: usize,
        mode: HaEvalMode,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>), String> {
        let n_orgs = pop.len();
        let eps = resets.len();
        assert!(n_orgs <= self.max_orgs && n_orgs <= self.max_lives && eps <= self.max_eps);
        let total_waves = n_orgs.div_ceil(32);

        let stride_u32 = HA_PROG_U32;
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
        let mut p_nm = self.d_mem_nonmat.as_raw();
        let mut p_mt = self.d_mem_mat.as_raw();
        let mut p_out = self.d_out_rets.as_raw();
        let mut p_rk = self.d_out_ranks.as_raw();
        let mut c_b = n_orgs as i32;
        let mut c_l = 1i32;
        let mut c_e = eps as i32;
        let mut c_t = ep_len as i32;
        let mut c_p = pgs_iters as i32;
        let mut c_mode = mode as i32;

        let mut w_off = 0usize;
        while w_off < total_waves {
            let cw = (total_waves - w_off).min(HA_L3_CHUNK_WAVES);
            let mut c_woff = w_off as i32;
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

        let raw_rets = self.d_out_rets.copy_to_vec()?;
        let raw_rks = self.d_out_ranks.copy_to_vec()?;
        let mut out = Vec::with_capacity(n_orgs);
        for i in 0..n_orgs {
            out.push(raw_rets[i * eps..(i + 1) * eps].to_vec());
        }
        Ok((out, raw_rks[..n_orgs].to_vec()))
    }
}

// ============================================================================
// Pure Linear-Algebra 4×4 VM-Intrinsic Archive Evolution (`offdiag r_eff(M) × parsimony`)
//   Row 0: r_eff < 0.5   (V-bandit quarantine!)
//   Row 1: 0.5 <= r_eff < 2.5
//   Row 2: 2.5 <= r_eff < 5.5
//   Row 3: r_eff >= 5.5
//   Col 0..3: len <= 12 | 13..24 | 25..40 | 41..64
//   Fitness: LateEp = mean(ep6, ep7, ep8) (zero ep1 reflex bias, 3-ep variance reduction)
//   Selection: 85% within-niche exponential rank (--elite 0) + 15% adjacent-niche + 8% attenuated HGT!
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct HaArchiveConfig {
    pub cells_per_niche: usize, // e.g. 32 => 16*32 = 512 orgs; 64 => 16*64 = 1,024 orgs
    pub rank_temp: f64,         // exponential rank temperature inside niche (e.g. 2.5)
    pub cross_niche_p: f64,     // fraction of births drawn from adjacent niches (e.g. 0.15)
    pub hgt_p: f64,             // register-remapped attenuated HGT probability (e.g. 0.08)
}

impl Default for HaArchiveConfig {
    fn default() -> Self {
        Self {
            cells_per_niche: 32,
            rank_temp: 2.5,
            cross_niche_p: 0.15,
            hgt_p: 0.08,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HaArchiveGenStats {
    pub best_idx: usize,
    pub best_late: f64,
    pub best_ep1: f64,
    pub best_ep_last: f64,
    pub top10_late: f64,
    pub median_late: f64,
    pub div_frac: f64,
    pub row_counts: [usize; 4],
    pub row_best_late: [f64; 4],
    pub row_best_idx: [Option<usize>; 4],
    pub occupied_niches: usize,
    pub mean_eff_rank: f64,
    pub max_eff_rank: f64,
}

#[inline]
pub fn ha_rank_row(eff_rk: f64) -> usize {
    if eff_rk < 0.5 {
        0
    } else if eff_rk < 2.5 {
        1
    } else if eff_rk < 5.5 {
        2
    } else {
        3
    }
}

#[inline]
pub fn ha_len_col(len: usize) -> usize {
    if len <= 12 {
        0
    } else if len <= 24 {
        1
    } else if len <= 40 {
        2
    } else {
        3
    }
}

pub fn evolve_ha32_archive_gen(
    pop: &[HaGenome],
    raw_ep_returns: &[f32],
    raw_life_ranks: &[f32],
    lives_per_org: usize,
    episodes: usize,
    cfg: &HaArchiveConfig,
    seed: u64,
    gen: usize,
) -> (Vec<HaGenome>, HaArchiveGenStats) {
    let n = pop.len();
    assert_eq!(n, 16 * cfg.cells_per_niche);
    let stride = lives_per_org * episodes;
    assert_eq!(raw_ep_returns.len(), n * stride);
    assert_eq!(raw_life_ranks.len(), n * lives_per_org);

    let late_start = episodes.saturating_sub(3);
    let late_cnt = (episodes - late_start).max(1) as f64;

    let mut scores = vec![-1.0e9f64; n];
    let mut ep1s = vec![-1.0e9f64; n];
    let mut epls = vec![-1.0e9f64; n];
    let mut org_rks = vec![0.0f64; n];
    let mut n_div = 0usize;

    for i in 0..n {
        let sl = &raw_ep_returns[i * stride..(i + 1) * stride];
        let rsl = &raw_life_ranks[i * lives_per_org..(i + 1) * lives_per_org];
        let mut any_div = false;
        let mut sum_late = 0.0f64;
        let mut sum_e1 = 0.0f64;
        let mut sum_el = 0.0f64;
        let mut sum_rk = 0.0f64;
        for l in 0..lives_per_org {
            let off = l * episodes;
            let e1 = sl[off];
            let el = sl[off + episodes - 1];
            sum_e1 += if e1.is_finite() && e1 > HA_DIV_THRESHOLD { e1 as f64 } else { any_div = true; HA_DIV_PENALTY as f64 };
            sum_el += if el.is_finite() && el > HA_DIV_THRESHOLD { el as f64 } else { any_div = true; HA_DIV_PENALTY as f64 };
            let mut l_late = 0.0f64;
            for e in late_start..episodes {
                let v = sl[off + e];
                l_late += if v.is_finite() && v > HA_DIV_THRESHOLD { v as f64 } else { any_div = true; HA_DIV_PENALTY as f64 };
            }
            sum_late += l_late / late_cnt;
            let rk = rsl[l];
            if rk.is_finite() && rk >= 0.0 {
                sum_rk += rk as f64;
            }
        }
        if any_div {
            n_div += 1;
        }
        scores[i] = sum_late / (lives_per_org as f64);
        ep1s[i] = sum_e1 / (lives_per_org as f64);
        epls[i] = sum_el / (lives_per_org as f64);
        org_rks[i] = sum_rk / (lives_per_org as f64);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let best_idx = order[0];
    let top10_n = (n / 10).max(1);
    let top10_late = order[..top10_n].iter().map(|&i| scores[i]).sum::<f64>() / (top10_n as f64);
    let median_late = scores[order[n / 2]];

    // Bucket organisms into the 4×4 (rank_row × parsimony_col) archive
    let mut buckets: [Vec<usize>; 16] = Default::default();
    let mut row_counts = [0usize; 4];
    let mut row_best_late = [f64::NEG_INFINITY; 4];
    let mut row_best_idx: [Option<usize>; 4] = [None; 4];
    let mut sum_rk_all = 0.0f64;
    let mut max_rk_all = 0.0f64;

    for i in 0..n {
        let rr = ha_rank_row(org_rks[i]);
        let cc = ha_len_col(pop[i].ops.len());
        buckets[rr * 4 + cc].push(i);
        row_counts[rr] += 1;
        if scores[i] > row_best_late[rr] {
            row_best_late[rr] = scores[i];
            row_best_idx[rr] = Some(i);
        }
        sum_rk_all += org_rks[i];
        max_rk_all = max_rk_all.max(org_rks[i]);
    }
    let mut occupied_niches = 0usize;
    let tie_hash = |idx: usize| -> u64 {
        splitmix64((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((gen as u64) << 17) ^ seed)
    };
    for b in &mut buckets {
        if !b.is_empty() {
            occupied_niches += 1;
            // Strict total order: LateEp DESC, with exact random tie-breaking (parsimony is handled by the 4 archive columns).
            b.sort_by(|&a, &b_idx| {
                scores[b_idx]
                    .total_cmp(&scores[a])
                    .then_with(|| tie_hash(a).cmp(&tie_hash(b_idx)))
            });
        }
    }

    let inv_t = 1.0 / cfg.rank_temp.max(1e-6);
    let sample_from_bucket = |b: &[usize], u: f64| -> usize {
        if b.len() == 1 {
            return b[0];
        }
        let mut wsum = 0.0f64;
        for rk in 0..b.len() {
            wsum += (-(rk as f64) * inv_t).exp();
        }
        let target = u * wsum;
        let mut acc = 0.0f64;
        for rk in 0..b.len() {
            acc += (-(rk as f64) * inv_t).exp();
            if acc >= target {
                return b[rk];
            }
        }
        b[0]
    };

    // For each target niche (r, c), produce `cfg.cells_per_niche` children (ZERO elites, strict rank quarantine!)
    let next_pop: Vec<HaGenome> = (0..n)
        .into_par_iter()
        .map(|slot| {
            let niche = slot / cfg.cells_per_niche;
            let tr = niche / 4;
            let tc = niche % 4;
            let bseed = (1u64 << 63)
                ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((gen as u64) << 24)
                ^ (slot as u64);
            let mut rng = stream_rng(bseed, 0);

            // Adjacent niches (same rank row or +/-1 rank row, +/-1 col)
            let mut adj: Vec<usize> = Vec::with_capacity(8);
            for dr in -1isize..=1 {
                for dc in -1isize..=1 {
                    if dr == 0 && dc == 0 { continue; }
                    let nr = tr as isize + dr;
                    let nc = tc as isize + dc;
                    if (0..4).contains(&nr) && (0..4).contains(&nc) {
                        let nb = (nr as usize) * 4 + (nc as usize);
                        if !buckets[nb].is_empty() {
                            adj.push(nb);
                        }
                    }
                }
            }

            // Pick parent bucket: own niche (85%) if populated, else nearest populated niche!
            let own = &buckets[niche];
            let p_bucket_idx = if !own.is_empty() && (adj.is_empty() || rng.gen::<f64>() >= cfg.cross_niche_p) {
                niche
            } else if !adj.is_empty() {
                adj[rng.gen_range(0..adj.len())]
            } else {
                // Fallback: nearest populated niche by Manhattan distance in (r, c)
                let mut best_b = 0usize;
                let mut best_dist = usize::MAX;
                for nb in 0..16 {
                    if buckets[nb].is_empty() { continue; }
                    let nr = nb / 4;
                    let nc = nb % 4;
                    let dist = tr.abs_diff(nr) + tc.abs_diff(nc);
                    if dist < best_dist {
                        best_dist = dist;
                        best_b = nb;
                    }
                }
                best_b
            };

            let p1 = sample_from_bucket(&buckets[p_bucket_idx], rng.gen::<f64>());
            if rng.gen::<f64>() < cfg.hgt_p && !adj.is_empty() {
                let donor_b = adj[rng.gen_range(0..adj.len())];
                let p2 = sample_from_bucket(&buckets[donor_b], rng.gen::<f64>());
                if scores[p2] > -0.15 {
                    pop[p1].graft_from(&pop[p2], &mut rng)
                } else {
                    pop[p1].mutate_birth(&mut rng)
                }
            } else {
                pop[p1].mutate_birth(&mut rng)
            }
        })
        .collect();

    let stats = HaArchiveGenStats {
        best_idx,
        best_late: scores[best_idx],
        best_ep1: ep1s[best_idx],
        best_ep_last: epls[best_idx],
        top10_late,
        median_late,
        div_frac: (n_div as f64) / (n as f64),
        row_counts,
        row_best_late,
        row_best_idx,
        occupied_niches,
        mean_eff_rank: sum_rk_all / (n as f64),
        max_eff_rank: max_rk_all,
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

    fn all_ops_program() -> HaGenome {
        // Exercises ALL 9 opcodes + all modes + 2-term scalar gates + per-register relaxation rates!
        let mut ops = vec![
            // Seed V1 from I, V2 from Z (with 2-term scalar gates!)
            HaInstr { op: OP_V_LIN, mode: 0, dst: 1, g_idx: 10, g_idx1: 8, i0: 8, i1: 9, j0: 0, j1: 0, a0: 0.7, a1: 0.3, b0: 0.0, b1: 0.0, w: 0.8, w1: 0.15, c: 0.0 },
            HaInstr { op: OP_V_LIN, mode: 0, dst: 2, g_idx: 10, g_idx1: 0, i0: 9, i1: 1, j0: 0, j1: 0, a0: 0.6, a1: -0.2, b0: 0.0, b1: 0.0, w: 0.7, w1: -0.10, c: 0.0 },
            // U_ALG: Hadamard, Abs, Even Mul, Damp
            HaInstr { op: OP_U_ALG, mode: 0, dst: 0, g_idx: 10, g_idx1: 10, i0: 1, i1: 8, j0: 2, j1: 9, a0: 0.5, a1: 0.4, b0: 0.6, b1: -0.3, w: 0.5, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_U_ALG, mode: 1, dst: 1, g_idx: 10, g_idx1: 10, i0: 1, i1: 2, j0: 0, j1: 0, a0: 0.8, a1: -0.4, b0: 0.0, b1: 0.0, w: 0.6, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_U_ALG, mode: 2, dst: 2, g_idx: 10, g_idx1: 10, i0: 0, i1: 4, j0: 1, j1: 4, a0: 0.5, a1: 0.2, b0: 0.4, b1: 0.3, w: 0.5, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_U_ALG, mode: 3, dst: 2, g_idx: 10, g_idx1: 8, i0: 0, i1: 0, j0: 0, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: 0.3, w1: 0.05, c: 0.0 },
            // V_DOT: odd dot + even mean
            HaInstr { op: OP_V_DOT, mode: 0, dst: 0, g_idx: 10, g_idx1: 10, i0: 1, i1: 8, j0: 2, j1: 9, a0: 0.7, a1: -0.3, b0: 0.5, b1: 0.4, w: 0.6, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_V_DOT, mode: 1, dst: 1, g_idx: 10, g_idx1: 10, i0: 0, i1: 1, j0: 0, j1: 0, a0: 0.6, a1: 0.4, b0: 0.0, b1: 0.0, w: 0.5, w1: 0.0, c: 0.0 },
            // S_ALG: mul, safe div, abs, exp damp
            HaInstr { op: OP_S_ALG, mode: 0, dst: 2, g_idx: 10, g_idx1: 10, i0: 0, i1: 8, j0: 1, j1: 10, a0: 0.5, a1: 0.4, b0: 0.6, b1: 0.3, w: 0.7, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_S_ALG, mode: 1, dst: 3, g_idx: 10, g_idx1: 10, i0: 2, i1: 8, j0: 1, j1: 10, a0: 0.8, a1: -0.2, b0: 0.7, b1: 0.5, w: 0.5, w1: 0.0, c: 0.4 },
            HaInstr { op: OP_S_ALG, mode: 2, dst: 4, g_idx: 10, g_idx1: 10, i0: 3, i1: 8, j0: 0, j1: 0, a0: 0.9, a1: 0.2, b0: 0.0, b1: 0.0, w: 0.4, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_S_ALG, mode: 3, dst: 2, g_idx: 10, g_idx1: 10, i0: 4, i1: 10, j0: 0, j1: 0, a0: 0.5, a1: 0.2, b0: 0.0, b1: 0.0, w: 0.4, w1: 0.0, c: 0.0 },
            // M_WRITE: outer (M0, M1) with 2-term gates, diag add (M0), row damp (M0), exp damp (M1), add/trans (M2)
            HaInstr { op: OP_M_WRITE, mode: 0, dst: 0, g_idx: 10, g_idx1: 8, i0: 1, i1: 9, j0: 2, j1: 8, a0: 0.6, a1: 0.3, b0: 0.5, b1: -0.4, w: 0.35, w1: -0.05, c: 0.0 },
            HaInstr { op: OP_M_WRITE, mode: 0, dst: 1, g_idx: 10, g_idx1: 2, i0: 2, i1: 8, j0: 1, j1: 9, a0: 0.5, a1: -0.3, b0: 0.6, b1: 0.2, w: 0.30, w1: 0.04, c: 0.0 },
            HaInstr { op: OP_M_WRITE, mode: 3, dst: 0, g_idx: 10, g_idx1: 10, i0: 1, i1: 4, j0: 0, j1: 0, a0: 0.3, a1: 0.2, b0: 0.0, b1: 0.0, w: 0.25, w1: 0.0, c: 1.0 },
            HaInstr { op: OP_M_WRITE, mode: 3, dst: 0, g_idx: 10, g_idx1: 10, i0: 0, i1: 4, j0: 0, j1: 0, a0: 0.2, a1: 0.1, b0: 0.0, b1: 0.0, w: 0.20, w1: 0.0, c: -1.0 },
            HaInstr { op: OP_M_WRITE, mode: 1, dst: 1, g_idx: 10, g_idx1: 10, i0: 0, i1: 0, j0: 0, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: 0.20, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_M_WRITE, mode: 2, dst: 2, g_idx: 10, g_idx1: 8, i0: 0, i1: 0, j0: 0, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: 0.40, w1: 0.05, c: -1.0 },
            // M_MUL: all 4 transpose combinations (WMMA on GPU!)
            HaInstr { op: OP_M_MUL, mode: 0, dst: 2, g_idx: 10, g_idx1: 8, i0: 0, i1: 0, j0: 1, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: 0.15, w1: 0.02, c: 0.0 },
            HaInstr { op: OP_M_MUL, mode: 1, dst: 2, g_idx: 10, g_idx1: 10, i0: 0, i1: 0, j0: 1, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: -0.10, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_M_MUL, mode: 2, dst: 2, g_idx: 10, g_idx1: 10, i0: 0, i1: 0, j0: 1, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: 0.12, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_M_MUL, mode: 3, dst: 2, g_idx: 10, g_idx1: 10, i0: 0, i1: 0, j0: 1, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: -0.08, w1: 0.0, c: 0.0 },
            // REPEAT x2 over 2 ops: M_READ fwd + M_READ trans
            HaInstr { op: OP_REPEAT, mode: 0, dst: 1, g_idx: 0, g_idx1: 10, i0: 0, i1: 0, j0: 0, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: 1.0, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_M_READ, mode: 0, dst: 3, g_idx: 2, g_idx1: 10, i0: 1, i1: 8, j0: 0, j1: 0, a0: 0.5, a1: 0.3, b0: 0.0, b1: 0.0, w: 0.35, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_M_READ, mode: 1, dst: 4, g_idx: 0, g_idx1: 10, i0: 3, i1: 2, j0: 0, j1: 0, a0: 0.4, a1: 0.2, b0: 0.0, b1: 0.0, w: 0.30, w1: 0.0, c: 0.0 },
            // M_READ diag & row_msq -> U
            HaInstr { op: OP_M_READ, mode: 2, dst: 3, g_idx: 2, g_idx1: 10, i0: 0, i1: 0, j0: 0, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: 0.4, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_M_READ, mode: 3, dst: 3, g_idx: 2, g_idx1: 10, i0: 0, i1: 0, j0: 0, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: 0.3, w1: 0.0, c: 0.0 },
            // V_MOD: all 4 modes -> V0
            HaInstr { op: OP_V_MOD, mode: 0, dst: 0, g_idx: 10, g_idx1: 10, i0: 3, i1: 4, j0: 0, j1: 3, a0: 0.4, a1: 0.3, b0: 0.5, b1: 0.2, w: 0.25, w1: 0.0, c: 0.0 },
            HaInstr { op: OP_V_MOD, mode: 1, dst: 0, g_idx: 10, g_idx1: 10, i0: 4, i1: 1, j0: 1, j1: 4, a0: 0.5, a1: -0.2, b0: 0.6, b1: 0.2, w: 0.25, w1: 0.0, c: 0.5 },
            HaInstr { op: OP_V_MOD, mode: 2, dst: 0, g_idx: 10, g_idx1: 10, i0: 1, i1: 2, j0: 2, j1: 4, a0: 0.4, a1: 0.3, b0: 0.5, b1: 0.4, w: 0.20, w1: 0.0, c: 0.5 },
            HaInstr { op: OP_V_MOD, mode: 3, dst: 0, g_idx: 10, g_idx1: 10, i0: 0, i1: 3, j0: 0, j1: 0, a0: 0.6, a1: 0.4, b0: 0.0, b1: 0.0, w: 0.30, w1: 0.0, c: 0.2 },
            HaInstr { op: OP_V_LIN, mode: 1, dst: 0, g_idx: 10, g_idx1: 0, i0: 0, i1: 0, j0: 0, j1: 0, a0: 0.0, a1: 0.0, b0: 0.0, b1: 0.0, w: 0.25, w1: 0.05, c: 0.0 },
        ];
        for ins in &mut ops {
            ins.sanitize();
        }
        HaGenome {
            ops,
            r_v: [0.4, 0.2, 0.5, 0.0, 0.3, 0.0, 0.0, 0.0],
            r_s: [0.3, 0.15, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0],
            r_u: [0.2, 0.0, 0.35, 0.1],
            r_m: [0.05, 0.0, 0.08],
        }
    }

    #[test]
    fn test_ha32_b32_equivariance_and_zero_ram() {
        let g = all_ops_program();
        let mut rng = stream_rng(123, 0);

        // 1) FreezeAllState + zero Z emits exact 0.000000 actions across arbitrary obs/rew/done
        let mut zst = HaState::new(111);
        let z_zero = [0.0f32; HA_W];
        for step in 0..20 {
            let mut raw = [0.0f32; HC_OBS_DIM];
            for i in 0..HC_OBS_DIM {
                raw[i] = rng.gen_range(-15.0..15.0);
            }
            let i_vec = zst.norm_obs_welford(&raw);
            let r_raw = if step > 0 { rng.gen_range(-5.0..5.0) } else { 0.0 };
            let act = zst
                .step_raw_normalized(&g, &i_vec, &z_zero, r_raw, if step == 7 { 1.0 } else { 0.0 }, true, true)
                .expect("finite");
            for (k, &a) in act.iter().enumerate() {
                assert_eq!(a, 0.0, "FreezeAllState+ZeroZ leaked on act[{k}] step {step}: {a}");
            }
        }

        // 2) Exact B_32 signed-permutation equivariance across ALL 9 opcodes & all 4 tensor types (S, odd V, even U, M)!
        let mut perm: Vec<usize> = (0..HA_W).collect();
        for i in (1..HA_W).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let mut signs = [1.0f32; HA_W];
        for s in &mut signs {
            if rng.gen::<bool>() { *s = -1.0; }
        }
        let pi_odd = |src: &[f32; HA_W]| -> [f32; HA_W] {
            let mut dst = [0.0f32; HA_W];
            for j in 0..HA_W { dst[perm[j]] = signs[j] * src[j]; }
            dst
        };
        let pi_even = |src: &[f32; HA_W]| -> [f32; HA_W] {
            let mut dst = [0.0f32; HA_W];
            for j in 0..HA_W { dst[perm[j]] = src[j]; } // sign-flip INVARIANT!
            dst
        };
        let pi_mat = |src: &[f32; HA_W * HA_W]| -> [f32; HA_W * HA_W] {
            let mut dst = [0.0f32; HA_W * HA_W];
            for r in 0..HA_W {
                for c in 0..HA_W {
                    dst[perm[r] * HA_W + perm[c]] = signs[r] * signs[c] * src[r * HA_W + c];
                }
            }
            dst
        };

        let mut st_a = HaState::new(999);
        for k in 0..HA_K {
            for idx in 0..(HA_W * HA_W) {
                st_a.m[k][idx] = q16(det_gauss_weight(999, k as u32, idx as u32, 0.15));
            }
        }
        let mut st_b = st_a.clone();
        for k in 0..HA_K {
            st_b.m[k] = pi_mat(&st_a.m[k]);
        }
        for step in 0..5 {
            let mut inp_a = [0.0f32; HA_W];
            let mut z_a = [0.0f32; HA_W];
            for j in 0..HA_W {
                inp_a[j] = rng.gen_range(-1.5..1.5);
                z_a[j] = rng.gen_range(-1.5..1.5);
            }
            let inp_b = pi_odd(&inp_a);
            let z_b = pi_odd(&z_a);
            let rew = rng.gen_range(-3.0..3.0);
            let done = if step == 2 { 1.0 } else { 0.0 };
            st_a.step_raw_normalized(&g, &inp_a, &z_a, rew, done, false, false).unwrap();
            st_b.step_raw_normalized(&g, &inp_b, &z_b, rew, done, false, false).unwrap();
            st_a.steps_done += 1;
            st_b.steps_done += 1;
            let dv = pi_odd(&st_a.v[0]).iter().zip(st_b.v[0].iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            let du = pi_even(&st_a.u[0]).iter().zip(st_b.u[0].iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            let ds = st_a.s.iter().zip(st_b.s.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            let drk = (st_a.offdiag_eff_rank_max() - st_b.offdiag_eff_rank_max()).abs();
            println!("HyperAlgebra-32 B_32 step {step}: dV={dv:.2e} dU={du:.2e} dS={ds:.2e} dRk={drk:.2e}");
            assert!(dv < 2e-4 && du < 2e-4 && ds < 2e-4 && drk < 1e-3, "B_32 equivariance violated");
        }

        // 3) Verify diagonal-only matrix has EXACT 0.0 offdiag_eff_rank_max (anti-spoofing!)
        let mut diag_st = HaState::new(7);
        for r in 0..HA_W {
            diag_st.m[0][r * HA_W + r] = 5.0;
        }
        assert_eq!(diag_st.offdiag_eff_rank_max(), 0.0, "diag(5*I) must have 0 offdiag rank");

        // 4) Verify anti-spoofing:
        //    (a) unread dead-write `M0 += Z (x) Z` -> k_live=0
        //    (b) zero-read `M_READ V0 += -0.1 * M0 * V0` (when V0==0) -> k_live=0
        //    (c) FP16 subnormal dust ||M_offdiag||_F = 1e-3 -> exact 0.0 rank
        let dead_g = HaGenome {
            ops: vec![
                HaInstr {
                    op: OP_M_WRITE, mode: 0, dst: 0, g_idx: 10, g_idx1: 10, i0: 9, i1: 9, j0: 9, j1: 9,
                    a0: 1.0, a1: 0.0, b0: 1.0, b1: 0.0, w: 0.5, w1: 0.0, c: 0.0,
                },
                HaInstr {
                    op: OP_M_READ, mode: 0, dst: 0, g_idx: 0, g_idx1: 10, i0: 0, i1: 0, j0: 0, j1: 0,
                    a0: 0.5, a1: 0.0, b0: 0.0, b1: 0.0, w: -0.1, w1: 0.0, c: 0.0,
                },
            ],
            r_v: [0.0; HA_NV],
            r_s: [0.0; HA_NS],
            r_u: [0.0; HA_NU],
            r_m: [0.0; HA_K],
        };
        assert_eq!(compute_live_m(&dead_g.ops), [false; HA_K], "zero-input M_READ must not make M live");
        let mut buf = vec![0u32; HA_PROG_U32];
        let (_, k_live, _) = dead_g.pack_into_ex(&mut buf, true);
        assert_eq!(k_live, 0, "dead M_WRITE + zero-read M_READ must compile to k_live=0");
        let mut dust_st = HaState::new(9);
        for idx in 0..(HA_W * HA_W) {
            dust_st.m[0][idx] = 1.0e-4; // ||M||_F ~ 3.2e-3 < 0.01
        }
        assert_eq!(dust_st.offdiag_eff_rank_max(), 0.0, "FP16 dust must have 0.0 offdiag rank");
    }

    #[test]
    fn test_ha32_ohno_dup_merge_and_continuity() {
        let base = all_ops_program();
        for idx in 0..base.ops.len() {
            if base.ops[idx].op == OP_REPEAT { continue; }
            let mut g = base.clone();
            assert!(g.ohno_dup_at(idx));
            assert_eq!(g.ops.len(), base.ops.len() + 1);
            assert!(g.try_ohno_merge());
            assert_eq!(g.ops.len(), base.ops.len());
            assert!((g.ops[idx].w - base.ops[idx].w).abs() < 1e-4);
        }
        // Verify exact identity at w == 0 for every opcode 1..=8
        let mut rng = stream_rng(42, 0);
        let obs = [0.3f32; HC_OBS_DIM];
        let run = |g: &HaGenome| -> [f32; HC_ACT_DIM] {
            let mut st = HaState::new(77);
            let mut out = [0.0; HC_ACT_DIM];
            for t in 0..6 {
                out = st.step_ex(g, &obs, t as f32 * 0.2, 0.0, false, false, false).unwrap();
            }
            out
        };
        let b_act = run(&base);
        for op in 1..=OP_M_MUL {
            for mode in 0..4u8 {
                let mut ins = HaInstr::random(&mut rng, true, false, 0.1);
                ins.op = op;
                ins.mode = mode;
                ins.zero_effect();
                ins.sanitize();
                let mut g0 = base.clone();
                g0.ops.push(ins);
                let d0 = b_act.iter().zip(run(&g0).iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert_eq!(d0, 0.0, "op={op} mode={mode} not exact identity at w=0: diff={d0}");
            }
        }
    }

    #[test]
    fn test_ha32_cpu_gpu_wmma_mujoco_parity() {
        let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
        let pop = vec![
            all_ops_program(),
            HaGenome::random_founder(202, 10, 0.25),
            HaGenome::random_founder(303, 12, 0.25),
        ];
        let resets = sample_resets(0xBEEF_7777, 2);
        let life_seed = 0x5EED_8888u64;

        let mut gpu = HipHa32Evaluator::new(4, 128, 2, 32, "gfx1201").expect("init HipHa32Evaluator");
        let resets32: Vec<Vec<ResetNoise>> = vec![resets.clone(); 32];
        let seeds32: Vec<u64> = vec![life_seed; 32];
        for &ep_len in &[1usize, 5usize, 10usize] {
            let (gpu_rets, gpu_rks) = gpu
                .eval_population_mode(&pop, &resets, life_seed, ep_len, 8, HaEvalMode::Normal)
                .expect("gpu eval");
            let (fast_rets, fast_rks) = gpu
                .eval_population_wave_flat(&pop, &resets32, &seeds32, ep_len, 8)
                .expect("fast eval");
            let fast_rets = fast_rets.to_vec();
            let fast_rks = fast_rks.to_vec();
            for (i, g) in pop.iter().enumerate() {
                let (cpu_rets, _, _, cpu_rk) =
                    eval_ha32_real_mujoco_seeded(&model, g, &resets, life_seed, ep_len, HaEvalMode::Normal);
                for ep in 0..2 {
                    let diff = (gpu_rets[i][ep] as f64 - cpu_rets[ep]).abs();
                    let f_ep = fast_rets[i * 32 * 2 + ep];
                    let f_diff = (f_ep - gpu_rets[i][ep]).abs();
                    println!(
                        "HyperAlgebra-32 parity len={ep_len:2} org={i} ep={ep}: gpu={:+9.4} fast={:+9.4} mj={:+9.4} d_mj={:.4} d_fast={:.2e} | rk: gpu={:.3} fast={:.3} cpu={:.3}",
                        gpu_rets[i][ep], f_ep, cpu_rets[ep], diff, f_diff, gpu_rks[i], fast_rks[i * 32], cpu_rk
                    );
                    let tol = if ep_len <= 1 { 0.01 } else if ep_len <= 5 { 0.02 } else { 0.25 };
                    assert!(diff < tol, "parity mismatch len={ep_len} org={i} ep={ep}: diff={diff}");
                    assert!(f_diff < 1e-3, "FAST_EVOLVE vs ablation mismatch len={ep_len} org={i} ep={ep}: f_diff={f_diff}");
                }
                if ep_len <= 5 {
                    assert!(
                        (fast_rks[i * 32] - cpu_rk).abs() < 0.05,
                        "WMMA live offdiag eff_rank mismatch org={i}: fast={} cpu={}",
                        fast_rks[i * 32], cpu_rk
                    );
                }
            }
        }
        // Check FreezeAllState & ZeroRam parity
        for &(label, mode) in &[("ZeroRam", HaEvalMode::ZeroRam), ("FreezeAllState", HaEvalMode::FreezeAllState)] {
            let (gpu_z, _) = gpu.eval_population_mode(&pop, &resets, life_seed, 20, 8, mode).expect("gpu mode");
            let (cpu_z, _, _, _) = eval_ha32_real_mujoco_seeded(&model, &pop[0], &resets, life_seed, 20, mode);
            let zdiff = (gpu_z[0][0] as f64 - cpu_z[0]).abs();
            println!("HyperAlgebra-32 {label} 20-step parity: gpu={:+.5} mj={:+.5} diff={:.5}", gpu_z[0][0], cpu_z[0], zdiff);
            assert!(zdiff < 0.05);
        }
    }

    #[test]
    fn test_ha32_gen0_maxload_sps_and_archive() {
        let cfg = HaArchiveConfig { cells_per_niche: 32, ..Default::default() };
        let n_orgs = 16 * cfg.cells_per_niche; // 512 orgs
        let lives_per_org = 32usize;
        let eps = 8usize;
        let ep_len = 1000usize;
        let w_scales = [0.05f32, 0.15, 0.35, 0.60];
        let pop: Vec<HaGenome> = (0..n_orgs)
            .map(|i| HaGenome::random_founder(0x9000 + i as u64, 6 + (i % 7), w_scales[i % 4]))
            .collect();
        let resets: Vec<Vec<ResetNoise>> = (0..lives_per_org).map(|l| sample_resets(0xA100 + l as u64, eps)).collect();
        let seeds: Vec<u64> = (0..lives_per_org).map(|l| 0xB200 + l as u64).collect();

        let mut gpu = HipHa32Evaluator::new(n_orgs, n_orgs * lives_per_org, eps, lives_per_org, "gfx1201").expect("init gpu");
        let t0 = Instant::now();
        let (rets, rks) = gpu.eval_population_wave_flat(&pop, &resets, &seeds, ep_len, 8).expect("eval");
        let dt = t0.elapsed().as_secs_f64();
        let sps = ((n_orgs * lives_per_org * eps * ep_len) as f64) / dt;
        let (next_pop, st) = evolve_ha32_archive_gen(&pop, rets, rks, lives_per_org, eps, &cfg, 42, 0);
        assert_eq!(next_pop.len(), n_orgs);
        println!(
            "HyperAlgebra-32 Gen-0 ({n_orgs} orgs x {lives_per_org}L, {dt:.3}s/g = {:.1}M SPS, div={:.2}%): best={:+.1} rows={:?} occ={}/16 max_rk={:.2}",
            sps / 1e6, st.div_frac * 100.0, st.best_late, st.row_counts, st.occupied_niches, st.max_eff_rank
        );
        assert_eq!(st.div_frac, 0.0, "Zero Gen-0 divergence expected");

        // Stress benchmark: ALL 512 orgs running `all_ops_program()` (32 ops incl. 4 WMMA M_MUL + 6 M_WRITE + 4 M_READ + REPEAT!)
        let heavy = all_ops_program();
        let heavy_pop = vec![heavy.clone(); n_orgs];
        let th = Instant::now();
        let (hrets, hrks) = gpu.eval_population_wave_flat(&heavy_pop, &resets, &seeds, ep_len, 8).expect("heavy eval");
        let dt_h = th.elapsed().as_secs_f64();
        let h_div = hrets.iter().filter(|&&x| !x.is_finite() || x <= HA_DIV_THRESHOLD).count();
        println!(
            "HyperAlgebra-32 WMMA MAX-LOAD (K=3, 32 ops, 14 mat ops incl 4 WMMA M_MUL + REPEAT, div_eps={h_div}/{}): {dt_h:.3}s/gen ({:.1}M SPS, {:.1} gen/min)",
            hrets.len(),
            ((n_orgs * lives_per_org * eps * ep_len) as f64) / dt_h / 1e6,
            60.0 / dt_h
        );
        assert_eq!(h_div, 0);

        // Long-horizon FAST_EVOLVE vs full ablation parity (8x1000 chaotic steps + 32,000 WMMA ops; exact 0.00e0 is pinned at len=1..10!)
        let h_ep0: Vec<f32> = hrets[..eps].to_vec();
        let h_rk0 = hrks[0];
        let (abl_r, abl_rk) = gpu.eval_population_mode(&[heavy], &resets[0], seeds[0], ep_len, 8, HaEvalMode::Normal).expect("abl");
        let max_ep_diff = (0..eps).map(|e| (h_ep0[e] - abl_r[0][e]).abs()).fold(0.0f32, f32::max);
        let rk_diff = (h_rk0 - abl_rk[0]).abs();
        println!("HyperAlgebra-32 FAST_EVOLVE vs ablation (8x1000 steps): max_ep_diff={max_ep_diff:.6e} rk_diff={rk_diff:.6e}");
        assert!(max_ep_diff < 50.0 && rk_diff < 0.05);
    }
}
