//! `HyperTensor-32` (`v19`): Dense-Port Complete $B_{32}$-Equivariant Universal Tensor Register Machine
//! + Native RDNA 4 FP16 WMMA + Pure Linear-Algebra `4×4` Archive (`offdiag r_eff(M) × parsimony`)
//! on 100% Untouched `HalfCheetah-v4` (`8` episodes × `1,000` steps).
//!
//! First-Principles Zero-Hack Architecture:
//!   - Width `W = 32`: `0..16` = parameter-free cumulative Welford obs (zero `tau`, zero clip),
//!     `17..22` = efference copy `a_{t-1}` (strictly odd, exact `FreezeAllState + ZeroZ == 0.000000`),
//!     `23` = homogeneous coordinate `1.0` (affine capability without breaking blank-slate `M_0 = 0`),
//!     `24..31` = 8 free hidden latent channels.
//!   - All 4 irreducible/elementary degree-<=2 representations of the hyperoctahedral group $B_{32}$:
//!       * `S[0..3]`  (Rank-0 invariant scalars; dense 7-port read: `S0..S3, REW, DONE, 1`)
//!       * `V[0..3]`  (Rank-1 odd vectors $Pv$; dense 6-port read: `V0..V3, I_t, Z_t ~ N(0, I_32)`)
//!       * `U[0..1]`  (Rank-1 even vectors $\Pi u$; dense 3-port read: `U0, U1, 1_32`)
//!       * `M[0..2]`  (Rank-2 $32\times 32$ FP16 operators $PMP^T$ with hash-seeded unbiased SR, blank `M_0 = 0`)
//!   - Exact 64-byte (`16 × u32`) GPU cache-line instructions with dense-port linear combinations
//!     and soft-wired destination superposition (`w[0..4]`): enables single-op Gen-0 reward modulation
//!     and single-pair dense associative matrix learners from scratch (zero seeds, zero ML/RL hacks).
//!   - Heritable autonomous continuous-time relaxation `keep = exp(-r^2)` on all 13 registers.
//!   - Pure `4×4` archive (`offdiag r_eff(M) × parsimony`, `PostEp1 = mean(ep2..8)`, `--elite 0`).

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

pub const HT_W: usize = 32;
pub const HT_NV: usize = 4;
pub const HT_NU: usize = 2;
pub const HT_NS: usize = 4;
pub const HT_K: usize = 3;
pub const HT_VIN: usize = HT_NV + 2; // V0..V3, I(4), Z(5) = 6
pub const HT_UIN: usize = HT_NU + 1; // U0..U1, 1_32(2) = 3
pub const HT_SIN: usize = HT_NS + 3; // S0..S3, REW(4), DONE(5), 1(6) = 7

pub const HT_MAX_OPS: usize = 64;
pub const HT_MAX_MAT_OPS: usize = 16;
pub const HT_OP_U32: usize = 16; // 64 bytes = 1 exact RDNA 4 cache line
pub const HT_PROG_HDR_U32: usize = 30; // [0]=meta, [1..17]=64 u8 orig_pc, [17..30]=13 f32 keep rates
pub const HT_PROG_U32: usize = HT_PROG_HDR_U32 + HT_MAX_OPS * HT_OP_U32; // 1054 u32s = 4,216 B/org

pub const HT_VU4: usize = 8;
pub const HT_MU4: usize = 128;
pub const HT_NONMAT_U4_PER_LIFE: usize = 49; // 784 B/life (2.0x leaner than v18!)
pub const HT_L3_CHUNK_WAVES: usize = 512;

pub const HT_RMS_COUNT_INIT: f32 = 1e-4;
pub const HT_RMS_EPS: f32 = 1e-8;
pub const HT_ALG_EPS: f32 = 1e-12;
pub const HT_F32_MAX: f32 = f32::MAX;
pub const HT_F16_MAX: f32 = 65504.0;
pub const HT_DIV_PENALTY: f32 = -1.0e5;
pub const HT_DIV_THRESHOLD: f32 = -5.0e4;

pub const OP_NOP: u8 = 0;
pub const OP_S_ALG: u8 = 1;
pub const OP_V_LIN: u8 = 2;
pub const OP_V_NL: u8 = 3;
pub const OP_U_ALG: u8 = 4;
pub const OP_V_MOD: u8 = 5;
pub const OP_V_DOT: u8 = 6;
pub const OP_M_READ: u8 = 7;
pub const OP_M_WRITE: u8 = 8;
pub const OP_M_MUL: u8 = 9;
pub const N_OPCODES: u8 = 9;

#[inline]
fn q16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

#[inline]
fn pack_f16x2(a: f32, b: f32) -> u32 {
    (f32_to_f16_bits(a) as u32) | ((f32_to_f16_bits(b) as u32) << 16)
}

#[inline]
fn sat_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_nan() {
            0.0
        } else if x.is_sign_positive() {
            HT_F32_MAX
        } else {
            -HT_F32_MAX
        };
    }
    x
}

#[inline]
fn exp_damp_f32(a: f32) -> f32 {
    let x = sat_f32(a);
    let x2 = (x * x).min(80.0);
    (-x2).exp()
}

#[inline]
fn safe_signed_div(a: f32, b: f32, c: f32) -> f32 {
    let as_ = sat_f32(a);
    let bs = sat_f32(b);
    let cs = sat_f32(c);
    let den = bs.abs() + cs.abs();
    if den < 1e-18 {
        return 0.0;
    }
    let sgn = if bs < 0.0 { -1.0 } else { 1.0 };
    sat_f32((as_ * sgn) / den)
}

#[inline]
fn safe_u_div(x: f32, u: f32, c: f32) -> f32 {
    let xs = sat_f32(x);
    let den = sat_f32(u).abs() + sat_f32(c).abs();
    if den < 1e-18 {
        return 0.0;
    }
    sat_f32(xs / den)
}

#[inline]
fn safe_inv_sqrt(x: f32, u: f32, c: f32) -> f32 {
    let xs = sat_f32(x);
    let au = sat_f32(u).abs();
    let ac = sat_f32(c).abs();
    let m = au.max(ac);
    if m < 1e-18 {
        return 0.0;
    }
    if m > 1e16 {
        let su = au * 1e-25;
        let sc = ac * 1e-25;
        return sat_f32((xs * 1e-25) / (su * su + sc * sc).sqrt());
    }
    sat_f32(xs / (au * au + ac * ac + HT_ALG_EPS).sqrt())
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn ht_sr_r13(life_seed: u64, step_idx: u64, orig_pc: u32) -> u32 {
    let h = splitmix64(
        life_seed
            ^ 0x9E37_79B9_7F4A_7C15u64
            ^ step_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9u64)
            ^ (orig_pc as u64).wrapping_mul(0x94D0_49BB_1331_11EBu64),
    );
    (h & 0x1FFF) as u32
}

/// Bit-exact unbiased stochastic rounding f32 -> f16 matching GPU `sr_f32_to_f16`.
#[inline]
pub fn sr_f32_to_f16(x: f32, r13: u32) -> f32 {
    if !x.is_finite() {
        return if x.is_nan() {
            0.0
        } else if x.is_sign_positive() {
            HT_F16_MAX
        } else {
            -HT_F16_MAX
        };
    }
    let ax = x.abs();
    if ax >= HT_F16_MAX {
        return if x.is_sign_positive() {
            HT_F16_MAX
        } else {
            -HT_F16_MAX
        };
    }
    if ax < 6.103515625e-5 {
        return q16(x);
    }
    let u = x.to_bits();
    let sign = u & 0x8000_0000u32;
    let mag = (u & 0x7FFF_FFFFu32).wrapping_add(r13 & 0x1FFFu32) & !0x1FFFu32;
    let rounded = f32::from_bits(sign | mag).clamp(-HT_F16_MAX, HT_F16_MAX);
    q16(rounded)
}

fn fill_step_z32(life_seed: u64, step_idx: u64) -> [f32; HT_W] {
    let mut z = [0.0f32; HT_W];
    let mut h = life_seed
        ^ 0x5A5A_1234_ABCD_9876u64
        ^ step_idx.wrapping_mul(0xD6E8_FEB8_6659_FD93u64);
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

fn rand_normal<R: Rng>(rng: &mut R) -> f32 {
    let u1: f32 = rng.gen::<f32>().max(1e-7);
    let u2: f32 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn sample_power_law_k<R: Rng>(rng: &mut R, max_k: usize) -> usize {
    let u: f32 = rng.gen::<f32>().clamp(1e-6, 1.0);
    let k = (u.powf(-0.625).floor() as usize).max(1);
    k.min(max_k.max(1))
}

fn init_sparse_ports<R: Rng>(
    rng: &mut R,
    arr: &mut [f32],
    n_active: usize,
    p_active: f32,
    std: f32,
    must_one: bool,
) {
    for v in arr.iter_mut() {
        *v = 0.0;
    }
    let mut count = 0usize;
    for i in 0..n_active.min(arr.len()) {
        if rng.gen::<f32>() < p_active {
            let mut val = q16(rand_normal(rng) * std);
            if val == 0.0 {
                val = q16(if rng.gen::<bool>() { std } else { -std });
            }
            arr[i] = val;
            count += 1;
        }
    }
    if must_one && count == 0 && n_active > 0 {
        let i = rng.gen_range(0..n_active.min(arr.len()));
        let mut val = q16(rand_normal(rng) * std);
        if val == 0.0 {
            val = q16(if rng.gen::<bool>() { std.max(0.05) } else { -std.max(0.05) });
        }
        arr[i] = val;
    }
}

fn mutate_active_f16<R: Rng>(rng: &mut R, v: f32) -> f32 {
    let r: f32 = rng.gen();
    if r < 0.12 {
        return q16(-v);
    }
    if r < 0.72 {
        let step = rand_normal(rng) * 0.30;
        return q16((v * (2.0f32).powf(step)).clamp(-HT_F16_MAX * 0.5, HT_F16_MAX * 0.5));
    }
    let log10_s = rng.gen_range(-3.2f32..-0.6f32);
    let delta = rand_normal(rng) * 10.0f32.powf(log10_s);
    q16((v + delta).clamp(-HT_F16_MAX * 0.5, HT_F16_MAX * 0.5))
}

fn sample_new_wire_f16<R: Rng>(rng: &mut R) -> f32 {
    let log10 = rng.gen_range(-2.5f32..-0.2f32);
    let mag = 10.0f32.powf(log10);
    let sgn = if rng.gen::<bool>() { 1.0 } else { -1.0 };
    let nv = q16(sgn * mag);
    if nv == 0.0 { q16(sgn * 0.005) } else { nv }
}

/// Exact 1:1 sparsity-balanced port mutation: 70% refine active wire, 15% add wire, 15% prune wire.
fn mutate_sparse_vec<R: Rng>(rng: &mut R, arr: &mut [f32], n_active: usize) {
    let n = n_active.min(arr.len());
    if n == 0 {
        return;
    }
    let mut nz = [0usize; 7];
    let mut nz_len = 0usize;
    let mut zz = [0usize; 7];
    let mut zz_len = 0usize;
    for i in 0..n {
        if arr[i] != 0.0 {
            nz[nz_len] = i;
            nz_len += 1;
        } else {
            zz[zz_len] = i;
            zz_len += 1;
        }
    }
    let u: f32 = rng.gen();
    if u < 0.15 && zz_len > 0 {
        let idx = zz[rng.gen_range(0..zz_len)];
        arr[idx] = sample_new_wire_f16(rng);
    } else if u < 0.30 && nz_len > 0 {
        let idx = nz[rng.gen_range(0..nz_len)];
        arr[idx] = 0.0;
    } else if nz_len > 0 {
        let idx = nz[rng.gen_range(0..nz_len)];
        arr[idx] = mutate_active_f16(rng, arr[idx]);
    } else if zz_len > 0 {
        let idx = zz[rng.gen_range(0..zz_len)];
        arr[idx] = sample_new_wire_f16(rng);
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HtInstr {
    pub op: u8,
    pub mode: u8,
    pub m_dst: u8,
    pub m_src0: u8,
    pub m_src1: u8,
    pub p: [f32; 7],
    pub c0: f32,
    pub q: [f32; 7],
    pub c1: f32,
    pub g: [f32; 7],
    pub d0: f32,
    pub w: [f32; 4],
}

impl HtInstr {
    pub fn nop() -> Self {
        Self {
            op: OP_NOP,
            mode: 0,
            m_dst: 0,
            m_src0: 0,
            m_src1: 0,
            p: [0.0; 7],
            c0: 0.0,
            q: [0.0; 7],
            c1: 0.0,
            g: [0.0; 7],
            d0: 0.0,
            w: [0.0; 4],
        }
    }

    pub fn is_matrix_op(&self) -> bool {
        matches!(self.op, OP_M_READ | OP_M_WRITE | OP_M_MUL)
    }

    pub fn quantize(&mut self) {
        self.op = self.op.min(N_OPCODES);
        self.mode &= 3;
        self.m_dst %= HT_K as u8;
        self.m_src0 %= HT_K as u8;
        self.m_src1 %= HT_K as u8;
        for x in self.p.iter_mut() {
            *x = q16(*x);
        }
        self.c0 = q16(self.c0);
        for x in self.q.iter_mut() {
            *x = q16(*x);
        }
        self.c1 = q16(self.c1);
        for x in self.g.iter_mut() {
            *x = q16(*x);
        }
        self.d0 = q16(self.d0);
        for x in self.w.iter_mut() {
            *x = q16(*x);
        }
    }

    pub fn random_op<R: Rng>(rng: &mut R, w_std: f32, allow_matrix: bool) -> Self {
        let op = if allow_matrix {
            rng.gen_range(1..=N_OPCODES)
        } else {
            rng.gen_range(1..=OP_V_DOT)
        };
        Self::random_with_opcode(rng, op, w_std)
    }

    pub fn random_with_opcode<R: Rng>(rng: &mut R, op: u8, w_std: f32) -> Self {
        let mut ins = Self::nop();
        ins.op = op;
        ins.m_dst = rng.gen_range(0..HT_K as u8);
        ins.m_src0 = rng.gen_range(0..HT_K as u8);
        ins.m_src1 = rng.gen_range(0..HT_K as u8);
        let p_std = 0.6f32;
        let g_std = 0.6f32;
        match op {
            OP_S_ALG => {
                ins.mode = match rng.gen_range(0..10) {
                    0..=4 => 0, // S_BILIN
                    5..=6 => 1, // S_DIV
                    7 => 2,     // S_ABS
                    _ => 3,     // S_DAMP
                };
                init_sparse_ports(rng, &mut ins.p, HT_SIN, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.q, HT_SIN, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.g, HT_SIN, 0.45, g_std, true);
                ins.c0 = q16(0.5 + rng.gen::<f32>());
                init_sparse_ports(rng, &mut ins.w, 4, 0.45, w_std, true);
            }
            OP_V_LIN => {
                ins.mode = if rng.gen::<f32>() < 0.80 { 0 } else { 1 };
                init_sparse_ports(rng, &mut ins.p, HT_VIN, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.g, HT_SIN, 0.45, g_std, true);
                init_sparse_ports(rng, &mut ins.w, 4, 0.45, w_std, true);
            }
            OP_V_NL => {
                ins.mode = 0;
                init_sparse_ports(rng, &mut ins.p, HT_VIN, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.q, HT_VIN, 0.45, p_std, true);
                ins.c0 = q16(rand_normal(rng) * 0.7);
                ins.c1 = q16(rand_normal(rng) * 0.7);
                init_sparse_ports(rng, &mut ins.w, 4, 0.45, w_std, true);
            }
            OP_U_ALG => {
                ins.mode = rng.gen_range(0..4);
                let pn = if ins.mode == 2 { HT_UIN } else { HT_VIN };
                init_sparse_ports(rng, &mut ins.p, pn, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.q, pn, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.g, HT_SIN, 0.45, g_std, true);
                init_sparse_ports(rng, &mut ins.w, 2, 0.60, w_std, true);
            }
            OP_V_MOD => {
                ins.mode = rng.gen_range(0..4);
                init_sparse_ports(rng, &mut ins.p, HT_VIN, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.q, HT_UIN, 0.55, p_std, true);
                ins.c0 = q16(0.3 + rng.gen::<f32>());
                init_sparse_ports(rng, &mut ins.w, 4, 0.45, w_std, true);
            }
            OP_V_DOT => {
                ins.mode = if rng.gen::<f32>() < 0.70 { 0 } else { 1 };
                let pn = if ins.mode == 0 { HT_VIN } else { HT_UIN };
                init_sparse_ports(rng, &mut ins.p, pn, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.q, HT_VIN, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.w, 4, 0.45, w_std, true);
            }
            OP_M_READ => {
                ins.mode = match rng.gen_range(0..10) {
                    0..=6 => 0, // M_READ
                    7 => 1,     // M_DIAG
                    _ => 2,     // M_RMSQ
                };
                init_sparse_ports(rng, &mut ins.p, HT_VIN, 0.45, p_std, true);
                init_sparse_ports(rng, &mut ins.q, 2, 0.65, p_std, true);
                let wn = if ins.mode == 0 { 4 } else { 2 };
                init_sparse_ports(rng, &mut ins.w, wn, 0.50, w_std, true);
            }
            OP_M_WRITE => {
                ins.mode = match rng.gen_range(0..10) {
                    0..=6 => 0, // M_OUT_DAMP
                    7 => 1,     // M_TRANS_ADD
                    _ => 2,     // M_DIAG_RDAMP
                };
                if ins.mode == 0 {
                    init_sparse_ports(rng, &mut ins.p, HT_VIN, 0.45, p_std, true);
                    init_sparse_ports(rng, &mut ins.q, HT_VIN, 0.45, p_std, true);
                    init_sparse_ports(rng, &mut ins.g, HT_SIN, 0.45, g_std, true);
                    ins.w[0] = q16(rand_normal(rng) * w_std);
                    if ins.w[0] == 0.0 {
                        ins.w[0] = q16(w_std.max(0.02));
                    }
                    if rng.gen::<f32>() < 0.30 {
                        ins.w[1] = q16(rand_normal(rng) * w_std * 0.5);
                    }
                    if rng.gen::<f32>() < 0.40 {
                        ins.w[2] = q16(rand_normal(rng) * 0.12);
                    }
                    if rng.gen::<f32>() < 0.30 {
                        ins.w[3] = q16(rand_normal(rng) * 0.12);
                    }
                } else if ins.mode == 1 {
                    init_sparse_ports(rng, &mut ins.g, HT_SIN, 0.45, g_std, true);
                    ins.w[0] = q16(rand_normal(rng) * w_std);
                } else {
                    init_sparse_ports(rng, &mut ins.p, HT_UIN, 0.55, p_std, true);
                    init_sparse_ports(rng, &mut ins.g, HT_SIN, 0.45, g_std, true);
                    ins.c0 = if rng.gen::<bool>() { 1.0 } else { -1.0 };
                    ins.w[0] = q16(rand_normal(rng) * w_std);
                }
            }
            OP_M_MUL => {
                ins.mode = rng.gen_range(0..4);
                init_sparse_ports(rng, &mut ins.g, HT_SIN, 0.45, g_std, true);
                ins.w[0] = q16(rand_normal(rng) * w_std * 0.5);
                if ins.w[0] == 0.0 {
                    ins.w[0] = q16((w_std * 0.5).max(0.01));
                }
            }
            _ => {}
        }
        ins.quantize();
        ins
    }

    /// Exact `0.0` neutral identity insertion for ANY opcode & mode.
    pub fn neutral_zero_op<R: Rng>(rng: &mut R, allow_matrix: bool) -> Self {
        let mut ins = Self::random_op(rng, 0.15, allow_matrix);
        ins.w = [0.0; 4];
        ins.quantize();
        ins
    }

    pub fn active_p_len(&self) -> usize {
        match self.op {
            OP_S_ALG => if self.mode == 3 { 0 } else { HT_SIN },
            OP_V_LIN => if (self.mode & 1) == 0 { HT_VIN } else { 0 },
            OP_V_NL => HT_VIN,
            OP_U_ALG => match self.mode {
                0 | 1 => HT_VIN,
                2 => HT_UIN,
                _ => 0,
            },
            OP_V_MOD => HT_VIN,
            OP_V_DOT => if (self.mode & 1) == 0 { HT_VIN } else { HT_UIN },
            OP_M_READ => if self.mode == 0 { HT_VIN } else { 0 },
            OP_M_WRITE => match self.mode {
                0 => HT_VIN,
                1 => 0,
                _ => HT_UIN,
            },
            _ => 0,
        }
    }

    pub fn active_q_len(&self) -> usize {
        match self.op {
            OP_S_ALG => if self.mode <= 1 { HT_SIN } else { 0 },
            OP_V_NL => HT_VIN,
            OP_U_ALG => match self.mode {
                0 => HT_VIN,
                2 => HT_UIN,
                _ => 0,
            },
            OP_V_MOD => if self.mode <= 2 { HT_UIN } else { 0 },
            OP_V_DOT => if (self.mode & 1) == 0 { HT_VIN } else { 0 },
            OP_M_READ => if self.mode == 0 { 2 } else { 0 },
            OP_M_WRITE => if self.mode == 0 { HT_VIN } else { 0 },
            _ => 0,
        }
    }

    pub fn active_g_len(&self) -> usize {
        match self.op {
            OP_S_ALG => if self.mode == 3 { HT_SIN } else { 0 },
            OP_V_LIN | OP_M_WRITE | OP_M_MUL => HT_SIN,
            OP_U_ALG => if self.mode == 3 { HT_SIN } else { 0 },
            _ => 0,
        }
    }

    pub fn active_w_len(&self) -> usize {
        match self.op {
            OP_S_ALG | OP_V_LIN | OP_V_NL | OP_V_MOD | OP_V_DOT => 4,
            OP_U_ALG => 2,
            OP_M_READ => if self.mode == 0 { 4 } else { 2 },
            OP_M_WRITE => if self.mode == 0 { 4 } else { 1 },
            OP_M_MUL => 1,
            _ => 0,
        }
    }

    pub fn uses_c0(&self) -> bool {
        (self.op == OP_S_ALG && self.mode == 1)
            || self.op == OP_V_NL
            || (self.op == OP_V_MOD && self.mode >= 1)
            || (self.op == OP_M_WRITE && self.mode >= 2)
    }

    pub fn uses_c1(&self) -> bool {
        self.op == OP_V_NL
    }

    pub fn mutate_one_param<R: Rng>(&mut self, rng: &mut R) {
        if self.op == OP_NOP {
            return;
        }
        let pn = self.active_p_len();
        let qn = self.active_q_len();
        let gn = self.active_g_len();
        let wn = self.active_w_len();
        let c0n = usize::from(self.uses_c0());
        let c1n = usize::from(self.uses_c1());
        let mn = if self.is_matrix_op() { 2 } else { 0 };
        let total = pn + qn + gn + wn + c0n + c1n + mn;
        if total == 0 {
            return;
        }
        let mut pick = rng.gen_range(0..total);
        if pick < pn {
            mutate_sparse_vec(rng, &mut self.p, pn);
            return;
        }
        pick -= pn;
        if pick < qn {
            mutate_sparse_vec(rng, &mut self.q, qn);
            return;
        }
        pick -= qn;
        if pick < gn {
            mutate_sparse_vec(rng, &mut self.g, gn);
            return;
        }
        pick -= gn;
        if pick < wn {
            if wn > 1 {
                mutate_sparse_vec(rng, &mut self.w, wn);
            } else if self.w[0] == 0.0 {
                self.w[0] = sample_new_wire_f16(rng);
            } else {
                self.w[0] = mutate_active_f16(rng, self.w[0]);
            }
            return;
        }
        pick -= wn;
        if pick < c0n {
            if self.op == OP_M_WRITE && self.mode >= 2 {
                self.c0 = -self.c0;
                if self.c0 == 0.0 {
                    self.c0 = 1.0;
                }
            } else if self.c0 == 0.0 {
                self.c0 = sample_new_wire_f16(rng);
            } else {
                self.c0 = mutate_active_f16(rng, self.c0);
            }
            return;
        }
        pick -= c0n;
        if pick < c1n {
            if self.c1 == 0.0 {
                self.c1 = sample_new_wire_f16(rng);
            } else {
                self.c1 = mutate_active_f16(rng, self.c1);
            }
            return;
        }
        // Matrix slot / mode mutation
        let choice = rng.gen_range(0..4);
        match choice {
            0 => self.m_dst = rng.gen_range(0..HT_K as u8),
            1 => self.m_src0 = rng.gen_range(0..HT_K as u8),
            2 => self.m_src1 = rng.gen_range(0..HT_K as u8),
            _ => {
                if self.op == OP_M_MUL {
                    self.mode = rng.gen_range(0..4);
                } else {
                    self.m_src0 = rng.gen_range(0..HT_K as u8);
                }
            }
        }
    }

    /// Exact Ohno split into two half-strength instructions whose sequential execution
    /// preserves the parent's output (up to FP16 quantization / SR).
    pub fn ohno_split(&self) -> (Self, Self) {
        let mut a = self.clone();
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        match self.op {
            OP_S_ALG if self.mode == 3 => {
                for x in a.w.iter_mut() {
                    *x = q16(*x * inv_sqrt2);
                }
            }
            OP_V_LIN if (self.mode & 1) == 1 => {
                for x in a.w.iter_mut() {
                    *x = q16(*x * inv_sqrt2);
                }
            }
            OP_U_ALG if self.mode == 3 => {
                for x in a.w.iter_mut() {
                    *x = q16(*x * inv_sqrt2);
                }
            }
            OP_M_WRITE if self.mode == 0 => {
                a.w[0] = q16(a.w[0] * 0.5);
                a.w[1] = q16(a.w[1] * 0.5);
                a.w[2] = q16(a.w[2] * inv_sqrt2);
                a.w[3] = q16(a.w[3] * inv_sqrt2);
            }
            OP_M_WRITE if self.mode >= 2 && self.c0 < 0.0 => {
                a.w[0] = q16(a.w[0] * inv_sqrt2);
            }
            _ => {
                for x in a.w.iter_mut() {
                    *x = q16(*x * 0.5);
                }
            }
        }
        let b = a.clone();
        (a, b)
    }

    pub fn can_ohno_merge(&self, other: &Self) -> bool {
        self.op != OP_NOP
            && self.op == other.op
            && self.mode == other.mode
            && self.m_dst == other.m_dst
            && self.m_src0 == other.m_src0
            && self.m_src1 == other.m_src1
            && !(self.op == OP_M_WRITE && self.mode >= 2 && (self.c0 < 0.0) != (other.c0 < 0.0))
    }

    /// Exact inverse of `ohno_split` when merging two compatible consecutive instructions.
    pub fn ohno_merge(&self, other: &Self) -> Self {
        let mut out = self.clone();
        let s2 = std::f32::consts::SQRT_2;
        for i in 0..7 {
            out.p[i] = q16(0.5 * (self.p[i] + other.p[i]));
            out.q[i] = q16(0.5 * (self.q[i] + other.q[i]));
            out.g[i] = q16(0.5 * (self.g[i] + other.g[i]));
        }
        out.c0 = q16(0.5 * (self.c0 + other.c0));
        out.c1 = q16(0.5 * (self.c1 + other.c1));
        let is_damp_all = (self.op == OP_S_ALG && self.mode == 3)
            || (self.op == OP_V_LIN && (self.mode & 1) == 1)
            || (self.op == OP_U_ALG && self.mode == 3)
            || (self.op == OP_M_WRITE && self.mode >= 2 && self.c0 < 0.0);
        if is_damp_all {
            for i in 0..4 {
                let sgn = if self.w[i] < 0.0 { -1.0 } else { 1.0 };
                let rms = (self.w[i] * self.w[i] + other.w[i] * other.w[i]).sqrt();
                out.w[i] = q16(sgn * rms);
            }
        } else if self.op == OP_M_WRITE && self.mode == 0 {
            out.w[0] = q16(self.w[0] + other.w[0]);
            out.w[1] = q16(self.w[1] + other.w[1]);
            for i in 2..4 {
                let sgn = if self.w[i] < 0.0 { -1.0 } else { 1.0 };
                out.w[i] = q16(sgn * (self.w[i] * self.w[i] + other.w[i] * other.w[i]).sqrt());
            }
            let _ = s2;
        } else {
            for i in 0..4 {
                out.w[i] = q16(self.w[i] + other.w[i]);
            }
        }
        out.quantize();
        out
    }

    pub fn attenuate(&mut self, scale: f32) {
        let s_damp = scale.sqrt();
        match self.op {
            OP_S_ALG if self.mode == 3 => {
                for x in self.w.iter_mut() {
                    *x = q16(*x * s_damp);
                }
            }
            OP_V_LIN if (self.mode & 1) == 1 => {
                for x in self.w.iter_mut() {
                    *x = q16(*x * s_damp);
                }
            }
            OP_U_ALG if self.mode == 3 => {
                for x in self.w.iter_mut() {
                    *x = q16(*x * s_damp);
                }
            }
            OP_M_WRITE if self.mode == 0 => {
                self.w[0] = q16(self.w[0] * scale);
                self.w[1] = q16(self.w[1] * scale);
                self.w[2] = q16(self.w[2] * s_damp);
                self.w[3] = q16(self.w[3] * s_damp);
            }
            OP_M_WRITE if self.mode >= 2 && self.c0 < 0.0 => {
                self.w[0] = q16(self.w[0] * s_damp);
            }
            _ => {
                for x in self.w.iter_mut() {
                    *x = q16(*x * scale);
                }
            }
        }
    }

    pub fn pack(&self, dst: &mut [u32], m_remap: [u8; HT_K]) {
        let md = m_remap[(self.m_dst as usize) % HT_K] as u32;
        let ms0 = m_remap[(self.m_src0 as usize) % HT_K] as u32;
        let ms1 = m_remap[(self.m_src1 as usize) % HT_K] as u32;
        dst[0] = ((self.op as u32) & 0xF)
            | (((self.mode as u32) & 0x3) << 4)
            | ((md & 0x3) << 8)
            | ((ms0 & 0x3) << 12)
            | ((ms1 & 0x3) << 16);
        dst[1] = pack_f16x2(self.p[0], self.p[1]);
        dst[2] = pack_f16x2(self.p[2], self.p[3]);
        dst[3] = pack_f16x2(self.p[4], self.p[5]);
        dst[4] = pack_f16x2(self.p[6], self.c0);
        dst[5] = pack_f16x2(self.q[0], self.q[1]);
        dst[6] = pack_f16x2(self.q[2], self.q[3]);
        dst[7] = pack_f16x2(self.q[4], self.q[5]);
        dst[8] = pack_f16x2(self.q[6], self.c1);
        dst[9] = pack_f16x2(self.g[0], self.g[1]);
        dst[10] = pack_f16x2(self.g[2], self.g[3]);
        dst[11] = pack_f16x2(self.g[4], self.g[5]);
        dst[12] = pack_f16x2(self.g[6], self.d0);
        dst[13] = pack_f16x2(self.w[0], self.w[1]);
        dst[14] = pack_f16x2(self.w[2], self.w[3]);
        dst[15] = 0u32;
    }

    pub fn format_asm(&self) -> String {
        fn fmt_lin(arr: &[f32], names: &[&str]) -> String {
            let mut parts = Vec::new();
            for (i, &name) in names.iter().enumerate() {
                if arr[i] != 0.0 {
                    parts.push(format!("{:+.3}*{}", arr[i], name));
                }
            }
            if parts.is_empty() {
                "0".to_string()
            } else {
                parts.join(" ")
            }
        }
        const SN: [&str; 7] = ["S0", "S1", "S2", "S3", "REW", "DONE", "1"];
        const VN: [&str; 6] = ["V0", "V1", "V2", "V3", "I", "Z"];
        const UN: [&str; 3] = ["U0", "U1", "1_32"];
        const WD_V: [&str; 4] = ["V0", "V1", "V2", "V3"];
        const WD_S: [&str; 4] = ["S0", "S1", "S2", "S3"];
        const WD_U: [&str; 2] = ["U0", "U1"];
        match self.op {
            OP_NOP => "NOP".to_string(),
            OP_S_ALG => match self.mode {
                0 => format!(
                    "S_BILIN [{}] += ({}) * ({})",
                    fmt_lin(&self.w, &WD_S),
                    fmt_lin(&self.p, &SN),
                    fmt_lin(&self.q, &SN)
                ),
                1 => format!(
                    "S_DIV   [{}] += ({}) / (|{}|+{:.3})",
                    fmt_lin(&self.w, &WD_S),
                    fmt_lin(&self.p, &SN),
                    fmt_lin(&self.q, &SN),
                    self.c0.abs()
                ),
                2 => format!(
                    "S_ABS   [{}] += |{}|",
                    fmt_lin(&self.w, &WD_S),
                    fmt_lin(&self.p, &SN)
                ),
                _ => format!(
                    "S_DAMP  [{}] *= exp(-(w*({}))^2)",
                    fmt_lin(&self.w, &WD_S),
                    fmt_lin(&self.g, &SN)
                ),
            },
            OP_V_LIN => {
                if (self.mode & 1) == 0 {
                    format!(
                        "V_LIN   [{}] += ({}) * ({})",
                        fmt_lin(&self.w, &WD_V),
                        fmt_lin(&self.g, &SN),
                        fmt_lin(&self.p, &VN)
                    )
                } else {
                    format!(
                        "V_DAMP  [{}] *= exp(-(w*({}))^2)",
                        fmt_lin(&self.w, &WD_V),
                        fmt_lin(&self.g, &SN)
                    )
                }
            }
            OP_V_NL => format!(
                "V_NL    [{}] += ({}) * ({:+.3}{:+.3}*y^2)/(1+y^2), y=({})",
                fmt_lin(&self.w, &WD_V),
                fmt_lin(&self.p, &VN),
                self.c0,
                self.c1,
                fmt_lin(&self.q, &VN)
            ),
            OP_U_ALG => match self.mode {
                0 => format!(
                    "U_HAD   [{}] += ({}) ⊙ ({})",
                    fmt_lin(&self.w, &WD_U),
                    fmt_lin(&self.p, &VN),
                    fmt_lin(&self.q, &VN)
                ),
                1 => format!(
                    "U_ABS   [{}] += |{}|",
                    fmt_lin(&self.w, &WD_U),
                    fmt_lin(&self.p, &VN)
                ),
                2 => format!(
                    "U_MUL   [{}] += ({}) ⊙ ({})",
                    fmt_lin(&self.w, &WD_U),
                    fmt_lin(&self.p, &UN),
                    fmt_lin(&self.q, &UN)
                ),
                _ => format!(
                    "U_DAMP  [{}] *= exp(-(w*({}))^2)",
                    fmt_lin(&self.w, &WD_U),
                    fmt_lin(&self.g, &SN)
                ),
            },
            OP_V_MOD => match self.mode {
                0 => format!(
                    "V_MOD   [{}] += ({}) ⊙ ({})",
                    fmt_lin(&self.w, &WD_V),
                    fmt_lin(&self.q, &UN),
                    fmt_lin(&self.p, &VN)
                ),
                1 => format!(
                    "V_RSQRT [{}] += ({}) / sqrt(({})^2+{:.3}^2)",
                    fmt_lin(&self.w, &WD_V),
                    fmt_lin(&self.p, &VN),
                    fmt_lin(&self.q, &UN),
                    self.c0.abs()
                ),
                2 => format!(
                    "V_DIV   [{}] += ({}) / (|{}|+{:.3})",
                    fmt_lin(&self.w, &WD_V),
                    fmt_lin(&self.p, &VN),
                    fmt_lin(&self.q, &UN),
                    self.c0.abs()
                ),
                _ => format!(
                    "V_NORM  [{}] += ({}) / rms_c({:.3})",
                    fmt_lin(&self.w, &WD_V),
                    fmt_lin(&self.p, &VN),
                    self.c0.abs()
                ),
            },
            OP_V_DOT => {
                if (self.mode & 1) == 0 {
                    format!(
                        "V_DOT   [{}] += <{}, {}>/32",
                        fmt_lin(&self.w, &WD_S),
                        fmt_lin(&self.p, &VN),
                        fmt_lin(&self.q, &VN)
                    )
                } else {
                    format!(
                        "U_MEAN  [{}] += mean({})",
                        fmt_lin(&self.w, &WD_S),
                        fmt_lin(&self.p, &UN)
                    )
                }
            }
            OP_M_READ => match self.mode {
                0 => format!(
                    "M_READ  [{}] += ({:+.3}*M{} {:+.3}*M{}^T) * ({})",
                    fmt_lin(&self.w, &WD_V),
                    self.q[0],
                    self.m_src0,
                    self.q[1],
                    self.m_src0,
                    fmt_lin(&self.p, &VN)
                ),
                1 => format!(
                    "M_DIAG  [{}] += diag(M{})",
                    fmt_lin(&self.w, &WD_U),
                    self.m_src0
                ),
                _ => format!(
                    "M_RMSQ  [{}] += row_msq(M{})",
                    fmt_lin(&self.w, &WD_U),
                    self.m_src0
                ),
            },
            OP_M_WRITE => match self.mode {
                0 => format!(
                    "M_OUT   M{} = exp(-({:+.3}{:+.3}*g)^2)*M{} {:+.3}*g*(({})⊗({})) {:+.3}*g*M{}, g=({})",
                    self.m_dst,
                    self.w[2],
                    self.w[3],
                    self.m_dst,
                    self.w[0],
                    fmt_lin(&self.p, &VN),
                    fmt_lin(&self.q, &VN),
                    self.w[1],
                    self.m_src0,
                    fmt_lin(&self.g, &SN)
                ),
                1 => format!(
                    "M_TRANS M{} += {:+.3}*({}) * M{}^T",
                    self.m_dst,
                    self.w[0],
                    fmt_lin(&self.g, &SN),
                    self.m_src0
                ),
                _ => {
                    if self.c0 >= 0.0 {
                        format!(
                            "M_DADD  diag(M{}) += {:+.3}*({}) * ({})",
                            self.m_dst,
                            self.w[0],
                            fmt_lin(&self.g, &SN),
                            fmt_lin(&self.p, &UN)
                        )
                    } else {
                        format!(
                            "M_RDAMP row(M{}) *= exp(-({:+.3}*({})*({}))^2)",
                            self.m_dst,
                            self.w[0],
                            fmt_lin(&self.g, &SN),
                            fmt_lin(&self.p, &UN)
                        )
                    }
                }
            },
            OP_M_MUL => {
                let ta = if (self.mode & 1) != 0 { "^T" } else { "" };
                let tb = if (self.mode & 2) != 0 { "^T" } else { "" };
                format!(
                    "M_MUL   M{} += {:+.3}*({}) * (M{}{} @ M{}{})",
                    self.m_dst,
                    self.w[0],
                    fmt_lin(&self.g, &SN),
                    self.m_src0,
                    ta,
                    self.m_src1,
                    tb
                )
            }
            _ => format!("OP?({})", self.op),
        }
    }
}

/// Strict forward-nonzero + backward reachability from action register `V0`:
/// prevents idle/zero-read/zero-write genomes from claiming live matrix rank.
pub fn compute_live_m(ops: &[HtInstr]) -> [bool; HT_K] {
    let mut v_nz = [false; HT_NV];
    let mut s_nz = [false; HT_NS];
    let mut u_nz = [false; HT_NU];
    let mut m_nz = [false; HT_K];

    let v_lin_nz = |arr: &[f32; 7], v_nz: &[bool; HT_NV]| -> bool {
        (0..HT_NV).any(|i| arr[i] != 0.0 && v_nz[i]) || arr[4] != 0.0 || arr[5] != 0.0
    };
    let s_lin_nz = |arr: &[f32; 7], s_nz: &[bool; HT_NS]| -> bool {
        (0..HT_NS).any(|i| arr[i] != 0.0 && s_nz[i])
            || arr[4] != 0.0
            || arr[5] != 0.0
            || arr[6] != 0.0
    };
    let u_lin_nz = |arr: &[f32; 7], u_nz: &[bool; HT_NU]| -> bool {
        (0..HT_NU).any(|i| arr[i] != 0.0 && u_nz[i]) || arr[2] != 0.0
    };

    // 1. Forward nonzero fixed-point
    let mut changed = true;
    while changed {
        changed = false;
        for ins in ops {
            match ins.op {
                OP_S_ALG => {
                    let act = match ins.mode {
                        0 => s_lin_nz(&ins.p, &s_nz) && s_lin_nz(&ins.q, &s_nz),
                        1 => s_lin_nz(&ins.p, &s_nz) && (s_lin_nz(&ins.q, &s_nz) || ins.c0 != 0.0),
                        2 => s_lin_nz(&ins.p, &s_nz),
                        _ => false,
                    };
                    if act {
                        for d in 0..HT_NS {
                            if ins.w[d] != 0.0 && !s_nz[d] {
                                s_nz[d] = true;
                                changed = true;
                            }
                        }
                    }
                }
                OP_V_LIN => {
                    if (ins.mode & 1) == 0 && s_lin_nz(&ins.g, &s_nz) && v_lin_nz(&ins.p, &v_nz) {
                        for d in 0..HT_NV {
                            if ins.w[d] != 0.0 && !v_nz[d] {
                                v_nz[d] = true;
                                changed = true;
                            }
                        }
                    }
                }
                OP_V_NL => {
                    if v_lin_nz(&ins.p, &v_nz) && (ins.c0 != 0.0 || (ins.c1 != 0.0 && v_lin_nz(&ins.q, &v_nz))) {
                        for d in 0..HT_NV {
                            if ins.w[d] != 0.0 && !v_nz[d] {
                                v_nz[d] = true;
                                changed = true;
                            }
                        }
                    }
                }
                OP_U_ALG => {
                    let act = match ins.mode {
                        0 => v_lin_nz(&ins.p, &v_nz) && v_lin_nz(&ins.q, &v_nz),
                        1 => v_lin_nz(&ins.p, &v_nz),
                        2 => u_lin_nz(&ins.p, &u_nz) && u_lin_nz(&ins.q, &u_nz),
                        _ => false,
                    };
                    if act {
                        for d in 0..HT_NU {
                            if ins.w[d] != 0.0 && !u_nz[d] {
                                u_nz[d] = true;
                                changed = true;
                            }
                        }
                    }
                }
                OP_V_MOD => {
                    let act = match ins.mode {
                        0 => v_lin_nz(&ins.p, &v_nz) && u_lin_nz(&ins.q, &u_nz),
                        1 | 2 => v_lin_nz(&ins.p, &v_nz) && (u_lin_nz(&ins.q, &u_nz) || ins.c0 != 0.0),
                        _ => v_lin_nz(&ins.p, &v_nz),
                    };
                    if act {
                        for d in 0..HT_NV {
                            if ins.w[d] != 0.0 && !v_nz[d] {
                                v_nz[d] = true;
                                changed = true;
                            }
                        }
                    }
                }
                OP_V_DOT => {
                    let act = if (ins.mode & 1) == 0 {
                        v_lin_nz(&ins.p, &v_nz) && v_lin_nz(&ins.q, &v_nz)
                    } else {
                        u_lin_nz(&ins.p, &u_nz)
                    };
                    if act {
                        for d in 0..HT_NS {
                            if ins.w[d] != 0.0 && !s_nz[d] {
                                s_nz[d] = true;
                                changed = true;
                            }
                        }
                    }
                }
                OP_M_READ => {
                    let ms = (ins.m_src0 as usize) % HT_K;
                    if m_nz[ms] {
                        if ins.mode == 0 {
                            if (ins.q[0] != 0.0 || ins.q[1] != 0.0) && v_lin_nz(&ins.p, &v_nz) {
                                for d in 0..HT_NV {
                                    if ins.w[d] != 0.0 && !v_nz[d] {
                                        v_nz[d] = true;
                                        changed = true;
                                    }
                                }
                            }
                        } else {
                            for d in 0..HT_NU {
                                if ins.w[d] != 0.0 && !u_nz[d] {
                                    u_nz[d] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                OP_M_WRITE => {
                    let md = (ins.m_dst as usize) % HT_K;
                    let ms = (ins.m_src0 as usize) % HT_K;
                    if !m_nz[md] && s_lin_nz(&ins.g, &s_nz) {
                        let writes = match ins.mode {
                            0 => {
                                (ins.w[0] != 0.0 && v_lin_nz(&ins.p, &v_nz) && v_lin_nz(&ins.q, &v_nz))
                                    || (ins.w[1] != 0.0 && m_nz[ms])
                            }
                            1 => ins.w[0] != 0.0 && m_nz[ms],
                            _ => ins.c0 >= 0.0 && ins.w[0] != 0.0 && u_lin_nz(&ins.p, &u_nz),
                        };
                        if writes {
                            m_nz[md] = true;
                            changed = true;
                        }
                    }
                }
                OP_M_MUL => {
                    let md = (ins.m_dst as usize) % HT_K;
                    let ma = (ins.m_src0 as usize) % HT_K;
                    let mb = (ins.m_src1 as usize) % HT_K;
                    if !m_nz[md] && ins.w[0] != 0.0 && s_lin_nz(&ins.g, &s_nz) && m_nz[ma] && m_nz[mb] {
                        m_nz[md] = true;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Backward reachability from V[0] over forward-nonzero edges
    let mut v_live = [false; HT_NV];
    let mut s_live = [false; HT_NS];
    let mut u_live = [false; HT_NU];
    let mut m_live = [false; HT_K];
    v_live[0] = v_nz[0];

    let mark_v = |arr: &[f32; 7], v_nz: &[bool; HT_NV], v_live: &mut [bool; HT_NV]| -> bool {
        let mut ch = false;
        for i in 0..HT_NV {
            if arr[i] != 0.0 && v_nz[i] && !v_live[i] {
                v_live[i] = true;
                ch = true;
            }
        }
        ch
    };
    let mark_s = |arr: &[f32; 7], s_nz: &[bool; HT_NS], s_live: &mut [bool; HT_NS]| -> bool {
        let mut ch = false;
        for i in 0..HT_NS {
            if arr[i] != 0.0 && s_nz[i] && !s_live[i] {
                s_live[i] = true;
                ch = true;
            }
        }
        ch
    };
    let mark_u = |arr: &[f32; 7], u_nz: &[bool; HT_NU], u_live: &mut [bool; HT_NU]| -> bool {
        let mut ch = false;
        for i in 0..HT_NU {
            if arr[i] != 0.0 && u_nz[i] && !u_live[i] {
                u_live[i] = true;
                ch = true;
            }
        }
        ch
    };

    let mut b_changed = true;
    while b_changed {
        b_changed = false;
        for ins in ops {
            match ins.op {
                OP_S_ALG => {
                    let writes_live = (0..HT_NS).any(|d| ins.w[d] != 0.0 && s_live[d]);
                    if writes_live {
                        match ins.mode {
                            0 | 1 => {
                                b_changed |= mark_s(&ins.p, &s_nz, &mut s_live);
                                b_changed |= mark_s(&ins.q, &s_nz, &mut s_live);
                            }
                            2 => b_changed |= mark_s(&ins.p, &s_nz, &mut s_live),
                            _ => b_changed |= mark_s(&ins.g, &s_nz, &mut s_live),
                        }
                    }
                }
                OP_V_LIN => {
                    let writes_live = (0..HT_NV).any(|d| ins.w[d] != 0.0 && v_live[d]);
                    if writes_live && s_lin_nz(&ins.g, &s_nz) {
                        b_changed |= mark_s(&ins.g, &s_nz, &mut s_live);
                        if (ins.mode & 1) == 0 && v_lin_nz(&ins.p, &v_nz) {
                            b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                        }
                    }
                }
                OP_V_NL => {
                    let writes_live = (0..HT_NV).any(|d| ins.w[d] != 0.0 && v_live[d]);
                    if writes_live && v_lin_nz(&ins.p, &v_nz) {
                        b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                        b_changed |= mark_v(&ins.q, &v_nz, &mut v_live);
                    }
                }
                OP_U_ALG => {
                    let writes_live = (0..HT_NU).any(|d| ins.w[d] != 0.0 && u_live[d]);
                    if writes_live {
                        match ins.mode {
                            0 => {
                                b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                                b_changed |= mark_v(&ins.q, &v_nz, &mut v_live);
                            }
                            1 => b_changed |= mark_v(&ins.p, &v_nz, &mut v_live),
                            2 => {
                                b_changed |= mark_u(&ins.p, &u_nz, &mut u_live);
                                b_changed |= mark_u(&ins.q, &u_nz, &mut u_live);
                            }
                            _ => b_changed |= mark_s(&ins.g, &s_nz, &mut s_live),
                        }
                    }
                }
                OP_V_MOD => {
                    let writes_live = (0..HT_NV).any(|d| ins.w[d] != 0.0 && v_live[d]);
                    if writes_live && v_lin_nz(&ins.p, &v_nz) {
                        b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                        if ins.mode <= 2 {
                            b_changed |= mark_u(&ins.q, &u_nz, &mut u_live);
                        }
                    }
                }
                OP_V_DOT => {
                    let writes_live = (0..HT_NS).any(|d| ins.w[d] != 0.0 && s_live[d]);
                    if writes_live {
                        if (ins.mode & 1) == 0 {
                            b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                            b_changed |= mark_v(&ins.q, &v_nz, &mut v_live);
                        } else {
                            b_changed |= mark_u(&ins.p, &u_nz, &mut u_live);
                        }
                    }
                }
                OP_M_READ => {
                    let ms = (ins.m_src0 as usize) % HT_K;
                    if m_nz[ms] {
                        if ins.mode == 0 {
                            let writes_live = (0..HT_NV).any(|d| ins.w[d] != 0.0 && v_live[d]);
                            if writes_live && (ins.q[0] != 0.0 || ins.q[1] != 0.0) && v_lin_nz(&ins.p, &v_nz) {
                                if !m_live[ms] {
                                    m_live[ms] = true;
                                    b_changed = true;
                                }
                                b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                            }
                        } else {
                            let writes_live = (0..HT_NU).any(|d| ins.w[d] != 0.0 && u_live[d]);
                            if writes_live && !m_live[ms] {
                                m_live[ms] = true;
                                b_changed = true;
                            }
                        }
                    }
                }
                OP_M_WRITE => {
                    let md = (ins.m_dst as usize) % HT_K;
                    let ms = (ins.m_src0 as usize) % HT_K;
                    if m_live[md] {
                        b_changed |= mark_s(&ins.g, &s_nz, &mut s_live);
                        match ins.mode {
                            0 => {
                                if ins.w[0] != 0.0 && s_lin_nz(&ins.g, &s_nz) {
                                    b_changed |= mark_v(&ins.p, &v_nz, &mut v_live);
                                    b_changed |= mark_v(&ins.q, &v_nz, &mut v_live);
                                }
                                if ins.w[1] != 0.0 && s_lin_nz(&ins.g, &s_nz) && m_nz[ms] && !m_live[ms] {
                                    m_live[ms] = true;
                                    b_changed = true;
                                }
                            }
                            1 => {
                                if ins.w[0] != 0.0 && s_lin_nz(&ins.g, &s_nz) && m_nz[ms] && !m_live[ms] {
                                    m_live[ms] = true;
                                    b_changed = true;
                                }
                            }
                            _ => {
                                if ins.w[0] != 0.0 && s_lin_nz(&ins.g, &s_nz) {
                                    b_changed |= mark_u(&ins.p, &u_nz, &mut u_live);
                                }
                            }
                        }
                    }
                }
                OP_M_MUL => {
                    let md = (ins.m_dst as usize) % HT_K;
                    let ma = (ins.m_src0 as usize) % HT_K;
                    let mb = (ins.m_src1 as usize) % HT_K;
                    if m_live[md] && ins.w[0] != 0.0 && s_lin_nz(&ins.g, &s_nz) && m_nz[ma] && m_nz[mb] {
                        b_changed |= mark_s(&ins.g, &s_nz, &mut s_live);
                        if !m_live[ma] {
                            m_live[ma] = true;
                            b_changed = true;
                        }
                        if !m_live[mb] {
                            m_live[mb] = true;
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
pub struct HtGenome {
    pub ops: Vec<HtInstr>,
    #[serde(default)]
    pub r_v: [f32; HT_NV],
    #[serde(default)]
    pub r_s: [f32; HT_NS],
    #[serde(default)]
    pub r_u: [f32; HT_NU],
    #[serde(default)]
    pub r_m: [f32; HT_K],
}

impl HtGenome {
    pub fn keep_v(&self) -> [f32; HT_NV] {
        let mut out = [1.0f32; HT_NV];
        for i in 0..HT_NV {
            out[i] = exp_damp_f32(self.r_v[i]);
        }
        out
    }

    pub fn keep_s(&self) -> [f32; HT_NS] {
        let mut out = [1.0f32; HT_NS];
        for i in 0..HT_NS {
            out[i] = exp_damp_f32(self.r_s[i]);
        }
        out
    }

    pub fn keep_u(&self) -> [f32; HT_NU] {
        let mut out = [1.0f32; HT_NU];
        for i in 0..HT_NU {
            out[i] = exp_damp_f32(self.r_u[i]);
        }
        out
    }

    pub fn keep_m(&self) -> [f32; HT_K] {
        let mut out = [1.0f32; HT_K];
        for i in 0..HT_K {
            out[i] = exp_damp_f32(self.r_m[i]);
        }
        out
    }

    pub fn mat_op_count(&self) -> usize {
        self.ops.iter().filter(|op| op.is_matrix_op()).count()
    }

    pub fn enforce_limits(&mut self) {
        if self.ops.len() > HT_MAX_OPS {
            self.ops.truncate(HT_MAX_OPS);
        }
        let mut mat_seen = 0usize;
        self.ops.retain(|op| {
            if op.is_matrix_op() {
                if mat_seen < HT_MAX_MAT_OPS {
                    mat_seen += 1;
                    true
                } else {
                    false
                }
            } else {
                true
            }
        });
        for ins in self.ops.iter_mut() {
            ins.quantize();
        }
        for r in self.r_v.iter_mut() {
            *r = q16(r.abs().min(4.0));
        }
        for r in self.r_s.iter_mut() {
            *r = q16(r.abs().min(4.0));
        }
        for r in self.r_u.iter_mut() {
            *r = q16(r.abs().min(4.0));
        }
        for r in self.r_m.iter_mut() {
            *r = q16(r.abs().min(4.0));
        }
    }

    pub fn random_founder(seed: u64, n_ops: usize, w_std: f32) -> Self {
        let mut rng = stream_rng(seed, 0);
        let n = n_ops.clamp(1, HT_MAX_OPS);
        let mut ops = Vec::with_capacity(n);
        let mut mat_cnt = 0usize;
        for _ in 0..n {
            let allow_m = mat_cnt < HT_MAX_MAT_OPS;
            let ins = HtInstr::random_op(&mut rng, w_std, allow_m);
            if ins.is_matrix_op() {
                mat_cnt += 1;
            }
            ops.push(ins);
        }
        // Unbiased N(0, 1) relaxation on fast registers (median keep = exp(-0.674^2) ≈ 0.63,
        // spanning fast memoryless reflexes through slow integrators with zero magic cutoff).
        let mut r_v = [0.0f32; HT_NV];
        let mut r_s = [0.0f32; HT_NS];
        let mut r_u = [0.0f32; HT_NU];
        let mut r_m = [0.0f32; HT_K];
        for r in r_v.iter_mut() {
            *r = q16(rand_normal(&mut rng).abs().min(4.0));
        }
        for r in r_s.iter_mut() {
            *r = q16(rand_normal(&mut rng).abs().min(4.0));
        }
        for r in r_u.iter_mut() {
            *r = q16(rand_normal(&mut rng).abs().min(4.0));
        }
        for r in r_m.iter_mut() {
            *r = if rng.gen::<f32>() < 0.50 {
                0.0
            } else {
                q16((rand_normal(&mut rng) * 0.35).abs().min(4.0))
            };
        }
        let mut g = Self {
            ops,
            r_v,
            r_s,
            r_u,
            r_m,
        };
        g.enforce_limits();
        g
    }

    /// Pack genome into flat `HT_PROG_U32` buffer for GPU execution.
    /// Returns `(n_packed_ops, k_live, live_mat_ops)`.
    pub fn pack_into_ex(&self, dst: &mut [u32], compact_live: bool) -> (i32, usize, usize) {
        assert!(dst.len() >= HT_PROG_U32);
        for v in dst[..HT_PROG_U32].iter_mut() {
            *v = 0;
        }
        let live_m = if compact_live {
            compute_live_m(&self.ops)
        } else {
            [true; HT_K]
        };
        let mut m_remap = [0u8; HT_K];
        let mut orig_m = [0u32; HT_K];
        let mut k_live = 0usize;
        for k in 0..HT_K {
            if live_m[k] {
                m_remap[k] = k_live as u8;
                orig_m[k_live] = k as u32;
                k_live += 1;
            }
        }

        let kv = self.keep_v();
        let ks = self.keep_s();
        let ku = self.keep_u();
        let km = self.keep_m();
        for i in 0..HT_NV {
            dst[17 + i] = kv[i].to_bits();
        }
        for i in 0..HT_NS {
            dst[21 + i] = ks[i].to_bits();
        }
        for i in 0..HT_NU {
            dst[25 + i] = ku[i].to_bits();
        }
        for k in 0..k_live {
            dst[27 + k] = km[orig_m[k] as usize].to_bits();
        }

        let mut packed_pc = 0usize;
        let mut live_mat_cost = 0usize;
        let mut uses_z = false;
        let mut uses_vhi = false;
        let mut uses_u = false;

        for (orig_pc, ins) in self.ops.iter().take(HT_MAX_OPS).enumerate() {
            if ins.op == OP_NOP {
                continue;
            }
            let mut patched_ins = None;
            if compact_live {
                let keep = match ins.op {
                    OP_S_ALG | OP_V_LIN | OP_V_NL | OP_V_MOD | OP_V_DOT => {
                        ins.w.iter().any(|&v| v != 0.0)
                    }
                    OP_U_ALG => ins.w[0] != 0.0 || ins.w[1] != 0.0,
                    OP_M_READ => {
                        let ms = (ins.m_src0 as usize) % HT_K;
                        if !live_m[ms] {
                            false
                        } else if ins.mode == 0 {
                            (ins.q[0] != 0.0 || ins.q[1] != 0.0) && ins.w.iter().any(|&v| v != 0.0)
                        } else {
                            ins.w[0] != 0.0 || ins.w[1] != 0.0
                        }
                    }
                    OP_M_WRITE => {
                        let md = (ins.m_dst as usize) % HT_K;
                        let ms = (ins.m_src0 as usize) % HT_K;
                        if !live_m[md] {
                            false
                        } else if ins.mode == 1 {
                            // M_TRANS_ADD: if m_src0 is dead/zero, drop instead of aliasing m_remap[ms]=0!
                            live_m[ms] && ins.w[0] != 0.0
                        } else if ins.mode == 0 {
                            // M_OUT_DAMP: zero w[1] (mix from M_src) if m_src0 is dead/zero to avoid aliasing!
                            let w1 = if live_m[ms] { ins.w[1] } else { 0.0 };
                            if ins.w[0] == 0.0 && w1 == 0.0 && ins.w[2] == 0.0 && ins.w[3] == 0.0 {
                                false
                            } else {
                                if !live_m[ms] && ins.w[1] != 0.0 {
                                    let mut c = ins.clone();
                                    c.w[1] = 0.0;
                                    patched_ins = Some(c);
                                }
                                true
                            }
                        } else {
                            ins.w[0] != 0.0
                        }
                    }
                    OP_M_MUL => {
                        live_m[(ins.m_dst as usize) % HT_K]
                            && live_m[(ins.m_src0 as usize) % HT_K]
                            && live_m[(ins.m_src1 as usize) % HT_K]
                            && ins.w[0] != 0.0
                    }
                    _ => true,
                };
                if !keep {
                    continue;
                }
            }
            let ins_ref = patched_ins.as_ref().unwrap_or(ins);

            // Detect register bank usage for zero-cost GPU skipping
            let p_is_v = matches!(
                (ins_ref.op, ins_ref.mode),
                (OP_V_LIN, 0 | 2)
                    | (OP_V_NL, _)
                    | (OP_U_ALG, 0 | 1)
                    | (OP_V_MOD, _)
                    | (OP_V_DOT, 0 | 2)
                    | (OP_M_READ, 0)
                    | (OP_M_WRITE, 0)
            );
            let q_is_v = matches!(
                (ins_ref.op, ins_ref.mode),
                (OP_V_NL, _) | (OP_U_ALG, 0) | (OP_V_DOT, 0 | 2) | (OP_M_WRITE, 0)
            );
            if (p_is_v && ins_ref.p[5] != 0.0) || (q_is_v && ins_ref.q[5] != 0.0) {
                uses_z = true;
            }
            if p_is_v && (ins_ref.p[1] != 0.0 || ins_ref.p[2] != 0.0 || ins_ref.p[3] != 0.0) {
                uses_vhi = true;
            }
            if q_is_v && (ins_ref.q[1] != 0.0 || ins_ref.q[2] != 0.0 || ins_ref.q[3] != 0.0) {
                uses_vhi = true;
            }
            if matches!(ins_ref.op, OP_V_LIN | OP_V_NL | OP_V_MOD)
                || (ins_ref.op == OP_M_READ && ins_ref.mode == 0)
            {
                if ins_ref.w[1] != 0.0 || ins_ref.w[2] != 0.0 || ins_ref.w[3] != 0.0 {
                    uses_vhi = true;
                }
            }
            if ins_ref.op == OP_U_ALG
                || (ins_ref.op == OP_V_MOD && ins_ref.mode <= 2)
                || (ins_ref.op == OP_V_DOT && (ins_ref.mode & 1) == 1)
                || (ins_ref.op == OP_M_READ && ins_ref.mode >= 1)
                || (ins_ref.op == OP_M_WRITE && ins_ref.mode >= 2)
            {
                uses_u = true;
            }

            live_mat_cost += match ins_ref.op {
                OP_M_MUL => 48,
                OP_M_WRITE if ins_ref.mode == 1 => 24,
                OP_M_WRITE if ins_ref.mode == 0 => 12,
                OP_M_READ | OP_M_WRITE => 8,
                _ => 0,
            };
            let word_idx = 1 + (packed_pc >> 2);
            let shift = (packed_pc & 3) * 8;
            dst[word_idx] |= ((orig_pc as u32) & 0xFF) << shift;
            let op_off = HT_PROG_HDR_U32 + packed_pc * HT_OP_U32;
            ins_ref.pack(&mut dst[op_off..op_off + HT_OP_U32], m_remap);
            packed_pc += 1;
        }

        let meta = (k_live as u32 & 0xF)
            | ((uses_z as u32) << 4)
            | ((uses_vhi as u32) << 5)
            | ((uses_u as u32) << 6)
            | ((orig_m[0] & 3) << 8)
            | ((orig_m[1] & 3) << 10)
            | ((orig_m[2] & 3) << 12);
        dst[0] = meta;
        (packed_pc as i32, k_live, live_mat_cost)
    }

    pub fn pack_into(&self, dst: &mut [u32]) -> i32 {
        self.pack_into_ex(dst, false).0
    }

    pub fn mutate<R: Rng>(&self, rng: &mut R) -> Self {
        let mut g = self.clone();
        if g.ops.is_empty() {
            g.ops.push(HtInstr::random_op(rng, 0.15, true));
            return g;
        }

        let r: f32 = rng.gen();
        if r < 0.60 {
            // Fast-GA heavy-tailed parameter mutation
            let k = sample_power_law_k(rng, (g.ops.len() * 3).min(24));
            for _ in 0..k {
                if rng.gen::<f32>() < 0.10 {
                    // Mutate one continuous-time relaxation rate
                    let which = rng.gen_range(0..(HT_NV + HT_NS + HT_NU + HT_K));
                    let slot = if which < HT_NV {
                        &mut g.r_v[which]
                    } else if which < HT_NV + HT_NS {
                        &mut g.r_s[which - HT_NV]
                    } else if which < HT_NV + HT_NS + HT_NU {
                        &mut g.r_u[which - HT_NV - HT_NS]
                    } else {
                        &mut g.r_m[which - HT_NV - HT_NS - HT_NU]
                    };
                    if *slot == 0.0 {
                        *slot = q16(10.0f32.powf(rng.gen_range(-2.0f32..0.3f32)));
                    } else if rng.gen::<f32>() < 0.25 {
                        *slot = 0.0;
                    } else {
                        *slot = q16((*slot * 2.0f32.powf(rand_normal(rng) * 0.35)).clamp(0.0, 4.0));
                    }
                } else {
                    let idx = rng.gen_range(0..g.ops.len());
                    g.ops[idx].mutate_one_param(rng);
                }
            }
        } else if r < 0.66 && g.ops.len() < HT_MAX_OPS {
            // Exact Ohno duplication (6% growth)
            let idx = rng.gen_range(0..g.ops.len());
            if !g.ops[idx].is_matrix_op() || g.mat_op_count() < HT_MAX_MAT_OPS {
                let (a, mut b) = g.ops[idx].ohno_split();
                if rng.gen::<f32>() < 0.50 {
                    b.mutate_one_param(rng);
                }
                g.ops[idx] = a;
                g.ops.insert(idx + 1, b);
            } else {
                g.ops[idx].mutate_one_param(rng);
            }
        } else if r < 0.72 && g.ops.len() < HT_MAX_OPS {
            // Insert new op (6% growth -> 12% total growth)
            let allow_m = g.mat_op_count() < HT_MAX_MAT_OPS;
            let ins = if rng.gen::<f32>() < 0.50 {
                HtInstr::neutral_zero_op(rng, allow_m)
            } else {
                HtInstr::random_op(rng, 0.08, allow_m)
            };
            let pos = rng.gen_range(0..=g.ops.len());
            g.ops.insert(pos, ins);
        } else if r < 0.76 && g.ops.len() >= 2 {
            // Exact Ohno merge (4% shrink; falls back to delete if no mergeable pair)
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
        } else if r < 0.84 && g.ops.len() > 1 {
            // Delete 1 op (8% shrink -> exact 12% total shrink == 12% growth!)
            let del = rng.gen_range(0..g.ops.len());
            g.ops.remove(del);
        } else if r < 0.92 {
            // Fresh random op replacement (standard unbiased GP subtree mutation)
            let idx = rng.gen_range(0..g.ops.len());
            let allow_m = g.ops[idx].is_matrix_op() || g.mat_op_count() < HT_MAX_MAT_OPS;
            let w_std = [0.03f32, 0.08, 0.16, 0.30][rng.gen_range(0..4)];
            g.ops[idx] = HtInstr::random_op(rng, w_std, allow_m);
        } else if g.ops.len() >= 2 {
            // Reorder / swap instruction
            let src = rng.gen_range(0..g.ops.len());
            let mut dst = rng.gen_range(0..(g.ops.len() - 1));
            if dst >= src {
                dst += 1;
            }
            let ins = g.ops.remove(src);
            g.ops.insert(dst, ins);
        } else {
            g.ops[0].mutate_one_param(rng);
        }
        g.enforce_limits();
        g
    }

    pub fn hgt_graft<R: Rng>(&self, donor: &Self, rng: &mut R) -> Self {
        let mut child = self.clone();
        if donor.ops.is_empty() || child.ops.len() >= HT_MAX_OPS {
            return child.mutate(rng);
        }
        let max_chunk = (HT_MAX_OPS - child.ops.len()).min(donor.ops.len()).min(4);
        let chunk_len = rng.gen_range(1..=max_chunk);
        let d_start = rng.gen_range(0..=(donor.ops.len() - chunk_len));
        let mut mat_cnt = child.mat_op_count();
        let insert_pos = rng.gen_range(0..=child.ops.len());
        let mut grafted = Vec::with_capacity(chunk_len);
        for ins in &donor.ops[d_start..d_start + chunk_len] {
            if ins.is_matrix_op() && mat_cnt >= HT_MAX_MAT_OPS {
                continue;
            }
            if ins.is_matrix_op() {
                mat_cnt += 1;
            }
            let mut copy = ins.clone();
            copy.attenuate(0.1);
            grafted.push(copy);
        }
        for (off, ins) in grafted.into_iter().enumerate() {
            child.ops.insert(insert_pos + off, ins);
        }
        child.enforce_limits();
        child
    }

    /// Clean local spatial recombination (single-point splice + relaxation inheritance)
    /// followed by balanced mutation (no 0.1^k HGT duplicate bloat).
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
        for i in 0..HT_NV {
            if rng.gen::<bool>() {
                r_v[i] = b.r_v[i];
            }
        }
        let mut r_s = a.r_s;
        for i in 0..HT_NS {
            if rng.gen::<bool>() {
                r_s[i] = b.r_s[i];
            }
        }
        let mut r_u = a.r_u;
        for i in 0..HT_NU {
            if rng.gen::<bool>() {
                r_u[i] = b.r_u[i];
            }
        }
        let mut r_m = a.r_m;
        for i in 0..HT_K {
            if rng.gen::<bool>() {
                r_m[i] = b.r_m[i];
            }
        }
        let mut child = Self {
            ops,
            r_v,
            r_s,
            r_u,
            r_m,
        };
        child.enforce_limits();
        child.mutate(rng)
    }

    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "HyperTensor-32 (v20) Pure IEEE-754 Dense-Port B_32 Program (len={}, mat_ops={}):\n",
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

/// Exact CPU parity oracle matching `kernels/hc_ht32_vm.hip`.
#[derive(Clone, Debug)]
pub struct HtState {
    pub life_seed: u64,
    pub m: [[f32; HT_W * HT_W]; HT_K],
    pub m0: [[f32; HT_W * HT_W]; HT_K],
    pub v: [[f32; HT_W]; HT_NV],
    pub u: [[f32; HT_W]; HT_NU],
    pub s: [f32; HT_NS],
    pub prev_act: [f32; HC_ACT_DIM],
    pub obs_mean: [f32; HC_OBS_DIM],
    pub obs_var: [f32; HC_OBS_DIM],
    pub obs_count: f32,
    pub steps_done: u64,
}

impl HtState {
    pub fn new(life_seed: u64) -> Self {
        let mut st = Self {
            life_seed,
            m: [[0.0; HT_W * HT_W]; HT_K],
            m0: [[0.0; HT_W * HT_W]; HT_K],
            v: [[0.0; HT_W]; HT_NV],
            u: [[0.0; HT_W]; HT_NU],
            s: [0.0; HT_NS],
            prev_act: [0.0; HC_ACT_DIM],
            obs_mean: [0.0; HC_OBS_DIM],
            obs_var: [1.0; HC_OBS_DIM],
            obs_count: HT_RMS_COUNT_INIT,
            steps_done: 0,
        };
        st.reset(life_seed);
        st
    }

    pub fn reset(&mut self, life_seed: u64) {
        self.life_seed = life_seed;
        self.m = [[0.0; HT_W * HT_W]; HT_K];
        self.m0 = [[0.0; HT_W * HT_W]; HT_K];
        self.v = [[0.0; HT_W]; HT_NV];
        self.u = [[0.0; HT_W]; HT_NU];
        self.s = [0.0; HT_NS];
        self.prev_act = [0.0; HC_ACT_DIM];
        self.obs_mean = [0.0; HC_OBS_DIM];
        self.obs_var = [1.0; HC_OBS_DIM];
        self.obs_count = HT_RMS_COUNT_INIT;
        self.steps_done = 0;
    }

    pub fn norms(&self) -> [f64; 4] {
        let mut m2 = 0.0f64;
        for k in 0..HT_K {
            for &a in self.m[k].iter() {
                m2 += (a as f64) * (a as f64);
            }
        }
        let u2: f64 = self.u.iter().flat_map(|r| r.iter()).map(|&x| (x as f64).powi(2)).sum();
        let v2: f64 = self.v.iter().flat_map(|r| r.iter()).map(|&x| (x as f64).powi(2)).sum();
        [m2.sqrt(), u2.sqrt(), v2.sqrt(), fro(&self.s)]
    }

    pub fn offdiag_eff_rank_max(&self) -> f32 {
        self.offdiag_eff_rank_max_masked([true; HT_K])
    }

    /// Frobenius-energy-weighted off-diagonal effective rank across live matrices:
    /// `sum_k (||M_k,off||_F^2 * r_eff(M_k,off)) / sum_k ||M_k,off||_F^2`.
    /// 100% B_32-invariant, bit-exact with GPU WMMA rank, and immune to tiny-sidecar rank spoofing.
    pub fn offdiag_eff_rank_max_masked(&self, mask: [bool; HT_K]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for k in 0..HT_K {
            if !mask[k] {
                continue;
            }
            let mk = &self.m[k];
            let mut moff = [0.0f64; HT_W * HT_W];
            let mut f2 = 0.0f64;
            for r in 0..HT_W {
                for c in 0..HT_W {
                    if r != c {
                        let v = mk[r * HT_W + c] as f64;
                        moff[r * HT_W + c] = v;
                        f2 += v * v;
                    }
                }
            }
            if f2 <= 1e-4 {
                continue;
            }
            let mut g2 = 0.0f64;
            for i in 0..HT_W {
                for j in 0..HT_W {
                    let mut acc = 0.0f64;
                    for r in 0..HT_W {
                        acc += moff[r * HT_W + i] * moff[r * HT_W + j];
                    }
                    g2 += acc * acc;
                }
            }
            if g2 > 1e-30 {
                let rk = (f2 * f2) / g2;
                num += f2 * rk;
                den += f2;
            }
        }
        if den > 1e-4 {
            (num / den) as f32
        } else {
            0.0
        }
    }

    /// `[weighted_offdiag_rk(M)/32, dom_act_obs_rk(M)/6, n_changed_M/K, max_drift_M]`
    pub fn ranks(&self) -> [f64; 4] {
        let mut dom_k = 0usize;
        let mut max_drift = -1.0f64;
        let mut changed = 0usize;
        for k in 0..HT_K {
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
        let mut act_obs = [0.0f32; HC_ACT_DIM * HC_OBS_DIM];
        for r in 0..HC_ACT_DIM {
            for c in 0..HC_OBS_DIM {
                act_obs[r * HC_OBS_DIM + c] = mk[(17 + r) * HT_W + c];
            }
        }
        let rk_m = self.offdiag_eff_rank_max() as f64;
        let act_rk = participation_rank_rows(&act_obs, 0, HC_ACT_DIM, HC_OBS_DIM);
        [rk_m, act_rk, changed as f64, max_drift.max(0.0)]
    }

    #[inline]
    fn dot_s7(&self, c: &[f32; 7], rew: f32, done: f32) -> f32 {
        let mut acc = 0.0f32;
        for i in 0..HT_NS {
            if c[i] != 0.0 {
                acc = c[i].mul_add(self.s[i], acc);
            }
        }
        if c[4] != 0.0 {
            acc = c[4].mul_add(rew, acc);
        }
        if c[5] != 0.0 {
            acc = c[5].mul_add(done, acc);
        }
        if c[6] != 0.0 {
            acc += c[6];
        }
        acc
    }

    #[inline]
    fn lin_v6(&self, c: &[f32; 7], i_vec: &[f32; HT_W], z_vec: &[f32; HT_W]) -> [f32; HT_W] {
        let mut out = [0.0f32; HT_W];
        if c[0] != 0.0 {
            for j in 0..HT_W {
                out[j] = c[0] * self.v[0][j];
            }
        }
        for k in 1..HT_NV {
            if c[k] != 0.0 {
                for j in 0..HT_W {
                    out[j] = c[k].mul_add(self.v[k][j], out[j]);
                }
            }
        }
        if c[4] != 0.0 {
            for j in 0..HT_W {
                out[j] = c[4].mul_add(i_vec[j], out[j]);
            }
        }
        if c[5] != 0.0 {
            for j in 0..HT_W {
                out[j] = c[5].mul_add(z_vec[j], out[j]);
            }
        }
        out
    }

    #[inline]
    fn lin_u3(&self, c: &[f32; 7]) -> [f32; HT_W] {
        let mut out = [c[2]; HT_W];
        for k in 0..HT_NU {
            if c[k] != 0.0 {
                for j in 0..HT_W {
                    out[j] = c[k].mul_add(self.u[k][j], out[j]);
                }
            }
        }
        out
    }

    #[inline]
    fn sr_f16_checked(x: f32, r13: u32, ov: &mut bool) -> f32 {
        if !x.is_finite() || x.abs() >= HT_F16_MAX {
            *ov = true;
            return 0.0;
        }
        sr_f32_to_f16(x, r13)
    }

    #[inline]
    fn acc_v4(&mut self, w: &[f32; 4], scale: f32, term: &[f32; HT_W], ov: &mut bool) {
        for d in 0..HT_NV {
            let wd = w[d] * scale;
            if !wd.is_finite() {
                *ov = true;
                continue;
            }
            if wd != 0.0 {
                for j in 0..HT_W {
                    let nv = wd.mul_add(term[j], self.v[d][j]);
                    if !nv.is_finite() {
                        *ov = true;
                    }
                    self.v[d][j] = nv;
                }
            }
        }
    }

    #[inline]
    fn acc_u2(&mut self, w: &[f32; 4], term: &[f32; HT_W], ov: &mut bool) {
        for d in 0..HT_NU {
            if w[d] != 0.0 {
                for j in 0..HT_W {
                    let nv = w[d].mul_add(term[j], self.u[d][j]);
                    if !nv.is_finite() {
                        *ov = true;
                    }
                    self.u[d][j] = nv;
                }
            }
        }
    }

    pub fn exec_one_op(
        &mut self,
        ins: &HtInstr,
        pc: usize,
        i_vec: &[f32; HT_W],
        z_vec: &[f32; HT_W],
        rew: f32,
        done: f32,
        write_ram: bool,
    ) -> bool {
        let mut ov = false;
        let m = ins.mode;
        match ins.op {
            OP_NOP => {}
            OP_S_ALG => match m {
                0 => {
                    let av = self.dot_s7(&ins.p, rew, done);
                    let bv = self.dot_s7(&ins.q, rew, done);
                    let prod = av * bv;
                    for d in 0..HT_NS {
                        if ins.w[d] != 0.0 {
                            let nv = ins.w[d].mul_add(prod, self.s[d]);
                            if !nv.is_finite() {
                                ov = true;
                            }
                            self.s[d] = nv;
                        }
                    }
                }
                1 => {
                    let av = self.dot_s7(&ins.p, rew, done);
                    let bv = self.dot_s7(&ins.q, rew, done);
                    let qv = safe_signed_div(av, bv, ins.c0);
                    for d in 0..HT_NS {
                        if ins.w[d] != 0.0 {
                            let nv = ins.w[d].mul_add(qv, self.s[d]);
                            if !nv.is_finite() {
                                ov = true;
                            }
                            self.s[d] = nv;
                        }
                    }
                }
                2 => {
                    let av = self.dot_s7(&ins.p, rew, done).abs();
                    for d in 0..HT_NS {
                        if ins.w[d] != 0.0 {
                            let nv = ins.w[d].mul_add(av, self.s[d]);
                            if !nv.is_finite() {
                                ov = true;
                            }
                            self.s[d] = nv;
                        }
                    }
                }
                _ => {
                    let gv = self.dot_s7(&ins.g, rew, done);
                    if !gv.is_finite() {
                        ov = true;
                    } else if gv != 0.0 {
                        for d in 0..HT_NS {
                            if ins.w[d] != 0.0 {
                                self.s[d] *= exp_damp_f32(ins.w[d] * gv);
                            }
                        }
                    }
                }
            },
            OP_V_LIN => {
                let gv = self.dot_s7(&ins.g, rew, done);
                if !gv.is_finite() {
                    ov = true;
                } else if gv != 0.0 {
                    if (m & 1) == 0 {
                        let x = self.lin_v6(&ins.p, i_vec, z_vec);
                        self.acc_v4(&ins.w, gv, &x, &mut ov);
                    } else {
                        for d in 0..HT_NV {
                            if ins.w[d] != 0.0 {
                                let dg = exp_damp_f32(ins.w[d] * gv);
                                for j in 0..HT_W {
                                    self.v[d][j] *= dg;
                                }
                            }
                        }
                    }
                }
            }
            OP_V_NL => {
                let mut x = self.lin_v6(&ins.p, i_vec, z_vec);
                let y = self.lin_v6(&ins.q, i_vec, z_vec);
                for j in 0..HT_W {
                    let yj = y[j];
                    let frac = if !yj.is_finite() {
                        ov = true;
                        0.0
                    } else if yj.abs() > 1e9 {
                        ins.c1
                    } else {
                        let y2 = yj * yj;
                        ins.c1.mul_add(y2, ins.c0) / (1.0 + y2)
                    };
                    x[j] *= frac;
                }
                self.acc_v4(&ins.w, 1.0, &x, &mut ov);
            }
            OP_U_ALG => match m {
                0 => {
                    let mut x = self.lin_v6(&ins.p, i_vec, z_vec);
                    let y = self.lin_v6(&ins.q, i_vec, z_vec);
                    for j in 0..HT_W {
                        x[j] *= y[j];
                    }
                    self.acc_u2(&ins.w, &x, &mut ov);
                }
                1 => {
                    let mut x = self.lin_v6(&ins.p, i_vec, z_vec);
                    for j in 0..HT_W {
                        x[j] = x[j].abs();
                    }
                    self.acc_u2(&ins.w, &x, &mut ov);
                }
                2 => {
                    let mut ua = self.lin_u3(&ins.p);
                    let ub = self.lin_u3(&ins.q);
                    for j in 0..HT_W {
                        ua[j] *= ub[j];
                    }
                    self.acc_u2(&ins.w, &ua, &mut ov);
                }
                _ => {
                    let gv = self.dot_s7(&ins.g, rew, done);
                    if !gv.is_finite() {
                        ov = true;
                    } else if gv != 0.0 {
                        for d in 0..HT_NU {
                            if ins.w[d] != 0.0 {
                                let dg = exp_damp_f32(ins.w[d] * gv);
                                for j in 0..HT_W {
                                    self.u[d][j] *= dg;
                                }
                            }
                        }
                    }
                }
            },
            OP_V_MOD => {
                let mut x = self.lin_v6(&ins.p, i_vec, z_vec);
                match m {
                    0 => {
                        let u = self.lin_u3(&ins.q);
                        for j in 0..HT_W {
                            x[j] *= u[j];
                        }
                        self.acc_v4(&ins.w, 1.0, &x, &mut ov);
                    }
                    1 => {
                        let u = self.lin_u3(&ins.q);
                        for j in 0..HT_W {
                            if !x[j].is_finite() || !u[j].is_finite() {
                                ov = true;
                            }
                            x[j] = safe_inv_sqrt(x[j], u[j], ins.c0);
                        }
                        self.acc_v4(&ins.w, 1.0, &x, &mut ov);
                    }
                    2 => {
                        let u = self.lin_u3(&ins.q);
                        for j in 0..HT_W {
                            if !x[j].is_finite() || !u[j].is_finite() {
                                ov = true;
                            }
                            x[j] = safe_u_div(x[j], u[j], ins.c0);
                        }
                        self.acc_v4(&ins.w, 1.0, &x, &mut ov);
                    }
                    _ => {
                        let mut mx = 0.0f32;
                        for j in 0..HT_W {
                            if !x[j].is_finite() {
                                ov = true;
                            }
                            mx = mx.max(x[j].abs());
                        }
                        if !ov && mx > 1e16 {
                            let mut ss = 0.0f32;
                            for j in 0..HT_W {
                                let s = x[j] * 1e-25;
                                ss = s.mul_add(s, ss);
                            }
                            let cs = ins.c0 * 1e-25;
                            let sc = 1.0 / cs.mul_add(cs, ss * (1.0 / 32.0)).sqrt();
                            for j in 0..HT_W {
                                x[j] *= 1e-25;
                            }
                            self.acc_v4(&ins.w, sc, &x, &mut ov);
                        } else if !ov && mx > 0.0 {
                            let mut ss = 0.0f32;
                            for j in 0..HT_W {
                                ss = x[j].mul_add(x[j], ss);
                            }
                            let sc = 1.0 / ins.c0.mul_add(ins.c0, ss * (1.0 / 32.0) + HT_ALG_EPS).sqrt();
                            self.acc_v4(&ins.w, sc, &x, &mut ov);
                        }
                    }
                }
            }
            OP_V_DOT => {
                let val = if (m & 1) == 0 {
                    let x = self.lin_v6(&ins.p, i_vec, z_vec);
                    let y = self.lin_v6(&ins.q, i_vec, z_vec);
                    let mut acc = 0.0f32;
                    for j in 0..HT_W {
                        acc = x[j].mul_add(y[j], acc);
                    }
                    acc * (1.0 / 32.0)
                } else {
                    let u = self.lin_u3(&ins.p);
                    let acc: f32 = u.iter().sum();
                    acc * (1.0 / 32.0)
                };
                for d in 0..HT_NS {
                    if ins.w[d] != 0.0 {
                        let nv = ins.w[d].mul_add(val, self.s[d]);
                        if !nv.is_finite() {
                            ov = true;
                        }
                        self.s[d] = nv;
                    }
                }
            }
            OP_M_READ => {
                let mk = (ins.m_src0 as usize) % HT_K;
                if m == 0 {
                    let wf = ins.q[0];
                    let wt = ins.q[1];
                    if wf != 0.0 || wt != 0.0 {
                        let x = self.lin_v6(&ins.p, i_vec, z_vec);
                        let mut out = [0.0f32; HT_W];
                        for r in 0..HT_W {
                            if wf != 0.0 {
                                let mut dr = 0.0f32;
                                for c in 0..HT_W {
                                    dr = self.m[mk][r * HT_W + c].mul_add(x[c], dr);
                                }
                                out[r] = wf.mul_add(dr, out[r]);
                            }
                            if wt != 0.0 {
                                let xr = wt * x[r];
                                for c in 0..HT_W {
                                    out[c] = xr.mul_add(self.m[mk][r * HT_W + c], out[c]);
                                }
                            }
                        }
                        self.acc_v4(&ins.w, 1.0, &out, &mut ov);
                    }
                } else if m == 1 {
                    let mut diag = [0.0f32; HT_W];
                    for r in 0..HT_W {
                        diag[r] = self.m[mk][r * HT_W + r];
                    }
                    self.acc_u2(&ins.w, &diag, &mut ov);
                } else {
                    let mut rmsq = [0.0f32; HT_W];
                    for r in 0..HT_W {
                        let mut ss = 0.0f32;
                        for c in 0..HT_W {
                            let v = self.m[mk][r * HT_W + c];
                            ss = v.mul_add(v, ss);
                        }
                        rmsq[r] = ss * (1.0 / 32.0);
                    }
                    self.acc_u2(&ins.w, &rmsq, &mut ov);
                }
            }
            OP_M_WRITE => {
                if !write_ram {
                    return false;
                }
                let md = (ins.m_dst as usize) % HT_K;
                let ms = (ins.m_src0 as usize) % HT_K;
                let r13 = ht_sr_r13(self.life_seed, self.steps_done, pc as u32);
                let gv = self.dot_s7(&ins.g, rew, done);
                if !gv.is_finite() {
                    return true;
                }
                if m == 0 {
                    let sc_out = if ins.w[0] != 0.0 && gv != 0.0 { ins.w[0] * gv } else { 0.0 };
                    let sc_mix = if ins.w[1] != 0.0 && gv != 0.0 { ins.w[1] * gv } else { 0.0 };
                    let darg = ins.w[3].mul_add(gv, ins.w[2]);
                    if !sc_out.is_finite() || !sc_mix.is_finite() || !darg.is_finite() {
                        return true;
                    }
                    let dg = if darg != 0.0 { exp_damp_f32(darg) } else { 1.0 };
                    if sc_out != 0.0 || sc_mix != 0.0 || dg < 1.0 {
                        let x = if sc_out != 0.0 {
                            self.lin_v6(&ins.p, i_vec, z_vec)
                        } else {
                            [0.0; HT_W]
                        };
                        let y = if sc_out != 0.0 {
                            self.lin_v6(&ins.q, i_vec, z_vec)
                        } else {
                            [0.0; HT_W]
                        };
                        let src_copy = if sc_mix != 0.0 { Some(self.m[ms]) } else { None };
                        for r in 0..HT_W {
                            let sr = if sc_out != 0.0 { sc_out * x[r] } else { 0.0 };
                            for c in 0..HT_W {
                                let idx = r * HT_W + c;
                                let mut v = dg * self.m[md][idx];
                                if let Some(ref sc) = src_copy {
                                    v = sc_mix.mul_add(sc[idx], v);
                                }
                                if sr != 0.0 {
                                    v = sr.mul_add(y[c], v);
                                }
                                self.m[md][idx] = Self::sr_f16_checked(v, r13, &mut ov);
                            }
                        }
                    }
                } else if m == 1 {
                    let sc = if ins.w[0] != 0.0 && gv != 0.0 { ins.w[0] * gv } else { 0.0 };
                    if !sc.is_finite() {
                        return true;
                    }
                    if sc != 0.0 {
                        let src_copy = self.m[ms];
                        for r in 0..HT_W {
                            for c in 0..HT_W {
                                let idx = r * HT_W + c;
                                self.m[md][idx] = Self::sr_f16_checked(
                                    sc.mul_add(src_copy[c * HT_W + r], self.m[md][idx]),
                                    r13,
                                    &mut ov,
                                );
                            }
                        }
                    }
                } else {
                    let sc = if ins.w[0] != 0.0 && gv != 0.0 { ins.w[0] * gv } else { 0.0 };
                    if !sc.is_finite() {
                        return true;
                    }
                    if sc != 0.0 {
                        let u = self.lin_u3(&ins.p);
                        if ins.c0 >= 0.0 {
                            for r in 0..HT_W {
                                let idx = r * HT_W + r;
                                self.m[md][idx] =
                                    Self::sr_f16_checked(self.m[md][idx] + sc * u[r], r13, &mut ov);
                            }
                        } else {
                            for r in 0..HT_W {
                                let arg = sc * u[r];
                                if !arg.is_finite() {
                                    return true;
                                }
                                let dg = exp_damp_f32(arg);
                                for c in 0..HT_W {
                                    let idx = r * HT_W + c;
                                    self.m[md][idx] = Self::sr_f16_checked(dg * self.m[md][idx], r13, &mut ov);
                                }
                            }
                        }
                    }
                }
            }
            OP_M_MUL => {
                if !write_ram {
                    return false;
                }
                let md = (ins.m_dst as usize) % HT_K;
                let ma = (ins.m_src0 as usize) % HT_K;
                let mb = (ins.m_src1 as usize) % HT_K;
                let ta = (m & 1) != 0;
                let tb = (m & 2) != 0;
                let gv = self.dot_s7(&ins.g, rew, done);
                let sc = if ins.w[0] != 0.0 && gv != 0.0 { ins.w[0] * gv } else { 0.0 };
                if !sc.is_finite() {
                    return true;
                }
                if sc != 0.0 {
                    let r13 = ht_sr_r13(self.life_seed, self.steps_done, pc as u32);
                    let a = self.m[ma];
                    let b = self.m[mb];
                    let d_old = self.m[md];
                    for r in 0..HT_W {
                        for c in 0..HT_W {
                            let mut acc = 0.0f32;
                            for k in 0..HT_W {
                                let av = if ta { a[k * HT_W + r] } else { a[r * HT_W + k] };
                                let bv = if tb { b[c * HT_W + k] } else { b[k * HT_W + c] };
                                acc = av.mul_add(bv, acc);
                            }
                            self.m[md][r * HT_W + c] = Self::sr_f16_checked(
                                sc.mul_add(acc, d_old[r * HT_W + c]),
                                r13,
                                &mut ov,
                            );
                        }
                    }
                }
            }
            _ => {}
        }
        ov
    }

    pub fn step_ex(
        &mut self,
        genome: &HtGenome,
        obs: &[f32; HC_OBS_DIM],
        rew_raw: f32,
        done_pulse: f32,
        write_ram: bool,
        clear_vs: bool,
        zero_obs: bool,
        zero_z: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        let mut i_vec = [0.0f32; HT_W];
        if !zero_obs {
            let n_prev = self.obs_count;
            let n_new = n_prev + 1.0;
            let inv_n = 1.0 / n_new;
            for i in 0..HC_OBS_DIM {
                let x = obs[i];
                let delta = x - self.obs_mean[i];
                let m_new = delta.mul_add(inv_n, self.obs_mean[i]);
                let delta2 = x - m_new;
                let v_new = (self.obs_var[i].mul_add(n_prev, delta * delta2) * inv_n).max(0.0);
                self.obs_mean[i] = m_new;
                self.obs_var[i] = v_new;
                i_vec[i] = (x - m_new) / (v_new + HT_RMS_EPS).sqrt();
            }
            self.obs_count = n_new;
        }
        for k in 0..HC_ACT_DIM {
            i_vec[17 + k] = self.prev_act[k];
        }
        i_vec[23] = 1.0;

        let z_vec = if zero_z {
            [0.0f32; HT_W]
        } else {
            fill_step_z32(self.life_seed, self.steps_done)
        };

        let kv = genome.keep_v();
        let ks = genome.keep_s();
        let ku = genome.keep_u();
        let km = genome.keep_m();
        for d in 0..HT_NV {
            if kv[d] < 1.0 {
                for j in 0..HT_W {
                    self.v[d][j] *= kv[d];
                }
            }
        }
        for d in 0..HT_NS {
            if ks[d] < 1.0 {
                self.s[d] *= ks[d];
            }
        }
        for d in 0..HT_NU {
            if ku[d] < 1.0 {
                for j in 0..HT_W {
                    self.u[d][j] *= ku[d];
                }
            }
        }
        if write_ram {
            for k in 0..HT_K {
                if km[k] < 1.0 {
                    let r13 = ht_sr_r13(self.life_seed, self.steps_done, 250 + k as u32);
                    for cell in self.m[k].iter_mut() {
                        *cell = sr_f32_to_f16(km[k] * (*cell), r13);
                    }
                }
            }
        }

        let mut step_ov = false;
        for (pc, ins) in genome.ops.iter().take(HT_MAX_OPS).enumerate() {
            if step_ov {
                break;
            }
            if self.exec_one_op(ins, pc, &i_vec, &z_vec, rew_raw, done_pulse, write_ram) {
                step_ov = true;
            }
        }

        self.steps_done += 1;
        if step_ov || !self.s.iter().all(|v| v.is_finite()) {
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
        if clear_vs {
            self.v = [[0.0; HT_W]; HT_NV];
            self.u = [[0.0; HT_W]; HT_NU];
            self.s = [0.0; HT_NS];
            self.prev_act = [0.0; HC_ACT_DIM];
        } else {
            self.prev_act = act;
        }
        Some(act)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HtEvalMode {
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
    static TL_HT_ENV: RefCell<Option<(usize, HcEnv)>> = const { RefCell::new(None) };
}

pub fn eval_ht32_real_mujoco_seeded(
    model: &Arc<HcModel>,
    genome: &HtGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    ep_len: usize,
    mode: HtEvalMode,
) -> (Vec<f64>, [f64; 4], [f64; 4], f32) {
    let model_ptr = Arc::as_ptr(model) as usize;
    TL_HT_ENV.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().map(|(p, _)| *p) != Some(model_ptr) {
            *slot = Some((model_ptr, HcEnv::new(Arc::clone(model))));
        }
        let env = &mut slot.as_mut().unwrap().1;
        let mut st = HtState::new(life_seed);
        let mut diverged = false;
        let mut ep_returns = Vec::with_capacity(resets.len());
        let mut prev_rew = 0.0f64;
        for (ep, rn) in resets.iter().enumerate() {
            if ep > 0 && mode == HtEvalMode::ResetEachEpisode {
                st.reset(life_seed);
                prev_rew = 0.0;
                diverged = false;
            }
            if diverged {
                ep_returns.push(HT_DIV_PENALTY as f64);
                continue;
            }
            let write_ram = !matches!(
                mode,
                HtEvalMode::FreezeRam | HtEvalMode::ZeroRam | HtEvalMode::FreezeAllState
            ) && !(mode == HtEvalMode::FreezeRamAfterEp1 && ep >= 1);
            let clear_vs = matches!(mode, HtEvalMode::ZeroRam | HtEvalMode::FreezeAllState);
            let zero_z = mode == HtEvalMode::FreezeAllState;
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;
            for step in 0..ep_len {
                let has_rew = step > 0 || (ep > 0 && mode != HtEvalMode::ResetEachEpisode);
                let eff_rew = if !has_rew {
                    0.0f32
                } else {
                    match mode {
                        HtEvalMode::ZeroReward => 0.0f32,
                        HtEvalMode::NegatedReward => -(prev_rew as f32),
                        _ => prev_rew as f32,
                    }
                };
                let mut obs_f = [0.0f32; HC_OBS_DIM];
                if mode != HtEvalMode::ZeroObs {
                    for i in 0..HC_OBS_DIM {
                        obs_f[i] = obs_d[i] as f32;
                    }
                }
                let Some(act_f) = st.step_ex(
                    genome,
                    &obs_f,
                    eff_rew,
                    done_pulse,
                    write_ram,
                    clear_vs,
                    mode == HtEvalMode::ZeroObs,
                    zero_z,
                ) else {
                    diverged = true;
                    ep_ret = HT_DIV_PENALTY as f64;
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
                    ep_ret = HT_DIV_PENALTY as f64;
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
pub struct HtAuditReport {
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
    pub final_norms: [f64; 4],
    pub final_ranks: [f64; 4],
}

pub fn audit_ht32_on_real_mujoco(
    model: &Arc<HcModel>,
    genome: &HtGenome,
    resets_per_life: &[Vec<ResetNoise>],
    life_seeds: &[u64],
    ep_len: usize,
    run_ablations: bool,
) -> HtAuditReport {
    let n_lives = resets_per_life.len().max(1);
    let n_eps = resets_per_life[0].len().max(1);
    let modes: &[HtEvalMode] = if run_ablations {
        &[
            HtEvalMode::Normal,
            HtEvalMode::FreezeAllState,
            HtEvalMode::FreezeRam,
            HtEvalMode::FreezeRamAfterEp1,
            HtEvalMode::ZeroRam,
            HtEvalMode::ZeroReward,
            HtEvalMode::NegatedReward,
            HtEvalMode::ResetEachEpisode,
            HtEvalMode::ZeroObs,
        ]
    } else {
        &[HtEvalMode::Normal]
    };

    let jobs: Vec<(usize, usize)> = (0..modes.len())
        .flat_map(|mi| (0..n_lives).map(move |li| (mi, li)))
        .collect();
    let results: Vec<(usize, Vec<f64>, [f64; 4], [f64; 4])> = jobs
        .par_iter()
        .map(|&(mi, li)| {
            let (eps, norms, ranks, _) = eval_ht32_real_mujoco_seeded(
                model,
                genome,
                &resets_per_life[li],
                life_seeds[li],
                ep_len,
                modes[mi],
            );
            (mi, eps, norms, ranks)
        })
        .collect();

    let mut per_mode: Vec<Vec<Vec<f64>>> = vec![Vec::new(); modes.len()];
    let mut final_norms = [0.0f64; 4];
    let mut final_ranks = [0.0f64; 4];
    for (mi, eps, norms, ranks) in results {
        if mi == 0 {
            for k in 0..4 {
                final_norms[k] += norms[k] / n_lives as f64;
                final_ranks[k] += ranks[k] / n_lives as f64;
            }
        }
        per_mode[mi].push(eps);
    }

    let mean_ep = |runs: &[Vec<f64>], idx: usize| -> f64 {
        runs.iter().map(|r| r[idx]).sum::<f64>() / runs.len().max(1) as f64
    };
    let mean_range = |runs: &[Vec<f64>], start: usize| -> f64 {
        let s = start.min(n_eps.saturating_sub(1));
        let cnt = (n_eps - s).max(1) as f64;
        runs.iter()
            .map(|r| r[s..].iter().sum::<f64>() / cnt)
            .sum::<f64>()
            / runs.len().max(1) as f64
    };

    let norm_runs = &per_mode[0];
    let mean_return = mean_range(norm_runs, 0);
    let post_ep1_return = mean_range(norm_runs, if n_eps > 1 { 1 } else { 0 });
    let late_return = mean_range(norm_runs, n_eps.saturating_sub(3));
    let ep1 = mean_ep(norm_runs, 0);
    let ep5 = mean_ep(norm_runs, 4.min(n_eps - 1));
    let ep_last = mean_ep(norm_runs, n_eps - 1);

    let (fa, fr, fe1, zr, tg, ra, or, ma, og) = if run_ablations {
        let fa_v = mean_ep(&per_mode[1], n_eps - 1);
        let fr_v = mean_ep(&per_mode[2], n_eps - 1);
        let fe1_v = mean_ep(&per_mode[3], n_eps - 1);
        let zr_v = mean_ep(&per_mode[4], n_eps - 1);
        (
            fa_v,
            fr_v,
            fe1_v,
            zr_v,
            fe1_v - zr_v,
            post_ep1_return - mean_range(&per_mode[5], if n_eps > 1 { 1 } else { 0 }),
            post_ep1_return - mean_range(&per_mode[6], if n_eps > 1 { 1 } else { 0 }),
            ep_last - mean_ep(&per_mode[7], n_eps - 1),
            post_ep1_return - mean_range(&per_mode[8], if n_eps > 1 { 1 } else { 0 }),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    HtAuditReport {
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
// Bare-Metal RDNA 4 (`gfx1201`) Native-WMMA L3-Resident Evaluator (`HyperTensor-32`)
// ============================================================================

const HC_HA32_FULL_SRC: &str = include_str!("../kernels/hc_ha32.hip");
const HC_HT32_VM_SRC: &str = include_str!("../kernels/hc_ht32_vm.hip");

fn build_ht32_hip_source() -> String {
    let start = HC_HA32_FULL_SRC
        .find("__constant__ float C_MASS[7]")
        .expect("ART-v4 physics prefix start not found in hc_ha32.hip");
    let end = HC_HA32_FULL_SRC
        .find("// HyperAlgebra-32 (`v17`) Register & Native RDNA 4")
        .expect("ART-v4 physics prefix end not found in hc_ha32.hip");
    let art4_prefix = &HC_HA32_FULL_SRC[start..end];
    let header = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
#define HA_ALG_EPS 1e-12f
#define HA_F32_MAX 3.402823466e38f
#define HA_F16_MAX 65504.0f
"#;
    let mut out = String::with_capacity(header.len() + art4_prefix.len() + HC_HT32_VM_SRC.len() + 64);
    out.push_str(header);
    out.push_str(art4_prefix);
    out.push('\n');
    out.push_str(HC_HT32_VM_SRC);
    out
}

pub struct HipHt32Evaluator {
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

impl HipHt32Evaluator {
    pub fn new(
        max_orgs: usize,
        max_lives: usize,
        max_eps: usize,
        max_reset_slots: usize,
        arch: &str,
    ) -> Result<Self, String> {
        hip_init_device(0)?;
        let src = build_ht32_hip_source();
        let module = HipModule::compile_and_load(&src, "hc_ht32.hip", arch)?;
        let k_evolve = module.get_function("hc_ht32_evolve_kernel")?;
        let k_ablation = module.get_function("hc_ht32_ablation_kernel")?;
        let stream = HipStream::new()?;

        let max_waves = max_lives.div_ceil(32).max(1);
        let l3_waves = max_waves.min(HT_L3_CHUNK_WAVES);
        let nonmat_u32s = l3_waves * HT_NONMAT_U4_PER_LIFE * 32 * 4;
        let mat_u32s = l3_waves * HT_K * 32 * HT_MU4 * 4;
        let reset_cap = max_reset_slots.max(1) * max_eps.max(1) * 9;
        let prog_u32s = max_orgs * HT_PROG_U32;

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
        pop: &[HtGenome],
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

        let stride_u32 = HT_PROG_U32;
        let waves_per_org = lives_per_org / 32;
        let total_waves = b_lives / 32;
        let pack_stats: Vec<(i32, usize, usize)> = self.h_prog[..n_orgs * stride_u32]
            .par_chunks_mut(stride_u32)
            .zip(pop.par_iter())
            .map(|(dst, g)| g.pack_into_ex(dst, true))
            .collect();
        let mut wave_costs: Vec<(usize, usize, i32)> = Vec::with_capacity(total_waves);
        for (i, &(n, k_live, live_mat_cost)) in pack_stats.iter().enumerate() {
            self.h_nops[i] = n;
            let cost = live_mat_cost + (n as usize);
            for w in 0..waves_per_org {
                wave_costs.push((cost, k_live, (i * waves_per_org + w) as i32));
            }
        }
        // Strictly descending heavy-first order (NO cross-chunk interleaving!):
        // Chunk 0 groups all heavy waves together (1 outlier tail, hidden by 256 persistent
        // L3-resident slots); subsequent light chunks finish rapidly with zero tail doubling.
        wave_costs.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (rank, &(_, _, wid)) in wave_costs.iter().enumerate() {
            self.h_wave_order[rank] = wid;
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

        // Adaptive contiguous chunking + full 8-wave/CU L3-budgeted persistent grid:
        // Runs all waves in 1 launch at full speed while launch time <= 5.5s, and
        // automatically steps chunk_cap down (1024 -> 640 -> 512 -> 384 -> 256) whenever
        // a launch exceeds 5.5s so no single kernel ever nears Linux amdgpu's 10s TDR.
        let chunk_cap = self.max_waves_per_launch.clamp(256, total_waves.max(256));
        let mut max_chunk_sec = 0.0f64;
        let mut chunk_start = 0usize;
        while chunk_start < total_waves {
            let chunk_waves = (total_waves - chunk_start).min(chunk_cap);
            self.d_wave_order.copy_prefix_from_slice(
                &self.h_wave_order[chunk_start..chunk_start + chunk_waves],
            )?;
            self.d_work_idx.copy_prefix_from_slice(&zero_idx)?;

            let chunk_k_sum: usize = wave_costs[chunk_start..chunk_start + chunk_waves]
                .iter()
                .map(|x| x.1)
                .sum();
            let chunk_avg_k = chunk_k_sum as f64 / chunk_waves.max(1) as f64;
            let bytes_per_wave = (HT_NONMAT_U4_PER_LIFE as f64) * 512.0 + chunk_avg_k * 65536.0;
            let l3_budget = 58.0 * 1024.0 * 1024.0;
            let max_l3_slots =
                ((l3_budget / bytes_per_wave).floor() as usize).clamp(128, HT_L3_CHUNK_WAVES);
            let n_slots = chunk_waves.min(((max_l3_slots / 64).max(2) * 64).min(HT_L3_CHUNK_WAVES));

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
            let t_chunk = std::time::Instant::now();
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
            max_chunk_sec = max_chunk_sec.max(t_chunk.elapsed().as_secs_f64());
            chunk_start += chunk_waves;
        }
        if total_waves > 256 {
            if max_chunk_sec > 5.5 && self.max_waves_per_launch > 256 {
                let next_cap = if self.max_waves_per_launch > 640 {
                    640
                } else {
                    (self.max_waves_per_launch - 128).max(256)
                };
                self.max_waves_per_launch = next_cap;
            } else if max_chunk_sec < 2.2 && self.max_waves_per_launch < total_waves {
                self.max_waves_per_launch = (self.max_waves_per_launch + 128).min(total_waves);
            }
        }

        let out_n = b_lives * eps;
        let raw_rets = self.d_out_rets.copy_to_vec()?;
        let raw_rks = self.d_out_ranks.copy_to_vec()?;
        self.h_out_rets[..out_n].copy_from_slice(&raw_rets[..out_n]);
        self.h_out_ranks[..b_lives].copy_from_slice(&raw_rks[..b_lives]);
        Ok((&self.h_out_rets[..out_n], &self.h_out_ranks[..b_lives]))
    }

    pub fn eval_population_mode(
        &mut self,
        pop: &[HtGenome],
        resets: &[ResetNoise],
        life_seed: u64,
        ep_len: usize,
        pgs_iters: usize,
        mode: HtEvalMode,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>), String> {
        let n_orgs = pop.len();
        let eps = resets.len();
        assert!(n_orgs <= self.max_orgs && n_orgs <= self.max_lives && eps <= self.max_eps);
        let total_waves = n_orgs.div_ceil(32);

        let stride_u32 = HT_PROG_U32;
        for (i, g) in pop.iter().enumerate() {
            let (n, _, _) =
                g.pack_into_ex(&mut self.h_prog[i * stride_u32..(i + 1) * stride_u32], true);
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
            let chunk = (total_waves - wave_off).min(HT_L3_CHUNK_WAVES);
            let mut c_off = wave_off as i32;
            let mut ab_params: [*mut c_void; 17] = [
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
                &mut c_off as *mut _ as *mut c_void,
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
                    &mut ab_params,
                )?;
            }
            wave_off += chunk;
        }
        self.stream.sync()?;

        let raw_rets = self.d_out_rets.copy_to_vec()?;
        let raw_rks = self.d_out_ranks.copy_to_vec()?;
        let mut out_rets = Vec::with_capacity(n_orgs);
        for i in 0..n_orgs {
            out_rets.push(raw_rets[i * eps..(i + 1) * eps].to_vec());
        }
        Ok((out_rets, raw_rks[..n_orgs].to_vec()))
    }
}

// ============================================================================
// Pure Linear-Algebra 4×4 Archive (`offdiag r_eff(M) × parsimony`, PostEp1, --elite 0)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct HtArchiveConfig {
    pub cells_per_niche: usize,
    pub rank_temp: f64,
    pub cross_niche_p: f64,
    pub hgt_p: f64,
}

#[derive(Clone, Debug)]
pub struct HtGenStats {
    pub best_idx: usize,
    pub best_post_ep1: f64,
    pub best_ep1: f64,
    pub best_ep_last: f64,
    pub top10_post_ep1: f64,
    pub median_post_ep1: f64,
    pub div_frac: f64,
    pub occupied_niches: usize,
    pub row_counts: [usize; 4],
    pub row_best_score: [f64; 4],
    pub row_best_idx: [Option<usize>; 4],
    pub mean_eff_rank: f64,
    pub max_eff_rank: f64,
    pub pop_mean_len: f64,
    pub pop_mean_mat_ops: f64,
}

#[inline]
pub fn ht_rank_bin(eff_rank: f64) -> usize {
    if eff_rank <= 1e-6 {
        0
    } else if eff_rank < 1.5 {
        1
    } else if eff_rank < 3.0 {
        2
    } else {
        3
    }
}

#[inline]
pub fn ht_len_bin(n_ops: usize) -> usize {
    if n_ops <= 8 {
        0
    } else if n_ops <= 16 {
        1
    } else if n_ops <= 32 {
        2
    } else {
        3
    }
}

#[inline]
fn ht_niche_idx(eff_rank: f64, n_ops: usize) -> usize {
    ht_rank_bin(eff_rank) * 4 + ht_len_bin(n_ops)
}

fn select_rank_idx<R: Rng>(
    bucket: &[usize],
    cap: usize,
    rank_temp: f64,
    rng: &mut R,
) -> usize {
    let n = bucket.len();
    if n <= 1 {
        return bucket[0];
    }
    // 5% full-support uniform exploration reserve, 95% exponential rank exp(-r / (rank_temp * min(n, cap)))
    if rng.gen::<f64>() < 0.05 {
        return bucket[rng.gen_range(0..n)];
    }
    let eff_n = n.min(cap.max(1));
    let scale = (eff_n as f64 * rank_temp.clamp(0.03, 0.50)).max(1.5);
    let mut weights = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for r in 0..n {
        let w = (-(r as f64) / scale).exp();
        weights.push(w);
        sum += w;
    }
    let mut draw = rng.gen::<f64>() * sum;
    for (r, &w) in weights.iter().enumerate() {
        draw -= w;
        if draw <= 0.0 {
            return bucket[r];
        }
    }
    bucket[n - 1]
}

pub fn evolve_ht32_archive_gen(
    pop: &[HtGenome],
    flat_rets: &[f32],
    life_ranks: &[f32],
    lives_per_org: usize,
    episodes: usize,
    cfg: &HtArchiveConfig,
    seed: u64,
    gen: usize,
) -> (Vec<HtGenome>, HtGenStats) {
    let n_orgs = pop.len();
    assert_eq!(flat_rets.len(), n_orgs * lives_per_org * episodes);
    assert_eq!(life_ranks.len(), n_orgs * lives_per_org);

    let post_start = if episodes > 1 { 1 } else { 0 };
    let post_cnt = (episodes - post_start).max(1) as f64;

    let mut scores = vec![HT_DIV_PENALTY as f64; n_orgs];
    let mut ep1s = vec![HT_DIV_PENALTY as f64; n_orgs];
    let mut eplasts = vec![HT_DIV_PENALTY as f64; n_orgs];
    let mut eff_ranks = vec![0.0f64; n_orgs];
    let mut div_lives = 0usize;

    for i in 0..n_orgs {
        let mut sum_post = 0.0f64;
        let mut sum_ep1 = 0.0f64;
        let mut sum_last = 0.0f64;
        let mut sum_rk = 0.0f64;
        let mut ok_lives = 0usize;
        for l in 0..lives_per_org {
            let lid = i * lives_per_org + l;
            let base = lid * episodes;
            let ep_slice = &flat_rets[base..base + episodes];
            let last_v = ep_slice[episodes - 1] as f64;
            if !last_v.is_finite() || last_v <= HT_DIV_THRESHOLD as f64 {
                div_lives += 1;
                sum_post += HT_DIV_PENALTY as f64;
                sum_ep1 += HT_DIV_PENALTY as f64;
                sum_last += HT_DIV_PENALTY as f64;
            } else {
                ok_lives += 1;
                let mut p_s = 0.0f64;
                for &v in &ep_slice[post_start..] {
                    p_s += v as f64;
                }
                sum_post += p_s / post_cnt;
                sum_ep1 += ep_slice[0] as f64;
                sum_last += last_v;
                sum_rk += life_ranks[lid] as f64;
            }
        }
        scores[i] = sum_post / lives_per_org as f64;
        ep1s[i] = sum_ep1 / lives_per_org as f64;
        eplasts[i] = sum_last / lives_per_org as f64;
        eff_ranks[i] = if ok_lives > 0 {
            sum_rk / ok_lives as f64
        } else {
            0.0
        };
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

    let mut all_order: Vec<usize> = (0..n_orgs).collect();
    all_order.sort_by(cmp_org);
    let best_idx = all_order[0];
    let top_k = (n_orgs / 10).max(1);
    let top10_post_ep1 = all_order[..top_k].iter().map(|&i| scores[i]).sum::<f64>() / top_k as f64;
    let median_post_ep1 = scores[all_order[n_orgs / 2]];

    let mut buckets: [Vec<usize>; 16] = Default::default();
    let mut row_counts = [0usize; 4];
    let mut row_best_score = [f64::NEG_INFINITY; 4];
    let mut row_best_idx = [None; 4];
    for i in 0..n_orgs {
        let rb = ht_rank_bin(eff_ranks[i]);
        let ni = ht_niche_idx(eff_ranks[i], pop[i].ops.len());
        buckets[ni].push(i);
        row_counts[rb] += 1;
        if scores[i] > row_best_score[rb] {
            row_best_score[rb] = scores[i];
            row_best_idx[rb] = Some(i);
        }
    }
    for b in buckets.iter_mut() {
        b.sort_by(cmp_org);
    }
    let occupied_niches = buckets.iter().filter(|b| !b.is_empty()).count();
    let mean_eff_rank = eff_ranks.iter().sum::<f64>() / n_orgs as f64;
    let max_eff_rank = eff_ranks.iter().copied().fold(0.0f64, f64::max);
    let pop_mean_len = pop.iter().map(|g| g.ops.len() as f64).sum::<f64>() / n_orgs as f64;
    let pop_mean_mat_ops =
        pop.iter().map(|g| g.mat_op_count() as f64).sum::<f64>() / n_orgs as f64;

    let stats = HtGenStats {
        best_idx,
        best_post_ep1: scores[best_idx],
        best_ep1: ep1s[best_idx],
        best_ep_last: eplasts[best_idx],
        top10_post_ep1,
        median_post_ep1,
        div_frac: div_lives as f64 / (n_orgs * lives_per_org) as f64,
        occupied_niches,
        row_counts,
        row_best_score,
        row_best_idx,
        mean_eff_rank,
        max_eff_rank,
        pop_mean_len,
        pop_mean_mat_ops,
    };

    // Pure --elite 0 archive breeding: 16 niches x cells_per_niche
    let mut next_pop = Vec::with_capacity(n_orgs);
    for ni in 0..16 {
        let r = ni / 4;
        let c = ni % 4;
        let mut adj: Vec<usize> = Vec::with_capacity(4);
        if r > 0 {
            adj.push((r - 1) * 4 + c);
        }
        if r < 3 {
            adj.push((r + 1) * 4 + c);
        }
        if c > 0 {
            adj.push(r * 4 + (c - 1));
        }
        if c < 3 {
            adj.push(r * 4 + (c + 1));
        }
        let non_empty_adj: Vec<usize> = adj.into_iter().filter(|&a| !buckets[a].is_empty()).collect();

        for slot in 0..cfg.cells_per_niche {
            let child_idx = ni * cfg.cells_per_niche + slot;
            if child_idx >= n_orgs {
                break;
            }
            let cseed = (1u64 << 63)
                ^ seed.wrapping_mul(0xD6E8_FEB8_6659_FD93)
                ^ ((gen as u64) << 24)
                ^ (child_idx as u64);
            let mut rng = stream_rng(cseed, 0);

            // Stationary 10% random immigration (Grefenstette 1992): prevents dead-zone plateau traps
            // without any fitness threshold or domain prior, while keeping 90% pure archive breeding.
            if rng.gen::<f64>() < 0.10 {
                let n_ops = 4 + rng.gen_range(0..5);
                let w_std = [0.03f32, 0.08, 0.16, 0.30][rng.gen_range(0..4)];
                let iseed = splitmix64(cseed ^ 0x517C_C1B7_2722_0A95);
                next_pop.push(HtGenome::random_founder(iseed, n_ops, w_std));
                continue;
            }

            let parent_idx = if !buckets[ni].is_empty()
                && (non_empty_adj.is_empty() || rng.gen::<f64>() >= cfg.cross_niche_p)
            {
                select_rank_idx(&buckets[ni], cfg.cells_per_niche, cfg.rank_temp, &mut rng)
            } else if !non_empty_adj.is_empty() {
                let ani = non_empty_adj[rng.gen_range(0..non_empty_adj.len())];
                select_rank_idx(&buckets[ani], cfg.cells_per_niche, cfg.rank_temp, &mut rng)
            } else {
                select_rank_idx(&all_order, cfg.cells_per_niche, cfg.rank_temp, &mut rng)
            };

            let child = if rng.gen::<f64>() < cfg.hgt_p {
                let p2 = if rng.gen::<bool>() {
                    select_rank_idx(&all_order, cfg.cells_per_niche, cfg.rank_temp, &mut rng)
                } else {
                    let non_empty: Vec<usize> =
                        (0..16).filter(|&b| !buckets[b].is_empty()).collect();
                    let bni = non_empty[rng.gen_range(0..non_empty.len())];
                    select_rank_idx(&buckets[bni], cfg.cells_per_niche, cfg.rank_temp, &mut rng)
                };
                if p2 != parent_idx && scores[p2] > 0.0 {
                    pop[parent_idx].hgt_graft(&pop[p2], &mut rng)
                } else {
                    pop[parent_idx].mutate(&mut rng)
                }
            } else {
                pop[parent_idx].mutate(&mut rng)
            };
            next_pop.push(child);
        }
    }
    while next_pop.len() < n_orgs {
        let cseed = (1u64 << 62) ^ seed ^ ((gen as u64) << 24) ^ (next_pop.len() as u64);
        let mut rng = stream_rng(cseed, 0);
        let p = select_rank_idx(&all_order, cfg.cells_per_niche, cfg.rank_temp, &mut rng);
        next_pop.push(pop[p].mutate(&mut rng));
    }
    (next_pop, stats)
}

// ============================================================================
// 4-Island Spatial Torus Evolution (`16×32 = 512` orgs, 100% compute on live lineages,
// 1 single L3-resident GPU launch, --elite 0, zero HGT bloat)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HtFitnessMode {
    /// Strictly positive logarithmic episode ramp `w_e = ln(e + 2)` (same as `hc_tcpu_v6`).
    LogEp,
    /// Post-episode-1 mean `mean(ep2..epN)`.
    PostEp1,
    /// Uniform mean across all episodes `mean(ep1..epN)`.
    MeanEp,
}

#[derive(Clone, Copy, Debug)]
pub struct HtSpatialConfig {
    pub grid_h: usize,
    pub grid_w: usize,
    pub radius: usize,
    pub rank_temp: f64,
    pub crossover_p: f64,
}

#[derive(Clone, Debug)]
pub struct HtSpatialGenStats {
    pub best_idx: usize,
    pub best_mean: f64,
    pub best_post1: f64,
    pub best_ep1: f64,
    pub best_ep_last: f64,
    pub top10_mean: f64,
    pub median_mean: f64,
    pub div_frac: f64,
    pub spatial_diversity: f64,
    pub mean_eff_rank: f64,
    pub max_eff_rank: f64,
    pub pop_mean_len: f64,
    pub pop_mean_mat_ops: f64,
    pub best_multirank_idx: Option<usize>,
    pub best_multirank_mean: f64,
}

pub fn evolve_ht32_spatial_gen(
    pop: &[HtGenome],
    flat_rets: &[f32],
    life_ranks: &[f32],
    lives_per_org: usize,
    episodes: usize,
    cfg: &HtSpatialConfig,
    fitness_mode: HtFitnessMode,
    seed: u64,
    gen: usize,
) -> (Vec<HtGenome>, HtSpatialGenStats) {
    let n = pop.len();
    assert_eq!(n, cfg.grid_h * cfg.grid_w);
    assert_eq!(flat_rets.len(), n * lives_per_org * episodes);
    assert_eq!(life_ranks.len(), n * lives_per_org);

    let mut ep_weights = vec![0.0f64; episodes];
    match fitness_mode {
        HtFitnessMode::LogEp => {
            let mut sum_w = 0.0f64;
            for e in 0..episodes {
                let w = ((e + 2) as f64).ln();
                ep_weights[e] = w;
                sum_w += w;
            }
            for w in &mut ep_weights {
                *w /= sum_w.max(1e-12);
            }
        }
        HtFitnessMode::PostEp1 => {
            let start = if episodes > 1 { 1 } else { 0 };
            let inv = 1.0 / ((episodes - start).max(1) as f64);
            for e in start..episodes {
                ep_weights[e] = inv;
            }
        }
        HtFitnessMode::MeanEp => {
            let inv = 1.0 / (episodes.max(1) as f64);
            for w in &mut ep_weights {
                *w = inv;
            }
        }
    }

    let post_start = if episodes > 1 { 1 } else { 0 };
    let post_cnt = (episodes - post_start).max(1) as f64;
    let inv_eps = 1.0 / (episodes.max(1) as f64);

    let mut scores = vec![HT_DIV_PENALTY as f64; n];
    let mut means = vec![HT_DIV_PENALTY as f64; n];
    let mut post1s = vec![HT_DIV_PENALTY as f64; n];
    let mut ep1s = vec![HT_DIV_PENALTY as f64; n];
    let mut eplasts = vec![HT_DIV_PENALTY as f64; n];
    let mut eff_ranks = vec![0.0f64; n];
    let mut div_lives = 0usize;

    for i in 0..n {
        let mut sum_fit = 0.0f64;
        let mut sum_mean = 0.0f64;
        let mut sum_post = 0.0f64;
        let mut sum_ep1 = 0.0f64;
        let mut sum_last = 0.0f64;
        let mut sum_rk = 0.0f64;
        let mut ok_lives = 0usize;
        for l in 0..lives_per_org {
            let lid = i * lives_per_org + l;
            let base = lid * episodes;
            let ep_slice = &flat_rets[base..base + episodes];
            let last_v = ep_slice[episodes - 1] as f64;
            if !last_v.is_finite() || last_v <= HT_DIV_THRESHOLD as f64 {
                div_lives += 1;
                sum_fit += HT_DIV_PENALTY as f64;
                sum_mean += HT_DIV_PENALTY as f64;
                sum_post += HT_DIV_PENALTY as f64;
                sum_ep1 += HT_DIV_PENALTY as f64;
                sum_last += HT_DIV_PENALTY as f64;
            } else {
                ok_lives += 1;
                let mut f_l = 0.0f64;
                let mut m_l = 0.0f64;
                let mut p_l = 0.0f64;
                for e in 0..episodes {
                    let v = ep_slice[e] as f64;
                    let safe = if v.is_finite() && v > HT_DIV_THRESHOLD as f64 {
                        v
                    } else {
                        HT_DIV_PENALTY as f64
                    };
                    f_l += ep_weights[e] * safe;
                    m_l += safe;
                    if e >= post_start {
                        p_l += safe;
                    }
                }
                sum_fit += f_l;
                sum_mean += m_l * inv_eps;
                sum_post += p_l / post_cnt;
                sum_ep1 += ep_slice[0] as f64;
                sum_last += last_v;
                sum_rk += life_ranks[lid] as f64;
            }
        }
        let inv_l = 1.0 / (lives_per_org as f64);
        scores[i] = sum_fit * inv_l;
        means[i] = sum_mean * inv_l;
        post1s[i] = sum_post * inv_l;
        ep1s[i] = sum_ep1 * inv_l;
        eplasts[i] = sum_last * inv_l;
        eff_ranks[i] = if ok_lives > 0 {
            sum_rk / ok_lives as f64
        } else {
            0.0
        };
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

    let best_mr_idx = order.iter().copied().find(|&i| eff_ranks[i] >= 1.5);

    let r = cfg.radius as isize;
    let gh = cfg.grid_h as isize;
    let gw = cfg.grid_w as isize;
    let n_nb = ((2 * cfg.radius + 1) * (2 * cfg.radius + 1)) as usize;
    let inv_t = 1.0 / cfg.rank_temp.max(1e-6);

    // 4-island allopatric spatial speciation (8x16 = 128 cells/island on 16x32):
    // 100% of GPU compute stays on competitive lineages while preserving 4 independent
    // architectural niches with rare cross-island migration (same mechanism as hc_tcpu_v6).
    let use_islands = cfg.grid_h >= 16
        && cfg.grid_w >= 32
        && cfg.grid_h % 8 == 0
        && cfg.grid_w % 16 == 0;
    const ISLAND_H: isize = 8;
    const ISLAND_W: isize = 16;
    const P_MIG: f64 = 0.00003;
    let n_iy = gh / ISLAND_H;
    let n_ix = gw / ISLAND_W;

    let next_pop: Vec<HtGenome> = (0..n)
        .into_par_iter()
        .map(|cell| {
            let cy = (cell / cfg.grid_w) as isize;
            let cx = (cell % cfg.grid_w) as isize;
            let bseed = (1u64 << 63)
                ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((gen as u64) << 24)
                ^ (cell as u64);
            let mut rng = stream_rng(bseed, 0);

            // Stationary 2% random immigration (Grefenstette 1992): prevents all-dead-rock
            // zero-action lockup on blank-slate B_32 founders while keeping 98% of GPU compute
            // on live spatial island lineages.
            if rng.gen::<f64>() < 0.02 {
                let n_ops = 4 + rng.gen_range(0..5);
                let w_std = [0.03f32, 0.08, 0.16, 0.30][rng.gen_range(0..4)];
                let iseed = splitmix64(bseed ^ 0x517C_C1B7_2722_0A95);
                return HtGenome::random_founder(iseed, n_ops, w_std);
            }

            let mut nbs = Vec::with_capacity(n_nb);
            if use_islands {
                let mut iy = cy / ISLAND_H;
                let mut ix = cx / ISLAND_W;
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
            nbs.sort_by(cmp_org);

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
                    if acc >= target {
                        return nbs[k];
                    }
                }
                nbs[0]
            };
            let p1 = sample_nb(rng.gen::<f64>());
            if rng.gen::<f64>() < cfg.crossover_p {
                let p2 = sample_nb(rng.gen::<f64>());
                if p2 != p1 {
                    HtGenome::recombine_and_mutate(&pop[p1], &pop[p2], &mut rng)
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
    let mean_eff_rank = eff_ranks.iter().sum::<f64>() / (n as f64);
    let max_eff_rank = eff_ranks.iter().copied().fold(0.0f64, f64::max);
    let pop_mean_len = pop.iter().map(|g| g.ops.len() as f64).sum::<f64>() / (n as f64);
    let pop_mean_mat_ops =
        pop.iter().map(|g| g.mat_op_count() as f64).sum::<f64>() / (n as f64);

    let stats = HtSpatialGenStats {
        best_idx,
        best_mean: means[best_idx],
        best_post1: post1s[best_idx],
        best_ep1: ep1s[best_idx],
        best_ep_last: eplasts[best_idx],
        top10_mean,
        median_mean,
        div_frac: (div_lives as f64) / ((n * lives_per_org) as f64),
        spatial_diversity,
        mean_eff_rank,
        max_eff_rank,
        pop_mean_len,
        pop_mean_mat_ops,
        best_multirank_idx: best_mr_idx,
        best_multirank_mean: best_mr_idx.map(|i| means[i]).unwrap_or(f64::NEG_INFINITY),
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
    fn test_ht32_b32_equivariance_and_anti_spoofing() {
        // 1. Blank-slate FreezeAllState + ZeroZ == EXACT 0.000000 across random programs
        for i in 0..8 {
            let g = HtGenome::random_founder(1000 + i, 8, 0.4);
            let mut st = HtState::new(777 + i);
            let obs = [0.5f32; HC_OBS_DIM];
            for _ in 0..5 {
                let act = st
                    .step_ex(&g, &obs, 1.25, 1.0, false, true, false, true)
                    .expect("finite");
                for &a in &act {
                    assert_eq!(a, 0.0, "blank-slate FreezeAllState + ZeroZ MUST emit exact 0.0");
                }
            }
        }

        // 2. Exact B_32 equivariance across ALL 9 opcodes and ALL 4 tensor types!
        let mut rng = stream_rng(202619, 0);
        let mut ops = Vec::new();
        for op in 1..=N_OPCODES {
            for mode in 0..4u8 {
                let mut ins = HtInstr::random_with_opcode(&mut rng, op, 0.25);
                ins.mode = mode;
                ins.quantize();
                ops.push(ins);
            }
        }
        let g = HtGenome {
            ops,
            r_v: [0.0, 0.1, 0.2, 0.05],
            r_s: [0.0, 0.15, 0.0, 0.1],
            r_u: [0.1, 0.0],
            r_m: [0.05, 0.0, 0.1],
        };

        // Random signed permutation P in B_32
        let mut perm: Vec<usize> = (0..HT_W).collect();
        for i in (1..HT_W).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let signs: Vec<f32> = (0..HT_W)
            .map(|_| if rng.gen::<bool>() { 1.0 } else { -1.0 })
            .collect();

        let mut st_a = HtState::new(4242);
        let mut st_b = HtState::new(4242);
        let mut i_a = [0.0f32; HT_W];
        let mut z_a = [0.0f32; HT_W];
        for j in 0..HT_W {
            i_a[j] = rand_normal(&mut rng) * 0.5;
            z_a[j] = rand_normal(&mut rng) * 0.5;
        }
        let mut i_b = [0.0f32; HT_W];
        let mut z_b = [0.0f32; HT_W];
        for j in 0..HT_W {
            i_b[perm[j]] = signs[j] * i_a[j];
            z_b[perm[j]] = signs[j] * z_a[j];
        }

        for step in 0..3 {
            let rew = 0.7 - 0.3 * step as f32;
            let done = if step == 1 { 1.0 } else { 0.0 };
            for (pc, ins) in g.ops.iter().enumerate() {
                st_a.exec_one_op(ins, pc, &i_a, &z_a, rew, done, true);
                st_b.exec_one_op(ins, pc, &i_b, &z_b, rew, done, true);
            }
            st_a.steps_done += 1;
            st_b.steps_done += 1;
        }

        let mut max_dv = 0.0f32;
        for d in 0..HT_NV {
            for j in 0..HT_W {
                max_dv = max_dv.max((st_b.v[d][perm[j]] - signs[j] * st_a.v[d][j]).abs());
            }
        }
        let mut max_du = 0.0f32;
        for d in 0..HT_NU {
            for j in 0..HT_W {
                max_du = max_du.max((st_b.u[d][perm[j]] - st_a.u[d][j]).abs());
            }
        }
        let mut max_ds = 0.0f32;
        for d in 0..HT_NS {
            max_ds = max_ds.max((st_b.s[d] - st_a.s[d]).abs());
        }
        let mut max_dm = 0.0f32;
        for k in 0..HT_K {
            for r in 0..HT_W {
                for c in 0..HT_W {
                    let expected = signs[r] * signs[c] * st_a.m[k][r * HT_W + c];
                    max_dm = max_dm.max((st_b.m[k][perm[r] * HT_W + perm[c]] - expected).abs());
                }
            }
        }
        println!(
            "[HT32 B32 EQUIV] dV={max_dv:.3e} dU={max_du:.3e} dS={max_ds:.3e} dM={max_dm:.3e}"
        );
        assert!(max_dv < 1e-4, "V equivariance failed: {max_dv}");
        assert!(max_du < 1e-4, "U equivariance failed: {max_du}");
        assert!(max_ds < 1e-4, "S equivariance failed: {max_ds}");
        assert!(max_dm < 1e-3, "M equivariance failed: {max_dm}");

        // 3. Anti-spoofing checks: diag(5*I) -> 0.0; FP16 dust -> 0.0; zero-read M -> k_live = 0
        let mut st_diag = HtState::new(1);
        for r in 0..HT_W {
            st_diag.m[0][r * HT_W + r] = 5.0;
        }
        assert_eq!(st_diag.offdiag_eff_rank_max(), 0.0, "diagonal must give rank 0");

        let mut st_dust = HtState::new(2);
        for r in 0..HT_W {
            for c in 0..HT_W {
                if r != c {
                    st_dust.m[0][r * HT_W + c] = 1e-4;
                }
            }
        }
        assert_eq!(st_dust.offdiag_eff_rank_max(), 0.0, "FP16 dust must give rank 0");

        // Zero-read M_READ (q = [0,0], never writes M0) -> live_m must be all false
        let mut mr = HtInstr::nop();
        mr.op = OP_M_READ;
        mr.mode = 0;
        mr.m_src0 = 0;
        mr.p[4] = 1.0;
        mr.w[0] = 1.0;
        assert_eq!(compute_live_m(&[mr]), [false; HT_K]);

        // Sidecar rank spoofing check: dominant rank-1 M0 + tiny high-rank M2 must report ≈ 1.0, NOT > 1.5!
        let mut st_sidecar = HtState::new(3);
        for r in 0..HT_W {
            for c in 0..HT_W {
                if r != c {
                    st_sidecar.m[0][r * HT_W + c] = 50.0; // rank-1 offdiag, huge Frobenius energy
                }
            }
        }
        for r in 0..6 {
            st_sidecar.m[2][r * HT_W + ((r + 1) % HT_W)] = 0.2; // tiny rank-6 sidecar
        }
        let rk_sc = st_sidecar.offdiag_eff_rank_max();
        assert!(rk_sc < 1.15, "sidecar rank spoofing leaked: {rk_sc}");

        // Pure IEEE-754 FP16 matrix overflow must cleanly trigger divergence (None), not saturate to 65504!
        let mut mw_ov = HtInstr::nop();
        mw_ov.op = OP_M_WRITE;
        mw_ov.mode = 0;
        mw_ov.m_dst = 0;
        mw_ov.p[4] = 100.0;
        mw_ov.q[4] = 100.0;
        mw_ov.g[6] = 10.0;
        mw_ov.w[0] = 1.0;
        mw_ov.quantize();
        let g_ov = HtGenome {
            ops: vec![mw_ov],
            r_v: [0.0; HT_NV],
            r_s: [0.0; HT_NS],
            r_u: [0.0; HT_NU],
            r_m: [0.0; HT_K],
        };
        let mut st_ov = HtState::new(4);
        let obs_one = [1.0f32; HC_OBS_DIM];
        assert!(
            st_ov.step_ex(&g_ov, &obs_one, 0.0, 0.0, true, false, false, false).is_none(),
            "FP16 matrix overflow MUST diverge (return None) under pure IEEE-754!"
        );
    }

    #[test]
    fn test_ht32_ohno_dup_merge_and_continuity() {
        let mut rng = stream_rng(99919, 0);
        for op in 1..=N_OPCODES {
            for mode in 0..4u8 {
                let mut ins = HtInstr::random_with_opcode(&mut rng, op, 0.25);
                ins.mode = mode;
                ins.quantize();

                // Continuity: w = 0 is an EXACT 0.0 identity!
                let mut zero_ins = ins.clone();
                zero_ins.w = [0.0; 4];
                let mut st0 = HtState::new(55);
                st0.v[0][0] = 0.7;
                st0.s[0] = 0.3;
                st0.u[0][1] = 0.5;
                st0.m[0][3] = 0.25;
                let snap = st0.clone();
                let iv = [0.4f32; HT_W];
                let zv = [-0.2f32; HT_W];
                st0.exec_one_op(&zero_ins, 0, &iv, &zv, 0.8, 1.0, true);
                assert_eq!(st0.v, snap.v, "w=0 not identity for op={op} mode={mode}");
                assert_eq!(st0.u, snap.u, "w=0 not identity for op={op} mode={mode}");
                assert_eq!(st0.s, snap.s, "w=0 not identity for op={op} mode={mode}");
                assert_eq!(st0.m, snap.m, "w=0 not identity for op={op} mode={mode}");

                // Ohno dup -> merge round-trip
                let (a, b) = ins.ohno_split();
                assert!(a.can_ohno_merge(&b));
                let merged = a.ohno_merge(&b);
                for k in 0..4 {
                    let diff = (merged.w[k] - ins.w[k]).abs();
                    assert!(
                        diff <= 0.02 + 0.02 * ins.w[k].abs(),
                        "ohno round-trip drift op={op} mode={mode} w[{k}]: orig={} merged={}",
                        ins.w[k],
                        merged.w[k]
                    );
                }
            }
        }
    }

    #[test]
    fn test_ht32_cpu_gpu_wmma_mujoco_parity() {
        let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
        let mut rng = stream_rng(314159, 0);

        // Build diverse test genomes including explicit WMMA M_MUL + M_TRANS + M_OUT_DAMP + all ops
        let mut pop = Vec::new();
        for i in 0..8 {
            let mut g = HtGenome::random_founder(5000 + i, 10, 0.15);
            // Force a live M_OUT -> M_MUL -> M_TRANS -> M_READ chain in genome 0..3
            if i < 4 {
                let mut mw = HtInstr::random_with_opcode(&mut rng, OP_M_WRITE, 0.12);
                mw.mode = 0;
                mw.m_dst = 0;
                mw.p[4] = 0.5;
                mw.q[5] = 0.5;
                mw.g[6] = 1.0;
                mw.w[0] = 0.1;
                mw.w[2] = 0.05;
                let mut mm = HtInstr::random_with_opcode(&mut rng, OP_M_MUL, 0.08);
                mm.mode = i as u8;
                mm.m_dst = 1;
                mm.m_src0 = 0;
                mm.m_src1 = 0;
                mm.g[6] = 1.0;
                mm.w[0] = 0.05;
                let mut mt = HtInstr::random_with_opcode(&mut rng, OP_M_WRITE, 0.08);
                mt.mode = 1;
                mt.m_dst = 1;
                mt.m_src0 = 0;
                mt.g[6] = 1.0;
                mt.w[0] = 0.05;
                let mut mr = HtInstr::random_with_opcode(&mut rng, OP_M_READ, 0.15);
                mr.mode = 0;
                mr.m_src0 = 1;
                mr.p[4] = 0.5;
                mr.q[0] = 0.5;
                mr.q[1] = -0.3;
                mr.w[0] = 0.25;
                g.ops.push(mw);
                g.ops.push(mm);
                g.ops.push(mt);
                g.ops.push(mr);
                g.enforce_limits();
            } else if i == 4 {
                // Pin dead-matrix aliasing fix: M0 live, M1 dead (never written),
                // M_TRANS_ADD(M0 <- M1) and M_OUT_DAMP(M0 <- mix M1) must NOT alias M1->M0!
                g.ops.clear();
                let mut mw = HtInstr::nop();
                mw.op = OP_M_WRITE;
                mw.mode = 0;
                mw.m_dst = 0;
                mw.m_src0 = 1; // dead!
                mw.p[4] = 0.6;
                mw.q[5] = 0.5;
                mw.g[6] = 1.0;
                mw.w[0] = 0.25;
                mw.w[1] = 0.8; // mix from dead M1 -> must be zeroed on pack!
                let mut mt = HtInstr::nop();
                mt.op = OP_M_WRITE;
                mt.mode = 1;
                mt.m_dst = 0;
                mt.m_src0 = 1; // dead! must be dropped on pack!
                mt.g[6] = 1.0;
                mt.w[0] = 0.9;
                let mut mr = HtInstr::nop();
                mr.op = OP_M_READ;
                mr.mode = 0;
                mr.m_src0 = 0;
                mr.p[4] = 0.7;
                mr.q[0] = 0.8;
                mr.w[0] = 0.6;
                g.ops.push(mw);
                g.ops.push(mt);
                g.ops.push(mr);
                g.enforce_limits();
            }
            pop.push(g);
        }

        let eps = 2usize;
        let resets = sample_resets(888, eps);
        let life_seed = 123456789u64;
        let mut gpu = HipHt32Evaluator::new(pop.len(), pop.len() * 32, eps, 32, "gfx1201")
            .expect("HipHt32Evaluator");

        for &ep_len in &[1usize, 5, 10] {
            let (ab_rets, ab_rks) = gpu
                .eval_population_mode(&pop, &resets, life_seed, ep_len, 8, HtEvalMode::Normal)
                .expect("ablation eval");
            let resets_32: Vec<Vec<ResetNoise>> = (0..32).map(|_| resets.clone()).collect();
            let seeds_32 = vec![life_seed; 32];
            let (fast_flat, fast_rks) = gpu
                .eval_population_wave_flat(&pop, &resets_32, &seeds_32, ep_len, 8)
                .expect("fast eval");

            let mut max_d_fast = 0.0f64;
            let mut max_d_mj = 0.0f64;
            let mut max_d_rk_gpu = 0.0f64;
            let mut max_d_rk_mj = 0.0f64;
            for (i, g) in pop.iter().enumerate() {
                let (mj_eps, _, _, mj_rk) = eval_ht32_real_mujoco_seeded(
                    &model,
                    g,
                    &resets,
                    life_seed,
                    ep_len,
                    HtEvalMode::Normal,
                );
                for ep in 0..eps {
                    let fv = fast_flat[(i * 32) * eps + ep] as f64;
                    let av = ab_rets[i][ep] as f64;
                    let mv = mj_eps[ep];
                    max_d_fast = max_d_fast.max((fv - av).abs());
                    max_d_mj = max_d_mj.max((av - mv).abs());
                }
                let frk = fast_rks[i * 32] as f64;
                let ark = ab_rks[i] as f64;
                max_d_rk_gpu = max_d_rk_gpu.max((frk - ark).abs());
                max_d_rk_mj = max_d_rk_mj.max((frk - mj_rk as f64).abs());
            }
            println!(
                "[HT32 PARITY len={ep_len:2}] d_fast(WMMA vs scalar)={max_d_fast:.3e} d_mj={max_d_mj:.3e} d_rk_gpu={max_d_rk_gpu:.3e} d_rk_mj={max_d_rk_mj:.3e}"
            );
            assert!(max_d_fast < 1e-3, "FAST vs ABLATION mismatch at len={ep_len}: {max_d_fast}");
            assert!(max_d_mj < 0.25, "GPU vs MuJoCo mismatch at len={ep_len}: {max_d_mj}");
            assert!(max_d_rk_gpu < 1e-3, "GPU WMMA vs scalar rank mismatch at len={ep_len}: {max_d_rk_gpu}");
            assert!(max_d_rk_mj < 0.5, "GPU vs MuJoCo rank mismatch at len={ep_len}: {max_d_rk_mj}");
        }

        // Verify FreezeAllState + ZeroZ == 0.000000 on GPU as well!
        let (fa_rets, _) = gpu
            .eval_population_mode(&pop, &resets, life_seed, 20, 8, HtEvalMode::FreezeAllState)
            .expect("FreezeAllState eval");
        for (i, g) in pop.iter().enumerate() {
            let (mj_fa, _, _, _) = eval_ht32_real_mujoco_seeded(
                &model,
                g,
                &resets,
                life_seed,
                20,
                HtEvalMode::FreezeAllState,
            );
            assert!(
                (fa_rets[i][1] as f64 - mj_fa[1]).abs() < 0.2,
                "FreezeAllState GPU vs MuJoCo mismatch: gpu={} mj={}",
                fa_rets[i][1],
                mj_fa[1]
            );
        }
    }

    #[test]
    fn test_ht32_early_reward_breakout_and_sps() {
        let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
        let pop_size = 1024usize;
        let lives_per_org = 32usize;
        let episodes = 8usize;
        let ep_len = 1000usize;
        let w_stds = [0.03f32, 0.08, 0.16, 0.30];

        let mut pop: Vec<HtGenome> = (0..pop_size)
            .map(|i| {
                let fseed = 0x7132_0000_0000_0000u64 ^ (i as u64 + 1);
                let h1 = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48;
                let h2 = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 48;
                let n_ops = 4 + ((h1 as usize) % 5); // 4..=8 ops (Col 0)
                let w_std = w_stds[(h2 as usize) % w_stds.len()];
                HtGenome::random_founder(fseed, n_ops, w_std)
            })
            .collect();

        let mut gpu = HipHt32Evaluator::new(
            pop_size,
            pop_size * lives_per_org,
            episodes,
            lives_per_org,
            "gfx1201",
        )
        .expect("init HipHt32Evaluator");

        let cfg = HtArchiveConfig {
            cells_per_niche: 64,
            rank_temp: 0.12,
            cross_niche_p: 0.15,
            hgt_p: 0.08,
        };

        let mut last_stats = None;
        let mut best_champ = pop[0].clone();
        let n_gens = 12usize;
        for gen in 0..n_gens {
            let gbase = 0xBEEF_0000u64 ^ (gen as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let resets_32: Vec<Vec<ResetNoise>> = (0..lives_per_org)
                .map(|l| sample_resets(gbase ^ (l as u64 + 1), episodes))
                .collect();
            let life_seeds: Vec<u64> = (0..lives_per_org)
                .map(|l| 0xCAFE_0000u64 ^ gbase ^ (l as u64 + 1))
                .collect();
            let t0 = Instant::now();
            let (flat_rets, life_rks) = gpu
                .eval_population_wave_flat(&pop, &resets_32, &life_seeds, ep_len, 8)
                .expect("GPU eval");
            let dt = t0.elapsed().as_secs_f64();
            let sps = (pop_size * lives_per_org * episodes * ep_len) as f64 / dt;
            let (next_pop, stats) = evolve_ht32_archive_gen(
                &pop,
                flat_rets,
                life_rks,
                lives_per_org,
                episodes,
                &cfg,
                1,
                gen,
            );
            if gen == 0 || gen == 4 || gen == 8 || gen + 1 == n_gens {
                println!(
                    "[HT32 GATE gen={gen:2}] dt={dt:.2}s SPS={:.2}M | best_post1={:+.2} ep1={:+.2} epN={:+.2} | occ={}/16 rows={:?} rbest=[{:.1},{:.1},{:.1},{:.1}] div={:.2}%",
                    sps / 1e6,
                    stats.best_post_ep1,
                    stats.best_ep1,
                    stats.best_ep_last,
                    stats.occupied_niches,
                    stats.row_counts,
                    stats.row_best_score[0],
                    stats.row_best_score[1],
                    stats.row_best_score[2],
                    stats.row_best_score[3],
                    stats.div_frac * 100.0
                );
            }
            best_champ = pop[stats.best_idx].clone();
            last_stats = Some(stats);
            pop = next_pop;
        }
        let stats = last_stats.unwrap();
        println!("GEN-{} CHAMP:\n{}", n_gens - 1, best_champ.disassemble());

        let audit_resets: Vec<Vec<ResetNoise>> = (0..8)
            .map(|l| sample_resets(0xA0D4_0000 + l as u64, episodes))
            .collect();
        let audit_seeds: Vec<u64> = (0..8).map(|l| 0xA0D4_5EED + l as u64).collect();
        let aud = audit_ht32_on_real_mujoco(&model, &best_champ, &audit_resets, &audit_seeds, ep_len, true);
        println!(
            "[HT32 GEN-{} MUJOCO(8L)] post1={:+.2} ep1={:+.2} epN={:+.2} | fall={:+.2} rew_abl={:+.2} opp_rew={:+.2} obs_gap={:+.2}",
            n_gens - 1,
            aud.post_ep1_return,
            aud.ep1_return,
            aud.ep_last_return,
            aud.freeze_all_return,
            aud.rew_ablation_gain,
            aud.opp_rew_gap,
            aud.sensory_obs_gap
        );

        assert!(
            stats.best_post_ep1 > 2.5,
            "Failed 12-gen breakout gate: best_post_ep1={}",
            stats.best_post_ep1
        );
        assert!(
            aud.rew_ablation_gain > 3.0 && aud.opp_rew_gap > 6.0,
            "Gen-11 champion is not a genuine reward learner! rew_abl={} opp_rew={}",
            aud.rew_ablation_gain,
            aud.opp_rew_gap
        );
    }
}
