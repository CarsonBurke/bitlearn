//! Zero-Bias Compact Residual $B_{24}$-Equivariant Register Machine (`TensorCPU v16`) +
//! Pure Biological 2D Spatial Torus Evolution (ZERO `log_sigma`, ZERO annealing, ZERO ML hacks)
//! on 100% Untouched `HalfCheetah-v4`.
//!
//! Principled Minimal Residual Architecture (`4V / 4S / 4M`, `16 u32/op = 64 B` cache line):
//!   1. Pure additive residual superposition (`r ← sat(r + w·T)`, exact identity at `w = 0`)
//!      with separate multiplicative exponential damping (`exp(-(w·g)²)` in `S_DAMP`/`V_DAMP` and
//!      symmetric evolvable per-register persistence `v_damp`/`s_damp`).
//!   2. Blank-slate `M_0 = 0` (exact `FreezeAllState == 0.0`), unclipped fixed-timescale EMA obs
//!      and dual `REW`/`REW_C` ports, scale-free `V_NORM` (`+1e-12`), zero hardcoded step scales.
//!   3. IEEE-754 format-max saturation (`±f32::MAX` for V/S, `±65504.0` for FP16 M) + deterministic
//!      unbiased hash-seeded stochastic rounding on FP16 `M` writes (`orig_pc` bit-exact CPU/GPU).

#[cfg(test)]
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
pub const TCPU_VU4: usize = 6; // 24 FP32 floats = 6 uint4s = 96 B/register
pub const TCPU_MU4: usize = 72; // 24x24 FP16 = 72 uint4s = 1,152 B/matrix
pub const TCPU_K: usize = 4;
pub const TCPU_NV: usize = 4;
pub const TCPU_NS: usize = 4;
pub const TCPU_VIN: usize = TCPU_NV + 2; // V0..V3, I, Z = 6
pub const TCPU_SIN: usize = TCPU_NS + 4; // S0..S3, REW, REW_C, DONE, 1 = 8
pub const TCPU_MAX_OPS: usize = 80;
pub const TCPU_MAX_MAT_OPS: usize = 16;
pub const TCPU_OP_U32: usize = 16; // Exact 64-byte GPU cache line per instruction!
pub const TCPU_PROG_HDR_U32: usize = 5; // [0]=meta, [1..2]=v_damp[0..4], [3..4]=s_damp[0..4]
pub const TCPU_PROG_U32: usize = TCPU_MAX_OPS * TCPU_OP_U32 + TCPU_PROG_HDR_U32;
pub const TCPU_L3_U4_PER_LIFE: usize = 9 + 3 * TCPU_VU4 + TCPU_K * TCPU_MU4; // 315 uint4s = 5,040 B/life (Welford[0..8] + FP32 V1..V3[9..26] + FP16 M0..M3[27..314])
pub const TCPU_L3_CHUNK_WAVES: usize = 512;
pub const TCPU_RMS_COUNT_INIT: f32 = 1e-4;
pub const TCPU_RMS_EPS: f32 = 1e-8;
pub const TCPU_REW_EMA_TAU: f32 = 100.0; // Unified fixed-timescale EMA horizon for obs and REW_C (steps)
pub const TCPU_F32_MAX: f32 = f32::MAX; // Exact IEEE-754 FP32 format maximum (zero arbitrary rail!)
pub const TCPU_DIV_PENALTY: f32 = -1.0e5; // Physics-only divergence penalty (CPU==GPU)
pub const TCPU_DIV_THRESHOLD: f32 = -5.0e4;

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

/// Format-max saturating FP32 cell write (clamps `±inf` to `±f32::MAX`, `NaN -> 0.0`, exact odd symmetry).
#[inline]
fn sat_f32(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else if x.is_nan() {
        0.0
    } else if x > 0.0 {
        TCPU_F32_MAX
    } else {
        -TCPU_F32_MAX
    }
}

/// Format-max saturating FP16 rail (`±65504.0`, exact odd symmetry, `NaN -> 0.0`).
#[inline]
fn sat_f16_range(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-TCPU_F16_MAX, TCPU_F16_MAX)
    } else if x.is_nan() {
        0.0
    } else if x > 0.0 {
        TCPU_F16_MAX
    } else {
        -TCPU_F16_MAX
    }
}

/// Universal multiplicative exponential damping `exp(-x^2) ∈ [0, 1]`:
/// exact `1.0` at `x = 0`, exact `0.0` on overflow, exact Ohno dup `exp(-(x/√2)^2)^2 == exp(-x^2)`.
#[inline]
fn exp_damp(x: f32) -> f32 {
    let neg_x2 = -(x * x);
    if !neg_x2.is_finite() {
        0.0
    } else {
        neg_x2.exp()
    }
}

/// Deterministic 13-bit stochastic rounding seed per `(life_seed, step_idx, orig_pc)` (bit-exact CPU/GPU).
#[inline]
fn tcpu_sr_r13(life_seed: u64, step_idx: u64, orig_pc: u32) -> u32 {
    let h = splitmix64(
        life_seed
            ^ 0x9E37_79B9_7F4A_7C15u64
            ^ step_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9u64)
            ^ (orig_pc as u64).wrapping_mul(0x94D0_49BB_1331_11EBu64),
    );
    ((h >> 32) as u32) & 0x1FFFu32
}

/// Deterministic unbiased IEEE-754 f32 -> f16 stochastic rounding with format-max saturation (`±65504.0`).
/// Guarantees: `SR(0.0) == 0.0`, `SR(-x, r) == -SR(x, r)`, `E[SR(x)] == sat_f16(x)`, bit-exact CPU/GPU.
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

const TCPU_F16_MAX: f32 = 65504.0;

#[inline]
fn gauss_f32<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let u1 = rng.gen::<f32>().max(1e-7);
    let u2 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Fast-GA power law P(K=k) ~ k^(-2) over 1..=k_max (always preserves P(k=1) > 60% at every genome length!).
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

/// Stationary scale-free log-uniform Gaussian step (ZERO log_sigma, ZERO annealing).
/// Full range 10^[-3.5, -0.5] => sigma in [0.00032, 0.316]: spans 3 decades uniformly in log space.
#[inline]
fn sample_scale_free_delta<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let log10_s = rng.gen_range(-3.5f32..-0.5f32);
    gauss_f32(rng) * 10.0f32.powf(log10_s)
}

/// Truly scale-invariant active-float tuner (zero density drift; wire add/prune handled symmetrically in `mutate_one_float`):
/// - 65% multiplicative log-normal `x *= exp(N(0, 0.25))`,
/// - 25% log-uniform additive step across 3 decades `[0.00032, 0.316]`,
/// - 10% exact sign flip (or fresh timescale draw on even-only decay rate slots).
#[inline]
fn tune_active_scalar_scale_free<R: Rng + ?Sized>(x: &mut f32, is_even_rate: bool, rng: &mut R) {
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
    *x = if x.is_finite() { x.clamp(-TCPU_F16_MAX, TCPU_F16_MAX) } else { 0.0 };
}

/// Scale-free log-uniform prior for exponential damping rate slots (`exp(-w^2)` spans `τ ∈ [1, 10^4]`).
#[inline]
fn sample_rate_w<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let log10_w = rng.gen_range(-2.0f32..0.3f32);
    let mag = 10.0f32.powf(log10_w);
    if rng.gen::<bool>() { mag } else { -mag }
}

/// Scale-free log-uniform prior for additive residual write weights (`|w| ∈ [0.003, 0.5]`).
#[inline]
fn sample_add_w<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let log10_w = rng.gen_range(-2.5f32..-0.3f32);
    let mag = 10.0f32.powf(log10_w);
    if rng.gen::<bool>() { mag } else { -mag }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic per-step O(24)-symmetric N(0, 1) FP32 synaptic excitation port Z_t (bit-exact with GPU).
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
        z[2 * i] = r * th.cos();
        z[2 * i + 1] = r * th.sin();
    }
    z
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PortDomain {
    Unused,
    Vector,
    Scalar,
    Coeff2,
}

#[inline]
fn p_domain(op: u8) -> PortDomain {
    match op {
        OP_S_BILIN => PortDomain::Scalar,
        OP_V_LIN | OP_V_NL | OP_V_NORM | OP_V_DOT | OP_M_READ | OP_M_WRITE => PortDomain::Vector,
        _ => PortDomain::Unused,
    }
}

#[inline]
fn q_domain(op: u8) -> PortDomain {
    match op {
        OP_S_BILIN => PortDomain::Scalar,
        OP_V_NL | OP_V_DOT | OP_M_WRITE => PortDomain::Vector,
        OP_M_READ => PortDomain::Coeff2,
        _ => PortDomain::Unused,
    }
}

#[inline]
fn uses_g(op: u8) -> bool {
    matches!(op, OP_S_DAMP | OP_V_LIN | OP_V_DAMP | OP_M_WRITE)
}

/// Evolution genome capacity (ample room for closed-loop multi-rank M + CPG circuits while keeping
/// GPU buffer TCPU_MAX_OPS=80 intact and compact 16-u32 ops blazing fast).
pub const TCPU_EVO_MAX_OPS: usize = 48;
pub const TCPU_EVO_MAX_MAT_OPS: usize = 16;

fn init_sparse_ports<R: Rng + ?Sized>(buf: &mut [f32; TCPU_SIN], domain: PortDomain, rng: &mut R) {
    *buf = [0.0; TCPU_SIN];
    match domain {
        PortDomain::Unused => {}
        PortDomain::Vector => {
            let mut any = false;
            for j in 0..TCPU_VIN {
                if rng.gen::<f32>() < 0.40 {
                    buf[j] = gauss_f32(rng) * 0.50;
                    any = true;
                }
            }
            if !any {
                let j = rng.gen_range(0..TCPU_VIN);
                buf[j] = gauss_f32(rng) * 0.50;
            }
        }
        PortDomain::Scalar => {
            let mut any = false;
            for j in 0..TCPU_SIN {
                if rng.gen::<f32>() < 0.35 {
                    buf[j] = gauss_f32(rng) * 0.50;
                    any = true;
                }
            }
            if !any {
                let j = rng.gen_range(0..TCPU_SIN);
                buf[j] = gauss_f32(rng) * 0.50;
            }
        }
        PortDomain::Coeff2 => {
            let pick = if rng.gen::<bool>() { 0 } else { 1 };
            buf[pick] = gauss_f32(rng) * 0.55;
            if rng.gen::<f32>() < 0.35 {
                buf[1 - pick] = gauss_f32(rng) * 0.55;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TcpuInstr {
    pub op: u8,
    pub m_idx: u8,
    #[serde(default, alias = "flag")]
    pub m_src: u8,
    pub p: [f32; TCPU_SIN],
    pub q: [f32; TCPU_SIN],
    pub g: [f32; TCPU_SIN],
    pub w: [f32; TCPU_NV],
}

impl TcpuInstr {
    #[inline]
    pub fn is_matrix_op(&self) -> bool {
        self.op == OP_M_READ || self.op == OP_M_WRITE
    }

    pub fn zero_effect(&mut self) {
        self.w = [0.0; TCPU_NV];
    }

    pub fn effect_norm_sq(&self) -> f64 {
        self.w.iter().map(|&x| (x as f64) * (x as f64)).sum()
    }

    pub fn sanitize(&mut self) {
        self.op = self.op.min(N_OPCODES);
        self.m_idx %= TCPU_K as u8;
        self.m_src %= TCPU_K as u8;
        for x in self
            .p
            .iter_mut()
            .chain(self.q.iter_mut())
            .chain(self.g.iter_mut())
            .chain(self.w.iter_mut())
        {
            if !x.is_finite() {
                *x = 0.0;
            } else {
                *x = x.clamp(-TCPU_F16_MAX, TCPU_F16_MAX);
            }
        }
        // Zero unused tail slots so bitmasks and input_cosine stay exact after op-switches.
        match self.op {
            OP_S_BILIN => {
                self.g = [0.0; TCPU_SIN];
            }
            OP_S_DAMP | OP_V_DAMP => {
                self.p = [0.0; TCPU_SIN];
                self.q = [0.0; TCPU_SIN];
            }
            OP_V_LIN => {
                self.p[TCPU_VIN..].fill(0.0);
                self.q = [0.0; TCPU_SIN];
            }
            OP_V_NL => {
                self.p[TCPU_VIN..].fill(0.0);
                self.g = [0.0; TCPU_SIN];
            }
            OP_V_NORM => {
                self.p[TCPU_VIN..].fill(0.0);
                self.q = [0.0; TCPU_SIN];
                self.g = [0.0; TCPU_SIN];
            }
            OP_V_DOT => {
                self.p[TCPU_VIN..].fill(0.0);
                self.q[TCPU_VIN..].fill(0.0);
                self.g = [0.0; TCPU_SIN];
            }
            OP_M_READ => {
                self.p[TCPU_VIN..].fill(0.0);
                self.q[2..].fill(0.0);
                self.g = [0.0; TCPU_SIN];
            }
            OP_M_WRITE => {
                self.p[TCPU_VIN..].fill(0.0);
                self.q[TCPU_VIN..].fill(0.0);
            }
            _ => {
                self.p = [0.0; TCPU_SIN];
                self.q = [0.0; TCPU_SIN];
                self.g = [0.0; TCPU_SIN];
                self.w = [0.0; TCPU_NV];
            }
        }
    }

    pub fn random<R: Rng + ?Sized>(rng: &mut R, allow_matrix: bool, w_std: f32) -> Self {
        let max_op = if allow_matrix { N_OPCODES } else { OP_V_DOT };
        let op = rng.gen_range(1..=max_op);
        let mut p = [0.0f32; TCPU_SIN];
        let mut q = [0.0f32; TCPU_SIN];
        let mut g = [0.0f32; TCPU_SIN];
        let mut w = [0.0f32; TCPU_NV];

        init_sparse_ports(&mut p, p_domain(op), rng);
        init_sparse_ports(&mut q, q_domain(op), rng);
        if op == OP_V_NL {
            let pick = if rng.gen::<bool>() { 6 } else { 7 };
            q[pick] = gauss_f32(rng) * 0.60;
        }
        if uses_g(op) {
            init_sparse_ports(&mut g, PortDomain::Scalar, rng);
        }

        if op == OP_M_WRITE {
            // w[0]=outer-product scale, w[1]=unconditional decay rate, w[2]=gated decay rate, w[3]=M_src mix scale
            let u = rng.gen::<f32>();
            let scale = if w_std > 0.0 { w_std } else { 0.05 };
            if u < 0.65 {
                w[0] = gauss_f32(rng) * scale;
            } else if u < 0.85 {
                w[3] = gauss_f32(rng) * scale;
            } else {
                w[0] = gauss_f32(rng) * scale;
                w[3] = gauss_f32(rng) * scale;
            }
            if rng.gen::<f32>() < 0.40 {
                w[1] = sample_rate_w(rng);
            }
            if rng.gen::<f32>() < 0.30 {
                w[2] = sample_rate_w(rng);
            }
        } else if op == OP_S_DAMP || op == OP_V_DAMP {
            let n_w = if w_std <= 0.0 || rng.gen::<bool>() { 1 } else { 2 };
            for _ in 0..n_w {
                let j = rng.gen_range(0..TCPU_NV);
                w[j] = sample_rate_w(rng);
            }
        } else if w_std <= 0.0 {
            let j = rng.gen_range(0..TCPU_NV);
            w[j] = gauss_f32(rng) * 0.05;
        } else {
            let n_w = if rng.gen::<bool>() { 1 } else { 2 };
            for _ in 0..n_w {
                let j = rng.gen_range(0..TCPU_NV);
                w[j] = gauss_f32(rng) * w_std;
            }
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

    #[inline]
    fn active_slot_count(&self) -> usize {
        match self.op {
            OP_S_BILIN => TCPU_SIN * 2 + TCPU_NS,             // 20: p[8], q[8], w[4]
            OP_S_DAMP | OP_V_DAMP => TCPU_SIN + TCPU_NV,      // 12: g[8], w[4]
            OP_V_LIN => TCPU_VIN + TCPU_SIN + TCPU_NV,        // 18: p[6], g[8], w[4]
            OP_V_NL => TCPU_VIN + TCPU_SIN + TCPU_NV,         // 18: p[6], q[6]+c0..c1, w[4]
            OP_V_NORM => TCPU_VIN + TCPU_NV,                  // 10: p[6], w[4]
            OP_V_DOT => TCPU_VIN * 2 + TCPU_NS,               // 16: p[6], q[6], w[4]
            OP_M_READ => TCPU_VIN + 2 + TCPU_NV,              // 12: p[6], q[2], w[4]
            OP_M_WRITE => TCPU_VIN * 2 + TCPU_SIN + 4,        // 24: p[6], q[6], g[8], w[4]
            _ => 0,
        }
    }

    #[inline]
    fn slot_val(&self, slot: usize) -> f32 {
        match self.op {
            OP_S_BILIN => {
                if slot < TCPU_SIN { self.p[slot] }
                else if slot < 2 * TCPU_SIN { self.q[slot - TCPU_SIN] }
                else { self.w[slot - 2 * TCPU_SIN] }
            }
            OP_S_DAMP | OP_V_DAMP => {
                if slot < TCPU_SIN { self.g[slot] }
                else { self.w[slot - TCPU_SIN] }
            }
            OP_V_LIN => {
                if slot < TCPU_VIN { self.p[slot] }
                else if slot < TCPU_VIN + TCPU_SIN { self.g[slot - TCPU_VIN] }
                else { self.w[slot - TCPU_VIN - TCPU_SIN] }
            }
            OP_V_NL => {
                if slot < TCPU_VIN { self.p[slot] }
                else if slot < TCPU_VIN + TCPU_SIN { self.q[slot - TCPU_VIN] }
                else { self.w[slot - TCPU_VIN - TCPU_SIN] }
            }
            OP_V_NORM => {
                if slot < TCPU_VIN { self.p[slot] }
                else { self.w[slot - TCPU_VIN] }
            }
            OP_V_DOT => {
                if slot < TCPU_VIN { self.p[slot] }
                else if slot < 2 * TCPU_VIN { self.q[slot - TCPU_VIN] }
                else { self.w[slot - 2 * TCPU_VIN] }
            }
            OP_M_READ => {
                if slot < TCPU_VIN { self.p[slot] }
                else if slot < TCPU_VIN + 2 { self.q[slot - TCPU_VIN] }
                else { self.w[slot - TCPU_VIN - 2] }
            }
            OP_M_WRITE => {
                if slot < TCPU_VIN { self.p[slot] }
                else if slot < 2 * TCPU_VIN { self.q[slot - TCPU_VIN] }
                else if slot < 2 * TCPU_VIN + TCPU_SIN { self.g[slot - 2 * TCPU_VIN] }
                else { self.w[slot - 2 * TCPU_VIN - TCPU_SIN] }
            }
            _ => 0.0,
        }
    }

    /// Returns `(mut_ref, is_add_w, is_even_rate)`.
    #[inline]
    fn slot_mut(&mut self, slot: usize) -> (&mut f32, bool, bool) {
        match self.op {
            OP_S_BILIN => {
                if slot < TCPU_SIN { (&mut self.p[slot], false, false) }
                else if slot < 2 * TCPU_SIN { (&mut self.q[slot - TCPU_SIN], false, false) }
                else { (&mut self.w[slot - 2 * TCPU_SIN], true, false) }
            }
            OP_S_DAMP | OP_V_DAMP => {
                if slot < TCPU_SIN { (&mut self.g[slot], false, false) }
                else { (&mut self.w[slot - TCPU_SIN], false, true) }
            }
            OP_V_LIN => {
                if slot < TCPU_VIN { (&mut self.p[slot], false, false) }
                else if slot < TCPU_VIN + TCPU_SIN { (&mut self.g[slot - TCPU_VIN], false, false) }
                else { (&mut self.w[slot - TCPU_VIN - TCPU_SIN], true, false) }
            }
            OP_V_NL => {
                if slot < TCPU_VIN { (&mut self.p[slot], false, false) }
                else if slot < TCPU_VIN + TCPU_SIN { (&mut self.q[slot - TCPU_VIN], false, false) }
                else { (&mut self.w[slot - TCPU_VIN - TCPU_SIN], true, false) }
            }
            OP_V_NORM => {
                if slot < TCPU_VIN { (&mut self.p[slot], false, false) }
                else { (&mut self.w[slot - TCPU_VIN], true, false) }
            }
            OP_V_DOT => {
                if slot < TCPU_VIN { (&mut self.p[slot], false, false) }
                else if slot < 2 * TCPU_VIN { (&mut self.q[slot - TCPU_VIN], false, false) }
                else { (&mut self.w[slot - 2 * TCPU_VIN], true, false) }
            }
            OP_M_READ => {
                if slot < TCPU_VIN { (&mut self.p[slot], false, false) }
                else if slot < TCPU_VIN + 2 { (&mut self.q[slot - TCPU_VIN], false, false) }
                else { (&mut self.w[slot - TCPU_VIN - 2], true, false) }
            }
            OP_M_WRITE => {
                if slot < TCPU_VIN { (&mut self.p[slot], false, false) }
                else if slot < 2 * TCPU_VIN { (&mut self.q[slot - TCPU_VIN], false, false) }
                else if slot < 2 * TCPU_VIN + TCPU_SIN { (&mut self.g[slot - 2 * TCPU_VIN], false, false) }
                else {
                    let wi = slot - 2 * TCPU_VIN - TCPU_SIN;
                    let is_even = wi == 1 || wi == 2;
                    (&mut self.w[wi], !is_even, is_even)
                }
            }
            _ => (&mut self.w[0], false, false),
        }
    }

    /// Exact 1:1 sparsity-balanced continuous mutation over the compact `10..24` active floats:
    /// - 50% tune one uniformly chosen non-zero active wire
    /// - 25% add one wire (wake a uniform 0.0 slot from its universal scale-free prior)
    /// - 25% prune one wire (set a uniform non-zero slot to 0.0 when > 1 active slots exist)
    pub fn mutate_one_float<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        let n = self.active_slot_count();
        if n == 0 {
            return;
        }
        let mut nz = [0usize; 24];
        let mut z = [0usize; 24];
        let mut n_nz = 0usize;
        let mut n_z = 0usize;
        for s in 0..n {
            if self.slot_val(s) != 0.0 {
                nz[n_nz] = s;
                n_nz += 1;
            } else {
                z[n_z] = s;
                n_z += 1;
            }
        }
        let u = rng.gen::<f32>();
        if (u < 0.25 && n_z > 0) || n_nz == 0 {
            let s = z[rng.gen_range(0..n_z)];
            let (target, is_add_w, is_even_rate) = self.slot_mut(s);
            *target = if is_even_rate {
                sample_rate_w(rng)
            } else if is_add_w {
                sample_add_w(rng)
            } else {
                sample_scale_free_delta(rng)
            };
            *target = if target.is_finite() { target.clamp(-TCPU_F16_MAX, TCPU_F16_MAX) } else { 0.0 };
        } else if u < 0.50 && n_nz > 1 {
            let s = nz[rng.gen_range(0..n_nz)];
            let (target, _, _) = self.slot_mut(s);
            *target = 0.0;
        } else {
            let s = nz[rng.gen_range(0..n_nz)];
            let (target, _, is_even_rate) = self.slot_mut(s);
            tune_active_scalar_scale_free(target, is_even_rate, rng);
        }
    }

    /// Pack into exact 16-u32 (64-byte) cache-line format:
    /// `[0]=hdr(op|m_idx|m_src|orig_pc), [1..4]=p[0..8], [5..8]=q[0..8], [9..12]=g[0..8], [13..14]=w[0..4], [15]=masks`.
    pub fn pack_u32x16(&self, dst: &mut [u32], orig_pc: u8) {
        debug_assert_eq!(dst.len(), TCPU_OP_U32);
        dst[0] = (self.op as u32)
            | ((self.m_idx as u32) << 8)
            | ((self.m_src as u32) << 16)
            | ((orig_pc as u32) << 24);
        dst[1] = pack2(self.p[0], self.p[1]);
        dst[2] = pack2(self.p[2], self.p[3]);
        dst[3] = pack2(self.p[4], self.p[5]);
        dst[4] = pack2(self.p[6], self.p[7]);
        dst[5] = pack2(self.q[0], self.q[1]);
        dst[6] = pack2(self.q[2], self.q[3]);
        dst[7] = pack2(self.q[4], self.q[5]);
        dst[8] = pack2(self.q[6], self.q[7]);
        dst[9] = pack2(self.g[0], self.g[1]);
        dst[10] = pack2(self.g[2], self.g[3]);
        dst[11] = pack2(self.g[4], self.g[5]);
        dst[12] = pack2(self.g[6], self.g[7]);
        dst[13] = pack2(self.w[0], self.w[1]);
        dst[14] = pack2(self.w[2], self.w[3]);

        let p_len = if self.op == OP_S_BILIN { TCPU_SIN } else { TCPU_VIN };
        let q_len = match self.op {
            OP_S_BILIN => TCPU_SIN,
            OP_V_NL | OP_V_DOT | OP_M_WRITE => TCPU_VIN,
            OP_M_READ => 2,
            _ => 0,
        };
        let mut p_mask = 0u32;
        for i in 0..p_len {
            if q16(self.p[i]) != 0.0 {
                p_mask |= 1u32 << i;
            }
        }
        let mut q_mask = 0u32;
        for i in 0..q_len {
            if q16(self.q[i]) != 0.0 {
                q_mask |= 1u32 << i;
            }
        }
        let mut g_mask = 0u32;
        if uses_g(self.op) {
            for i in 0..TCPU_SIN {
                if q16(self.g[i]) != 0.0 {
                    g_mask |= 1u32 << i;
                }
            }
        }
        let mut w_mask = 0u32;
        for i in 0..TCPU_NV {
            if q16(self.w[i]) != 0.0 {
                w_mask |= 1u32 << i;
            }
        }
        dst[15] = p_mask | (q_mask << 8) | (g_mask << 16) | (w_mask << 24);
    }

    fn input_cosine(&self, other: &Self) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut acc = |xs: &[f32], ys: &[f32]| {
            for (&a, &b) in xs.iter().zip(ys.iter()) {
                let (af, bf) = (a as f64, b as f64);
                dot += af * bf;
                na += af * af;
                nb += bf * bf;
            }
        };
        match self.op {
            OP_S_BILIN => {
                acc(&self.p, &other.p);
                acc(&self.q, &other.q);
            }
            OP_S_DAMP | OP_V_DAMP => {
                acc(&self.g, &other.g);
            }
            OP_V_LIN => {
                acc(&self.p[..TCPU_VIN], &other.p[..TCPU_VIN]);
                acc(&self.g, &other.g);
            }
            OP_V_NL => {
                acc(&self.p[..TCPU_VIN], &other.p[..TCPU_VIN]);
                acc(&self.q, &other.q);
            }
            OP_V_NORM => {
                acc(&self.p[..TCPU_VIN], &other.p[..TCPU_VIN]);
            }
            OP_V_DOT => {
                acc(&self.p[..TCPU_VIN], &other.p[..TCPU_VIN]);
                acc(&self.q[..TCPU_VIN], &other.q[..TCPU_VIN]);
            }
            OP_M_READ => {
                acc(&self.p[..TCPU_VIN], &other.p[..TCPU_VIN]);
                acc(&self.q[..2], &other.q[..2]);
            }
            OP_M_WRITE => {
                acc(&self.p[..TCPU_VIN], &other.p[..TCPU_VIN]);
                acc(&self.q[..TCPU_VIN], &other.q[..TCPU_VIN]);
                acc(&self.g, &other.g);
            }
            _ => {}
        }
        let den = (na * nb).sqrt();
        if den > 1e-12 { dot / den } else { 0.0 }
    }

    fn fmt_lin(xs: &[f32], names: &[&str]) -> String {
        let mut parts = Vec::new();
        for (&v, &n) in xs.iter().zip(names.iter()) {
            let vq = q16(v);
            if vq.abs() >= 0.02 {
                parts.push(format!("{vq:+.2}*{n}"));
            } else if vq.abs() >= 0.0005 {
                parts.push(format!("{vq:+.4}*{n}"));
            }
        }
        if parts.is_empty() {
            "0".to_string()
        } else {
            format!("({})", parts.join(" "))
        }
    }

    pub fn format_asm(&self) -> String {
        const VNAMES: [&str; TCPU_VIN] = ["V0", "V1", "V2", "V3", "I", "Z"];
        const SNAMES: [&str; TCPU_SIN] = ["S0", "S1", "S2", "S3", "REW", "REW_C", "DONE", "1"];
        const WVN: [&str; TCPU_NV] = ["V0", "V1", "V2", "V3"];
        const WSN: [&str; TCPU_NS] = ["S0", "S1", "S2", "S3"];
        let wv = Self::fmt_lin(&self.w, &WVN);
        let ws = Self::fmt_lin(&self.w, &WSN);
        let gs = Self::fmt_lin(&self.g, &SNAMES);
        match self.op {
            OP_S_BILIN => format!(
                "S_BILIN {ws} += {} * {}",
                Self::fmt_lin(&self.p, &SNAMES),
                Self::fmt_lin(&self.q, &SNAMES),
            ),
            OP_S_DAMP => format!("S_DAMP  {ws} *= exp(-({gs} * w)^2)"),
            OP_V_LIN => format!(
                "V_LIN   {wv} += {gs} * {}",
                Self::fmt_lin(&self.p[..TCPU_VIN], &VNAMES),
            ),
            OP_V_NL => {
                let c0 = q16(self.q[6]);
                let c1 = q16(self.q[7]);
                format!(
                    "V_NL    {wv} += {} * ({c1:+.2}{:+.2}/sqrt(1+y^2)) | y={}",
                    Self::fmt_lin(&self.p[..TCPU_VIN], &VNAMES),
                    c0 - c1,
                    Self::fmt_lin(&self.q[..TCPU_VIN], &VNAMES),
                )
            }
            OP_V_DAMP => format!("V_DAMP  {wv} *= exp(-({gs} * w)^2)"),
            OP_V_NORM => format!(
                "V_NORM  {wv} += norm({})",
                Self::fmt_lin(&self.p[..TCPU_VIN], &VNAMES),
            ),
            OP_V_DOT => format!(
                "V_DOT   {ws} += dot({}, {})/24",
                Self::fmt_lin(&self.p[..TCPU_VIN], &VNAMES),
                Self::fmt_lin(&self.q[..TCPU_VIN], &VNAMES),
            ),
            OP_M_READ => format!(
                "M_READ  {wv} += ({:+.2}*M{} {:+.2}*M{}^T) * {}",
                q16(self.q[0]),
                self.m_idx,
                q16(self.q[1]),
                self.m_idx,
                Self::fmt_lin(&self.p[..TCPU_VIN], &VNAMES),
            ),
            OP_M_WRITE => format!(
                "M_WRITE M{}: damp({:.3}, g*{:+.3})*M{} + g*({:+.3}*({} (x) {}) {:+.3}*M{}) | g={gs}",
                self.m_idx,
                exp_damp(q16(self.w[1])),
                q16(self.w[2]),
                self.m_idx,
                q16(self.w[0]),
                Self::fmt_lin(&self.p[..TCPU_VIN], &VNAMES),
                Self::fmt_lin(&self.q[..TCPU_VIN], &VNAMES),
                q16(self.w[3]),
                self.m_src,
            ),
            _ => "NOP".to_string(),
        }
    }
}

fn default_v_damp() -> [f32; TCPU_NV] {
    [0.0; TCPU_NV]
}

fn default_s_damp() -> [f32; TCPU_NS] {
    [0.0; TCPU_NS]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TcpuGenome {
    pub ops: Vec<TcpuInstr>,
    #[serde(default = "default_v_damp")]
    pub v_damp: [f32; TCPU_NV],
    #[serde(default = "default_s_damp")]
    pub s_damp: [f32; TCPU_NS],
}

impl TcpuGenome {
    pub fn empty() -> Self {
        Self {
            ops: Vec::new(),
            v_damp: [0.0; TCPU_NV],
            s_damp: [0.0; TCPU_NS],
        }
    }

    pub fn mat_op_count(&self) -> usize {
        self.ops.iter().filter(|i| i.is_matrix_op()).count()
    }

    pub fn enforce_limits(&mut self) {
        for x in self.v_damp.iter_mut().chain(self.s_damp.iter_mut()) {
            *x = if x.is_finite() { x.clamp(-TCPU_F16_MAX, TCPU_F16_MAX) } else { 0.0 };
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
        // Symmetric unbiased initialization across ALL V and S registers (N(0, 1) => median keep ≈ 0.63)
        let mut v_damp = [0.0f32; TCPU_NV];
        let mut s_damp = [0.0f32; TCPU_NS];
        for j in 0..TCPU_NV {
            v_damp[j] = gauss_f32(&mut rng);
        }
        for j in 0..TCPU_NS {
            s_damp[j] = gauss_f32(&mut rng);
        }
        let mut g = Self { ops, v_damp, s_damp };
        g.enforce_limits();
        g
    }

    /// Pack program into GPU u32 buffer. Returns `(n_emitted_ops, k_live_matrices, live_mat_ops)`.
    /// When `compact_evolve == true`, performs 100% bit-exact dead-op & dead-matrix elimination
    /// and remaps live matrices to compact slots `0..k_live-1`, preserving `orig_pc` in `ins[0]`
    /// so hash-seeded stochastic rounding stays 100% bit-exact between compact and full modes.
    pub fn pack_into_ex(&self, dst_prog: &mut [u32], compact_evolve: bool) -> (i32, usize, usize) {
        debug_assert_eq!(dst_prog.len(), TCPU_PROG_U32);

        let raw_ops = &self.ops[..self.ops.len().min(TCPU_MAX_OPS)];
        let mut written_m = [!compact_evolve; TCPU_K];
        let mut live_m = [!compact_evolve; TCPU_K];
        if compact_evolve {
            // Forward liveness from blank M_0 = 0
            for _ in 0..TCPU_K {
                for ins in raw_ops {
                    if ins.op == OP_M_WRITE {
                        let has_g = ins.g.iter().any(|&x| q16(x) != 0.0);
                        if !has_g {
                            continue;
                        }
                        let dst_m = (ins.m_idx as usize) % TCPU_K;
                        let src_m = (ins.m_src as usize) % TCPU_K;
                        let out_nz = q16(ins.w[0]) != 0.0
                            && ins.p[..TCPU_VIN].iter().any(|&x| q16(x) != 0.0)
                            && ins.q[..TCPU_VIN].iter().any(|&x| q16(x) != 0.0);
                        let mix_nz = q16(ins.w[3]) != 0.0 && written_m[src_m];
                        if out_nz || mix_nz {
                            written_m[dst_m] = true;
                        }
                    }
                }
            }
            // Backward liveness: allocate L3 matrix slot only if BOTH written AND read
            let mut read_m = [false; TCPU_K];
            for ins in raw_ops {
                if ins.op == OP_M_READ {
                    let has_w = ins.w.iter().any(|&x| q16(x) != 0.0);
                    let has_p = ins.p[..TCPU_VIN].iter().any(|&x| q16(x) != 0.0);
                    if has_w && has_p && (q16(ins.q[0]) != 0.0 || q16(ins.q[1]) != 0.0) {
                        read_m[(ins.m_idx as usize) % TCPU_K] = true;
                    }
                }
            }
            for _ in 0..TCPU_K {
                for ins in raw_ops {
                    if ins.op == OP_M_WRITE {
                        let dst_m = (ins.m_idx as usize) % TCPU_K;
                        if !read_m[dst_m] {
                            continue;
                        }
                        let has_g = ins.g.iter().any(|&x| q16(x) != 0.0);
                        if has_g && q16(ins.w[3]) != 0.0 {
                            read_m[(ins.m_src as usize) % TCPU_K] = true;
                        }
                    }
                }
            }
            for m in 0..TCPU_K {
                live_m[m] = written_m[m] && read_m[m];
            }
        }

        let mut slot_of = [0u8; TCPU_K];
        let mut orig_of = [0u32; TCPU_K];
        let mut k_live = 0usize;
        for m in 0..TCPU_K {
            if live_m[m] {
                slot_of[m] = k_live as u8;
                orig_of[k_live] = m as u32;
                k_live += 1;
            }
        }

        let mut n_emit = 0usize;
        let mut live_mat_ops = 0usize;
        let mut uses_z = false;
        let mut uses_vhi = false;
        for (orig_pc, ins) in raw_ops.iter().enumerate() {
            let has_w = ins.w.iter().any(|&x| q16(x) != 0.0);
            let has_g = ins.g.iter().any(|&x| q16(x) != 0.0);
            if compact_evolve {
                if ins.op == OP_NOP || !has_w {
                    continue;
                }
                match ins.op {
                    OP_S_BILIN => {
                        if !ins.p.iter().any(|&x| q16(x) != 0.0) || !ins.q.iter().any(|&x| q16(x) != 0.0) {
                            continue;
                        }
                    }
                    OP_S_DAMP | OP_V_DAMP => {
                        if !has_g {
                            continue;
                        }
                    }
                    OP_V_LIN => {
                        if !has_g || !ins.p[..TCPU_VIN].iter().any(|&x| q16(x) != 0.0) {
                            continue;
                        }
                    }
                    OP_V_NL => {
                        if !ins.p[..TCPU_VIN].iter().any(|&x| q16(x) != 0.0)
                            || (q16(ins.q[6]) == 0.0 && q16(ins.q[7]) == 0.0)
                        {
                            continue;
                        }
                    }
                    OP_V_NORM => {
                        if !ins.p[..TCPU_VIN].iter().any(|&x| q16(x) != 0.0) {
                            continue;
                        }
                    }
                    OP_V_DOT => {
                        if !ins.p[..TCPU_VIN].iter().any(|&x| q16(x) != 0.0)
                            || !ins.q[..TCPU_VIN].iter().any(|&x| q16(x) != 0.0)
                        {
                            continue;
                        }
                    }
                    OP_M_READ => {
                        let dst_m = (ins.m_idx as usize) % TCPU_K;
                        if !live_m[dst_m]
                            || !ins.p[..TCPU_VIN].iter().any(|&x| q16(x) != 0.0)
                            || (q16(ins.q[0]) == 0.0 && q16(ins.q[1]) == 0.0)
                        {
                            continue;
                        }
                    }
                    OP_M_WRITE => {
                        let dst_m = (ins.m_idx as usize) % TCPU_K;
                        if !live_m[dst_m] {
                            continue;
                        }
                        if q16(ins.w[1]) == 0.0 && (!has_g || (q16(ins.w[0]) == 0.0 && q16(ins.w[2]) == 0.0 && q16(ins.w[3]) == 0.0)) {
                            continue;
                        }
                    }
                    _ => continue,
                }
            }
            let mut packed_ins = *ins;
            if packed_ins.is_matrix_op() {
                live_mat_ops += 1;
                if compact_evolve {
                    let dst_m = (packed_ins.m_idx as usize) % TCPU_K;
                    let src_m = (packed_ins.m_src as usize) % TCPU_K;
                    packed_ins.m_idx = slot_of[dst_m];
                    if packed_ins.op == OP_M_WRITE && !live_m[src_m] {
                        packed_ins.w[3] = 0.0;
                        packed_ins.m_src = 0;
                    } else {
                        packed_ins.m_src = if live_m[src_m] { slot_of[src_m] } else { 0 };
                    }
                }
            }
            // Track Z usage (index 5) and high FP32 vector register V[1..3] usage
            match packed_ins.op {
                OP_V_LIN | OP_V_NORM | OP_M_READ => {
                    if q16(packed_ins.p[5]) != 0.0 {
                        uses_z = true;
                    }
                    if packed_ins.p[1..4].iter().any(|&x| q16(x) != 0.0)
                        || packed_ins.w[1..4].iter().any(|&x| q16(x) != 0.0)
                    {
                        uses_vhi = true;
                    }
                }
                OP_V_DAMP => {
                    if packed_ins.w[1..4].iter().any(|&x| q16(x) != 0.0) {
                        uses_vhi = true;
                    }
                }
                OP_V_NL => {
                    if q16(packed_ins.p[5]) != 0.0 || q16(packed_ins.q[5]) != 0.0 {
                        uses_z = true;
                    }
                    if packed_ins.p[1..4].iter().any(|&x| q16(x) != 0.0)
                        || packed_ins.q[1..4].iter().any(|&x| q16(x) != 0.0)
                        || packed_ins.w[1..4].iter().any(|&x| q16(x) != 0.0)
                    {
                        uses_vhi = true;
                    }
                }
                OP_V_DOT => {
                    if q16(packed_ins.p[5]) != 0.0 || q16(packed_ins.q[5]) != 0.0 {
                        uses_z = true;
                    }
                    if packed_ins.p[1..4].iter().any(|&x| q16(x) != 0.0)
                        || packed_ins.q[1..4].iter().any(|&x| q16(x) != 0.0)
                    {
                        uses_vhi = true;
                    }
                }
                OP_M_WRITE => {
                    if q16(packed_ins.w[0]) != 0.0 && packed_ins.g.iter().any(|&x| q16(x) != 0.0) {
                        if q16(packed_ins.p[5]) != 0.0 || q16(packed_ins.q[5]) != 0.0 {
                            uses_z = true;
                        }
                        if packed_ins.p[1..4].iter().any(|&x| q16(x) != 0.0)
                            || packed_ins.q[1..4].iter().any(|&x| q16(x) != 0.0)
                        {
                            uses_vhi = true;
                        }
                    }
                }
                _ => {}
            }
            let off = TCPU_PROG_HDR_U32 + n_emit * TCPU_OP_U32;
            packed_ins.pack_u32x16(&mut dst_prog[off..off + TCPU_OP_U32], orig_pc as u8);
            n_emit += 1;
        }
        let meta: u32 = (k_live as u32)
            | (orig_of[0] << 4)
            | (orig_of[1] << 8)
            | (orig_of[2] << 12)
            | (orig_of[3] << 16)
            | ((uses_z as u32) << 20)
            | ((uses_vhi as u32) << 21);
        dst_prog[0] = meta;
        dst_prog[1] = pack2(self.v_damp[0], self.v_damp[1]);
        dst_prog[2] = pack2(self.v_damp[2], self.v_damp[3]);
        dst_prog[3] = pack2(self.s_damp[0], self.s_damp[1]);
        dst_prog[4] = pack2(self.s_damp[2], self.s_damp[3]);
        for v in &mut dst_prog[TCPU_PROG_HDR_U32 + n_emit * TCPU_OP_U32..] {
            *v = 0;
        }
        (n_emit as i32, k_live, live_mat_ops)
    }

    pub fn pack_into(&self, dst_prog: &mut [u32]) -> i32 {
        self.pack_into_ex(dst_prog, false).0
    }

    /// Exact Ohno gene duplication across all 9 opcodes:
    /// - Additive ops: `w' = 0.5 * w` (`0.5w + 0.5w == w` exact)
    /// - Exponential damping ops (`S_DAMP`, `V_DAMP`): `w' = w / √2` (`exp(-(w/√2*g)^2)^2 == exp(-(w*g)^2)` exact)
    /// - `M_WRITE`: `w[0], w[3] *= 0.5`, `w[1], w[2] *= 1/√2`.
    pub fn ohno_dup_at(&mut self, idx: usize) -> bool {
        if self.ops.len() >= TCPU_EVO_MAX_OPS || idx >= self.ops.len() {
            return false;
        }
        if self.ops[idx].is_matrix_op() && self.mat_op_count() >= TCPU_EVO_MAX_MAT_OPS {
            return false;
        }
        match self.ops[idx].op {
            OP_S_DAMP | OP_V_DAMP => {
                for j in 0..TCPU_NV {
                    self.ops[idx].w[j] *= std::f32::consts::FRAC_1_SQRT_2;
                }
            }
            OP_M_WRITE => {
                self.ops[idx].w[0] *= 0.5;
                self.ops[idx].w[1] *= std::f32::consts::FRAC_1_SQRT_2;
                self.ops[idx].w[2] *= std::f32::consts::FRAC_1_SQRT_2;
                self.ops[idx].w[3] *= 0.5;
            }
            _ => {
                for j in 0..TCPU_NV {
                    self.ops[idx].w[j] *= 0.5;
                }
            }
        }
        let dup = self.ops[idx];
        self.ops.insert(idx + 1, dup);
        true
    }

    /// Exact algebraic inverse of Ohno duplication across all 9 opcodes.
    pub fn try_ohno_merge(&mut self) -> bool {
        if self.ops.len() <= 2 {
            return false;
        }
        let mut best_pair: Option<(usize, usize, f64)> = None;
        for i in 0..self.ops.len() {
            for j in (i + 1)..self.ops.len() {
                let a = &self.ops[i];
                let b = &self.ops[j];
                if a.op != b.op {
                    continue;
                }
                if a.is_matrix_op() && a.m_idx != b.m_idx {
                    continue;
                }
                if a.op == OP_M_WRITE && a.m_src != b.m_src {
                    continue;
                }
                let cos = a.input_cosine(b);
                if best_pair.map_or(true, |(_, _, bc)| cos > bc) {
                    best_pair = Some((i, j, cos));
                }
            }
        }
        let Some((i, j, _)) = best_pair else {
            return false;
        };
        let a = self.ops[i];
        let b = self.ops[j];
        let na = a.effect_norm_sq().sqrt() as f32;
        let nb = b.effect_norm_sq().sqrt() as f32;
        let (wa, wb) = if na + nb > 1e-12 {
            (na / (na + nb), nb / (na + nb))
        } else {
            (0.5, 0.5)
        };
        let mut m = a;
        for k in 0..TCPU_SIN {
            m.p[k] = wa * a.p[k] + wb * b.p[k];
            m.q[k] = wa * a.q[k] + wb * b.q[k];
            m.g[k] = wa * a.g[k] + wb * b.g[k];
        }
        let combine_rate = |u: f32, v: f32| -> f32 {
            let sgn = if u + v >= 0.0 { 1.0 } else { -1.0 };
            sgn * u.hypot(v)
        };
        match m.op {
            OP_S_DAMP | OP_V_DAMP => {
                for d in 0..TCPU_NV {
                    m.w[d] = combine_rate(a.w[d], b.w[d]);
                }
            }
            OP_M_WRITE => {
                m.w[0] = a.w[0] + b.w[0];
                m.w[1] = combine_rate(a.w[1], b.w[1]);
                m.w[2] = combine_rate(a.w[2], b.w[2]);
                m.w[3] = a.w[3] + b.w[3];
            }
            _ => {
                for d in 0..TCPU_NV {
                    m.w[d] = a.w[d] + b.w[d];
                }
            }
        }
        m.sanitize();
        self.ops[i] = m;
        self.ops.remove(j);
        true
    }

    /// Balanced reversible neutral-network & exact Ohno dup/merge mutation suite (ZERO log_sigma, ZERO annealing).
    pub fn mutate_birth<R: Rng + ?Sized>(&self, rng: &mut R) -> Self {
        let mut g = self.clone();
        if g.ops.is_empty() {
            g.ops.push(TcpuInstr::random(rng, true, 0.08));
            return g;
        }
        let r = rng.gen::<f32>();
        if r < 0.66 {
            let k_max = g.ops.len().clamp(8, 24);
            let k = sample_power_law_k(rng, k_max);
            for _ in 0..k {
                if rng.gen_ratio(1, 14) {
                    let j = rng.gen_range(0..(TCPU_NV + TCPU_NS));
                    let target = if j < TCPU_NV {
                        &mut g.v_damp[j]
                    } else {
                        &mut g.s_damp[j - TCPU_NV]
                    };
                    if *target == 0.0 {
                        *target = sample_rate_w(rng);
                    } else if rng.gen::<f32>() < 0.20 {
                        *target = 0.0; // exact keep = 1.0 (infinite persistence reachable in 1 mutation!)
                    } else {
                        tune_active_scalar_scale_free(target, true, rng);
                    }
                } else {
                    let idx = rng.gen_range(0..g.ops.len());
                    g.ops[idx].mutate_one_float(rng);
                }
            }
        } else if r < 0.70 {
            let idx = rng.gen_range(0..g.ops.len());
            if !g.ohno_dup_at(idx) {
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.75 {
            if !g.try_ohno_merge() {
                let idx = rng.gen_range(0..g.ops.len());
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.82 {
            if g.ops.len() < TCPU_EVO_MAX_OPS {
                let allow_m = g.mat_op_count() < TCPU_EVO_MAX_MAT_OPS;
                let ins = TcpuInstr::random(rng, allow_m, 0.0);
                let pos = rng.gen_range(0..=g.ops.len());
                g.ops.insert(pos, ins);
            } else {
                let idx = rng.gen_range(0..g.ops.len());
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.90 {
            if g.ops.len() > 2 {
                let del = rng.gen_range(0..g.ops.len());
                g.ops.remove(del);
            } else {
                let idx = rng.gen_range(0..g.ops.len());
                g.ops[idx].mutate_one_float(rng);
            }
        } else if r < 0.97 {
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
                let allow_m = was_mat || g.mat_op_count() < TCPU_EVO_MAX_MAT_OPS;
                let max_op = if allow_m { N_OPCODES } else { OP_V_DOT };
                let old_op = g.ops[idx].op;
                let mut new_op = rng.gen_range(1..=max_op);
                if new_op == old_op {
                    new_op = (old_op % max_op) + 1;
                }
                if p_domain(old_op) != p_domain(new_op) {
                    init_sparse_ports(&mut g.ops[idx].p, p_domain(new_op), rng);
                }
                if q_domain(old_op) != q_domain(new_op) {
                    init_sparse_ports(&mut g.ops[idx].q, q_domain(new_op), rng);
                }
                if new_op == OP_V_NL && g.ops[idx].q[6] == 0.0 && g.ops[idx].q[7] == 0.0 {
                    let pick = if rng.gen::<bool>() { 6 } else { 7 };
                    g.ops[idx].q[pick] = gauss_f32(rng) * 0.60;
                }
                if uses_g(new_op) && !uses_g(old_op) {
                    init_sparse_ports(&mut g.ops[idx].g, PortDomain::Scalar, rng);
                }
                g.ops[idx].op = new_op;
                g.ops[idx].w = [0.0; TCPU_NV];
                if new_op == OP_M_WRITE {
                    let u = rng.gen::<f32>();
                    if u < 0.65 {
                        g.ops[idx].w[0] = gauss_f32(rng) * 0.05;
                    } else if u < 0.85 {
                        g.ops[idx].w[3] = gauss_f32(rng) * 0.05;
                    } else {
                        g.ops[idx].w[0] = gauss_f32(rng) * 0.05;
                        g.ops[idx].w[3] = gauss_f32(rng) * 0.05;
                    }
                    if rng.gen::<f32>() < 0.40 {
                        g.ops[idx].w[1] = sample_rate_w(rng);
                    }
                } else if new_op == OP_S_DAMP || new_op == OP_V_DAMP {
                    let j = rng.gen_range(0..TCPU_NV);
                    g.ops[idx].w[j] = sample_rate_w(rng);
                } else {
                    let j = rng.gen_range(0..TCPU_NV);
                    g.ops[idx].w[j] = gauss_f32(rng) * 0.05;
                }
                g.ops[idx].sanitize();
            }
        } else if g.ops.len() >= 2 {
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

    pub fn recombine_and_mutate<R: Rng + ?Sized>(p1: &Self, p2: &Self, rng: &mut R) -> Self {
        let mut ops = Vec::with_capacity(TCPU_MAX_OPS);
        if p1.ops.is_empty() || p2.ops.is_empty() {
            ops = if p1.ops.is_empty() { p2.ops.clone() } else { p1.ops.clone() };
        } else if rng.gen::<bool>() {
            let n = p1.ops.len().max(p2.ops.len());
            for i in 0..n {
                match (p1.ops.get(i), p2.ops.get(i)) {
                    (Some(a), Some(b)) if a.op == b.op && a.m_idx == b.m_idx => {
                        let mut c = *a;
                        for j in 0..TCPU_SIN {
                            if rng.gen::<bool>() { c.p[j] = b.p[j]; }
                            if rng.gen::<bool>() { c.q[j] = b.q[j]; }
                            if rng.gen::<bool>() { c.g[j] = b.g[j]; }
                        }
                        for j in 0..TCPU_NV {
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
            "TensorCPU v16 9-Op Compact Residual B_24 Program (len={}, mat_ops={}):\n",
            self.ops.len(),
            self.mat_op_count()
        ));
        out.push_str(&format!(
            "  keep: V=[{:.2}, {:.2}, {:.2}, {:.2}] S=[{:.2}, {:.2}, {:.2}, {:.2}]\n",
            exp_damp(q16(self.v_damp[0])),
            exp_damp(q16(self.v_damp[1])),
            exp_damp(q16(self.v_damp[2])),
            exp_damp(q16(self.v_damp[3])),
            exp_damp(q16(self.s_damp[0])),
            exp_damp(q16(self.s_damp[1])),
            exp_damp(q16(self.s_damp[2])),
            exp_damp(q16(self.s_damp[3])),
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

/// Exact CPU parity oracle matching `kernels/hc_tcpu.hip` (TensorCPU v8:
/// FP32 V/S + FP16 M with deterministic hash-seeded stochastic rounding + DSP saturation `±4096`).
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
    pub rew_mean: f32,
    pub rew_var: f32,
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
            rew_mean: 0.0,
            rew_var: 1.0,
            rew_count: TCPU_RMS_COUNT_INIT,
            steps_done: 0,
        };
        st.reset(life_seed);
        st
    }

    fn reset_norms(&mut self) {
        self.obs_mean = [0.0; HC_OBS_DIM];
        self.obs_var = [1.0; HC_OBS_DIM];
        self.obs_count = TCPU_RMS_COUNT_INIT;
        self.rew_mean = 0.0;
        self.rew_var = 1.0;
        self.rew_count = TCPU_RMS_COUNT_INIT;
        self.steps_done = 0;
    }

    pub fn reset(&mut self, life_seed: u64) {
        self.life_seed = life_seed;
        self.m = [[0.0; TCPU_W * TCPU_W]; TCPU_K];
        self.m0 = [[0.0; TCPU_W * TCPU_W]; TCPU_K];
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

    /// Per-matrix honest rank diagnostics (immune to diagonal `c*I` inflation & unused-matrix spoofing):
    /// returns `(||M_k||_F, ||ΔM_k||_F, offdiag_rk(M_k)/24, offdiag_rk(ΔM_k)/24, act_obs_rk(M_k)/6)`.
    pub fn matrix_rank_summary(&self, k: usize) -> (f64, f64, f64, f64, f64) {
        let mk = &self.m[k];
        let m0k = &self.m0[k];
        let mut m2 = 0.0f64;
        let mut d2 = 0.0f64;
        let mut m_off = [0.0f32; TCPU_W * TCPU_W];
        let mut dm_off = [0.0f32; TCPU_W * TCPU_W];
        for r in 0..TCPU_W {
            for c in 0..TCPU_W {
                let idx = r * TCPU_W + c;
                let a = mk[idx] as f64;
                let d = (mk[idx] - m0k[idx]) as f64;
                m2 += a * a;
                d2 += d * d;
                if r != c {
                    m_off[idx] = mk[idx];
                    dm_off[idx] = mk[idx] - m0k[idx];
                }
            }
        }
        let mut act_obs = [0.0f32; HC_ACT_DIM * HC_OBS_DIM];
        for r in 0..HC_ACT_DIM {
            for c in 0..HC_OBS_DIM {
                act_obs[r * HC_OBS_DIM + c] = mk[(17 + r) * TCPU_W + c];
            }
        }
        let rk_m = participation_rank_rows(&m_off, 0, TCPU_W, TCPU_W);
        let rk_dm = participation_rank_rows(&dm_off, 0, TCPU_W, TCPU_W);
        let act_rk = participation_rank_rows(&act_obs, 0, HC_ACT_DIM, HC_OBS_DIM);
        (m2.sqrt(), d2.sqrt(), rk_m, rk_dm, act_rk)
    }

    /// `[dom_offdiag_rk(M)/24, dom_act_obs_rk(M)/6, n_changed_M/K, max_drift_M]`
    pub fn ranks(&self) -> [f64; 4] {
        let mut dom_k = 0usize;
        let mut max_drift = -1.0f64;
        let mut changed = 0usize;
        for k in 0..TCPU_K {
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
        let (_, _, dom_rk, _, dom_act_rk) = self.matrix_rank_summary(dom_k);
        [dom_rk, dom_act_rk, changed as f64, max_drift.max(0.0)]
    }

    #[inline]
    fn dot_s8(&self, c: &[f32; TCPU_SIN], rew_raw: f32, rew_cen: f32, done_p: f32) -> f32 {
        q16(c[0]) * self.s[0]
            + q16(c[1]) * self.s[1]
            + q16(c[2]) * self.s[2]
            + q16(c[3]) * self.s[3]
            + q16(c[4]) * rew_raw
            + q16(c[5]) * rew_cen
            + q16(c[6]) * done_p
            + q16(c[7])
    }

    #[inline]
    fn mix_v6(&self, c: &[f32; TCPU_SIN], inp: &[f32; TCPU_W], z: &[f32; TCPU_W]) -> [f32; TCPU_W] {
        let mut k = [0.0f32; TCPU_VIN];
        for r in 0..TCPU_VIN {
            k[r] = q16(c[r]);
        }
        let mut out = [0.0f32; TCPU_W];
        for d in 0..TCPU_NV {
            let kd = k[d];
            if kd != 0.0 {
                for j in 0..TCPU_W {
                    out[j] += kd * self.v[d][j];
                }
            }
        }
        if k[4] != 0.0 {
            let k4 = k[4];
            for j in 0..TCPU_W {
                out[j] += k4 * inp[j];
            }
        }
        if k[5] != 0.0 {
            let k5 = k[5];
            for j in 0..TCPU_W {
                out[j] += k5 * z[j];
            }
        }
        out
    }

    #[inline]
    fn scatter_s4(&mut self, term: f32, w: &[f32; TCPU_NS]) {
        let tf = sat_f32(term);
        for d in 0..TCPU_NS {
            let wd = w[d];
            if wd == 0.0 {
                continue;
            }
            self.s[d] = sat_f32(self.s[d] + wd * tf);
        }
    }

    #[inline]
    fn scatter_v4(&mut self, term: &[f32; TCPU_W], w: &[f32; TCPU_NV]) {
        for d in 0..TCPU_NV {
            let wd = w[d];
            if wd == 0.0 {
                continue;
            }
            for j in 0..TCPU_W {
                let tj = sat_f32(term[j]);
                self.v[d][j] = sat_f32(self.v[d][j] + wd * tj);
            }
        }
    }

    /// Unified fixed-timescale capped-Welford EMA observation adaptation (`τ = TCPU_REW_EMA_TAU`, zero arbitrary clip):
    /// exact same channel adaptation law as `norm_rew_ema`.
    #[inline]
    fn norm_obs_welford(&mut self, raw_obs: &[f32]) -> [f32; TCPU_W] {
        let eff_n = (self.obs_count + 1.0).min(TCPU_REW_EMA_TAU);
        let alpha = 1.0 / eff_n;
        let one_m_alpha = 1.0 - alpha;
        let mut inp = [0.0f32; TCPU_W];
        for j in 0..HC_OBS_DIM {
            let x = raw_obs[j];
            let delta = x - self.obs_mean[j];
            let m_new = self.obs_mean[j] + alpha * delta;
            let delta2 = x - m_new;
            let v_new = (one_m_alpha * self.obs_var[j] + alpha * delta * delta2).max(0.0);
            self.obs_mean[j] = m_new;
            self.obs_var[j] = v_new;
            inp[j] = (x - m_new) / (v_new + TCPU_RMS_EPS).sqrt();
        }
        self.obs_count = eff_n;
        inp[23] = 1.0;
        inp
    }

    /// Fixed-timescale capped-Welford EMA reward deviation (`τ = 200` steps):
    /// exact online Welford for steps 1..200, then fixed `α = 1/200` EMA so late-life
    /// improvements adapt back to mean 0.0 cleanly (strictly odd: `norm(-r) == -norm(r)`).
    #[inline]
    fn norm_rew_ema(&mut self, eff_rew: f32) -> f32 {
        let eff_n = (self.rew_count + 1.0).min(TCPU_REW_EMA_TAU);
        let alpha = 1.0 / eff_n;
        let delta = eff_rew - self.rew_mean;
        let m_new = self.rew_mean + alpha * delta;
        let delta2 = eff_rew - m_new;
        let v_new = ((1.0 - alpha) * self.rew_var + alpha * delta * delta2).max(0.0);
        self.rew_mean = m_new;
        self.rew_var = v_new;
        self.rew_count = eff_n;
        (eff_rew - m_new) / (v_new + TCPU_RMS_EPS).sqrt()
    }

    pub fn step(
        &mut self,
        genome: &TcpuGenome,
        inp: &[f32; TCPU_W],
        prev_rew: f32,
        done_pulse: f32,
    ) -> Option<[f32; HC_ACT_DIM]> {
        self.step_ex(genome, inp, prev_rew, done_pulse, false, false, false)
    }

    pub fn step_ex(
        &mut self,
        genome: &TcpuGenome,
        inp: &[f32; TCPU_W],
        prev_rew: f32,
        done_pulse: f32,
        freeze_ram: bool,
        clear_vs_after_step: bool,
        zero_obs: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        let i_vec = if zero_obs {
            let mut z = [0.0f32; TCPU_W];
            z[23] = 1.0;
            z
        } else {
            self.norm_obs_welford(&inp[..HC_OBS_DIM])
        };
        let (rew_raw, rew_cen) = if self.steps_done > 0 {
            (prev_rew, self.norm_rew_ema(prev_rew))
        } else {
            (0.0, 0.0)
        };
        let z_vec = det_step_z(self.life_seed, self.steps_done);
        let out = self.step_raw_normalized(
            genome,
            &i_vec,
            &z_vec,
            rew_raw,
            rew_cen,
            done_pulse,
            freeze_ram,
            clear_vs_after_step,
        );
        self.steps_done += 1;
        out
    }

    /// Execute one VM step on already-normalized `i_vec`, `z_vec`, `rew_raw`, `rew_cen`
    /// (used for exact B_24 core equivariance tests).
    #[allow(clippy::too_many_arguments)]
    pub fn step_raw_normalized(
        &mut self,
        genome: &TcpuGenome,
        i_vec: &[f32; TCPU_W],
        z_vec: &[f32; TCPU_W],
        rew_raw: f32,
        rew_cen: f32,
        done_pulse: f32,
        freeze_ram: bool,
        clear_vs_after_step: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        for (orig_pc, ins) in genome.ops.iter().take(TCPU_MAX_OPS).enumerate() {
            let w = [q16(ins.w[0]), q16(ins.w[1]), q16(ins.w[2]), q16(ins.w[3])];
            if w[0] == 0.0 && w[1] == 0.0 && w[2] == 0.0 && w[3] == 0.0 {
                continue;
            }
            let m_idx = (ins.m_idx as usize) % TCPU_K;
            let m_src = (ins.m_src as usize) % TCPU_K;
            match ins.op {
                OP_S_BILIN => {
                    let pv = self.dot_s8(&ins.p, rew_raw, rew_cen, done_pulse);
                    let qv = self.dot_s8(&ins.q, rew_raw, rew_cen, done_pulse);
                    self.scatter_s4(pv * qv, &w);
                }
                OP_S_DAMP => {
                    let gv = self.dot_s8(&ins.g, rew_raw, rew_cen, done_pulse);
                    if gv != 0.0 {
                        for d in 0..TCPU_NS {
                            if w[d] != 0.0 {
                                self.s[d] *= exp_damp(w[d] * gv);
                            }
                        }
                    }
                }
                OP_V_LIN => {
                    let gv = self.dot_s8(&ins.g, rew_raw, rew_cen, done_pulse);
                    if gv != 0.0 {
                        let x = self.mix_v6(&ins.p, i_vec, z_vec);
                        let ws = [
                            sat_f32(w[0] * gv),
                            sat_f32(w[1] * gv),
                            sat_f32(w[2] * gv),
                            sat_f32(w[3] * gv),
                        ];
                        self.scatter_v4(&x, &ws);
                    }
                }
                OP_V_NL => {
                    let c0 = q16(ins.q[6]);
                    let c1 = q16(ins.q[7]);
                    if c0 != 0.0 || c1 != 0.0 {
                        let x = self.mix_v6(&ins.p, i_vec, z_vec);
                        let y = self.mix_v6(&ins.q, i_vec, z_vec);
                        let mut term = [0.0f32; TCPU_W];
                        for j in 0..TCPU_W {
                            let ay = y[j].abs();
                            let inv_r = if ay > 1.0e16 { 0.0 } else { 1.0 / (y[j] * y[j] + 1.0).sqrt() };
                            let frac = c1 + (c0 - c1) * inv_r;
                            term[j] = x[j] * frac;
                        }
                        self.scatter_v4(&term, &w);
                    }
                }
                OP_V_DAMP => {
                    let gv = self.dot_s8(&ins.g, rew_raw, rew_cen, done_pulse);
                    if gv != 0.0 {
                        for d in 0..TCPU_NV {
                            if w[d] != 0.0 {
                                let dg = exp_damp(w[d] * gv);
                                for j in 0..TCPU_W {
                                    self.v[d][j] *= dg;
                                }
                            }
                        }
                    }
                }
                OP_V_NORM => {
                    let mut x = self.mix_v6(&ins.p, i_vec, z_vec);
                    let mut mx = 0.0f32;
                    for j in 0..TCPU_W {
                        x[j] = sat_f32(x[j]);
                        mx = mx.max(x[j].abs());
                    }
                    let mut term = [0.0f32; TCPU_W];
                    if mx > 1.0e16 {
                        let mut ss = 0.0f32;
                        for j in 0..TCPU_W {
                            let s = x[j] * 1.0e-25f32;
                            ss += s * s;
                        }
                        let scale = 1.0 / (ss * (1.0 / 24.0)).sqrt();
                        for j in 0..TCPU_W {
                            term[j] = scale * (x[j] * 1.0e-25f32);
                        }
                        self.scatter_v4(&term, &w);
                    } else if mx > 0.0 {
                        let mut ss = 0.0f32;
                        for j in 0..TCPU_W {
                            ss += x[j] * x[j];
                        }
                        let scale = 1.0 / (ss * (1.0 / 24.0) + 1.0e-12).sqrt();
                        for j in 0..TCPU_W {
                            term[j] = scale * x[j];
                        }
                        self.scatter_v4(&term, &w);
                    }
                }
                OP_V_DOT => {
                    let x = self.mix_v6(&ins.p, i_vec, z_vec);
                    let y = self.mix_v6(&ins.q, i_vec, z_vec);
                    let mut acc = 0.0f32;
                    for j in 0..TCPU_W {
                        acc += x[j] * y[j];
                    }
                    self.scatter_s4(acc * (1.0 / 24.0), &w);
                }
                OP_M_READ => {
                    let qa = q16(ins.q[0]);
                    let qb = q16(ins.q[1]);
                    let do_f = qa != 0.0;
                    let do_t = qb != 0.0;
                    if do_f || do_t {
                        let x = self.mix_v6(&ins.p, i_vec, z_vec);
                        let mk = &self.m[m_idx];
                        let mut term = [0.0f32; TCPU_W];
                        let mut yf = [0.0f32; TCPU_W];
                        for r in 0..TCPU_W {
                            let base = r * TCPU_W;
                            if do_f {
                                let mut acc = 0.0f32;
                                for j in 0..TCPU_W {
                                    acc += mk[base + j] * x[j];
                                }
                                yf[r] = qa * acc;
                            }
                            if do_t {
                                let sr = qb * x[r];
                                for j in 0..TCPU_W {
                                    term[j] += sr * mk[base + j];
                                }
                            }
                        }
                        if do_f {
                            for j in 0..TCPU_W {
                                term[j] += yf[j];
                            }
                        }
                        self.scatter_v4(&term, &w);
                    }
                }
                OP_M_WRITE => {
                    if !freeze_ram {
                        let gv = self.dot_s8(&ins.g, rew_raw, rew_cen, done_pulse);
                        let dg = exp_damp(w[1]) * exp_damp(w[2] * gv);
                        let do_out = gv != 0.0 && w[0] != 0.0;
                        let do_mix = gv != 0.0 && w[3] != 0.0;
                        if dg == 1.0 && !do_out && !do_mix {
                            continue;
                        }
                        let sc_out = if do_out { sat_f32(w[0] * gv) } else { 0.0 };
                        let sc_mix = if do_mix { sat_f32(w[3] * gv) } else { 0.0 };
                        let r13 = tcpu_sr_r13(self.life_seed, self.steps_done, orig_pc as u32);
                        let u = if do_out { self.mix_v6(&ins.p, i_vec, z_vec) } else { [0.0; TCPU_W] };
                        let v = if do_out { self.mix_v6(&ins.q, i_vec, z_vec) } else { [0.0; TCPU_W] };
                        let src_mat = self.m[m_src];
                        let md = &mut self.m[m_idx];
                        for r in 0..TCPU_W {
                            let sr = if do_out { sat_f32(sc_out * u[r]) } else { 0.0 };
                            let base = r * TCPU_W;
                            for j in 0..TCPU_W {
                                let mut val = dg * md[base + j];
                                if do_out {
                                    val += sr * v[j];
                                }
                                if do_mix {
                                    val += sc_mix * src_mat[base + j];
                                }
                                md[base + j] = sr_f32_to_f16(val, r13);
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
        if clear_vs_after_step {
            self.v = [[0.0; TCPU_W]; TCPU_NV];
            self.s = [0.0; TCPU_NS];
        } else {
            for d in 0..TCPU_NS {
                let sk = exp_damp(q16(genome.s_damp[d]));
                if sk != 1.0 {
                    self.s[d] *= sk;
                }
            }
            for d in 0..TCPU_NV {
                let vk = exp_damp(q16(genome.v_damp[d]));
                if vk != 1.0 {
                    for j in 0..TCPU_W {
                        self.v[d][j] *= vk;
                    }
                }
            }
        }
        Some(act)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcpuEvalMode {
    Normal = 0,
    /// Freezes M only (lets V and S persist — isolates M vs V/S memory).
    FreezeRam = 1,
    FreezeRamAfterEp1 = 2,
    /// Zeroes & freezes M AND clears V, S after every step (exact 0.0 bias control).
    ZeroRam = 3,
    ZeroReward = 4,
    NegatedReward = 5,
    ZeroObs = 6,
    ResetEachEpisode = 7,
    /// Freezes M AND clears V, S after every step (ZERO cross-step persistence in M, V, or S!).
    FreezeAllState = 8,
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
                ep_returns.push(TCPU_DIV_PENALTY as f64);
                continue;
            }
            let freeze_ram = matches!(
                mode,
                TcpuEvalMode::FreezeRam | TcpuEvalMode::ZeroRam | TcpuEvalMode::FreezeAllState
            ) || (mode == TcpuEvalMode::FreezeRamAfterEp1 && ep >= 1);
            let clear_vs = matches!(mode, TcpuEvalMode::ZeroRam | TcpuEvalMode::FreezeAllState);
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
                    clear_vs,
                    mode == TcpuEvalMode::ZeroObs,
                ) else {
                    diverged = true;
                    ep_ret = TCPU_DIV_PENALTY as f64;
                    break;
                };
                done_pulse = 0.0;
                let mut act = [0.0f64; HC_ACT_DIM];
                for k in 0..HC_ACT_DIM {
                    act[k] = act_f[k] as f64;
                }
                let (next_obs, rew) = env.step(&act);
                // Unified physics divergence guard identical to GPU kernel!
                if !rew.is_finite() || next_obs[0].abs() > 50.0 || next_obs[8].abs() > 200.0 {
                    diverged = true;
                    ep_ret = TCPU_DIV_PENALTY as f64;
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
    /// FreezeAllState return (freezes M and clears V, S after every step — ZERO cross-step persistence!).
    pub freeze_all_return: f64,
    /// FreezeRam return (freezes M only — lets V, S persist to isolate M vs V/S memory).
    pub freeze_ram_return: f64,
    pub freeze_ep1_return: f64,
    pub zero_ram_return: f64,
    pub ram_transfer_gain: f64,
    pub rew_ablation_gain: f64,
    pub opp_rew_gap: f64,
    pub memory_ablation_gain: f64,
    pub sensory_obs_gap: f64,
    pub final_norms: [f64; 4], // [||M||, ||M-M0||, ||V||, ||S||]
    pub final_ranks: [f64; 4], // [dom_offdiag_rk(M)/24, dom_act_obs_rk/6, changed_M/K, max_drift]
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
    let modes: &[TcpuEvalMode] = if run_ablations {
        &[
            TcpuEvalMode::Normal,
            TcpuEvalMode::FreezeAllState,
            TcpuEvalMode::FreezeRam,
            TcpuEvalMode::FreezeRamAfterEp1,
            TcpuEvalMode::ZeroRam,
            TcpuEvalMode::ZeroReward,
            TcpuEvalMode::NegatedReward,
            TcpuEvalMode::ResetEachEpisode,
            TcpuEvalMode::ZeroObs,
        ]
    } else {
        &[TcpuEvalMode::Normal]
    };
    let n_modes = modes.len();
    let flat_results: Vec<(Vec<f64>, [f64; 4], [f64; 4])> = (0..(n_modes * n_lives))
        .into_par_iter()
        .map(|idx| {
            let mi = idx / n_lives;
            let li = idx % n_lives;
            eval_tcpu_real_mujoco_seeded(
                model,
                genome,
                &resets_per_life[li],
                life_seeds[li],
                ep_len,
                modes[mi],
            )
        })
        .collect();

    let mode_rows = |mi: usize| -> Vec<Vec<f64>> {
        flat_results[mi * n_lives..(mi + 1) * n_lives]
            .iter()
            .map(|(x, _, _)| x.clone())
            .collect()
    };
    let mut final_norms = [0.0; 4];
    let mut final_ranks = [0.0; 4];
    for (_, n, r) in &flat_results[..n_lives] {
        for k in 0..4 {
            final_norms[k] += n[k] / (n_lives as f64);
            final_ranks[k] += r[k] / (n_lives as f64);
        }
    }
    let norm = mode_rows(0);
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

    let (fa, fr, fe1, zr, tg, ra, or, ma, og) = if run_ablations {
        let fall = mode_rows(1);
        let fram = mode_rows(2);
        let fep1 = mode_rows(3);
        let zram = mode_rows(4);
        let zrew = mode_rows(5);
        let nrew = mode_rows(6);
        let rst = mode_rows(7);
        let zobs = mode_rows(8);
        let fa_v = mean_all(&fall);
        let fr_v = mean_all(&fram);
        let fe1_v = mean_future(&fep1);
        let zr_v = mean_future(&zram);
        (
            fa_v,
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
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    TcpuAuditReport {
        mean_return,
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
    d_wave_order: HipBuffer<i32>,
    d_work_idx: HipBuffer<i32>,
    h_prog: Vec<u32>,
    h_nops: Vec<i32>,
    h_life_seeds: Vec<u64>,
    h_reset_stride: Vec<i32>,
    h_rqpos: Vec<f32>,
    h_rqvel: Vec<f32>,
    h_wave_order: Vec<i32>,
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

        let max_waves = max_lives.div_ceil(32).max(1);
        let l3_waves = max_waves.min(TCPU_L3_CHUNK_WAVES);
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
            d_wave_order: HipBuffer::alloc(max_waves)?,
            d_work_idx: HipBuffer::alloc(1)?,
            h_prog: vec![0u32; prog_u32s],
            h_nops: vec![0i32; max_orgs],
            h_life_seeds: vec![0u64; max_lives],
            h_reset_stride: vec![0i32; max_lives],
            h_rqpos: vec![0.0f32; reset_cap],
            h_rqvel: vec![0.0f32; reset_cap],
            h_wave_order: vec![0i32; max_waves],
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
        // Longest-Processing-Time (LPT) wave ordering eliminates tail bubbles on the persistent workqueue!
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

        // Keep full 4-wave/SIMD occupancy (512 waves on R9700) whenever total_waves <= TCPU_L3_CHUNK_WAVES;
        // dropping to 256 waves halves SIMD latency hiding (measured 2.0x slower on gfx1201).
        let n_slots = if total_waves <= TCPU_L3_CHUNK_WAVES {
            total_waves
        } else {
            let avg_u4_per_wave = 27.0 + (sum_k_live as f64 / total_waves.max(1) as f64) * 72.0;
            let bytes_per_wave = avg_u4_per_wave * 512.0;
            let l3_budget_bytes = 56.0 * 1024.0 * 1024.0;
            let max_l3_slots = ((l3_budget_bytes / bytes_per_wave).floor() as usize)
                .clamp(384, TCPU_L3_CHUNK_WAVES);
            (max_l3_slots / 64).max(6) * 64
        };

        let mut p_pr = self.d_prog.as_raw();
        let mut p_no = self.d_nops.as_raw();
        let mut p_seeds = self.d_life_seeds.as_raw();
        let mut p_qp = self.d_reset_qpos.as_raw();
        let mut p_qv = self.d_reset_qvel.as_raw();
        let mut p_st = self.d_reset_stride.as_raw();
        let mut p_mem = self.d_mem_l3.as_raw();
        let mut p_out = self.d_out.as_raw();
        let mut p_worder = self.d_wave_order.as_raw();
        let mut p_widx = self.d_work_idx.as_raw();
        let mut c_tw = total_waves as i32;
        let mut c_b = b_lives as i32;
        let mut c_l = lives_per_org as i32;
        let mut c_e = eps as i32;
        let mut c_t = ep_len as i32;
        let mut c_p = pgs_iters as i32;

        let mut ev_params: [*mut c_void; 16] = [
            &mut p_pr as *mut _ as *mut c_void,
            &mut p_no as *mut _ as *mut c_void,
            &mut p_seeds as *mut _ as *mut c_void,
            &mut p_qp as *mut _ as *mut c_void,
            &mut p_qv as *mut _ as *mut c_void,
            &mut p_st as *mut _ as *mut c_void,
            &mut p_mem as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcpuFitnessMode {
    /// Final episode only (`epN`).
    FinalEp,
    /// Logarithmic episode weighting: `w_e = ln(e + 1)` for `e = 0..N` (`ep1 = 0`, `epN = max`), normalized.
    LogEp,
    /// Uniform mean across all episodes (`mean(ep1..epN)`).
    MeanEp,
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
    evolve_tcpu_spatial_gen_flat_with_mode(
        pop,
        raw_ep_returns,
        lives_per_org,
        episodes,
        cfg,
        seed,
        gen,
        TcpuFitnessMode::FinalEp,
    )
}

pub fn evolve_tcpu_spatial_gen_flat_with_mode(
    pop: &[TcpuGenome],
    raw_ep_returns: &[f32],
    lives_per_org: usize,
    episodes: usize,
    cfg: &SpatialEvoConfig,
    seed: u64,
    gen: usize,
    fitness_mode: TcpuFitnessMode,
) -> (Vec<TcpuGenome>, SpatialEvoGenStats) {
    let n = pop.len();
    assert_eq!(n, cfg.grid_h * cfg.grid_w);
    let stride = lives_per_org * episodes;
    assert_eq!(raw_ep_returns.len(), n * stride);

    let mut ep_weights = vec![0.0f64; episodes];
    match fitness_mode {
        TcpuFitnessMode::FinalEp => {
            ep_weights[episodes - 1] = 1.0;
        }
        TcpuFitnessMode::LogEp => {
            if episodes <= 1 {
                ep_weights[0] = 1.0;
            } else {
                // Strictly positive logarithmic ramp: w_e = ln(e + 2) for 0-based e (ep1 = ln 2, ..., ep8 = ln 9)
                let mut sum_w = 0.0f64;
                for e in 0..episodes {
                    let w = ((e + 2) as f64).ln();
                    ep_weights[e] = w;
                    sum_w += w;
                }
                for w in &mut ep_weights {
                    *w /= sum_w;
                }
            }
        }
        TcpuFitnessMode::MeanEp => {
            let inv = 1.0 / (episodes.max(1) as f64);
            for w in &mut ep_weights {
                *w = inv;
            }
        }
    }

    let mut scores = vec![-1.0e9f64; n];
    let mut ep1s = vec![-1.0e9f64; n];
    let mut epls = vec![-1.0e9f64; n];
    let mut n_div = 0usize;

    for i in 0..n {
        let sl = &raw_ep_returns[i * stride..(i + 1) * stride];
        let mut any_div = false;
        let mut sum_fit = 0.0f64;
        let mut sum_e1 = 0.0f64;
        let mut sum_el = 0.0f64;
        for l in 0..lives_per_org {
            let off = l * episodes;
            let e1 = sl[off];
            let el = sl[off + episodes - 1];
            sum_e1 += if e1.is_finite() && e1 > TCPU_DIV_THRESHOLD {
                e1 as f64
            } else {
                any_div = true;
                TCPU_DIV_PENALTY as f64
            };
            sum_el += if el.is_finite() && el > TCPU_DIV_THRESHOLD {
                el as f64
            } else {
                any_div = true;
                TCPU_DIV_PENALTY as f64
            };
            for e in 0..episodes {
                let v = sl[off + e];
                let val = if !v.is_finite() || v <= TCPU_DIV_THRESHOLD {
                    any_div = true;
                    TCPU_DIV_PENALTY as f64
                } else {
                    v as f64
                };
                sum_fit += ep_weights[e] * val;
            }
        }
        if any_div {
            n_div += 1;
        }
        scores[i] = sum_fit / (lives_per_org as f64);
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

    // Allopatric 4-island (8x16 = 128 cells/island on 16x32) spatial speciation:
    // preserves 4 independent architectural niches (protecting nascent M-learners from V-bandit sweeps)
    // while keeping 2x larger per-island population (128 cells) and faster breakthrough sharing (~16 gens/island).
    let use_islands = cfg.grid_h >= 16
        && cfg.grid_w >= 32
        && cfg.grid_h % 8 == 0
        && cfg.grid_w % 16 == 0;
    const ISLAND_H: isize = 8;
    const ISLAND_W: isize = 16;
    const P_MIG: f64 = 0.00003;
    let n_iy = gh / ISLAND_H;
    let n_ix = gw / ISLAND_W;

    let next_pop: Vec<TcpuGenome> = (0..n)
        .into_par_iter()
        .map(|cell| {
            let cy = (cell / cfg.grid_w) as isize;
            let cx = (cell % cfg.grid_w) as isize;
            let bseed = (1u64 << 63)
                ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((gen as u64) << 24)
                ^ (cell as u64);
            let mut rng = stream_rng(bseed, 0);

            let mut nbs = Vec::with_capacity(n_nb);
            if use_islands {
                let mut iy = cy / ISLAND_H;
                let mut ix = cx / ISLAND_W;
                let mut ly = cy % ISLAND_H;
                let mut lx = cx % ISLAND_W;
                if rng.gen::<f64>() < P_MIG {
                    // Rare cross-island migrant from a cardinal neighbor island (torus of islands)
                    let dir = rng.gen_range(0..4usize);
                    match dir {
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
            nbs.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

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
            let mut ins = TcpuInstr::random(&mut rng, true, 0.15);
            ins.op = op;
            ins.m_idx = (op % TCPU_K as u8) as u8;
            ins.m_src = ((op + 1) % TCPU_K as u8) as u8;
            if uses_g(op) {
                ins.g[TCPU_SIN - 1] = 0.8; // constant
                ins.g[5] = 0.25;           // REW_C
                ins.g[4] = -0.15;          // raw REW
            }
            if p_domain(op) == PortDomain::Vector {
                ins.p[5] = 0.35; // Z excitation port
                ins.p[2] = 0.25; // V2 (high FP32 vector register in L1/L2)
                ins.p[4] = 0.30; // obs I
            }
            if op == OP_S_BILIN {
                ins.p[TCPU_SIN - 1] = 0.7;
                ins.q[TCPU_SIN - 1] = 0.6;
                ins.w = [0.25, -0.15, 0.10, 0.05];
            }
            if op == OP_S_DAMP || op == OP_V_DAMP {
                ins.w = [0.30, 0.20, -0.15, 0.10];
            }
            if op == OP_V_LIN || op == OP_V_NORM {
                ins.w = [0.35, -0.20, 0.15, 0.0];
            }
            if op == OP_V_NL {
                ins.q[6] = 0.8;
                ins.q[7] = -0.4;
                ins.q[5] = -0.25;
                ins.q[2] = 0.30;
                ins.w = [0.30, 0.0, 0.20, 0.0];
            }
            if op == OP_V_DOT {
                ins.q[4] = 0.40;
                ins.w = [0.20, -0.15, 0.0, 0.10];
            }
            if op == OP_M_READ {
                ins.q[0] = 0.7;
                ins.q[1] = -0.5;
                ins.w = [0.40, 0.0, -0.25, 0.0];
            }
            if op == OP_M_WRITE {
                ins.q[4] = 0.35;
                ins.q[5] = -0.20;
                ins.w = [0.25, 0.15, 0.12, 0.30];
            }
            ins.sanitize();
            ops.push(ins);
        }
        TcpuGenome {
            ops,
            v_damp: [0.6, 0.9, 1.1, 0.4],
            s_damp: [0.5, 0.8, 0.3, 1.0],
        }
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
            let i_vec = zst.norm_obs_welford(&raw);
            let r_raw = if step > 0 { rng.gen_range(-3.0..3.0) } else { 0.0 };
            let r_cen = if step > 0 { zst.norm_rew_ema(r_raw) } else { 0.0 };
            let act = zst
                .step_raw_normalized(
                    &g,
                    &i_vec,
                    &z_zero,
                    r_raw,
                    r_cen,
                    if step == 10 { 1.0 } else { 0.0 },
                    true,
                    true,
                )
                .expect("finite");
            for (k, &a) in act.iter().enumerate() {
                assert_eq!(a, 0.0, "ZeroRAM+ZeroZ must emit exact 0.0 on act[{k}] at step {step}, got {a}");
            }
        }

        // 2) Exact B_24 signed-permutation equivariance on the VM core across ALL 7 opcodes (incl. SR FP16 M, FP32 V/S, exp(-(l*g)^2)!)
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
        for k in 0..TCPU_K {
            for idx in 0..(TCPU_W * TCPU_W) {
                st_a.m[k][idx] = q16(det_gauss_weight(999, k as u32, idx as u32, 0.20412415));
            }
        }
        let mut st_b = st_a.clone();
        for k in 0..TCPU_K {
            st_b.m[k] = pi_mat(&st_a.m[k]);
        }
        for step in 0..5 {
            let mut inp_a = [0.0f32; TCPU_W];
            let mut z_a = [0.0f32; TCPU_W];
            for j in 0..TCPU_W {
                inp_a[j] = rng.gen_range(-1.5f32..1.5f32);
                z_a[j] = rng.gen_range(-1.5f32..1.5f32);
            }
            let inp_b = pi_vec(&inp_a);
            let z_b = pi_vec(&z_a);
            let r_raw = rng.gen_range(-2.0f32..2.0f32);
            let r_cen = rng.gen_range(-2.0f32..2.0f32);
            let done = if step == 2 { 1.0 } else { 0.0 };
            st_a.step_raw_normalized(&g, &inp_a, &z_a, r_raw, r_cen, done, false, false).unwrap();
            st_b.step_raw_normalized(&g, &inp_b, &z_b, r_raw, r_cen, done, false, false).unwrap();
            st_a.steps_done += 1;
            st_b.steps_done += 1;
            let pv_a = pi_vec(&st_a.v[0]);
            let max_diff = pv_a
                .iter()
                .zip(st_b.v[0].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("TensorCPU v8 B_24 core equivariance step {step}: max|pi(V0_a) - V0_b| = {max_diff:.6e}");
            assert!(max_diff < 1e-4, "B_24 core equivariance violated at step {step}: {max_diff}");
        }

        // 3) End-to-end B_17 x B_6 equivariance WITH Welford obs + fixed-tau EMA reward active!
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
            let i_a = ea.norm_obs_welford(&inp_a[..HC_OBS_DIM]);
            let i_b = eb.norm_obs_welford(&inp_b[..HC_OBS_DIM]);
            let rc_a = if step > 0 { ea.norm_rew_ema(rew) } else { 0.0 };
            let rc_b = if step > 0 { eb.norm_rew_ema(rew) } else { 0.0 };
            let rr = if step > 0 { rew } else { 0.0 };
            ea.step_raw_normalized(&g, &i_a, &z_a, rr, rc_a, done, false, false).unwrap();
            eb.step_raw_normalized(&g, &i_b, &z_b, rr, rc_b, done, false, false).unwrap();
            ea.steps_done += 1;
            eb.steps_done += 1;
            let pv_a = pi_io_vec(&ea.v[0]);
            let max_diff = pv_a
                .iter()
                .zip(eb.v[0].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("TensorCPU v8 B_17xB_6+Welford equivariance step {step}: max_diff = {max_diff:.6e}");
            assert!(max_diff < 1e-4, "Welford B_17xB_6 equivariance violated at step {step}: {max_diff}");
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
                ins.q[6] = 0.8;
                ins.q[7] = 0.4;
            }
            if op == OP_M_READ {
                ins.q[0] = 0.7;
                ins.q[1] = 0.5;
            }
            ins.zero_effect();
            let mut g0 = base.clone();
            g0.ops.insert(g0.ops.len(), ins); // append at end so earlier M_WRITE orig_pc hashes stay identical!
            let act0 = run_prog(&g0);
            let diff0 = base_act
                .iter()
                .zip(act0.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(diff0, 0.0, "opcode {op} NOT exact identity at w=0,l=0: diff={diff0}");

            let mut g1 = g0.clone();
            let idx = g1.ops.len() - 1;
            g1.ops[idx].w = [0.001; TCPU_NV];
            let d1 = base_act
                .iter()
                .zip(run_prog(&g1).iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);

            let mut g2 = g0.clone();
            g2.ops[idx].w = [0.01; TCPU_NV];
            let d2 = base_act
                .iter()
                .zip(run_prog(&g2).iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);

            println!("TensorCPU v8 continuity op={op}: diff(0)={diff0:.1e}, diff(1e-3)={d1:.4e}, diff(1e-2)={d2:.4e}");
            assert!(d1 < 0.05, "opcode {op} cliff at 1e-3: {d1}");
            assert!(d2 < 0.30, "opcode {op} cliff at 1e-2: {d2}");
        }
    }

    #[test]
    fn test_tcpu_ohno_dup_merge_and_rew_norm_symmetry() {
        // 1) Fixed-timescale EMA reward norm is strictly odd, adapts cleanly to late-life shifts, & preserves SNR
        let mut sa = TcpuState::new(42);
        let mut sb = TcpuState::new(42);
        for t in 0..800 {
            let base_lvl = if t < 300 { 1.0 } else { 12.0 }; // late-life jump from 1 -> 12 m/s!
            let r = base_lvl + ((t as f32) * 0.7).sin() * 1.5;
            let na = sa.norm_rew_ema(r);
            let nb = sb.norm_rew_ema(-r);
            assert!((na + nb).abs() < 1e-5, "norm_rew_ema not odd at t={t}: {na} vs {nb}");
            if t == 799 {
                let hi = sa.norm_rew_ema(13.5);
                let lo = sa.norm_rew_ema(10.5);
                println!("Fixed-tau EMA REW_C after 1->12 m/s shift: hi={hi:+.3} lo={lo:+.3} spread={:.3}", hi - lo);
                assert!(hi > 0.8 && lo < -0.8, "Fixed-tau REW_C failed to re-center after late jump: hi={hi} lo={lo}");
                assert!(hi - lo > 2.0, "High-speed advantage SNR collapsed: spread={}", hi - lo);
            }
        }

        // 2) Deterministic stochastic rounding: SR(0)==0, odd symmetry, unbiasedness in normal & subnormal range
        for &target in &[0.0f32, 1.0e-5, -1.0e-5, 1.0003, -1.0003, 123.456] {
            let mut sum = 0.0f64;
            let n = 8192u32;
            for r13 in 0..n {
                let a = sr_f32_to_f16(target, r13);
                let b = sr_f32_to_f16(-target, r13);
                assert_eq!(a, -b, "SR not odd-symmetric at target={target} r13={r13}");
                if target == 0.0 {
                    assert_eq!(a, 0.0, "SR(0) must be exact 0.0");
                }
                sum += a as f64;
            }
            let mean = sum / (n as f64);
            let err = (mean - target as f64).abs();
            assert!(err < 1e-4 * target.abs().max(1.0) as f64 + 1e-7, "SR biased at {target}: mean={mean}");
        }

        // 3) Format-max saturation prevents S_BILIN finite-time blowup to NaN/Inf!
        let mut blow = TcpuGenome::empty();
        let mut ins = TcpuInstr::random(&mut stream_rng(9, 0), false, 0.0);
        ins.op = OP_S_BILIN;
        ins.p = [0.0; TCPU_SIN]; ins.p[0] = 2.0; ins.p[TCPU_SIN - 1] = 1.0;
        ins.q = [0.0; TCPU_SIN]; ins.q[0] = 2.0; ins.q[TCPU_SIN - 1] = 1.0;
        ins.w = [0.0; TCPU_NV]; ins.w[0] = 4.0;
        ins.sanitize();
        blow.ops.push(ins);
        let mut st_sat = TcpuState::new(7);
        let zero_in = [0.0f32; TCPU_W];
        for _ in 0..25 {
            let act = st_sat.step(&blow, &zero_in, 0.0, 0.0);
            assert!(act.is_some(), "Format-max saturation must prevent S_BILIN blowup to NaN/Inf");
            assert!(st_sat.s[0].is_finite() && st_sat.s[0].abs() <= TCPU_F32_MAX);
        }

        // 4) Exact Ohno duplication + exact algebraic inverse `try_ohno_merge` across ALL 9 opcodes!
        let base = all_ops_program();
        for idx in 0..base.ops.len() {
            let mut g = base.clone();
            assert!(g.ohno_dup_at(idx));
            assert_eq!(g.ops.len(), base.ops.len() + 1);
            if matches!(base.ops[idx].op, OP_S_DAMP | OP_V_DAMP) {
                let gv = 1.37f32;
                let w_orig = base.ops[idx].w[0];
                let w_dup = g.ops[idx].w[0];
                let d_exact = exp_damp(w_orig * gv);
                let d_two = exp_damp(w_dup * gv) * exp_damp(w_dup * gv);
                assert!((d_exact - d_two).abs() < 1e-5, "Ohno damp dup not exact: {d_exact} vs {d_two}");
            }

            assert!(g.try_ohno_merge());
            assert_eq!(g.ops.len(), base.ops.len());
            let orig = &base.ops[idx];
            let merged = &g.ops[idx];
            let max_w_diff = orig.w.iter().zip(merged.w.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_p_diff = orig.p.iter().zip(merged.p.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_w_diff < 1e-4 && max_p_diff < 1e-5,
                "dup+merge not inverse for op {}: w={max_w_diff} p={max_p_diff}",
                orig.op
            );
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
                        "TensorCPU v8 parity len={ep_len:2} org={i} ep={ep}: gpu={:+9.4} mj={:+9.4} diff={:.4}",
                        gpu_rets[i][ep], cpu_rets[ep], diff
                    );
                    let tol = if ep_len <= 1 { 0.01 } else if ep_len <= 5 { 0.02 } else { 0.12 };
                    assert!(diff < tol, "parity mismatch len={ep_len} org={i} ep={ep}: diff={diff}");
                }
            }
        }

        for &(label, mode, steps, tol) in &[
            ("ZeroRam", TcpuEvalMode::ZeroRam, 20usize, 0.05f64),
            ("FreezeAllState", TcpuEvalMode::FreezeAllState, 20usize, 0.05f64),
            ("FreezeRam-5", TcpuEvalMode::FreezeRam, 5usize, 0.02f64),
            ("FreezeRam-20", TcpuEvalMode::FreezeRam, 20usize, 0.25f64),
        ] {
            let gpu_z = gpu
                .eval_population_mode(&pop, &resets, life_seed, steps, 8, mode)
                .expect("gpu mode");
            let (cpu_z, _, _) = eval_tcpu_real_mujoco_seeded(
                &model,
                &pop[0],
                &resets,
                life_seed,
                steps,
                mode,
            );
            let zdiff = (gpu_z[0][0] as f64 - cpu_z[0]).abs();
            println!("TensorCPU v16 {label} {steps}-step parity: gpu={:+.5} mj={:+.5} diff={:.5}", gpu_z[0][0], cpu_z[0], zdiff);
            assert!(zdiff < tol, "{label} parity mismatch: {zdiff}");
        }
    }

    #[test]
    fn test_tcpu_gen0_liftoff_and_sps() {
        let n_orgs = 512usize;
        let lives_per_org = 32usize;
        let eps = 8usize;
        let ep_len = 1000usize;
        let w_stds = [0.05f32, 0.12, 0.25, 0.45];
        let pop: Vec<TcpuGenome> = (0..n_orgs)
            .map(|i| {
                let n_ops = 3 + (i % 4);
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
                if sl.iter().any(|&x| !x.is_finite() || x <= TCPU_DIV_THRESHOLD) {
                    (i, TCPU_DIV_PENALTY as f64)
                } else {
                    (i, sl.iter().map(|&x| x as f64).sum::<f64>() / (stride as f64))
                }
            })
            .collect();
        org_means.sort_by(|a, b| b.1.total_cmp(&a.1));
        let n_positive = org_means.iter().filter(|x| x.1 > 1.0).count();
        let n_above_10 = org_means.iter().filter(|x| x.1 > 10.0).count();
        let n_div = org_means.iter().filter(|x| x.1 <= TCPU_DIV_THRESHOLD as f64).count();
        println!(
            "TensorCPU v8 W32-L3 Gen-0 ({n_orgs} orgs x {lives_per_org}L = {}L, {dt:.3}s/g = {:.1}M SPS, div={n_div}): best={:+.1}, top5={:+.1}, top20={:+.1}, >+1={n_positive}, >+10={n_above_10}",
            n_orgs * lives_per_org,
            sps / 1e6,
            org_means[0].1,
            org_means[4].1,
            org_means[19].1,
        );
        println!("Gen-0 best founder:\n{}", pop[org_means[0].0].disassemble());
        assert_eq!(n_div, 0, "DSP saturation should eliminate Gen-0 divergence: n_div={n_div}");

        // Stress benchmark: ALL orgs packed with MAX 20 ops (4 M_READ + 4 M_WRITE + 12 V_NL)
        let mut heavy = TcpuGenome::empty();
        heavy.v_damp = [0.7, 0.8, 0.9, 1.0];
        heavy.s_damp = [0.5, 0.6, 0.7, 0.8];
        let mut rng = stream_rng(0xDEAD_BEEF, 0);
        for k in 0..4 {
            let mut r = TcpuInstr::random(&mut rng, true, 0.1);
            r.op = OP_M_READ; r.m_idx = (k % TCPU_K) as u8; r.q[0] = 0.5; r.q[1] = -0.3;
            r.w = [0.25, 0.25, 0.15, 0.0];
            r.sanitize();
            heavy.ops.push(r);
            let mut w = TcpuInstr::random(&mut rng, true, 0.02);
            w.op = OP_M_WRITE; w.m_idx = (k % TCPU_K) as u8; w.m_src = ((k + 1) % TCPU_K) as u8;
            w.w = [0.10, 0.15, 0.10, 0.20];
            w.g[TCPU_SIN - 1] = 1.0;
            w.sanitize();
            heavy.ops.push(w);
        }
        for _ in 0..12 {
            let mut v = TcpuInstr::random(&mut rng, false, 0.1);
            v.op = OP_V_NL; v.w = [0.20, 0.20, 0.20, 0.20];
            v.q[6] = 0.8; v.q[7] = -0.3;
            v.sanitize();
            heavy.ops.push(v);
        }
        let heavy_pop = vec![heavy.clone(); n_orgs];
        let th = Instant::now();
        let hflat = gpu
            .eval_population_wave_flat(&heavy_pop, &resets, &seeds, ep_len, 8)
            .expect("heavy eval");
        let dt_heavy = th.elapsed().as_secs_f64();
        let h_div = hflat.iter().filter(|&&x| !x.is_finite() || x <= TCPU_DIV_THRESHOLD).count();
        println!(
            "TensorCPU v8 W32-L3 MAX-LOAD (K=4, FP32 V/S, SR FP16 M, 20 ops, 8 mat ops, {n_orgs} orgs x {lives_per_org}L, div_eps={h_div}/{}): {dt_heavy:.3}s/gen ({:.1}M SPS, {:.1} gen/min)",
            hflat.len(),
            ((n_orgs * lives_per_org * eps * ep_len) as f64) / dt_heavy / 1e6,
            60.0 / dt_heavy
        );
        assert!(dt_heavy < 4.5, "W32-L3 v8 MAX-LOAD regressed: {dt_heavy:.3}s/gen");

        // Verify bit-exact parity of compact FAST_EVOLVE vs full ablation mode (including SR orig_pc!)
        let h_ep0: Vec<f32> = hflat[..eps].to_vec();
        let abl_h = gpu
            .eval_population_mode(&[heavy], &resets[0], seeds[0], ep_len, 8, TcpuEvalMode::Normal)
            .expect("heavy abl");
        let max_ep_diff = (0..eps)
            .map(|e| (h_ep0[e] - abl_h[0][e]).abs())
            .fold(0.0f32, f32::max);
        println!("TensorCPU v8 compact FAST_EVOLVE vs full ablation max_ep_diff (8x1000 steps) = {max_ep_diff:.6e}");
        assert!(max_ep_diff < 1e-3, "compact FAST_EVOLVE diverged from full mode: {max_ep_diff}");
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
