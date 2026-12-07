//! Typed Basis-Free Associative Vector-Matrix Computer (`O=18`, `H=16`, `A=6`, `S=8`, `M=8`,
//! 11 pure IEEE-754 mathematical primitives, ZERO `VRoll`, ZERO `ConstVec`, standard per-life
//! random Gaussian weight init W_0 ~ N(0, 1/sqrt(d_in))) with Tag-Bound Dataflow, 2-parameter
//! Imperfect-Copy Polymerase (`ε`, `ρ`), 2D spatial torus evolution over 10-episode lifetimes,
//! bare-metal RDNA 4 (`gfx1201`) Persistent Cholesky-Space HIP megakernel, and exact real
//! `libmujoco.so` verification.

use crate::hc_field::ResetNoise;
use crate::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_EPISODE_LEN, HC_OBS_DIM};
use crate::hip_rt::{hip_init_device, HipBuffer, HipFunction, HipModule, HipStream};
use crate::rng::stream_rng;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Arc;

pub const ALG_DO: usize = 18; // 17 raw HalfCheetah obs + 1.0 homogeneous bias
pub const ALG_DH: usize = 16; // Latent / hidden dimension
pub const ALG_DA: usize = 6;  // 6 HalfCheetah actuators
pub const ALG_N_OREGS: usize = 2;
pub const ALG_N_HREGS: usize = 8;
pub const ALG_N_AREGS: usize = 6;
pub const ALG_N_SREGS: usize = 8;
pub const ALG_N_MATS: usize = 8;
pub const ALG_MAX_PROG_LEN: usize = 96;

pub const MAT_OFF: [usize; ALG_N_MATS] = [0, 288, 576, 672, 768, 1024, 1280, 1388];
pub const MAT_ROWS: [usize; ALG_N_MATS] = [16, 16, 6, 6, 16, 16, 6, 6];
pub const MAT_COLS: [usize; ALG_N_MATS] = [18, 18, 16, 16, 16, 16, 18, 18];
pub const MAT_SIZE: [usize; ALG_N_MATS] = [288, 288, 96, 96, 256, 256, 108, 108];
pub const MAT_TOTAL_COMPACT: usize = 768; // M[0..4]: HxO(2) + AxH(2) = 3.0 KB (CPU)
pub const MAT_TOTAL_FULL: usize = 1496;   // M[0..8]: + HxH(2) + AxO(2) = 5.98 KB (CPU)
pub const MAT_TOTAL_GPU_COMPACT: usize = 832; // float4 AoSoA-32: 2*(16*20) + 2*(6*16) = 208 float4s
pub const MAT_TOTAL_GPU_FULL: usize = 1584;   // float4 AoSoA-32: + 2*(16*16) + 2*(6*20) = 396 float4s

/// Bit-exact deterministic SplitMix64 + Box-Muller Gaussian (identical to `kernels/hc_alg_fast.hip`).
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub fn det_gauss_weight(seed: u64, m: u32, idx: u32, scale: f32) -> f32 {
    let k = seed
        ^ (m as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ (idx as u64).wrapping_mul(0xA076_1D64_78BD_642F);
    let h1 = splitmix64(k);
    let h2 = splitmix64(h1);
    let u1 = (((h1 >> 40) as u32) as f32 + 0.5) * (1.0 / 16_777_216.0);
    let u2 = (((h2 >> 40) as u32) as f32 + 0.5) * (1.0 / 16_777_216.0);
    let r = (-2.0 * u1.max(1e-7).ln()).sqrt();
    let th = std::f32::consts::TAU * u2;
    r * th.cos() * scale
}

/// Deterministic zero-noise orthonormal DCT-II matrix entry `Q[r, c]` (`rows <= cols`):
/// exact unit-norm orthogonal rows (`Q Q^T = I`), ZERO random noise, identical across lives!
#[inline]
pub fn det_ortho_weight(rows: usize, cols: usize, r: usize, c: usize, scale: f32) -> f32 {
    let _ = rows;
    let norm = (2.0f32 / (cols as f32)).sqrt();
    let angle = std::f32::consts::PI * (r as f32 + 0.5) * (c as f32 + 0.5) / (cols as f32);
    norm * angle.cos() * scale
}

/// All 4 matrix shape pairs `(W, E)`:
///   M[0..1]: HxO (16x18), M[2..3]: AxH (6x16), M[4..5]: HxH (16x16), M[6..7]: AxO (6x18).
#[inline]
pub fn map_same_shape(md: usize, m_raw: usize) -> usize {
    (md & 6) | (m_raw & 1)
}

#[inline]
pub fn matmul_operands(md: usize, sa: usize, sb: usize) -> (usize, usize) {
    if md < 2 {
        (4 + (sa & 1), sb & 1)             // (HxH) @ (HxO) -> HxO
    } else if md < 4 {
        (2 + (sa & 1), 4 + (sb & 1))       // (AxH) @ (HxH) -> AxH
    } else if md < 6 {
        (4 + (sa & 1), 4 + (sb & 1))       // (HxH) @ (HxH) -> HxH
    } else {
        (2 + (sa & 1), sb & 1)             // (AxH) @ (HxO) -> AxO
    }
}

/// Vector space tag encoded in `(flags >> 2) & 3` for vector ops (`0..=6`):
///   `0` or `1` -> `H` (dim 16, 8 regs `0..7`)
///   `2`        -> `A` (dim  6, 4 regs `0..3`; `A[1]` read-only `prev_act`)
///   `3`        -> `O` (dim 18, 2 regs `0..1`; `O[0]` read-only `obs`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VecSpace {
    H,
    A,
    O,
}

impl VecSpace {
    #[inline]
    pub fn from_flags(flags: u8) -> Self {
        match (flags >> 2) & 3 {
            2 => VecSpace::A,
            3 => VecSpace::O,
            _ => VecSpace::H,
        }
    }

    #[inline]
    pub fn flag_bits(self) -> u8 {
        match self {
            VecSpace::H => 0,
            VecSpace::A => 2 << 2,
            VecSpace::O => 3 << 2,
        }
    }

    #[inline]
    pub fn dim(self) -> usize {
        match self {
            VecSpace::H => ALG_DH,
            VecSpace::A => ALG_DA,
            VecSpace::O => ALG_DO,
        }
    }

    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            VecSpace::H => "H",
            VecSpace::A => "A",
            VecSpace::O => "O",
        }
    }
}

/// Exact 12-byte polymerase-mutable instruction (`96` raw bits).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlgInst {
    pub w0: u32, // op | dst<<8 | src_a<<16 | src_b<<24
    pub w1: u32, // aux | flags<<8 | s_tag<<16
    pub w2: u32, // f32 bits of imm
}

/// Compact 8-byte GPU execution instruction (`1` 64-bit load in `hc_typed_persistent_kernel`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PackedInst {
    pub w0: u32, // op(4) | dst(4) | src_a(4) | src_b(4) | aux(4) | flags(4) | s_idx(4) | 0(4)
    pub w2: u32, // f32 bits of imm
}

impl AlgInst {
    #[inline]
    pub fn new(op: u8, dst: u8, src_a: u8, src_b: u8, aux: u8, flags: u8, s_idx: u8, imm: f32) -> Self {
        let w0 = (op as u32)
            | ((dst as u32) << 8)
            | ((src_a as u32) << 16)
            | ((src_b as u32) << 24);
        let w1 = (aux as u32) | ((flags as u32) << 8) | ((s_idx as u32) << 16);
        let w2 = imm.to_bits();
        Self { w0, w1, w2 }
    }

    #[inline] pub fn op(&self) -> u8 { (self.w0 & 0xFF) as u8 }
    #[inline] pub fn dst(&self) -> u8 { ((self.w0 >> 8) & 0xFF) as u8 }
    #[inline] pub fn src_a(&self) -> u8 { ((self.w0 >> 16) & 0xFF) as u8 }
    #[inline] pub fn src_b(&self) -> u8 { ((self.w0 >> 24) & 0xFF) as u8 }
    #[inline] pub fn aux(&self) -> u8 { (self.w1 & 0xFF) as u8 }
    #[inline] pub fn flags(&self) -> u8 { ((self.w1 >> 8) & 0xFF) as u8 }
    #[inline] pub fn s_idx(&self) -> u8 { ((self.w1 >> 16) & 0x7) as u8 }
    #[inline] pub fn s_tag(&self) -> u8 { ((self.w1 >> 16) & 0xFF) as u8 }
    #[inline] pub fn imm(&self) -> f32 { f32::from_bits(self.w2) }

    #[inline]
    pub fn pack_gpu(&self) -> PackedInst {
        let op = self.op().min(15) as u32;
        let dst = (self.dst() & 0xF) as u32;
        let sa = (self.src_a() & 0xF) as u32;
        let sb = (self.src_b() & 0xF) as u32;
        let aux = (self.aux() & 0xF) as u32;
        let flg = (self.flags() & 0xF) as u32;
        let si = (self.s_idx() & 0x7) as u32;
        let w0 = op
            | (dst << 4)
            | (sa << 8)
            | (sb << 12)
            | (aux << 16)
            | (flg << 20)
            | (si << 24);
        PackedInst { w0, w2: self.w2 }
    }

    #[inline]
    pub fn hamming96(&self, other: &Self) -> u32 {
        (self.w0 ^ other.w0).count_ones()
            + (self.w1 ^ other.w1).count_ones()
            + (self.w2 ^ other.w2).count_ones()
    }

    /// Canonical functional key masking out ignored/synonymous bits.
    #[inline]
    pub fn canonical_key(&self) -> (u8, u8, u8, u8, u8, u8, u8, u32) {
        let op = self.op();
        if op > 10 {
            return (255, 0, 0, 0, 0, 0, 0, 0);
        }
        let d = self.dst();
        let a = self.src_a();
        let b = self.src_b();
        let aux = self.aux();
        let flg = self.flags();
        let si = self.s_idx();
        let imm_bits = if self.imm() == 0.0 { 0u32 } else { self.w2 };
        let sp = VecSpace::from_flags(flg);
        let sp_code = match sp { VecSpace::H => 0u8, VecSpace::A => 2u8, VecSpace::O => 3u8 };
        let mask_reg = |r: u8| match sp {
            VecSpace::H => r & 7,
            VecSpace::A => (r & 7) % (ALG_N_AREGS as u8),
            VecSpace::O => r & 1,
        };
        let is_ro_dst = |r: u8| match sp {
            VecSpace::H => false,
            VecSpace::A => ((r & 7) % (ALG_N_AREGS as u8)) == 1,
            VecSpace::O => (r & 1) == 0,
        };
        match op {
            0 => {
                if is_ro_dst(d) { (255, 0, 0, 0, 0, 0, 0, 0) }
                else { (0, mask_reg(d), mask_reg(a), mask_reg(b), 0, sp_code, 0, imm_bits) }
            }
            1 | 3 | 4 => {
                if is_ro_dst(d) { (255, 0, 0, 0, 0, 0, 0, 0) }
                else { (op, mask_reg(d), mask_reg(a), mask_reg(b), 0, sp_code, 0, 0) }
            }
            2 => {
                if is_ro_dst(d) { (255, 0, 0, 0, 0, 0, 0, 0) }
                else { (2, mask_reg(d), mask_reg(a), 0, 0, sp_code, si & 7, imm_bits) }
            }
            5 => {
                if is_ro_dst(d) {
                    (255, 0, 0, 0, 0, 0, 0, 0)
                } else {
                    let u = aux & 3;
                    let uses_imm = u == 0 || u == 3;
                    (5, mask_reg(d), mask_reg(a), 0, u, sp_code, 0, if uses_imm { imm_bits } else { 0 })
                }
            }
            6 => {
                let sd = d & 7;
                if sd < 2 {
                    (255, 0, 0, 0, 0, 0, 0, 0)
                } else if (flg & 1) == 0 {
                    (6, sd, mask_reg(a), mask_reg(b), 0, sp_code << 2, 0, imm_bits)
                } else {
                    (6, sd, mask_reg(a), 0, 0, (sp_code << 2) | 1, 0, 0)
                }
            }
            7 => {
                let sd = d & 7;
                if sd < 2 {
                    (255, 0, 0, 0, 0, 0, 0, 0)
                } else {
                    let sop = aux & 7;
                    let uses_imm = matches!(sop, 0 | 4 | 7);
                    let uses_b = matches!(sop, 0 | 1 | 2 | 3);
                    let uses_a = sop != 7;
                    (
                        7,
                        sd,
                        if uses_a { a & 7 } else { 0 },
                        if uses_b { b & 7 } else { 0 },
                        sop,
                        0,
                        0,
                        if uses_imm { imm_bits } else { 0 },
                    )
                }
            }
            8 => {
                let m = (b & 7) as usize;
                let tr = (flg & 1) != 0;
                let (dst_sp, src_sp) = matvec_spaces(m, tr);
                let mr = |s: VecSpace, r: u8| match s { VecSpace::H => r & 7, VecSpace::A => (r & 7) % (ALG_N_AREGS as u8), VecSpace::O => r & 1 };
                let ro = match dst_sp { VecSpace::H => false, VecSpace::A => ((d & 7) % (ALG_N_AREGS as u8)) == 1, VecSpace::O => (d & 1) == 0 };
                if ro { (255, 0, 0, 0, 0, 0, 0, 0) }
                else { (8, mr(dst_sp, d), mr(src_sp, a), m as u8, 0, flg & 3, 0, 0) }
            }
            9 => {
                let m = (d & 7) as usize;
                let (rsp, csp) = mat_row_col_spaces(m);
                let mr = |s: VecSpace, r: u8| match s { VecSpace::H => r & 7, VecSpace::A => (r & 7) % (ALG_N_AREGS as u8), VecSpace::O => r & 1 };
                (9, m as u8, mr(rsp, a), mr(csp, b), 0, flg & 1, if (flg & 1) != 0 { si & 7 } else { 0 }, imm_bits)
            }
            10 => {
                let md = (d & 7) as usize;
                let mop = aux & 7;
                let ma = map_same_shape(md, (a & 7) as usize) as u8;
                let mb = map_same_shape(md, (b & 7) as usize) as u8;
                match mop {
                    0 => {
                        let f2 = flg & 3;
                        (10, md as u8, if f2 != 0 { ma } else { 0 }, 0, 0, f2, if f2 == 1 || f2 == 2 { si & 7 } else { 0 }, imm_bits)
                    }
                    1 | 2 | 3 => (10, md as u8, ma, mb, mop, 0, 0, 0),
                    4 => (10, md as u8, ma, 0, 4, 0, 0, imm_bits),
                    5 => {
                        let (ml, mr) = matmul_operands(md, a as usize, b as usize);
                        (10, md as u8, ml as u8, mr as u8, 5, 0, 0, 0)
                    }
                    6 => if md == 4 || md == 5 { (10, md as u8, ma, 0, 6, 0, 0, 0) } else { (255, 0, 0, 0, 0, 0, 0, 0) },
                    _ => (10, md as u8, 0, 0, 7, 0, 0, imm_bits),
                }
            }
            _ => (255, 0, 0, 0, 0, 0, 0, 0),
        }
    }

    #[inline]
    pub fn flops(&self) -> u64 {
        let sp = VecSpace::from_flags(self.flags());
        let dim = sp.dim() as u64;
        match self.op() {
            0 | 2 | 3 | 5 | 6 => 2 * dim,
            1 | 4 => dim,
            7 => 4,
            8 => {
                let m = (self.src_b() & 7) as usize;
                2 * (MAT_SIZE[m] as u64)
            }
            9 => {
                let m = (self.dst() & 7) as usize;
                3 * (MAT_SIZE[m] as u64)
            }
            10 => {
                let m = (self.dst() & 7) as usize;
                match self.aux() & 7 {
                    5 => 2 * (MAT_ROWS[m] as u64) * 16 * (MAT_COLS[m] as u64),
                    7 => MAT_ROWS[m].min(MAT_COLS[m]) as u64,
                    _ => 2 * (MAT_SIZE[m] as u64),
                }
            }
            _ => 0,
        }
    }

    #[inline]
    pub fn mdl_bits(&self) -> f64 {
        let base = 13.0f64;
        let imm = self.imm();
        let imm_bits = if !imm.is_finite()
            || imm == 0.0
            || (imm - 1.0).abs() < 1e-6
            || (imm + 1.0).abs() < 1e-6
        {
            2.0
        } else {
            10.0
        };
        base + imm_bits
    }

    pub fn noop(reg: u8) -> Self {
        let r = reg & 7;
        Self::new(0, r, r, r, 0, 0, 0, 0.0)
    }

    pub fn disassemble(&self) -> String {
        let op = self.op();
        let dst = self.dst();
        let sa = self.src_a();
        let sb = self.src_b();
        let aux = self.aux();
        let flg = self.flags();
        let si = self.s_idx();
        let imm = self.imm();
        let sp = VecSpace::from_flags(flg);
        let sn = sp.name();
        let mr = |s: VecSpace, r: u8| match s { VecSpace::H => r & 7, VecSpace::A => (r & 7) % (ALG_N_AREGS as u8), VecSpace::O => r & 1 };
        let (vd, va, vb) = (mr(sp, dst), mr(sp, sa), mr(sp, sb));
        match op {
            0 => format!("{sn}[{vd}] = {sn}[{va}] + ({imm:+.4}) * {sn}[{vb}]"),
            1 => format!("{sn}[{vd}] = {sn}[{va}] * {sn}[{vb}]"),
            2 => format!("{sn}[{vd}] = s[{si}] * {sn}[{va}] + ({imm:+.4})"),
            3 => format!("{sn}[{vd}] = {sn}[{va}] / {sn}[{vb}]"),
            4 => format!("{sn}[{vd}] = max({sn}[{va}], {sn}[{vb}])"),
            5 => match aux & 3 {
                0 => format!("{sn}[{vd}] = exp(({imm:+.4}) * {sn}[{va}])"),
                1 => format!("{sn}[{vd}] = log({sn}[{va}])"),
                2 => format!("{sn}[{vd}] = sqrt({sn}[{va}])"),
                _ => format!("{sn}[{vd}] = ({imm:+.4}) / {sn}[{va}]"),
            },
            6 => {
                if (flg & 1) == 0 {
                    format!("s[{}] = ({imm:+.4}) * s[{}] + dot({sn}[{va}], {sn}[{vb}])", dst & 7, dst & 7)
                } else {
                    format!("s[{}] = max_reduce({sn}[{va}])", dst & 7)
                }
            }
            7 => {
                let (sd, s_a, s_b) = (dst & 7, sa & 7, sb & 7);
                let rhs = match aux & 7 {
                    0 => format!("s[{s_a}] + ({imm:+.4}) * s[{s_b}]"),
                    1 => format!("s[{s_a}] * s[{s_b}]"),
                    2 => format!("s[{s_a}] / s[{s_b}]"),
                    3 => format!("max(s[{s_a}], s[{s_b}])"),
                    4 => format!("exp(({imm:+.4}) * s[{s_a}])"),
                    5 => format!("log(s[{s_a}])"),
                    6 => format!("sqrt(s[{s_a}])"),
                    _ => format!("{imm:+.4}"),
                };
                format!("s[{sd}] = {rhs}")
            }
            8 => {
                let m = (sb & 7) as usize;
                let tr = (flg & 1) != 0;
                let acc = if (flg & 2) != 0 { "+=" } else { "=" };
                let (dsp, ssp) = matvec_spaces(m, tr);
                let trs = if tr { "^T" } else { "" };
                format!("{}[{}] {acc} M[{m}]{trs} @ {}[{}]", dsp.name(), mr(dsp, dst), ssp.name(), mr(ssp, sa))
            }
            9 => {
                let m = (dst & 7) as usize;
                let (rsp, csp) = mat_row_col_spaces(m);
                let step = if (flg & 1) != 0 { format!("({imm:+.4})*s[{si}]") } else { format!("({imm:+.4})") };
                format!("M[{m}] += {step} * ({}[{}] ⊗ {}[{}])", rsp.name(), mr(rsp, sa), csp.name(), mr(csp, sb))
            }
            10 => {
                let md = (dst & 7) as usize;
                let ma = map_same_shape(md, (sa & 7) as usize);
                let mb = map_same_shape(md, (sb & 7) as usize);
                match aux & 7 {
                    0 => {
                        let st = match flg & 3 {
                            0 => "0".to_string(),
                            1 => format!("s[{si}]"),
                            2 => format!("-s[{si}]"),
                            _ => "1".to_string(),
                        };
                        format!("M[{md}] = ({imm:+.4})*M[{md}] + ({st})*M[{ma}]")
                    }
                    1 => format!("M[{md}] = M[{ma}] * M[{mb}]"),
                    2 => format!("M[{md}] = M[{ma}] / M[{mb}]"),
                    3 => format!("M[{md}] = max(M[{ma}], M[{mb}])"),
                    4 => format!("M[{md}] = exp(({imm:+.4}) * M[{ma}])"),
                    5 => {
                        let (ml, mr_m) = matmul_operands(md, sa as usize, sb as usize);
                        format!("M[{md}] = M[{ml}] @ M[{mr_m}]")
                    }
                    6 => format!("M[{md}] = M[{ma}]^T"),
                    _ => format!("M[{md}] += ({imm:+.4}) * I"),
                }
            }
            _ => format!("NOP({op})"),
        }
    }

    pub fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let op = rng.gen_range(0..11u8);
        let dst = rng.gen_range(0..8u8);
        let src_a = rng.gen_range(0..8u8);
        let src_b = rng.gen_range(0..8u8);
        let aux = match op {
            5 => rng.gen_range(0..4u8),
            7 | 10 => rng.gen_range(0..8u8),
            _ => 0,
        };
        let flags = rng.gen_range(0..16u8);
        let s_idx = rng.gen_range(0..8u8);
        let imm = if rng.gen::<f32>() < 0.30 {
            *[-1.0f32, 0.0, 1.0].get(rng.gen_range(0..3)).unwrap()
        } else {
            let log10_mag = rng.gen_range(-5.0f32..1.0f32);
            let mag = 10.0f32.powf(log10_mag);
            if rng.gen::<bool>() { mag } else { -mag }
        };
        Self::new(op, dst, src_a, src_b, aux, flags, s_idx, imm)
    }
}

#[inline]
pub fn mat_row_col_spaces(m: usize) -> (VecSpace, VecSpace) {
    if m < 2 {
        (VecSpace::H, VecSpace::O)
    } else if m < 4 {
        (VecSpace::A, VecSpace::H)
    } else if m < 6 {
        (VecSpace::H, VecSpace::H)
    } else {
        (VecSpace::A, VecSpace::O)
    }
}

#[inline]
pub fn matvec_spaces(m: usize, transpose: bool) -> (VecSpace, VecSpace) {
    let (r, c) = mat_row_col_spaces(m);
    if transpose { (c, r) } else { (r, c) }
}

/// Pure Typed Basis-Free Genome — ZERO `ConstVec`, ZERO `VRoll`, purely symbolic instructions!
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlgGenome {
    pub prog: Vec<AlgInst>,
}

#[derive(Clone, Debug)]
pub struct ProgramAnalysis {
    pub raw_len: usize,
    pub effective_len: usize,
    pub live_mask: Vec<bool>,
    pub live_mat_ops: usize,
    pub live_mats_rw: usize,
    pub reward_reaches_act: bool,
    pub memory_reaches_act: bool,
}

#[derive(Clone, Debug)]
pub struct CompiledTagProgram {
    pub exec_genome: AlgGenome,
    pub analysis: ProgramAnalysis,
    pub live_raw_mask: Vec<bool>,
    pub n_mats_allocated: usize,
    pub n_persistent_v: usize,
    pub n_persistent_s: usize,
}

impl AlgGenome {
    pub fn len(&self) -> usize {
        self.prog.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prog.is_empty()
    }

    pub fn random_founder<R: Rng + ?Sized>(rng: &mut R, min_len: usize, max_len: usize) -> Self {
        let len = rng.gen_range(min_len..=max_len).min(ALG_MAX_PROG_LEN);
        let prog: Vec<AlgInst> = (0..len).map(|_| AlgInst::random(rng)).collect();
        Self { prog }
    }

    pub fn mdl_bits(&self) -> f64 {
        let prog_bits: f64 = self.prog.iter().map(|i| i.mdl_bits()).sum();
        8.0 + prog_bits
    }

    pub fn flops_per_step(&self) -> u64 {
        self.prog.iter().map(|i| i.flops()).sum()
    }

    /// Opcode-sequence hash for Wave32 SIMT-coherence batching (pure speed optimization!).
    /// Structural control-flow Wave32 sort key:
    ///   `(matmul_count, uses_full_mats, prog_len, cf_seq)`
    /// Encodes ONLY control-flow-relevant fields `(op, shape, tr, mop, fused)` so point mutations
    /// to immediates/tags/registers/scalar-aux stay in 100%-lockstep Wave32s, while heavy
    /// `MatMul` / full-matrix / tandem-duplication / unfused mutants are cleanly isolated!
    pub fn opcode_wave_key(&self) -> (u8, u8, u8, Vec<u8>) {
        let mut matmul_cnt: u8 = 0;
        let mut uses_full: u8 = 0;
        let n = self.prog.len().min(ALG_MAX_PROG_LEN);
        let mut seq = Vec::with_capacity(n);
        for (pc, ins) in self.prog.iter().take(n).enumerate() {
            let op = ins.op();
            let sub: u8 = match op {
                0..=6 => {
                    let sp = (ins.flags() >> 2) & 3;
                    if sp < 2 { 0 } else if sp == 2 { 1 } else { 2 }
                }
                7 => 0, // tiny scalar switch, never worth splitting a wave
                8 => {
                    let m = ins.src_b() & 7;
                    if m >= 4 { uses_full = 1; }
                    let sh = m >> 1;
                    (sh << 1) | (ins.flags() & 1)
                }
                9 => {
                    let m = ins.dst() & 7;
                    if m >= 4 { uses_full = 1; }
                    m >> 1
                }
                10 => {
                    let md = ins.dst() & 7;
                    let mop = ins.aux() & 7;
                    if md >= 4 || mop == 5 { uses_full = 1; }
                    if mop == 5 { matmul_cnt = matmul_cnt.saturating_add(1); }
                    let sh = md >> 1;
                    if mop == 0 {
                        let f2 = ins.flags() & 3;
                        let fused2 = pc + 1 < n
                            && self.prog[pc + 1].op() == 9
                            && (self.prog[pc + 1].dst() & 7) == md;
                        let fused3 = fused2
                            && pc + 2 < n
                            && self.prog[pc + 2].op() == 10
                            && (self.prog[pc + 2].aux() & 7) == 0
                            && (self.prog[pc + 2].flags() & 3) != 0
                            && (self.prog[pc + 2].dst() & 7) != md;
                        let tag = if fused3 { 3 } else if fused2 && f2 == 0 { 2 } else if f2 == 0 { 0 } else { 1 };
                        (sh << 2) | tag
                    } else {
                        8 | (mop & 7)
                    }
                }
                _ => 15,
            };
            seq.push(((op & 0xF) << 4) | (sub & 0xF));
        }
        (matmul_cnt, uses_full, n as u8, seq)
    }

    /// Compute exact persistence & active-matrix bitmasks for GPU kernel:
    ///   `h_pmask(8) | a_pmask(4)<<8 | o_pmask(2)<<12 | mat_mask(8)<<16`
    pub fn gpu_persist_pack(&self) -> u32 {
        let mut h_written = 0u32;
        let mut h_pmask = 0u32;
        let mut a_written = 0u32;
        let mut a_pmask = 0u32;
        let mut o_written = 0u32;
        let mut o_pmask = 0u32;
        let mut mat_mask = 0u32;

        let mark_read = |sp: VecSpace, r: u8, hw: u32, hp: &mut u32, aw: u32, ap: &mut u32, ow: u32, opm: &mut u32| {
            match sp {
                VecSpace::H => {
                    let b = 1u32 << (r & 7);
                    if (hw & b) == 0 { *hp |= b; }
                }
                VecSpace::A => {
                    let reg = (r & 7) % (ALG_N_AREGS as u8);
                    if reg != 1 {
                        let b = 1u32 << reg;
                        if (aw & b) == 0 { *ap |= b; }
                    }
                }
                VecSpace::O => {
                    let reg = r & 1;
                    if reg == 1 && (ow & 2) == 0 { *opm |= 2; }
                }
            }
        };
        let mark_write = |sp: VecSpace, r: u8, hw: &mut u32, aw: &mut u32, ow: &mut u32| {
            match sp {
                VecSpace::H => *hw |= 1u32 << (r & 7),
                VecSpace::A => {
                    let reg = (r & 7) % (ALG_N_AREGS as u8);
                    if reg != 1 { *aw |= 1u32 << reg; }
                }
                VecSpace::O => {
                    if (r & 1) == 1 { *ow |= 2; }
                }
            }
        };

        for ins in &self.prog {
            let op = ins.op();
            let sp = VecSpace::from_flags(ins.flags());
            match op {
                0 | 1 | 3 | 4 => {
                    mark_read(sp, ins.src_a(), h_written, &mut h_pmask, a_written, &mut a_pmask, o_written, &mut o_pmask);
                    if op != 0 || ins.imm() != 0.0 {
                        mark_read(sp, ins.src_b(), h_written, &mut h_pmask, a_written, &mut a_pmask, o_written, &mut o_pmask);
                    }
                    mark_write(sp, ins.dst(), &mut h_written, &mut a_written, &mut o_written);
                }
                2 | 5 => {
                    mark_read(sp, ins.src_a(), h_written, &mut h_pmask, a_written, &mut a_pmask, o_written, &mut o_pmask);
                    mark_write(sp, ins.dst(), &mut h_written, &mut a_written, &mut o_written);
                }
                6 => {
                    mark_read(sp, ins.src_a(), h_written, &mut h_pmask, a_written, &mut a_pmask, o_written, &mut o_pmask);
                    if (ins.flags() & 1) == 0 {
                        mark_read(sp, ins.src_b(), h_written, &mut h_pmask, a_written, &mut a_pmask, o_written, &mut o_pmask);
                    }
                }
                8 => {
                    let m = (ins.src_b() & 7) as usize;
                    mat_mask |= 1u32 << m;
                    let tr = (ins.flags() & 1) != 0;
                    let (dsp, ssp) = matvec_spaces(m, tr);
                    mark_read(ssp, ins.src_a(), h_written, &mut h_pmask, a_written, &mut a_pmask, o_written, &mut o_pmask);
                    if (ins.flags() & 2) != 0 {
                        mark_read(dsp, ins.dst(), h_written, &mut h_pmask, a_written, &mut a_pmask, o_written, &mut o_pmask);
                    }
                    mark_write(dsp, ins.dst(), &mut h_written, &mut a_written, &mut o_written);
                }
                9 => {
                    let m = (ins.dst() & 7) as usize;
                    mat_mask |= 1u32 << m;
                    let (rsp, csp) = mat_row_col_spaces(m);
                    mark_read(rsp, ins.src_a(), h_written, &mut h_pmask, a_written, &mut a_pmask, o_written, &mut o_pmask);
                    mark_read(csp, ins.src_b(), h_written, &mut h_pmask, a_written, &mut a_pmask, o_written, &mut o_pmask);
                }
                10 => {
                    let md = (ins.dst() & 7) as usize;
                    mat_mask |= 1u32 << md;
                    match ins.aux() & 7 {
                        0 => {
                            if (ins.flags() & 3) != 0 {
                                mat_mask |= 1u32 << map_same_shape(md, (ins.src_a() & 7) as usize);
                            }
                        }
                        1 | 2 | 3 => {
                            mat_mask |= 1u32 << map_same_shape(md, (ins.src_a() & 7) as usize);
                            mat_mask |= 1u32 << map_same_shape(md, (ins.src_b() & 7) as usize);
                        }
                        4 | 6 => {
                            mat_mask |= 1u32 << map_same_shape(md, (ins.src_a() & 7) as usize);
                        }
                        5 => {
                            let (ml, mr) = matmul_operands(md, ins.src_a() as usize, ins.src_b() as usize);
                            mat_mask |= (1u32 << ml) | (1u32 << mr);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        // If motor A[0] was never written, keep it zeroed (not persistent).
        (h_pmask & 0xFF) | ((a_pmask & 0x3F) << 8) | ((o_pmask & 0x3) << 14) | ((mat_mask & 0xFF) << 16)
    }

    pub fn functional_differs(&self, other: &Self) -> bool {
        let ka: Vec<_> = self.prog.iter().map(|i| i.canonical_key()).filter(|k| k.0 != 255).collect();
        let kb: Vec<_> = other.prog.iter().map(|i| i.canonical_key()).filter(|k| k.0 != 255).collect();
        ka != kb
    }

    pub fn functional_differs_tag(&self, other: &Self) -> bool {
        let ca = self.compile_tag_bound();
        let cb = other.compile_tag_bound();
        ca.exec_genome.functional_differs(&cb.exec_genome)
    }

    /// True if any instruction in this compiled `exec_genome` reads sensory input `O[0]`.
    pub fn reads_obs(&self) -> bool {
        for &ins in &self.prog {
            let op = ins.op();
            let flg = ins.flags();
            let sp = VecSpace::from_flags(flg);
            match op {
                0 | 1 | 3 | 4 | 6 if sp == VecSpace::O => {
                    if (ins.src_a() & 1) == 0 || ((op != 6 || (flg & 1) == 0) && (ins.src_b() & 1) == 0) {
                        return true;
                    }
                }
                2 | 5 if sp == VecSpace::O => {
                    if (ins.src_a() & 1) == 0 { return true; }
                }
                8 => {
                    let m = ins.src_b() & 7;
                    let tr = (flg & 1) != 0;
                    if (m < 2 || m >= 6) && !tr && (ins.src_a() & 1) == 0 {
                        return true;
                    }
                }
                9 => {
                    let m = ins.dst() & 7;
                    if (m < 2 || m >= 6) && (ins.src_b() & 1) == 0 {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

/// 12-bit Gray-coded signed logarithmic immediate encoding (`bit 11 = sign`, `bits 0..10 = Gray(g)`):
/// `g = 0` -> exact `0.0`; `g in 1..=2047` -> `sign * 2^((g - 1280) / 64)` spanning `[9.6e-7, 4051.0]`
/// with 1.09% step resolution and exact powers of two (`0.25, 0.5, 1.0, 2.0`).
/// Every single polymerase bit-flip produces a clean, safe, scale-invariant step — ZERO `10^38` Inf bombs
/// and ZERO wasted low-mantissa dust!
#[inline]
pub fn f32_to_log12(x: f32) -> u16 {
    if !x.is_finite() || x == 0.0 {
        return 0;
    }
    let sign_bit: u16 = if x.is_sign_negative() { 1 << 11 } else { 0 };
    let g = (x.abs().log2() * 64.0 + 1280.0).round().clamp(1.0, 2047.0) as u16;
    let gray = g ^ (g >> 1);
    sign_bit | (gray & 0x7FF)
}

#[inline]
pub fn log12_to_f32(code: u16) -> f32 {
    let sign = if (code & (1 << 11)) != 0 { -1.0f32 } else { 1.0f32 };
    let mut g = code & 0x7FF;
    g ^= g >> 8;
    g ^= g >> 4;
    g ^= g >> 2;
    g ^= g >> 1;
    if g == 0 {
        return 0.0f32;
    }
    sign * ((g as f32 - 1280.0) / 64.0).exp2()
}

/// 2-Parameter Biological Imperfect-Copy Polymerase (`ε` per-bit flip, `ρ` context-matched slippage).
/// Operates on 68 dense active bits per instruction: `w0` (32b) + `w1` (24b) + `log12(imm)` (12b).
    pub fn replicate_polymerase<R: Rng + ?Sized>(
        &self,
        mate: Option<&Self>,
        bit_flip_eps: f64,
        slip_rho: f64,
        rng: &mut R,
    ) -> (Self, bool) {
        let eps = bit_flip_eps.clamp(0.0, 0.5);
        let rho = slip_rho.clamp(0.0, 1.0);
        let ln_1me = if eps > 0.0 { (1.0 - eps).ln() } else { 0.0 };

        let flip_inst = |mut ins: AlgInst, rng: &mut R| -> AlgInst {
            if eps <= 0.0 {
                return ins;
            }
            let mut bit: usize = 0;
            let mut imm_dirty = false;
            let mut imm_code: u16 = 0;
            loop {
                let u: f64 = rng.gen::<f64>().max(1e-16);
                let skip = (u.ln() / ln_1me).floor() as usize;
                bit += skip;
                if bit >= 68 {
                    break;
                }
                if bit < 32 {
                    ins.w0 ^= 1u32 << bit;
                } else if bit < 56 {
                    ins.w1 ^= 1u32 << (bit - 32);
                } else {
                    if !imm_dirty {
                        imm_code = Self::f32_to_log12(ins.imm());
                        imm_dirty = true;
                    }
                    imm_code ^= 1u16 << (bit - 56);
                }
                bit += 1;
            }
            if imm_dirty {
                ins.w2 = Self::log12_to_f32(imm_code).to_bits();
            }
            ins
        };

        let mut out_prog = Vec::with_capacity(self.prog.len().min(ALG_MAX_PROG_LEN));
        let mut tmpl: usize = 0;
        let mut idx: usize = 0;
        let mut did_slip = false;

        while out_prog.len() < ALG_MAX_PROG_LEN {
            let cur_prog = if tmpl == 0 {
                &self.prog
            } else {
                match mate {
                    Some(m) => &m.prog,
                    None => &self.prog,
                }
            };
            if idx >= cur_prog.len() {
                break;
            }
            let raw_ins = cur_prog[idx];
            out_prog.push(flip_inst(raw_ins, rng));
            idx += 1;

            if rho > 0.0 && rng.gen::<f64>() < rho {
                let mut cands: [(usize, usize, f64); ALG_MAX_PROG_LEN * 2 + 2] =
                    [(0, 0, 0.0); ALG_MAX_PROG_LEN * 2 + 2];
                let mut n_cands = 0usize;
                let mut total_w = 0.0f64;

                for pos in 1..=self.prog.len() {
                    if tmpl == 0 && pos == idx {
                        continue;
                    }
                    let h = raw_ins.hamming96(&self.prog[pos - 1]);
                    let w = 2.0f64.powi(-(h as i32));
                    cands[n_cands] = (0, pos, w);
                    n_cands += 1;
                    total_w += w;
                }
                if let Some(m) = mate {
                    for pos in 1..=m.prog.len() {
                        if tmpl == 1 && pos == idx {
                            continue;
                        }
                        let h = raw_ins.hamming96(&m.prog[pos - 1]);
                        let w = 2.0f64.powi(-(h as i32));
                        cands[n_cands] = (1, pos, w);
                        n_cands += 1;
                        total_w += w;
                    }
                }
                if n_cands > 0 && total_w > 0.0 {
                    let mut target = rng.gen::<f64>() * total_w;
                    let mut chosen = (cands[n_cands - 1].0, cands[n_cands - 1].1);
                    for c in &cands[..n_cands] {
                        target -= c.2;
                        if target <= 0.0 {
                            chosen = (c.0, c.1);
                            break;
                        }
                    }
                    tmpl = chosen.0;
                    idx = chosen.1;
                    did_slip = true;
                }
            }
        }
        if out_prog.is_empty() {
            let fallback = self.prog.first().copied().unwrap_or_else(|| AlgInst::noop(0));
            out_prog.push(flip_inst(fallback, rng));
        }

        (Self { prog: out_prog }, did_slip)
    }

    /// Multi-step backward static liveness analysis on a flat physical-register genome.
    pub fn analyze_liveness(&self) -> ProgramAnalysis {
        let n = self.prog.len();
        let mut live_h = [false; ALG_N_HREGS];
        let mut live_a = [false; ALG_N_AREGS];
        let mut live_o = [false; ALG_N_OREGS];
        let mut live_s = [false; ALG_N_SREGS];
        let mut live_m = [false; ALG_N_MATS];
        live_a[0] = true; // Motor output A[0]

        let mut live_inst = vec![false; n];
        let mut mat_read = [false; ALG_N_MATS];
        let mut mat_write = [false; ALG_N_MATS];

        let is_live_vec = |sp: VecSpace, r: u8, lh: &[bool; 8], la: &[bool; 6], lo: &[bool; 2]| -> bool {
            match sp {
                VecSpace::H => lh[(r & 7) as usize],
                VecSpace::A => {
                    let reg = ((r & 7) % (ALG_N_AREGS as u8)) as usize;
                    reg != 1 && la[reg]
                }
                VecSpace::O => (r & 1) == 1 && lo[1],
            }
        };
        let mark_vec = |sp: VecSpace, r: u8, lh: &mut [bool; 8], la: &mut [bool; 6], lo: &mut [bool; 2]| -> bool {
            let slot = match sp {
                VecSpace::H => &mut lh[(r & 7) as usize],
                VecSpace::A => &mut la[((r & 7) % (ALG_N_AREGS as u8)) as usize],
                VecSpace::O => &mut lo[(r & 1) as usize],
            };
            if !*slot { *slot = true; true } else { false }
        };

        for _ in 0..(n + 8) {
            let mut changed = false;
            for pc in (0..n).rev() {
                let ins = self.prog[pc];
                let op = ins.op();
                let sp = VecSpace::from_flags(ins.flags());
                match op {
                    0..=5 => {
                        if is_live_vec(sp, ins.dst(), &live_h, &live_a, &live_o) {
                            if !live_inst[pc] { live_inst[pc] = true; changed = true; }
                            changed |= mark_vec(sp, ins.src_a(), &mut live_h, &mut live_a, &mut live_o);
                            if matches!(op, 0 | 1 | 3 | 4) && (op != 0 || ins.imm() != 0.0) {
                                changed |= mark_vec(sp, ins.src_b(), &mut live_h, &mut live_a, &mut live_o);
                            }
                            if op == 2 {
                                let si = (ins.s_idx() & 7) as usize;
                                if !live_s[si] { live_s[si] = true; changed = true; }
                            }
                        }
                    }
                    6 => {
                        let sd = (ins.dst() & 7) as usize;
                        if sd >= 2 && live_s[sd] {
                            if !live_inst[pc] { live_inst[pc] = true; changed = true; }
                            changed |= mark_vec(sp, ins.src_a(), &mut live_h, &mut live_a, &mut live_o);
                            if (ins.flags() & 1) == 0 {
                                changed |= mark_vec(sp, ins.src_b(), &mut live_h, &mut live_a, &mut live_o);
                            }
                        }
                    }
                    7 => {
                        let sd = (ins.dst() & 7) as usize;
                        if sd >= 2 && live_s[sd] {
                            if !live_inst[pc] { live_inst[pc] = true; changed = true; }
                            let sop = ins.aux() & 7;
                            if sop != 7 {
                                let sa = (ins.src_a() & 7) as usize;
                                if !live_s[sa] { live_s[sa] = true; changed = true; }
                            }
                            if matches!(sop, 0 | 1 | 2 | 3) {
                                let sb = (ins.src_b() & 7) as usize;
                                if !live_s[sb] { live_s[sb] = true; changed = true; }
                            }
                        }
                    }
                    8 => {
                        let m = (ins.src_b() & 7) as usize;
                        let tr = (ins.flags() & 1) != 0;
                        let (dsp, ssp) = matvec_spaces(m, tr);
                        if is_live_vec(dsp, ins.dst(), &live_h, &live_a, &live_o) {
                            if !live_inst[pc] { live_inst[pc] = true; changed = true; }
                            changed |= mark_vec(ssp, ins.src_a(), &mut live_h, &mut live_a, &mut live_o);
                            if !live_m[m] { live_m[m] = true; changed = true; }
                            mat_read[m] = true;
                        }
                    }
                    9 => {
                        let m = (ins.dst() & 7) as usize;
                        if live_m[m] && ins.imm() != 0.0 {
                            if !live_inst[pc] { live_inst[pc] = true; changed = true; }
                            mat_write[m] = true;
                            let (rsp, csp) = mat_row_col_spaces(m);
                            changed |= mark_vec(rsp, ins.src_a(), &mut live_h, &mut live_a, &mut live_o);
                            changed |= mark_vec(csp, ins.src_b(), &mut live_h, &mut live_a, &mut live_o);
                            if (ins.flags() & 1) != 0 {
                                let si = (ins.s_idx() & 7) as usize;
                                if !live_s[si] { live_s[si] = true; changed = true; }
                            }
                        }
                    }
                    10 => {
                        let md = (ins.dst() & 7) as usize;
                        let mop = ins.aux() & 7;
                        if live_m[md] && !(mop == 6 && !(md == 4 || md == 5)) {
                            if !live_inst[pc] { live_inst[pc] = true; changed = true; }
                            mat_write[md] = true;
                            match mop {
                                0 => {
                                    let f2 = ins.flags() & 3;
                                    if f2 != 0 {
                                        let ma = map_same_shape(md, (ins.src_a() & 7) as usize);
                                        if !live_m[ma] { live_m[ma] = true; changed = true; }
                                        mat_read[ma] = true;
                                    }
                                    if f2 == 1 || f2 == 2 {
                                        let si = (ins.s_idx() & 7) as usize;
                                        if !live_s[si] { live_s[si] = true; changed = true; }
                                    }
                                }
                                1 | 2 | 3 => {
                                    let ma = map_same_shape(md, (ins.src_a() & 7) as usize);
                                    let mb = map_same_shape(md, (ins.src_b() & 7) as usize);
                                    if !live_m[ma] { live_m[ma] = true; changed = true; }
                                    if !live_m[mb] { live_m[mb] = true; changed = true; }
                                    mat_read[ma] = true; mat_read[mb] = true;
                                }
                                4 | 6 => {
                                    let ma = map_same_shape(md, (ins.src_a() & 7) as usize);
                                    if !live_m[ma] { live_m[ma] = true; changed = true; }
                                    mat_read[ma] = true;
                                }
                                5 => {
                                    let (ml, mr) = matmul_operands(md, ins.src_a() as usize, ins.src_b() as usize);
                                    if !live_m[ml] { live_m[ml] = true; changed = true; }
                                    if !live_m[mr] { live_m[mr] = true; changed = true; }
                                    mat_read[ml] = true; mat_read[mr] = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !changed {
                break;
            }
        }

        let effective_len = live_inst.iter().filter(|&&b| b).count();
        let live_mat_ops = (0..n)
            .filter(|&pc| live_inst[pc] && matches!(self.prog[pc].op(), 8 | 9 | 10))
            .count();
        let live_mats_rw = (0..ALG_N_MATS).filter(|&m| mat_read[m] && mat_write[m]).count();
        let memory_reaches_act = live_m.iter().any(|&b| b) || live_o[1] || live_a[2] || live_a[3];

        ProgramAnalysis {
            raw_len: n,
            effective_len,
            live_mask: live_inst,
            live_mat_ops,
            live_mats_rw,
            reward_reaches_act: live_s[0],
            memory_reaches_act,
        }
    }

    pub fn disassemble_report(&self) -> String {
        let a = self.analyze_liveness();
        let mut s = String::new();
        s.push_str(&format!(
            "Typed Basis-Free Program (O=18, H=16, A=6): raw_len={} effective_len={} | live_mat_ops={} live_mats_rw={} | rew->act={} mem->act={} | mdl={:.1} bits | flops={}\n",
            a.raw_len, a.effective_len, a.live_mat_ops, a.live_mats_rw, a.reward_reaches_act, a.memory_reaches_act,
            self.mdl_bits(), self.flops_per_step(),
        ));
        for (pc, ins) in self.prog.iter().enumerate() {
            let tag = if a.live_mask[pc] { "LIVE" } else { "dead" };
            s.push_str(&format!("  {:2} [{tag}] {}\n", pc, ins.disassemble()));
        }
        s
    }

    /// Compile a **Typed Tag-Bound Dataflow** genome into flat physical registers
    /// (`O[2]`, `H[8]`, `A[4]`, `S[8]`, `M[8]` — dead/pseudogene ops stripped -> 0% GPU overhead!).
    ///
    /// Separate typed molecular promoter namespaces (`O`, `H`, `A`, `S`) ensure:
    ///   - 100% coordinate-equivariant type safety (no cross-space index leaks!)
    ///   - 100% neutral tandem duplication (re-anchored copies preserve internal binding!)
    ///   - 1-bit divergence isolation (flipping 1 bit of a duplicate's dst tag detaches it!)
    pub fn compile_tag_bound(&self) -> CompiledTagProgram {
        const O_SENSOR_TAG: u8 = 0x00;
        const A_PREV_TAG: u8 = 0x01;
        const A_MOTOR_TAG: u8 = 0xFF;
        const S_REW_TAG: u8 = 0x00;
        const S_DONE_TAG: u8 = 0x01;

        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum VNode {
            OSensor,
            APrev,
            Inst(usize),
        }
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum SNode {
            Rew,
            Done,
            Inst(usize),
        }

        let n = self.prog.len().min(ALG_MAX_PROG_LEN);

        // Determine the output vector space (if any) produced by instruction `pc`.
        let prod_space = |ins: AlgInst| -> Option<VecSpace> {
            match ins.op() {
                0..=5 => Some(VecSpace::from_flags(ins.flags())),
                8 => {
                    let m = (ins.src_b() & 7) as usize;
                    let tr = (ins.flags() & 1) != 0;
                    Some(matvec_spaces(m, tr).0)
                }
                _ => None,
            }
        };
        let is_sprod = |op: u8| matches!(op, 6 | 7);

        let mut h_prods: Vec<(usize, u8)> = Vec::new();
        let mut a_prods: Vec<(usize, u8)> = Vec::new();
        let mut o_prods: Vec<(usize, u8)> = Vec::new();
        let mut s_prods: Vec<(usize, u8)> = Vec::new();
        for pc in 0..n {
            let ins = self.prog[pc];
            match prod_space(ins) {
                Some(VecSpace::H) => h_prods.push((pc, ins.dst())),
                Some(VecSpace::A) => a_prods.push((pc, ins.dst())),
                Some(VecSpace::O) => o_prods.push((pc, ins.dst())),
                None => {}
            }
            if is_sprod(ins.op()) {
                s_prods.push((pc, ins.dst()));
            }
        }

        let resolve_vec = |sp: VecSpace, at_pc: usize, tag: u8| -> Option<VNode> {
            let mut best: Option<VNode> = None;
            let mut best_key = (u32::MAX, usize::MAX);
            match sp {
                VecSpace::O => {
                    best = Some(VNode::OSensor);
                    best_key = ((tag ^ O_SENSOR_TAG).count_ones(), at_pc + 1);
                    for &(j, dt) in &o_prods {
                        let age = if j < at_pc { at_pc - j } else { at_pc + 1 + (n - j) };
                        let key = ((tag ^ dt).count_ones(), age);
                        if key < best_key { best_key = key; best = Some(VNode::Inst(j)); }
                    }
                }
                VecSpace::A => {
                    best = Some(VNode::APrev);
                    best_key = ((tag ^ A_PREV_TAG).count_ones(), at_pc + 1);
                    for &(j, dt) in &a_prods {
                        let age = if j < at_pc { at_pc - j } else { at_pc + 1 + (n - j) };
                        let key = ((tag ^ dt).count_ones(), age);
                        if key < best_key { best_key = key; best = Some(VNode::Inst(j)); }
                    }
                }
                VecSpace::H => {
                    for &(j, dt) in &h_prods {
                        let age = if j < at_pc { at_pc - j } else { at_pc + 1 + (n - j) };
                        let key = ((tag ^ dt).count_ones(), age);
                        if key < best_key { best_key = key; best = Some(VNode::Inst(j)); }
                    }
                }
            }
            best
        };

        let resolve_sca = |at_pc: usize, tag: u8| -> SNode {
            let mut best = SNode::Rew;
            let mut best_key = ((tag ^ S_REW_TAG).count_ones(), at_pc + 1, 0u8);
            let done_key = ((tag ^ S_DONE_TAG).count_ones(), at_pc + 1, 1u8);
            if done_key < best_key {
                best_key = done_key;
                best = SNode::Done;
            }
            for &(j, dt) in &s_prods {
                let age = if j < at_pc { at_pc - j } else { at_pc + 1 + (n - j) };
                let key = ((tag ^ dt).count_ones(), age, 0u8);
                if key < best_key {
                    best_key = key;
                    best = SNode::Inst(j);
                }
            }
            best
        };

        #[derive(Clone, Copy)]
        struct ResolvedOp {
            op: u8,
            out_sp: Option<VecSpace>,
            va: Option<(VecSpace, VNode)>,
            vb: Option<(VecSpace, VNode)>,
            vacc: Option<(VecSpace, VNode)>,
            sa: Option<SNode>,
            sb: Option<SNode>,
            sacc: Option<SNode>,
            md: Option<usize>,
            ma: Option<usize>,
            mb: Option<usize>,
        }

        let mut resolved: Vec<ResolvedOp> = Vec::with_capacity(n);
        for pc in 0..n {
            let ins = self.prog[pc];
            let op = ins.op();
            let aux = ins.aux();
            let flg = ins.flags();
            let imm = ins.imm();
            let sp = VecSpace::from_flags(flg);
            let mut ro = ResolvedOp {
                op,
                out_sp: prod_space(ins),
                va: None,
                vb: None,
                vacc: None,
                sa: None,
                sb: None,
                sacc: None,
                md: None,
                ma: None,
                mb: None,
            };
            match op {
                0 => {
                    ro.va = resolve_vec(sp, pc, ins.src_a()).map(|v| (sp, v));
                    if imm != 0.0 {
                        ro.vb = resolve_vec(sp, pc, ins.src_b()).map(|v| (sp, v));
                    }
                }
                1 | 3 | 4 => {
                    ro.va = resolve_vec(sp, pc, ins.src_a()).map(|v| (sp, v));
                    ro.vb = resolve_vec(sp, pc, ins.src_b()).map(|v| (sp, v));
                }
                2 => {
                    ro.va = resolve_vec(sp, pc, ins.src_a()).map(|v| (sp, v));
                    ro.sa = Some(resolve_sca(pc, ins.s_tag()));
                }
                5 => {
                    ro.va = resolve_vec(sp, pc, ins.src_a()).map(|v| (sp, v));
                }
                6 => {
                    ro.va = resolve_vec(sp, pc, ins.src_a()).map(|v| (sp, v));
                    if (flg & 1) == 0 {
                        ro.vb = resolve_vec(sp, pc, ins.src_b()).map(|v| (sp, v));
                        if imm != 0.0 {
                            ro.sacc = Some(resolve_sca(pc, ins.dst()));
                        }
                    }
                }
                7 => {
                    let sop = aux & 7;
                    match sop {
                        0 => {
                            ro.sa = Some(resolve_sca(pc, ins.src_a()));
                            if imm != 0.0 { ro.sb = Some(resolve_sca(pc, ins.src_b())); }
                        }
                        1 | 2 | 3 => {
                            ro.sa = Some(resolve_sca(pc, ins.src_a()));
                            ro.sb = Some(resolve_sca(pc, ins.src_b()));
                        }
                        4 | 5 | 6 => {
                            ro.sa = Some(resolve_sca(pc, ins.src_a()));
                        }
                        _ => {}
                    }
                }
                8 => {
                    let m = (ins.src_b() & 7) as usize;
                    let tr = (flg & 1) != 0;
                    let (dsp, ssp) = matvec_spaces(m, tr);
                    ro.va = resolve_vec(ssp, pc, ins.src_a()).map(|v| (ssp, v));
                    ro.mb = Some(m);
                    if (flg & 2) != 0 {
                        ro.vacc = resolve_vec(dsp, pc, ins.dst()).map(|v| (dsp, v));
                    }
                }
                9 => {
                    let m = (ins.dst() & 7) as usize;
                    let (rsp, csp) = mat_row_col_spaces(m);
                    ro.md = Some(m);
                    ro.va = resolve_vec(rsp, pc, ins.src_a()).map(|v| (rsp, v));
                    ro.vb = resolve_vec(csp, pc, ins.src_b()).map(|v| (csp, v));
                    if (flg & 1) != 0 {
                        ro.sa = Some(resolve_sca(pc, ins.s_tag()));
                    }
                }
                10 => {
                    let md = (ins.dst() & 7) as usize;
                    ro.md = Some(md);
                    match aux & 7 {
                        0 => {
                            let f2 = flg & 3;
                            if f2 != 0 { ro.ma = Some(map_same_shape(md, (ins.src_a() & 7) as usize)); }
                            if f2 == 1 || f2 == 2 { ro.sa = Some(resolve_sca(pc, ins.s_tag())); }
                        }
                        1 | 2 | 3 => {
                            ro.ma = Some(map_same_shape(md, (ins.src_a() & 7) as usize));
                            ro.mb = Some(map_same_shape(md, (ins.src_b() & 7) as usize));
                        }
                        4 | 6 => {
                            ro.ma = Some(map_same_shape(md, (ins.src_a() & 7) as usize));
                        }
                        5 => {
                            let (ml, mr) = matmul_operands(md, ins.src_a() as usize, ins.src_b() as usize);
                            ro.ma = Some(ml);
                            ro.mb = Some(mr);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            resolved.push(ro);
        }

        let motor_node = resolve_vec(VecSpace::A, n, A_MOTOR_TAG);

        // Exact backward liveness fixed point.
        let mut live_inst = vec![false; n];
        let mut live_mat = [false; ALG_N_MATS];
        if let Some(VNode::Inst(m_pc)) = motor_node {
            live_inst[m_pc] = true;
        }
        let mut rew_reaches = false;
        let mut mem_reaches = false;

        loop {
            let mut changed = false;
            for pc in 0..n {
                let ro = resolved[pc];
                if !live_inst[pc] {
                    if let Some(md) = ro.md {
                        if live_mat[md] {
                            let active_write = match ro.op {
                                9 => self.prog[pc].imm() != 0.0,
                                10 => {
                                    let mop = self.prog[pc].aux() & 7;
                                    !(mop == 6 && !(md == 4 || md == 5))
                                        && !(mop == 0 && (self.prog[pc].flags() & 3) == 0 && self.prog[pc].imm() == 1.0)
                                }
                                _ => false,
                            };
                            if active_write {
                                live_inst[pc] = true;
                                changed = true;
                            }
                        }
                    }
                }
                if !live_inst[pc] {
                    continue;
                }
                for vn in [ro.va, ro.vb, ro.vacc].into_iter().flatten() {
                    if let (_, VNode::Inst(j)) = vn {
                        if j >= pc { mem_reaches = true; }
                        if !live_inst[j] { live_inst[j] = true; changed = true; }
                    }
                }
                for sn in [ro.sa, ro.sb, ro.sacc].into_iter().flatten() {
                    match sn {
                        SNode::Rew => rew_reaches = true,
                        SNode::Inst(j) => {
                            if j >= pc { mem_reaches = true; }
                            if !live_inst[j] { live_inst[j] = true; changed = true; }
                        }
                        SNode::Done => {}
                    }
                }
                for m_opt in [ro.ma, ro.mb] {
                    if let Some(m) = m_opt {
                        if !live_mat[m] { live_mat[m] = true; mem_reaches = true; changed = true; }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Track cross-step persistence & step-local lifetimes per SSA node.
        let mut v_persist = vec![false; n];
        let mut v_last_use = vec![0usize; n];
        let mut s_persist = vec![false; n];
        let mut s_last_use = vec![0usize; n];
        if let Some(VNode::Inst(m_pc)) = motor_node {
            v_last_use[m_pc] = n;
        }
        for pc in 0..n {
            if !live_inst[pc] { continue; }
            let ro = resolved[pc];
            for (_, vn) in [ro.va, ro.vb, ro.vacc].into_iter().flatten() {
                if let VNode::Inst(j) = vn {
                    if pc <= j { v_persist[j] = true; }
                    else if pc > v_last_use[j] { v_last_use[j] = pc; }
                }
            }
            for sn in [ro.sa, ro.sb, ro.sacc].into_iter().flatten() {
                if let SNode::Inst(j) = sn {
                    if pc <= j { s_persist[j] = true; }
                    else if pc > s_last_use[j] { s_last_use[j] = pc; }
                }
            }
        }

        // Physical register allocation per typed space!
        let mut v_reg = vec![0u8; n];
        let mut n_persistent_v = 0usize;

        // Allocate H[0..8]: persistent first, then linear-scan temps.
        {
            let mut next_p = 0u8;
            let mut busy = [0usize; ALG_N_HREGS];
            for pc in 0..n {
                if live_inst[pc] && resolved[pc].out_sp == Some(VecSpace::H) && v_persist[pc] {
                    v_reg[pc] = next_p;
                    busy[next_p as usize] = usize::MAX;
                    next_p = (next_p + 1) & 7;
                    n_persistent_v += 1;
                }
            }
            let mut fb = 0usize;
            for pc in 0..n {
                if live_inst[pc] && resolved[pc].out_sp == Some(VecSpace::H) && !v_persist[pc] {
                    let r = (0..ALG_N_HREGS).find(|&r| busy[r] <= pc).unwrap_or_else(|| {
                        let b = (0..ALG_N_HREGS).find(|&c| busy[c] != usize::MAX).unwrap_or(fb);
                        fb = (b + 1) & 7;
                        b
                    });
                    v_reg[pc] = r as u8;
                    busy[r] = v_last_use[pc].max(pc + 1);
                }
            }
        }

        // Allocate A[2, 3, 4, 5] for non-motor temps & persistent regs (A[0] reserved for motor output, A[1] = read-only prev_act!):
        let motor_pc = match motor_node {
            Some(VNode::Inst(m_pc)) => Some(m_pc),
            _ => None,
        };
        {
            let writable_a = [2usize, 3, 4, 5];
            let mut next_pi = 0usize;
            let mut busy = [0usize; ALG_N_AREGS];
            busy[0] = usize::MAX;
            busy[1] = usize::MAX;
            for pc in 0..n {
                if live_inst[pc] && resolved[pc].out_sp == Some(VecSpace::A) {
                    if Some(pc) == motor_pc && !v_persist[pc] {
                        v_reg[pc] = 0;
                        continue;
                    }
                    if v_persist[pc] {
                        let r = writable_a[next_pi % writable_a.len()];
                        v_reg[pc] = r as u8;
                        busy[r] = usize::MAX;
                        next_pi += 1;
                        n_persistent_v += 1;
                    }
                }
            }
            let mut fb = 0usize;
            for pc in 0..n {
                if live_inst[pc] && resolved[pc].out_sp == Some(VecSpace::A) && !v_persist[pc] {
                    if Some(pc) == motor_pc {
                        continue;
                    }
                    let r = writable_a.iter().copied().find(|&r| busy[r] <= pc).unwrap_or_else(|| {
                        let b = writable_a.iter().copied().find(|&c| busy[c] != usize::MAX).unwrap_or(writable_a[fb % 4]);
                        fb += 1;
                        b
                    });
                    v_reg[pc] = r as u8;
                    busy[r] = v_last_use[pc].max(pc + 1);
                }
            }
        }

        // Allocate O[1] (O[0] is read-only sensor):
        for pc in 0..n {
            if live_inst[pc] && resolved[pc].out_sp == Some(VecSpace::O) {
                v_reg[pc] = 1;
                if v_persist[pc] { n_persistent_v += 1; }
            }
        }

        // Allocate S[2..8]:
        let mut s_reg = vec![0u8; n];
        let mut n_persistent_s = 0usize;
        {
            let mut next_ps = 2u8;
            let mut busy = [0usize; ALG_N_SREGS];
            for pc in 0..n {
                if live_inst[pc] && is_sprod(resolved[pc].op) && s_persist[pc] {
                    s_reg[pc] = next_ps;
                    busy[next_ps as usize] = usize::MAX;
                    next_ps = if next_ps + 1 < ALG_N_SREGS as u8 { next_ps + 1 } else { 2 };
                    n_persistent_s += 1;
                }
            }
            let mut fb = 2usize;
            for pc in 0..n {
                if live_inst[pc] && is_sprod(resolved[pc].op) && !s_persist[pc] {
                    let r = (2..ALG_N_SREGS).find(|&r| busy[r] <= pc).unwrap_or_else(|| {
                        let b = (2..ALG_N_SREGS).find(|&c| busy[c] != usize::MAX).unwrap_or(fb);
                        fb = 2 + ((b - 1) % (ALG_N_SREGS - 2));
                        b
                    });
                    s_reg[pc] = r as u8;
                    busy[r] = s_last_use[pc].max(pc + 1);
                }
            }
        }

        // Copy to A[0] only if motor producer is persistent (allocated in A[2..3]) or is APrev.
        let need_motor_copy = match motor_node {
            Some(VNode::Inst(m_pc)) => v_reg[m_pc] != 0,
            Some(VNode::APrev) => true,
            _ => false,
        };

        let vnode_reg = |vn: Option<(VecSpace, VNode)>| -> u8 {
            match vn {
                Some((_, VNode::OSensor)) => 0,
                Some((_, VNode::APrev)) => 1,
                Some((_, VNode::Inst(j))) => v_reg[j],
                None => 0,
            }
        };
        let snode_reg = |sn: Option<SNode>| -> u8 {
            match sn {
                Some(SNode::Rew) | None => 0,
                Some(SNode::Done) => 1,
                Some(SNode::Inst(j)) => s_reg[j],
            }
        };

        let mut exec_prog: Vec<AlgInst> = Vec::with_capacity(n + 2);
        let mut live_mat_ops = 0usize;
        let mut mat_read = [false; ALG_N_MATS];
        let mut mat_write = [false; ALG_N_MATS];

        for pc in 0..n {
            if !live_inst[pc] { continue; }
            if exec_prog.len() >= ALG_MAX_PROG_LEN { break; }
            let ins = self.prog[pc];
            let ro = resolved[pc];
            let op = ro.op;
            let aux = ins.aux();
            let flg = ins.flags();
            let imm = ins.imm();
            let sp = VecSpace::from_flags(flg);

            if let Some((asp, vn)) = ro.vacc {
                let src_r = vnode_reg(Some((asp, vn)));
                if src_r != v_reg[pc] && exec_prog.len() + 1 < ALG_MAX_PROG_LEN {
                    exec_prog.push(AlgInst::new(0, v_reg[pc], src_r, 0, 0, asp.flag_bits(), 0, 0.0));
                }
            }
            if let Some(sn) = ro.sacc {
                let src_r = snode_reg(Some(sn));
                if src_r != s_reg[pc] && exec_prog.len() + 1 < ALG_MAX_PROG_LEN {
                    exec_prog.push(AlgInst::new(7, s_reg[pc], src_r, 0, 0, 0, 0, 0.0));
                }
            }

            match op {
                0 => exec_prog.push(AlgInst::new(0, v_reg[pc], vnode_reg(ro.va), vnode_reg(ro.vb), 0, sp.flag_bits(), 0, imm)),
                1 | 3 | 4 => exec_prog.push(AlgInst::new(op, v_reg[pc], vnode_reg(ro.va), vnode_reg(ro.vb), 0, sp.flag_bits(), 0, 0.0)),
                2 => exec_prog.push(AlgInst::new(2, v_reg[pc], vnode_reg(ro.va), 0, 0, sp.flag_bits(), snode_reg(ro.sa), imm)),
                5 => exec_prog.push(AlgInst::new(5, v_reg[pc], vnode_reg(ro.va), 0, aux & 3, sp.flag_bits(), 0, imm)),
                6 => exec_prog.push(AlgInst::new(6, s_reg[pc], vnode_reg(ro.va), vnode_reg(ro.vb), 0, sp.flag_bits() | (flg & 1), 0, imm)),
                7 => exec_prog.push(AlgInst::new(7, s_reg[pc], snode_reg(ro.sa), snode_reg(ro.sb), aux & 7, 0, 0, imm)),
                8 => {
                    let m = ro.mb.unwrap_or(0);
                    live_mat_ops += 1;
                    mat_read[m] = true;
                    exec_prog.push(AlgInst::new(8, v_reg[pc], vnode_reg(ro.va), m as u8, 0, flg & 3, 0, 0.0));
                }
                9 => {
                    let m = ro.md.unwrap_or(0);
                    live_mat_ops += 1;
                    mat_write[m] = true;
                    exec_prog.push(AlgInst::new(9, m as u8, vnode_reg(ro.va), vnode_reg(ro.vb), 0, flg & 1, snode_reg(ro.sa), imm));
                }
                10 => {
                    let md = ro.md.unwrap_or(0);
                    let ma = ro.ma.unwrap_or(md);
                    let mb = ro.mb.unwrap_or(md);
                    live_mat_ops += 1;
                    mat_write[md] = true;
                    if let Some(a) = ro.ma { mat_read[a] = true; }
                    if let Some(b) = ro.mb { mat_read[b] = true; }
                    exec_prog.push(AlgInst::new(10, md as u8, ma as u8, mb as u8, aux & 7, flg & 3, snode_reg(ro.sa), imm));
                }
                _ => {}
            }
        }

        if need_motor_copy && exec_prog.len() < ALG_MAX_PROG_LEN {
            let src = vnode_reg(motor_node.map(|v| (VecSpace::A, v)));
            exec_prog.push(AlgInst::new(0, 0, src, 0, 0, VecSpace::A.flag_bits(), 0, 0.0));
        }

        let effective_len = live_inst.iter().filter(|&&b| b).count();
        let live_mats_rw = (0..ALG_N_MATS).filter(|&m| mat_read[m] && mat_write[m]).count();
        let n_mats_allocated = (0..ALG_N_MATS).filter(|&m| mat_read[m] || mat_write[m]).count();

        CompiledTagProgram {
            exec_genome: AlgGenome { prog: exec_prog },
            analysis: ProgramAnalysis {
                raw_len: n,
                effective_len,
                live_mask: live_inst.clone(),
                live_mat_ops,
                live_mats_rw,
                reward_reaches_act: rew_reaches,
                memory_reaches_act: mem_reaches,
            },
            live_raw_mask: live_inst,
            n_mats_allocated,
            n_persistent_v,
            n_persistent_s,
        }
    }

    pub fn disassemble_tag_report(&self) -> String {
        let c = self.compile_tag_bound();
        let a = &c.analysis;
        let mut s = String::new();
        s.push_str(&format!(
            "Typed Tag-Bound Program (O=18, H=16, A=6): raw_len={} effective_len={} compiled_len={} | live_mat_ops={} live_mats_rw={} mats_alloc={} | persist_v={} persist_s={} | rew->act={} mem->act={} | mdl={:.1} bits | live_flops={}\n",
            a.raw_len, a.effective_len, c.exec_genome.len(), a.live_mat_ops, a.live_mats_rw,
            c.n_mats_allocated, c.n_persistent_v, c.n_persistent_s,
            a.reward_reaches_act, a.memory_reaches_act, self.mdl_bits(), c.exec_genome.flops_per_step(),
        ));
        s.push_str("--- Compiled Physical GPU Program (O[2]/H[8]/A[4]/S[8]/M[8], dead ops stripped) ---\n");
        for (pc, ins) in c.exec_genome.prog.iter().enumerate() {
            s.push_str(&format!("  {:2}: {}\n", pc, ins.disassemble()));
        }
        s
    }

    /// 100% Pure-Math, Coordinate-Equivariant, Typed Basis-Free 2-Layer Temporal-Contrast
    /// Advantage Backprop Seed (`M[0]=W_ho`, `M[1]=E_ho`, `M[2]=W_ah`, `M[3]=E_ah`)!
    ///   - ZERO `VRoll`, ZERO `ConstVec`, ZERO hardcoded `tanh`/`relu`/`rsqrt`!
    ///   - Starts every life from fresh standard Gaussian weights W_ho ~ N(0, 1/√18), W_ah ~ N(0, 1/√16).
    ///   - Leaves M[4..7] (`H×H` recurrent / Transformer `K, V`!) completely free for evolution!
    ///   - Uses exact triple-fusible `Decay -> Outer -> MatAdd` order for max GPU speed!
    pub fn backprop_tag_seed() -> Self {
        const FH: u8 = 0;       // VecSpace::H
        const FA: u8 = 2 << 2;  // VecSpace::A
        const FO: u8 = 3 << 2;  // VecSpace::O

        // O tags
        const O_SENS: u8 = 0x00;
        const O_PREV: u8 = 0x5A;
        // A tags
        const A_PREV: u8  = 0x01;
        const A_MOTOR: u8 = 0xFF;
        const A_BDEC: u8  = 0x33;
        const A_BAR: u8   = 0x3C;
        const A_DARAW: u8 = 0x66;
        const A_ASQ: u8   = 0x69;
        const A_OMSQ: u8  = 0x96;
        const A_DA: u8    = 0x99;
        // H tags
        const H_PRE: u8   = 0x11;
        const H_E1: u8    = 0x12;
        const H_E2: u8    = 0x14;
        const H_E3: u8    = 0x18;
        const H_CUR: u8   = 0x2D;
        const H_PREV: u8  = 0x4B;
        const H_WV: u8    = 0x78;
        const H_WVDEC: u8 = 0x72;
        const H_WVSTP: u8 = 0x74;
        const H_W2TDA: u8 = 0xA5;
        const H_HSQ: u8   = 0xAA;
        const H_OMHSQ: u8 = 0xAC;
        const H_DH: u8    = 0xC3;
        // S tags (only 1 constant S_ONE kept live + 1 persistent S_VPREV -> peak <= 5 scalars, ZERO clobber!)
        const S_REW: u8   = 0x00;
        const S_ONE: u8   = 0x1E;
        const S_NEG1: u8  = 0x2D;
        const S_VCUR: u8  = 0x33;
        const S_VPREV: u8 = 0x3C;
        const S_RPV: u8   = 0x4B;
        const S_TD: u8    = 0x55;
        const S_TDE1: u8  = 0x66;
        const S_TDE2: u8  = 0x69;
        const S_TDE3: u8  = 0x78;
        const S_TDCL: u8  = 0x87;
        const S_HN2: u8   = 0x96;
        const S_HN2P: u8  = 0x99;
        const S_INVN: u8  = 0xA5;
        const S_LRA: u8   = 0xB4;
        const S_C_W: u8   = 0xB9;
        const S_C_V: u8   = 0xBC;
        const S_STPW: u8  = 0xC3;
        const S_STPV: u8  = 0xD2;

        let prog = vec![
            // === 0. Forward pass: h = tanh(W_ho @ obs), a_raw = W_ah @ h ===
            AlgInst::new(7, S_ONE,  0, 0, 7, 0, 0, 1.0),             // s_one  = +1.0
            AlgInst::new(8, H_PRE, O_SENS, 0, 0, 0, 0, 0.0),         // H_PRE = M[0](W_ho) @ O_SENS
            AlgInst::new(5, H_E1,  H_PRE,  0, 0, FH, 0, -2.0),       // H_E1  = exp(-2 * H_PRE)
            AlgInst::new(2, H_E2,  H_E1,   0, 0, FH, S_ONE, 1.0),    // H_E2  = 1 * H_E1 + 1.0
            AlgInst::new(5, H_E3,  H_E2,   0, 3, FH, 0, 2.0),        // H_E3  = 2.0 / H_E2
            AlgInst::new(2, H_CUR, H_E3,   0, 0, FH, S_ONE, -1.0),   // H_CUR = tanh(H_PRE)
            AlgInst::new(8, A_MOTOR, H_CUR, 2, 0, 0, 0, 0.0),        // A_MOTOR = M[2](W_ah) @ H_CUR

            // === 1. Critic V(h_t) = dot(w_v, h_t) & clipped TD(0) advantage ===
            AlgInst::new(6, S_VCUR, H_WV, H_CUR, 0, FH, 0, 0.0),     // V_cur = dot(H_WV[t-1], H_CUR)
            AlgInst::new(7, S_RPV,  S_REW, S_VCUR, 0, 0, 0, 0.90),   // r + 0.90 * V_cur
            AlgInst::new(7, S_TD,   S_RPV, S_VPREV, 0, 0, 0, -1.0),  // td = r + 0.90*V_cur - V_prev
            AlgInst::new(7, S_VPREV, S_VCUR, 0, 0, 0, 0, 0.0),       // latch V_prev = V_cur early (frees S_VCUR!)
            AlgInst::new(7, S_TDE1, S_TD,  0, 4, 0, 0, -1.0),        // exp(-1.0 * td)
            AlgInst::new(7, S_TDE2, S_TDE1, S_ONE, 0, 0, 0, 1.0),    // 1 + exp(-td)
            AlgInst::new(7, S_TDE3, S_ONE, S_TDE2, 2, 0, 0, 0.0),    // 1 / (1 + exp(-td))
            AlgInst::new(7, S_NEG1, 0, 0, 7, 0, 0, -1.0),            // s_neg1 = -1.0
            AlgInst::new(7, S_TDCL, S_NEG1, S_TDE3, 0, 0, 0, 2.0),   // td_clip = tanh(0.5 * td) in (-1, +1)

            // === 2. NLMS normalization 1 / (||h_prev||^2 + 1) & step sizes ===
            AlgInst::new(6, S_HN2,  H_PREV, H_PREV, 0, FH, 0, 0.0),  // ||h_prev||^2
            AlgInst::new(7, S_HN2P, S_HN2,  S_ONE, 0, 0, 0, 1.0),    // ||h_prev||^2 + 1.0
            AlgInst::new(7, S_INVN, S_ONE,  S_HN2P, 2, 0, 0, 0.0),   // inv_n = 1 / (||h_prev||^2 + 1)
            AlgInst::new(7, S_LRA,  S_TDCL, S_INVN, 1, 0, 0, 0.0),   // td_clip * inv_n
            AlgInst::new(7, S_C_V,  0, 0, 7, 0, 0, 0.040),           // lr_v = 0.040
            AlgInst::new(7, S_STPV, S_C_V,  S_LRA,  1, 0, 0, 0.0),   // step_v = 0.040 * td_clip * inv_n

            // === 3. Update critic weights w_v = 0.999 * w_v + step_v * h_prev ===
            AlgInst::new(2, H_WVSTP, H_PREV, 0, 0, FH, S_STPV, 0.0), // step_v * h_prev
            AlgInst::new(0, H_WVDEC, H_WV, H_WV, 0, FH, 0, -0.001),  // 0.999 * w_v
            AlgInst::new(0, H_WV,    H_WVDEC, H_WVSTP, 0, FH, 0, 1.0),

            // Compute actor step_w right before matrix updates (frees S_STPV!)
            AlgInst::new(7, S_C_W,  0, 0, 7, 0, 0, 0.025),           // lr_w = 0.025
            AlgInst::new(7, S_STPW, S_C_W,  S_LRA,  1, 0, 0, 0.0),   // step_w = 0.025 * td_clip * inv_n

            // === 4. Action-space temporal contrast da = (a_prev - a_bar) * (1 - a_prev^2) ===
            AlgInst::new(0, A_DARAW, A_PREV, A_BAR, 0, FA, 0, -1.0), // a_prev - a_bar[t-1]
            AlgInst::new(1, A_ASQ,   A_PREV, A_PREV, 0, FA, 0, 0.0), // a_prev^2
            AlgInst::new(2, A_OMSQ,  A_ASQ,  0, 0, FA, S_NEG1, 1.0), // 1 - a_prev^2
            AlgInst::new(1, A_DA,    A_DARAW, A_OMSQ, 0, FA, 0, 0.0),// da
            AlgInst::new(0, A_BDEC,  A_BAR,  A_BAR, 0, FA, 0, -0.08),// 0.92 * a_bar
            AlgInst::new(0, A_BAR,   A_BDEC, A_PREV, 0, FA, 0, 0.08),// a_bar = 0.92*a_bar + 0.08*a_prev

            // === 5. Backprop through W_ah^T and tanh'(h_prev) ===
            AlgInst::new(8, H_W2TDA, A_DA, 2, 0, 1, 0, 0.0),         // M[2]^T @ da
            AlgInst::new(1, H_HSQ,   H_PREV, H_PREV, 0, FH, 0, 0.0), // h_prev^2
            AlgInst::new(2, H_OMHSQ, H_HSQ,  0, 0, FH, S_NEG1, 1.0), // 1 - h_prev^2
            AlgInst::new(1, H_DH,    H_W2TDA, H_OMHSQ, 0, FH, 0, 0.0),// dh

            // === 6. Triple-fusible eligibility trace + weight consolidation! ===
            AlgInst::new(10, 3, 3, 0, 0, 0, 0, 0.85),
            AlgInst::new(9,  3, A_DA, H_PREV, 0, 0, 0, 1.0),
            AlgInst::new(10, 2, 3, 0, 0, 1, S_STPW, 1.0),

            AlgInst::new(10, 1, 1, 0, 0, 0, 0, 0.85),
            AlgInst::new(9,  1, H_DH, O_PREV, 0, 0, 0, 1.0),
            AlgInst::new(10, 0, 1, 0, 0, 1, S_STPW, 1.0),

            // === 7. Latch previous-step state (O_PREV, H_PREV) ===
            AlgInst::new(0, O_PREV, O_SENS, 0, 0, FO, 0, 0.0),
            AlgInst::new(0, H_PREV, H_CUR,  0, 0, FH, 0, 0.0),
        ];

        Self { prog }
    }

    pub fn backprop_rl_seed() -> Self {
        Self::backprop_tag_seed().compile_tag_bound().exec_genome
    }
}

// ============================================================================
// Exact Rust CPU Oracle (mirrors `kernels/hc_alg_fast.hip` instruction-for-instruction!)
// ============================================================================

#[derive(Clone)]
pub struct AlgCpuState {
    pub o: [[f32; ALG_DO]; ALG_N_OREGS],
    pub h: [[f32; ALG_DH]; ALG_N_HREGS],
    pub a: [[f32; ALG_DA]; ALG_N_AREGS],
    pub s: [f32; ALG_N_SREGS],
    pub m: Vec<f32>, // flat 1,792 floats using MAT_OFF[m]
}

impl Default for AlgCpuState {
    fn default() -> Self {
        Self::new(0)
    }
}

impl AlgCpuState {
    pub fn new(life_seed: u64) -> Self {
        let mut st = Self {
            o: [[0.0; ALG_DO]; ALG_N_OREGS],
            h: [[0.0; ALG_DH]; ALG_N_HREGS],
            a: [[0.0; ALG_DA]; ALG_N_AREGS],
            s: [0.0; ALG_N_SREGS],
            m: vec![0.0; MAT_TOTAL_FULL],
        };
        st.reset(life_seed);
        st
    }

    pub fn reset(&mut self, life_seed: u64) {
        self.o = [[0.0; ALG_DO]; ALG_N_OREGS];
        self.h = [[0.0; ALG_DH]; ALG_N_HREGS];
        self.a = [[0.0; ALG_DA]; ALG_N_AREGS];
        self.s = [0.0; ALG_N_SREGS];
        self.m.fill(0.0);
        if life_seed == 0 || life_seed == 1 {
            // ZERO-NOISE deterministic orthogonal/silent initialization:
            //   - M[0] (HxO): orthonormal DCT-II projection (full rank, zero noise!)
            //   - M[4] (HxH): exact identity I_16 (zero noise!)
            //   - M[2] (AxH) & M[6] (AxO): silent 0.0 (life_seed==0) or tiny 0.02*DCT-II symmetry-breaking (life_seed==1)
            for r in 0..ALG_DH {
                for c in 0..ALG_DO {
                    self.m[MAT_OFF[0] + r * ALG_DO + c] = det_ortho_weight(ALG_DH, ALG_DO, r, c, 1.0);
                }
                self.m[MAT_OFF[4] + r * ALG_DH + r] = 1.0;
            }
            if life_seed == 1 {
                for r in 0..ALG_DA {
                    for c in 0..ALG_DH {
                        self.m[MAT_OFF[2] + r * ALG_DH + c] = det_ortho_weight(ALG_DA, ALG_DH, r, c, 0.25);
                    }
                    for c in 0..ALG_DO {
                        self.m[MAT_OFF[6] + r * ALG_DO + c] = det_ortho_weight(ALG_DA, ALG_DO, r, c, 0.0);
                    }
                }
            }
        } else {
            // Standard per-life Gaussian init on M[0] (HxO), M[2] (AxH), M[4] (HxH); M[6] (AxO) silent 0.0!
            let sc0 = 1.0f32 / (ALG_DO as f32).sqrt();
            for i in 0..MAT_SIZE[0] {
                self.m[MAT_OFF[0] + i] = det_gauss_weight(life_seed, 0, i as u32, sc0);
            }
            let sc2 = 1.0f32 / (ALG_DH as f32).sqrt();
            for i in 0..MAT_SIZE[2] {
                self.m[MAT_OFF[2] + i] = det_gauss_weight(life_seed, 2, i as u32, sc2);
            }
            let sc4 = 1.0f32 / (ALG_DH as f32).sqrt();
            for i in 0..MAT_SIZE[4] {
                self.m[MAT_OFF[4] + i] = det_gauss_weight(life_seed, 4, i as u32, sc4);
            }
        }
    }

    #[inline]
    fn read_v(&self, sp: VecSpace, r: u8, i: usize) -> f32 {
        match sp {
            VecSpace::H => self.h[(r & 7) as usize][i],
            VecSpace::A => self.a[((r & 7) % (ALG_N_AREGS as u8)) as usize][i],
            VecSpace::O => self.o[(r & 1) as usize][i],
        }
    }

    #[inline]
    fn write_v(&mut self, sp: VecSpace, r: u8, i: usize, val: f32) {
        match sp {
            VecSpace::H => self.h[(r & 7) as usize][i] = val,
            VecSpace::A => {
                let reg = ((r & 7) % (ALG_N_AREGS as u8)) as usize;
                if reg != 1 { self.a[reg][i] = val; }
            }
            VecSpace::O => {
                if (r & 1) == 1 { self.o[1][i] = val; }
            }
        }
    }

    /// Execute one program step in pure unclamped IEEE-754 FP32 arithmetic.
    pub fn exec_program(&mut self, genome: &AlgGenome) -> bool {
        let mut bad = false;
        for &ins in &genome.prog {
            let op = ins.op();
            let dst = ins.dst();
            let sa = ins.src_a();
            let sb = ins.src_b();
            let aux = ins.aux();
            let flg = ins.flags();
            let si = (ins.s_idx() & 7) as usize;
            let imm = ins.imm();
            let sp = VecSpace::from_flags(flg);
            let dim = sp.dim();

            match op {
                0 => {
                    for i in 0..dim {
                        let r = imm.mul_add(self.read_v(sp, sb, i), self.read_v(sp, sa, i));
                        self.write_v(sp, dst, i, r);
                        if !r.is_finite() { bad = true; }
                    }
                }
                1 => {
                    for i in 0..dim {
                        let r = self.read_v(sp, sa, i) * self.read_v(sp, sb, i);
                        self.write_v(sp, dst, i, r);
                        if !r.is_finite() { bad = true; }
                    }
                }
                2 => {
                    let sv = self.s[si];
                    for i in 0..dim {
                        let r = sv.mul_add(self.read_v(sp, sa, i), imm);
                        self.write_v(sp, dst, i, r);
                        if !r.is_finite() { bad = true; }
                    }
                }
                3 => {
                    for i in 0..dim {
                        let r = self.read_v(sp, sa, i) / self.read_v(sp, sb, i);
                        self.write_v(sp, dst, i, r);
                        if !r.is_finite() { bad = true; }
                    }
                }
                4 => {
                    for i in 0..dim {
                        let r = self.read_v(sp, sa, i).max(self.read_v(sp, sb, i));
                        self.write_v(sp, dst, i, r);
                        if !r.is_finite() { bad = true; }
                    }
                }
                5 => {
                    let u = aux & 3;
                    for i in 0..dim {
                        let x = self.read_v(sp, sa, i);
                        let r = match u {
                            0 => (imm * x).exp(),
                            1 => if x > 0.0 { x.ln() } else { f32::NAN },
                            2 => if x >= 0.0 { x.sqrt() } else { f32::NAN },
                            _ => imm / x,
                        };
                        self.write_v(sp, dst, i, r);
                        if !r.is_finite() { bad = true; }
                    }
                }
                6 => {
                    let sd = (dst & 7) as usize;
                    if (flg & 1) == 0 {
                        let mut acc = 0.0f32;
                        for i in 0..dim {
                            acc = self.read_v(sp, sa, i).mul_add(self.read_v(sp, sb, i), acc);
                        }
                        if sd >= 2 {
                            self.s[sd] = imm.mul_add(self.s[sd], acc);
                            if !self.s[sd].is_finite() { bad = true; }
                        }
                    } else {
                        let mut mx = self.read_v(sp, sa, 0);
                        for i in 1..dim {
                            mx = mx.max(self.read_v(sp, sa, i));
                        }
                        if sd >= 2 {
                            self.s[sd] = mx;
                            if !mx.is_finite() { bad = true; }
                        }
                    }
                }
                7 => {
                    let sd = (dst & 7) as usize;
                    let s_a = self.s[(sa & 7) as usize];
                    let s_b = self.s[(sb & 7) as usize];
                    let r = match aux & 7 {
                        0 => imm.mul_add(s_b, s_a),
                        1 => s_a * s_b,
                        2 => s_a / s_b,
                        3 => s_a.max(s_b),
                        4 => (imm * s_a).exp(),
                        5 => if s_a > 0.0 { s_a.ln() } else { f32::NAN },
                        6 => if s_a >= 0.0 { s_a.sqrt() } else { f32::NAN },
                        _ => imm,
                    };
                    if sd >= 2 {
                        self.s[sd] = r;
                        if !r.is_finite() { bad = true; }
                    }
                }
                8 => {
                    let m = (sb & 7) as usize;
                    let moff = MAT_OFF[m];
                    let rows = MAT_ROWS[m];
                    let cols = MAT_COLS[m];
                    let tr = (flg & 1) != 0;
                    let add_acc = (flg & 2) != 0;
                    let (row_sp, col_sp) = mat_row_col_spaces(m);
                    if !tr {
                        let mut out = [0.0f32; ALG_DO];
                        for i in 0..rows {
                            let mut acc = if add_acc { self.read_v(row_sp, dst, i) } else { 0.0 };
                            let rbase = moff + i * cols;
                            for j in 0..cols {
                                acc = self.m[rbase + j].mul_add(self.read_v(col_sp, sa, j), acc);
                            }
                            out[i] = acc;
                            if !acc.is_finite() { bad = true; }
                        }
                        for i in 0..rows {
                            self.write_v(row_sp, dst, i, out[i]);
                        }
                    } else {
                        let mut out = [0.0f32; ALG_DO];
                        for j in 0..cols {
                            let mut acc = if add_acc { self.read_v(col_sp, dst, j) } else { 0.0 };
                            for i in 0..rows {
                                acc = self.m[moff + i * cols + j].mul_add(self.read_v(row_sp, sa, i), acc);
                            }
                            out[j] = acc;
                            if !acc.is_finite() { bad = true; }
                        }
                        for j in 0..cols {
                            self.write_v(col_sp, dst, j, out[j]);
                        }
                    }
                }
                9 => {
                    let m = (dst & 7) as usize;
                    let moff = MAT_OFF[m];
                    let rows = MAT_ROWS[m];
                    let cols = MAT_COLS[m];
                    let (row_sp, col_sp) = mat_row_col_spaces(m);
                    let step = if (flg & 1) != 0 { imm * self.s[si] } else { imm };
                    let mut bv = [0.0f32; ALG_DO];
                    for j in 0..cols { bv[j] = self.read_v(col_sp, sb, j); }
                    for i in 0..rows {
                        let u = self.read_v(row_sp, sa, i) * step;
                        let rbase = moff + i * cols;
                        for j in 0..cols {
                            let nv = u.mul_add(bv[j], self.m[rbase + j]);
                            self.m[rbase + j] = nv;
                            if !nv.is_finite() { bad = true; }
                        }
                    }
                }
                10 => {
                    let md = (dst & 7) as usize;
                    let ma = map_same_shape(md, (sa & 7) as usize);
                    let mb = map_same_shape(md, (sb & 7) as usize);
                    let mop = aux & 7;
                    let od = MAT_OFF[md];
                    let oa = MAT_OFF[ma];
                    let ob = MAT_OFF[mb];
                    let msz = MAT_SIZE[md];
                    match mop {
                        0 => {
                            let f2 = flg & 3;
                            let step = match f2 {
                                0 => 0.0,
                                1 => self.s[si],
                                2 => -self.s[si],
                                _ => 1.0,
                            };
                            let src_a: Vec<f32> = self.m[oa..oa + msz].to_vec();
                            for i in 0..msz {
                                let nv = if f2 == 0 {
                                    imm * self.m[od + i]
                                } else {
                                    imm.mul_add(self.m[od + i], step * src_a[i])
                                };
                                self.m[od + i] = nv;
                                if !nv.is_finite() { bad = true; }
                            }
                        }
                        1 | 2 | 3 => {
                            let a_c: Vec<f32> = self.m[oa..oa + msz].to_vec();
                            let b_c: Vec<f32> = self.m[ob..ob + msz].to_vec();
                            for i in 0..msz {
                                let nv = match mop {
                                    1 => a_c[i] * b_c[i],
                                    2 => a_c[i] / b_c[i],
                                    _ => a_c[i].max(b_c[i]),
                                };
                                self.m[od + i] = nv;
                                if !nv.is_finite() { bad = true; }
                            }
                        }
                        4 => {
                            let a_c: Vec<f32> = self.m[oa..oa + msz].to_vec();
                            for i in 0..msz {
                                let nv = (imm * a_c[i]).exp();
                                self.m[od + i] = nv;
                                if !nv.is_finite() { bad = true; }
                            }
                        }
                        5 => {
                            let rows = MAT_ROWS[md];
                            let cols = MAT_COLS[md];
                            let (ml, mr) = matmul_operands(md, sa as usize, sb as usize);
                            let ol = MAT_OFF[ml];
                            let orr = MAT_OFF[mr];
                            let mut out = vec![0.0f32; msz];
                            for r in 0..rows {
                                for c in 0..cols {
                                    let mut acc = 0.0f32;
                                    for k in 0..16 {
                                        acc = self.m[ol + r * 16 + k].mul_add(self.m[orr + k * cols + c], acc);
                                    }
                                    out[r * cols + c] = acc;
                                    if !acc.is_finite() { bad = true; }
                                }
                            }
                            self.m[od..od + msz].copy_from_slice(&out);
                        }
                        6 => {
                            if md == 4 || md == 5 {
                                let mut out = vec![0.0f32; 256];
                                for r in 0..16 {
                                    for c in 0..16 {
                                        let nv = self.m[oa + c * 16 + r];
                                        out[r * 16 + c] = nv;
                                        if !nv.is_finite() { bad = true; }
                                    }
                                }
                                self.m[od..od + 256].copy_from_slice(&out);
                            }
                        }
                        _ => {
                            let rows = MAT_ROWS[md];
                            let cols = MAT_COLS[md];
                            let dn = rows.min(cols);
                            for i in 0..dn {
                                let nv = self.m[od + i * cols + i] + imm;
                                self.m[od + i * cols + i] = nv;
                                if !nv.is_finite() { bad = true; }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        !bad
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlgAblation {
    Normal = 0,
    ResetEachEpisode = 1,
    ZeroReward = 2,
    NegatedReward = 3,
    ZeroObs = 4,
}

thread_local! {
    static TLS_ALG_ENV: RefCell<Option<HcEnv>> = const { RefCell::new(None) };
}

fn with_alg_env<T>(model: &Arc<HcModel>, f: impl FnOnce(&mut HcEnv) -> T) -> T {
    TLS_ALG_ENV.with(|cell| {
        let mut slot = cell.borrow_mut();
        let env = slot.get_or_insert_with(|| HcEnv::new(Arc::clone(model)));
        f(env)
    })
}

/// Evaluate one `AlgGenome` on 100.000% REAL `libmujoco.so.2.3.3` `HalfCheetah-v4` with deterministic `life_seed`!
pub fn eval_alg_real_mujoco_seeded(
    model: &Arc<HcModel>,
    genome: &AlgGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    ep_len: usize,
    ablation: AlgAblation,
) -> Vec<f64> {
    with_alg_env(model, |env| {
        let mut st = AlgCpuState::new(life_seed);
        let mut prev_rew = 0.0f64;
        let mut prev_act = [0.0f64; HC_ACT_DIM];
        let mut ep_returns = Vec::with_capacity(resets.len());
        let mut diverged = false;

        for (ep, rn) in resets.iter().enumerate() {
            if ep > 0 && ablation == AlgAblation::ResetEachEpisode {
                st.reset(life_seed);
                prev_rew = 0.0;
                prev_act = [0.0; HC_ACT_DIM];
                diverged = false;
            }
            if diverged {
                ep_returns.push(-1.0e9);
                continue;
            }
            let mut obs = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;

            for _ in 0..ep_len {
                let eff_rew = match ablation {
                    AlgAblation::ZeroReward => 0.0f32,
                    AlgAblation::NegatedReward => -(prev_rew as f32),
                    _ => prev_rew as f32,
                };
                if ablation != AlgAblation::ZeroObs {
                    for i in 0..HC_OBS_DIM { st.o[0][i] = obs[i] as f32; }
                    st.o[0][17] = 1.0;
                    for k in 0..HC_ACT_DIM { st.a[1][k] = prev_act[k] as f32; }
                    st.s[0] = eff_rew;
                    st.s[1] = done_pulse;
                } else {
                    st.o[0] = [0.0; ALG_DO];
                    st.o[0][17] = 1.0;
                    st.a[1] = [0.0; ALG_DA];
                    st.s[0] = 0.0;
                    st.s[1] = 0.0;
                }
                done_pulse = 0.0;

                if !st.exec_program(genome) {
                    diverged = true;
                    ep_ret = -1.0e9;
                    break;
                }
                let mut act = [0.0f64; HC_ACT_DIM];
                for k in 0..HC_ACT_DIM {
                    act[k] = (st.a[0][k] as f64).tanh();
                }
                let (next_obs, rew) = env.step(&act);
                if !rew.is_finite() {
                    diverged = true;
                    ep_ret = -1.0e9;
                    break;
                }
                obs = next_obs;
                prev_act = act;
                prev_rew = rew;
                ep_ret += rew;
            }
            ep_returns.push(ep_ret);
        }
        ep_returns
    })
}

pub fn eval_alg_real_mujoco(
    model: &Arc<HcModel>,
    genome: &AlgGenome,
    resets: &[ResetNoise],
    ep_len: usize,
    ablation: AlgAblation,
) -> Vec<f64> {
    eval_alg_real_mujoco_seeded(model, genome, resets, 0xA160_5EED_0000_0001, ep_len, ablation)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeTrace {
    pub ep: usize,
    pub ret: f64,
    pub diverged: bool,
    pub mat_fro_norms: [f64; ALG_N_MATS],
    pub s_regs: [f32; ALG_N_SREGS],
}

pub fn eval_alg_real_mujoco_with_trace(
    model: &Arc<HcModel>,
    genome: &AlgGenome,
    resets: &[ResetNoise],
    ep_len: usize,
    ablation: AlgAblation,
) -> Vec<EpisodeTrace> {
    let life_seed = 0xA160_5EED_0000_0001u64;
    with_alg_env(model, |env| {
        let mut st = AlgCpuState::new(life_seed);
        let mut prev_rew = 0.0f64;
        let mut prev_act = [0.0f64; HC_ACT_DIM];
        let mut diverged = false;
        let mut traces = Vec::with_capacity(resets.len());

        for (ep, rn) in resets.iter().enumerate() {
            if ep > 0 && ablation == AlgAblation::ResetEachEpisode {
                st.reset(life_seed);
                prev_rew = 0.0;
                prev_act = [0.0; HC_ACT_DIM];
                diverged = false;
            }
            let mut ep_ret = if diverged { -1.0e9 } else { 0.0 };
            if !diverged {
                let mut obs = env.reset_with_noise(&rn.qpos, &rn.qvel);
                let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
                for _ in 0..ep_len {
                    let eff_rew = match ablation {
                        AlgAblation::ZeroReward => 0.0f32,
                        AlgAblation::NegatedReward => -(prev_rew as f32),
                        _ => prev_rew as f32,
                    };
                    if ablation != AlgAblation::ZeroObs {
                        for i in 0..HC_OBS_DIM { st.o[0][i] = obs[i] as f32; }
                        st.o[0][17] = 1.0;
                        for k in 0..HC_ACT_DIM { st.a[1][k] = prev_act[k] as f32; }
                        st.s[0] = eff_rew;
                        st.s[1] = done_pulse;
                    } else {
                        st.o[0] = [0.0; ALG_DO];
                        st.o[0][17] = 1.0;
                        st.a[1] = [0.0; ALG_DA];
                        st.s[0] = 0.0;
                        st.s[1] = 0.0;
                    }
                    done_pulse = 0.0;

                    if !st.exec_program(genome) {
                        diverged = true;
                        ep_ret = -1.0e9;
                        break;
                    }
                    let mut act = [0.0f64; HC_ACT_DIM];
                    for k in 0..HC_ACT_DIM { act[k] = (st.a[0][k] as f64).tanh(); }
                    let (next_obs, rew) = env.step(&act);
                    if !rew.is_finite() {
                        diverged = true;
                        ep_ret = -1.0e9;
                        break;
                    }
                    obs = next_obs;
                    prev_act = act;
                    prev_rew = rew;
                    ep_ret += rew;
                }
            }
            let mut mat_fro_norms = [0.0f64; ALG_N_MATS];
            for m in 0..ALG_N_MATS {
                let s2: f64 = st.m[MAT_OFF[m]..MAT_OFF[m] + MAT_SIZE[m]]
                    .iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum();
                mat_fro_norms[m] = s2.sqrt();
            }
            traces.push(EpisodeTrace {
                ep,
                ret: ep_ret,
                diverged,
                mat_fro_norms,
                s_regs: st.s,
            });
        }
        traces
    })
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AlgAuditReport {
    pub mean_return: f64,
    pub ep1_return: f64,
    pub ep5_return: f64,
    pub ep_last_return: f64,
    pub within_life_gain: f64,
    pub rew_ablation_gain: f64,
    pub opp_rew_gap: f64,
    pub memory_ablation_gain: f64,
    pub closed_loop_gain: f64,
}

/// Full held-out real `libmujoco.so` audit across `eval_lives` (each life gets its own fresh random W_0!).
pub fn audit_on_real_mujoco(
    model: &Arc<HcModel>,
    genome: &AlgGenome,
    eval_lives: &[Vec<ResetNoise>],
    run_ablations: bool,
) -> AlgAuditReport {
    let n_lives = eval_lives.len().max(1);
    let n_eps = eval_lives[0].len().max(1);

    let run_mode = |abl: AlgAblation| -> Vec<Vec<f64>> {
        eval_lives
            .par_iter()
            .enumerate()
            .map(|(li, resets)| {
                let lseed = 0xA160_5EED_0000_0001u64.wrapping_add((li as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                eval_alg_real_mujoco_seeded(model, genome, resets, lseed, HC_EPISODE_LEN, abl)
            })
            .collect()
    };

    let normal = run_mode(AlgAblation::Normal);
    let mean_ep = |runs: &[Vec<f64>], ep: usize| -> f64 {
        runs.iter().map(|r| r[ep]).sum::<f64>() / (n_lives as f64)
    };
    let mean_all = |runs: &[Vec<f64>]| -> f64 {
        runs.iter().flat_map(|r| r.iter()).sum::<f64>() / ((n_lives * n_eps) as f64)
    };

    let mean_return = mean_all(&normal);
    let ep1 = mean_ep(&normal, 0);
    let ep5 = mean_ep(&normal, (4).min(n_eps - 1));
    let ep_last = mean_ep(&normal, n_eps - 1);

    let (rew_ablation_gain, opp_rew_gap, memory_ablation_gain, closed_loop_gain) = if run_ablations {
        let zero_r = run_mode(AlgAblation::ZeroReward);
        let neg_r = run_mode(AlgAblation::NegatedReward);
        let rst = run_mode(AlgAblation::ResetEachEpisode);
        let zobs = run_mode(AlgAblation::ZeroObs);
        (
            ep_last - mean_ep(&zero_r, n_eps - 1),
            ep_last - mean_ep(&neg_r, n_eps - 1),
            ep_last - mean_ep(&rst, n_eps - 1),
            ep1 - mean_ep(&zobs, 0),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    AlgAuditReport {
        mean_return,
        ep1_return: ep1,
        ep5_return: ep5,
        ep_last_return: ep_last,
        within_life_gain: ep_last - ep1,
        rew_ablation_gain,
        opp_rew_gap,
        memory_ablation_gain,
        closed_loop_gain,
    }
}

// ============================================================================
// Bare-Metal RDNA 4 (gfx1201) Persistent Multi-Episode HIP Evaluator
// ============================================================================

const HC_ALG_HIP_SRC: &str = include_str!("../kernels/hc_alg_fast.hip");

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipKernelArgs {
    progs_aosoa: *mut c_void,
    wave_max_plen: *mut c_void,
    prog_lens: *mut c_void,
    persist_masks: *mut c_void,
    wave_mat_off: *mut c_void,
    life_seeds: *mut c_void,
    reset_qpos: *mut c_void,
    reset_qvel: *mut c_void,
    life_reset_stride: *mut c_void,
    m_aosoa: *mut c_void,
    m_scratch_aosoa: *mut c_void,
    v_ext_aosoa: *mut c_void,
    v_pers_aosoa: *mut c_void,
    out_ep_returns: *mut c_void,
    b_lives: i32,
    max_plen_stride: i32,
    episodes: i32,
    ep_len: i32,
    pgs_iters: i32,
    rew_dir: f32,
    ablation_mode: i32,
    _pad: i32,
}

pub struct HipAlgEvaluator {
    _module: HipModule,
    stream: HipStream,
    k_init: HipFunction,
    k_persistent: HipFunction,
    max_lives: usize,
    max_eps: usize,
    d_args: HipBuffer<HipKernelArgs>,
    d_progs: HipBuffer<PackedInst>,
    d_wave_max_plen: HipBuffer<i32>,
    d_prog_lens: HipBuffer<i32>,
    d_persist_masks: HipBuffer<u32>,
    d_wave_mat_off: HipBuffer<u32>,
    d_life_seeds: HipBuffer<u64>,
    d_reset_qpos: HipBuffer<f32>,
    d_reset_qvel: HipBuffer<f32>,
    d_reset_stride: HipBuffer<i32>,
    d_m_aosoa: HipBuffer<f32>,
    d_m_scratch: HipBuffer<f32>,
    d_v_ext: HipBuffer<f32>,
    d_v_pers: HipBuffer<f32>,
    d_out: HipBuffer<f32>,
    pub last_unique_orgs: usize,
    pub last_total_orgs: usize,
}

impl HipAlgEvaluator {
    pub fn new(max_lives: usize, max_eps: usize, arch: &str) -> Result<Self, String> {
        hip_init_device(0)?;
        let module = HipModule::compile_and_load(HC_ALG_HIP_SRC, "hc_alg_fast.hip", arch)?;
        let k_init = module.get_function("hc_init_lives_kernel")?;
        let k_persistent = module.get_function("hc_typed_persistent_kernel")?;
        let stream = HipStream::new()?;

        let max_waves = (max_lives + 31) / 32;
        let padded_lives = max_waves * 32;

        Ok(Self {
            _module: module,
            stream,
            k_init,
            k_persistent,
            max_lives,
            max_eps,
            d_args: HipBuffer::alloc(1)?,
            d_progs: HipBuffer::alloc(max_waves * ALG_MAX_PROG_LEN * 32)?,
            d_wave_max_plen: HipBuffer::alloc(max_waves)?,
            d_prog_lens: HipBuffer::alloc(padded_lives)?,
            d_persist_masks: HipBuffer::alloc(padded_lives)?,
            d_wave_mat_off: HipBuffer::alloc(max_waves)?,
            d_life_seeds: HipBuffer::alloc(padded_lives)?,
            d_reset_qpos: HipBuffer::alloc(max_eps.max(1) * 64 * 9)?,
            d_reset_qvel: HipBuffer::alloc(max_eps.max(1) * 64 * 9)?,
            d_reset_stride: HipBuffer::alloc(padded_lives)?,
            d_m_aosoa: HipBuffer::alloc(max_waves * MAT_TOTAL_GPU_FULL * 32)?,
            d_m_scratch: HipBuffer::alloc(max_waves * 288 * 32)?,
            d_v_ext: HipBuffer::alloc(max_waves * 82 * 32)?,
            d_v_pers: HipBuffer::alloc(max_waves * 112 * 32)?,
            d_out: HipBuffer::alloc(padded_lives * max_eps.max(1))?,
            last_unique_orgs: 0,
            last_total_orgs: 0,
        })
    }

    /// Evaluate `genomes.len()` organisms across `k_lives` independent random `W_0` lives each
    /// with **exact zero-loss compiled-program deduplication**: functionally identical compiled
    /// programs (`(persist_pack, Vec<PackedInst>)`) are evaluated ONCE on the GPU and their
    /// bit-for-bit identical episode returns are scattered to all matching organisms (4x-8x free
    /// exact speedup in biological populations with silent/clone births!).
    pub fn eval_population_multi_life(
        &mut self,
        genomes: &[AlgGenome],
        resets_per_life: &[Vec<ResetNoise>],
        life_seeds: &[u64],
        ep_len: usize,
        pgs_iters: usize,
        rew_dir: f32,
        ablation: AlgAblation,
    ) -> Result<Vec<Vec<Vec<f32>>>, String> {
        use std::collections::HashMap;
        let n_org = genomes.len();
        let sigs: Vec<(u32, Vec<PackedInst>)> = genomes
            .par_iter()
            .map(|g| {
                let pm = g.gpu_persist_pack();
                let pk: Vec<PackedInst> = g.prog.iter().take(ALG_MAX_PROG_LEN).map(|i| i.pack_gpu()).collect();
                (pm, pk)
            })
            .collect();
        let mut uniq_map: HashMap<&(u32, Vec<PackedInst>), usize> = HashMap::with_capacity(n_org / 2 + 16);
        let mut uniq_genomes: Vec<AlgGenome> = Vec::with_capacity(n_org / 2 + 16);
        let mut org_to_uniq: Vec<usize> = Vec::with_capacity(n_org);
        for (oi, sig) in sigs.iter().enumerate() {
            if let Some(&ui) = uniq_map.get(sig) {
                org_to_uniq.push(ui);
            } else {
                let ui = uniq_genomes.len();
                uniq_map.insert(sig, ui);
                uniq_genomes.push(genomes[oi].clone());
                org_to_uniq.push(ui);
            }
        }
        self.last_unique_orgs = uniq_genomes.len();
        self.last_total_orgs = n_org;
        let uniq_rets = self.eval_population_multi_life_raw(
            &uniq_genomes,
            resets_per_life,
            life_seeds,
            ep_len,
            pgs_iters,
            rew_dir,
            ablation,
        )?;
        Ok(org_to_uniq.into_iter().map(|ui| uniq_rets[ui].clone()).collect())
    }

    /// Raw (non-deduplicated) GPU evaluation of every `(org, life)` pair in ONE persistent launch.
    pub fn eval_population_multi_life_raw(
        &mut self,
        genomes: &[AlgGenome],
        resets_per_life: &[Vec<ResetNoise>],
        life_seeds: &[u64],
        ep_len: usize,
        pgs_iters: usize,
        rew_dir: f32,
        ablation: AlgAblation,
    ) -> Result<Vec<Vec<Vec<f32>>>, String> {
        let n_org = genomes.len();
        let k_lives = resets_per_life.len().max(1);
        assert_eq!(life_seeds.len(), k_lives);
        let b_lives = n_org * k_lives;
        let eps = resets_per_life[0].len();
        assert!(b_lives <= self.max_lives, "b_lives {b_lives} > max_lives {}", self.max_lives);
        assert!(eps <= self.max_eps, "eps {eps} > max_eps {}", self.max_eps);

        // Precompute per-org structural lexicographic wave sort key, persist mask, and packed instructions.
        let org_meta: Vec<((u8, u8, u8, Vec<u8>), u32, Vec<PackedInst>)> = genomes
            .par_iter()
            .map(|g| {
                let key = g.opcode_wave_key();
                let pm = g.gpu_persist_pack();
                let pk: Vec<PackedInst> = g.prog.iter().take(ALG_MAX_PROG_LEN).map(|i| i.pack_gpu()).collect();
                (key, pm, pk)
            })
            .collect();

        // Build and sort `(org_idx, life_idx)` by structural control-flow skeleton!
        let mut order: Vec<(usize, usize)> = Vec::with_capacity(b_lives);
        for oi in 0..n_org {
            for li in 0..k_lives {
                order.push((oi, li));
            }
        }
        order.sort_unstable_by(|&(oa, la), &(ob, lb)| {
            org_meta[oa].0.cmp(&org_meta[ob].0).then_with(|| oa.cmp(&ob)).then_with(|| la.cmp(&lb))
        });

        // Adaptive exact-length LPT wave packing:
        //   - When unique programs <= 1024 (steady-state evolution), require exact `cf_seq` match
        //     (`ka.3 == kb.3`) for 0.000% SIMT opcode divergence!
        //   - When unique programs > 1024 (e.g. Gen 0 random founders), pack full 32-lane waves
        //     per `(matmul_cnt, uses_full, prog_len)` in lexicographic `cf_seq` order to avoid
        //     4-lane wave explosion!
        let exact_cf = n_org <= 1024;
        let mut waves: Vec<Vec<(usize, usize)>> = Vec::with_capacity((b_lives + 31) / 32 + 32);
        let mut cur_wave: Vec<(usize, usize)> = Vec::with_capacity(32);
        let mut cur_anchor_oi: usize = 0;
        for &(oi, li) in &order {
            let compatible = if cur_wave.is_empty() {
                true
            } else if cur_wave.len() >= 32 {
                false
            } else {
                let ka = &org_meta[cur_anchor_oi].0;
                let kb = &org_meta[oi].0;
                ka.0 == kb.0 && ka.1 == kb.1 && ka.2 == kb.2 && (!exact_cf || ka.3 == kb.3)
            };
            if !compatible {
                waves.push(cur_wave);
                cur_wave = Vec::with_capacity(32);
            }
            if cur_wave.is_empty() {
                cur_anchor_oi = oi;
            }
            cur_wave.push((oi, li));
        }
        if !cur_wave.is_empty() {
            waves.push(cur_wave);
        }

        // Longest-Processing-Time-First (LPT) wave scheduling: launch heaviest (MatMul / longest)
        // waves FIRST at t=0 so they finish completely hidden behind normal waves (zero tail straggler!).
        waves.sort_unstable_by(|wa, wb| {
            let ka = &org_meta[wa[0].0].0;
            let kb = &org_meta[wb[0].0].0;
            kb.0.cmp(&ka.0).then_with(|| kb.2.cmp(&ka.2)).then_with(|| kb.1.cmp(&ka.1))
        });

        let n_waves = waves.len();
        let padded = n_waves * 32;
        let max_plen_stride = genomes
            .iter()
            .map(|g| g.len().min(ALG_MAX_PROG_LEN))
            .max()
            .unwrap_or(1)
            .max(1);

        let mut h_progs = vec![PackedInst::default(); n_waves * max_plen_stride * 32];
        let mut h_wave_max_plen = vec![0i32; n_waves];
        let mut h_prog_lens = vec![-1i32; padded];
        let mut h_persist = vec![0u32; padded];
        let mut h_wave_mat_off = vec![0u32; n_waves];
        let mut h_lseeds = vec![0u64; padded];
        let mut h_rstride = vec![0i32; padded];

        let mut cur_mat_off: u32 = 0;
        for (wg, wave) in waves.iter().enumerate() {
            let mut w_plen = 0usize;
            let mut w_mat_union = 0u32;
            for (lane, &(oi, li)) in wave.iter().enumerate() {
                let lid = wg * 32 + lane;
                let (_, pm, ref pk) = org_meta[oi];
                let pl = pk.len();
                if pl > w_plen { w_plen = pl; }
                w_mat_union |= (pm >> 16) & 0xFF;
                h_prog_lens[lid] = pl as i32;
                h_persist[lid] = pm;
                h_lseeds[lid] = life_seeds[li];
                h_rstride[lid] = (li * eps) as i32;
                for (pc, &ins) in pk.iter().enumerate() {
                    h_progs[(wg * max_plen_stride + pc) * 32 + lane] = ins;
                }
            }
            h_wave_max_plen[wg] = w_plen as i32;
            h_wave_mat_off[wg] = cur_mat_off;
            let wave_floats = if (w_mat_union & 0xF0) != 0 {
                MAT_TOTAL_GPU_FULL as u32
            } else {
                MAT_TOTAL_GPU_COMPACT as u32
            };
            cur_mat_off += wave_floats * 32;
        }

        // Auto-grow device buffers if dynamic zero-divergence waves exceed initial capacity.
        if h_progs.len() > self.d_progs.len() { self.d_progs = HipBuffer::alloc(h_progs.len())?; }
        if n_waves > self.d_wave_max_plen.len() {
            self.d_wave_max_plen = HipBuffer::alloc(n_waves)?;
            self.d_wave_mat_off = HipBuffer::alloc(n_waves)?;
            self.d_m_scratch = HipBuffer::alloc(n_waves * 288 * 32)?;
            self.d_v_ext = HipBuffer::alloc(n_waves * 82 * 32)?;
            self.d_v_pers = HipBuffer::alloc(n_waves * 112 * 32)?;
        }
        if padded > self.d_prog_lens.len() {
            self.d_prog_lens = HipBuffer::alloc(padded)?;
            self.d_persist_masks = HipBuffer::alloc(padded)?;
            self.d_life_seeds = HipBuffer::alloc(padded)?;
            self.d_reset_stride = HipBuffer::alloc(padded)?;
        }
        if (cur_mat_off as usize) > self.d_m_aosoa.len() {
            self.d_m_aosoa = HipBuffer::alloc(cur_mat_off as usize)?;
        }
        if padded * eps > self.d_out.len() {
            self.d_out = HipBuffer::alloc(padded * eps)?;
        }

        // Upload reset tables `[k_lives * eps * 9]`.
        let mut h_rqp = Vec::with_capacity(k_lives * eps * 9);
        let mut h_rqv = Vec::with_capacity(k_lives * eps * 9);
        for life_resets in resets_per_life {
            for rn in life_resets {
                for &x in &rn.qpos { h_rqp.push(x as f32); }
                for &x in &rn.qvel { h_rqv.push(x as f32); }
            }
        }
        if h_rqp.len() > self.d_reset_qpos.len() {
            self.d_reset_qpos = HipBuffer::alloc(h_rqp.len())?;
            self.d_reset_qvel = HipBuffer::alloc(h_rqv.len())?;
        }

        self.d_progs.copy_prefix_from_slice(&h_progs)?;
        self.d_wave_max_plen.copy_prefix_from_slice(&h_wave_max_plen)?;
        self.d_prog_lens.copy_prefix_from_slice(&h_prog_lens)?;
        self.d_persist_masks.copy_prefix_from_slice(&h_persist)?;
        self.d_wave_mat_off.copy_prefix_from_slice(&h_wave_mat_off)?;
        self.d_life_seeds.copy_prefix_from_slice(&h_lseeds)?;
        self.d_reset_qpos.copy_prefix_from_slice(&h_rqp)?;
        self.d_reset_qvel.copy_prefix_from_slice(&h_rqv)?;
        self.d_reset_stride.copy_prefix_from_slice(&h_rstride)?;

        let kargs = HipKernelArgs {
            progs_aosoa: self.d_progs.as_raw(),
            wave_max_plen: self.d_wave_max_plen.as_raw(),
            prog_lens: self.d_prog_lens.as_raw(),
            persist_masks: self.d_persist_masks.as_raw(),
            wave_mat_off: self.d_wave_mat_off.as_raw(),
            life_seeds: self.d_life_seeds.as_raw(),
            reset_qpos: self.d_reset_qpos.as_raw(),
            reset_qvel: self.d_reset_qvel.as_raw(),
            life_reset_stride: self.d_reset_stride.as_raw(),
            m_aosoa: self.d_m_aosoa.as_raw(),
            m_scratch_aosoa: self.d_m_scratch.as_raw(),
            v_ext_aosoa: self.d_v_ext.as_raw(),
            v_pers_aosoa: self.d_v_pers.as_raw(),
            out_ep_returns: self.d_out.as_raw(),
            b_lives: padded as i32,
            max_plen_stride: max_plen_stride as i32,
            episodes: eps as i32,
            ep_len: ep_len as i32,
            pgs_iters: pgs_iters as i32,
            rew_dir,
            ablation_mode: ablation as i32,
            _pad: 0,
        };
        self.d_args.copy_from_slice(&[kargs])?;
        let mut p_args = self.d_args.as_raw();
        let mut p_progs = self.d_progs.as_raw();
        let mut p_m = self.d_m_aosoa.as_raw();
        let mut p_mscr = self.d_m_scratch.as_raw();
        let mut p_vext = self.d_v_ext.as_raw();
        let mut p_vpers = self.d_v_pers.as_raw();
        let mut init_params: [*mut c_void; 1] = [&mut p_args as *mut _ as *mut c_void];
        let mut run_params: [*mut c_void; 6] = [
            &mut p_args as *mut _ as *mut c_void,
            &mut p_progs as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_mscr as *mut _ as *mut c_void,
            &mut p_vext as *mut _ as *mut c_void,
            &mut p_vpers as *mut _ as *mut c_void,
        ];

        unsafe {
            self.k_init.launch_on_stream(
                (n_waves as u32, 1, 1),
                (32, 1, 1),
                0,
                self.stream.raw(),
                &mut init_params,
            )?;
            self.k_persistent.launch_on_stream(
                (n_waves as u32, 1, 1),
                (32, 1, 1),
                0,
                self.stream.raw(),
                &mut run_params,
            )?;
        }
        self.stream.sync()?;

        let raw = self.d_out.copy_to_vec()?;
        let mut out = vec![vec![vec![0.0f32; eps]; k_lives]; n_org];
        for (wg, wave) in waves.iter().enumerate() {
            for (lane, &(oi, li)) in wave.iter().enumerate() {
                let lid = wg * 32 + lane;
                out[oi][li].copy_from_slice(&raw[lid * eps..(lid + 1) * eps]);
            }
        }
        Ok(out)
    }

    pub fn eval_population(
        &mut self,
        genomes: &[AlgGenome],
        resets: &[ResetNoise],
        ep_len: usize,
        pgs_iters: usize,
        ablation: AlgAblation,
    ) -> Result<Vec<Vec<f32>>, String> {
        let multi = self.eval_population_multi_life(
            genomes,
            &[resets.to_vec()],
            &[0xA160_5EED_0000_0001u64],
            ep_len,
            pgs_iters,
            1.0,
            ablation,
        )?;
        Ok(multi.into_iter().map(|mut v| v.remove(0)).collect())
    }
}

// ============================================================================
// Pure Biological 2D Spatial Torus Evolution (Imperfact-Copy Polymerase + Pure sum_reward)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BioAlgConfig {
    pub pop_size: usize,
    pub islands: usize,
    /// Last `denovo_islands` islands start from pure `random_founder` and stay isolated from seeded migrants!
    pub denovo_islands: usize,
    pub generations: usize,
    pub episodes_per_life: usize,
    pub episode_len: usize,
    pub pgs_iters: usize,
    pub select_frac: f64,
    pub select_rank_temp: f64,
    pub explore_frac: f64,
    pub crossover_p: f64,
    pub migrate_every: usize,
    pub bit_flip_eps: f64,
    pub slip_rho: f64,
    pub tag_bound: bool,
    /// Number of independent random W_0 lives evaluated in parallel per organism per generation!
    pub eval_lives_per_gen: usize,
    pub bidirectional_reward: bool,
    pub lambda_genome_bits: f64,
    pub lambda_flops: f64,
    pub seed: u64,
}

impl Default for BioAlgConfig {
    fn default() -> Self {
        Self {
            pop_size: 8192,
            islands: 8,
            denovo_islands: 2,
            generations: 5000,
            episodes_per_life: 10,
            episode_len: HC_EPISODE_LEN,
            pgs_iters: 12,
            select_frac: 0.25,
            select_rank_temp: 0.50,
            explore_frac: 0.05,
            crossover_p: 0.10,
            migrate_every: 20,
            bit_flip_eps: 1.8e-4,
            slip_rho: 1.5e-3,
            tag_bound: true,
            eval_lives_per_gen: 4,
            bidirectional_reward: false,
            lambda_genome_bits: 1.5e-4,
            lambda_flops: 0.03,
            seed: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BioGenStats {
    pub generation: usize,
    pub total_env_steps: u64,
    pub unique_orgs: usize,
    pub best_mean_ret: f64,
    pub best_fwd_ret: f64,
    pub best_bwd_ret: f64,
    pub best_late_ret: f64,
    pub best_ep1_ret: f64,
    pub best_ep_last_ret: f64,
    pub best_within_life_gain: f64,
    pub pop_top10_ret: f64,
    pub pop_median_ret: f64,
    pub diverged_frac: f64,
    pub birth_expressed_frac: f64,
    pub birth_slip_frac: f64,
    pub mean_len: f64,
    pub best_len: usize,
    pub mean_mdl_bits: f64,
    pub best_mdl_bits: f64,
    pub mean_flops: f64,
    pub best_flops: u64,
    pub best_genome: AlgGenome,
    pub best_late_genome: AlgGenome,
    /// Per-island champions: `(island_idx, is_denovo, raw_mean_ret, best_genome)`.
    pub island_bests: Vec<(usize, bool, f64, AlgGenome)>,
}

/// Scale-invariant, sign-consistent multiplicative efficiency fitness (LINEAR in active FLOPs!):
///   `k = exp(lambda_bits * mdl_bits + lambda_flops * (flops / 1000.0)) >= 1.0`
///   `F(R, k) = R / k` if `R > 0`, `R * k` if `R < 0`, `-1e-6 * (k - 1.0)` at exact `R == 0`.
/// Guarantees:
///   1. Exact positive homogeneity `F(a*R, k) = a*F(R, k)` for all `a > 0` (same % parsimony bar at R=60 and R=6000!).
///   2. Linear FLOPs in exponent prevents copy-paste matrix bloat (`+1k FLOPs` always requires `+3%` raw return at `λ_flops=0.03`).
///   3. Strictly decreasing in `k` for all `R != 0` (bloat is NEVER rewarded when `R < 0`).
///   4. A `0-op` corpse (`R == 0`) can NEVER outscore any `R > 0` learner regardless of `lambda`.
#[inline]
pub fn multiplicative_fitness(
    raw_return: f64,
    mdl_bits: f64,
    flops: u64,
    lambda_bits: f64,
    lambda_flops: f64,
) -> f64 {
    if !raw_return.is_finite() || raw_return <= -1.0e8 {
        return -1.0e9;
    }
    let flops_k = (flops as f64) / 1000.0;
    let exp_arg = (lambda_bits * mdl_bits + lambda_flops * flops_k).clamp(0.0, 20.0);
    let k = exp_arg.exp();
    if raw_return > 0.0 {
        raw_return / k
    } else if raw_return < 0.0 {
        raw_return * k
    } else {
        -1.0e-6 * (k - 1.0)
    }
}

pub fn evolve_alg_bio(
    gpu: &mut HipAlgEvaluator,
    cfg: &BioAlgConfig,
    init_seed: Option<&AlgGenome>,
    observer: &mut dyn FnMut(&BioGenStats),
) -> Result<AlgGenome, String> {
    let n_islands = cfg.islands.max(1);
    let island_n = (cfg.pop_size / n_islands).max(16);
    let pop_n = island_n * n_islands;
    let n_eps = cfg.episodes_per_life.max(1);
    let n_lives = cfg.eval_lives_per_gen.max(1);

    let n_denovo = if init_seed.is_some() {
        cfg.denovo_islands.min(n_islands.saturating_sub(1))
    } else {
        n_islands
    };
    let n_seeded = n_islands - n_denovo;

    // Each island is its own 2D spatial torus (`grid_h x grid_w = island_n`).
    let mut grid_h = (island_n as f64).sqrt().floor() as usize;
    while grid_h > 1 && island_n % grid_h != 0 {
        grid_h -= 1;
    }
    let grid_w = island_n / grid_h.max(1);

    // Tiered metabolic tax & exploration diversity across islands:
    //   - Seeded islands span low-tax inventors (0.4x) to strict-tax compressors (2.0x),
    //     plus high-mutation valley-jumpers on the last 2 seeded islands when n_seeded >= 4.
    //   - De novo islands start from pure random_founder, run higher slippage/mutation, and
    //     NEVER receive seeded migrants (100% uncontaminated de novo discovery!).
    const TAX_TIERS: [f64; 6] = [0.4, 0.8, 1.2, 2.0, 0.6, 1.5];
    let island_tax_mult: Vec<f64> = (0..n_islands)
        .map(|isl| {
            if isl < n_seeded {
                TAX_TIERS[isl % TAX_TIERS.len()]
            } else {
                1.0
            }
        })
        .collect();
    let island_eps_mult: Vec<f64> = (0..n_islands)
        .map(|isl| {
            if isl >= n_seeded {
                2.0
            } else if n_seeded >= 4 && isl >= n_seeded - 2 {
                2.5
            } else {
                1.0
            }
        })
        .collect();
    let island_rho_mult: Vec<f64> = (0..n_islands)
        .map(|isl| {
            if isl >= n_seeded {
                2.5
            } else if n_seeded >= 4 && isl >= n_seeded - 2 {
                2.0
            } else {
                1.0
            }
        })
        .collect();

    let cell_lbits: Vec<f64> = (0..pop_n)
        .map(|idx| {
            let local = idx % island_n;
            let x = local % grid_w;
            let phase = 0.5 * (1.0 - (std::f64::consts::TAU * (x as f64) / (grid_w as f64)).cos());
            cfg.lambda_genome_bits * (0.7 + 0.7 * phase)
        })
        .collect();
    let cell_lflops: Vec<f64> = (0..pop_n)
        .map(|idx| {
            let isl = idx / island_n;
            let local = idx % island_n;
            let y = local / grid_w;
            let phase = 0.5 * (1.0 - (std::f64::consts::TAU * (y as f64) / (grid_h as f64)).cos());
            cfg.lambda_flops * island_tax_mult[isl] * (0.7 + 0.7 * phase)
        })
        .collect();

    let mut pop: Vec<AlgGenome> = (0..pop_n)
        .map(|i| {
            let isl = i / island_n;
            let mut rng = stream_rng(cfg.seed ^ 0xA160_B100_0000_0001, i as u64);
            if isl < n_seeded {
                if let Some(s) = init_seed {
                    if i % 4 == 0 {
                        s.clone()
                    } else {
                        s.replicate_polymerase(
                            None,
                            cfg.bit_flip_eps * island_eps_mult[isl],
                            cfg.slip_rho * island_rho_mult[isl],
                            &mut rng,
                        )
                        .0
                    }
                } else {
                    AlgGenome::random_founder(&mut rng, 4, 10)
                }
            } else {
                AlgGenome::random_founder(&mut rng, 4, 10)
            }
        })
        .collect();

    let mut total_env_steps: u64 = 0;
    let mut last_best = pop[0].clone();
    let mut prev_expressed_frac = 0.0f64;
    let mut prev_slip_frac = 0.0f64;

    let late_lo = if n_eps >= 4 { n_eps - 2 } else { n_eps / 2 };
    let late_hi = n_eps;

    let local_temp = cfg.select_rank_temp.max(0.15);
    let mut local_cdf = [0.0f64; 9];
    let mut acc = 0.0f64;
    for r in 0..9 {
        acc += (-(r as f64) / local_temp).exp();
        local_cdf[r] = acc;
    }
    for v in &mut local_cdf {
        *v /= acc;
    }

    for gen in 0..cfg.generations {
        let compiled_pop: Option<Vec<AlgGenome>> = if cfg.tag_bound {
            Some(pop.par_iter().map(|g| g.compile_tag_bound().exec_genome).collect())
        } else {
            None
        };
        let eval_pop: &[AlgGenome] = match &compiled_pop {
            Some(cp) => cp.as_slice(),
            None => pop.as_slice(),
        };

        // Generate `n_lives` independent reset trajectories + fresh per-life W_0 seeds (Common Random Numbers!).
        let mut resets_per_life: Vec<Vec<ResetNoise>> = Vec::with_capacity(n_lives);
        let mut life_seeds: Vec<u64> = Vec::with_capacity(n_lives);
        for life in 0..n_lives {
            let salt = (life as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut env_rng = stream_rng(cfg.seed ^ 0xE11F_A160_0000_0001 ^ salt, gen as u64);
            resets_per_life.push((0..n_eps).map(|_| ResetNoise::sample(&mut env_rng)).collect());
            life_seeds.push(splitmix64(cfg.seed ^ ((gen as u64) << 16) ^ salt ^ 0x5EED_CAFE_BABE_0001));
        }

        // ONE SINGLE persistent GPU launch with exact compiled-program deduplication!
        let all_rets = gpu.eval_population_multi_life(
            eval_pop,
            &resets_per_life,
            &life_seeds,
            cfg.episode_len,
            cfg.pgs_iters,
            1.0,
            AlgAblation::Normal,
        )?;
        let unique_orgs = gpu.last_unique_orgs;
        total_env_steps += (pop_n as u64) * (n_lives as u64) * (n_eps as u64) * (cfg.episode_len as u64);

        let mdl_bits: Vec<f64> = pop.iter().map(|g| g.mdl_bits()).collect();
        let flops: Vec<u64> = eval_pop.iter().map(|g| g.flops_per_step()).collect();

        let mut raw_mean_ret = vec![0.0f64; pop_n];
        let mut raw_late_ret = vec![0.0f64; pop_n];
        let mut base_score = vec![0.0f64; pop_n];

        let ep_scale = (HC_EPISODE_LEN as f64) / (cfg.episode_len.max(1) as f64);
        for i in 0..pop_n {
            let mut sum_full = 0.0f64;
            let mut sum_late = 0.0f64;
            let mut any_div = false;
            for life in 0..n_lives {
                let rs = &all_rets[i][life];
                let fm = rs.iter().map(|&v| v as f64).sum::<f64>() / (n_eps as f64);
                let lm = rs[late_lo..late_hi].iter().map(|&v| v as f64).sum::<f64>() / ((late_hi - late_lo).max(1) as f64);
                if fm <= -1.0e8 { any_div = true; }
                sum_full += fm;
                sum_late += lm;
            }
            let full_mean = if any_div { -1.0e9 } else { sum_full / (n_lives as f64) };
            let late_mean = if any_div { -1.0e9 } else { sum_late / (n_lives as f64) };
            raw_mean_ret[i] = full_mean;
            raw_late_ret[i] = late_mean;
            base_score[i] = multiplicative_fitness(
                full_mean * ep_scale,
                mdl_bits[i],
                flops[i],
                cfg.lambda_genome_bits,
                cfg.lambda_flops,
            );
        }

        let best_idx = (0..pop_n).max_by(|&a, &b| base_score[a].total_cmp(&base_score[b])).unwrap_or(0);
        let best_late_idx = (0..pop_n)
            .max_by(|&a, &b| {
                let sa = multiplicative_fitness(raw_late_ret[a] * ep_scale, mdl_bits[a], flops[a], cfg.lambda_genome_bits, cfg.lambda_flops);
                let sb = multiplicative_fitness(raw_late_ret[b] * ep_scale, mdl_bits[b], flops[b], cfg.lambda_genome_bits, cfg.lambda_flops);
                sa.total_cmp(&sb)
            })
            .unwrap_or(best_idx);

        // Per-island best champion (scored under each island's own metabolic pressure).
        let island_bests: Vec<(usize, bool, f64, AlgGenome)> = (0..n_islands)
            .map(|isl| {
                let lo = isl * island_n;
                let hi = lo + island_n;
                let tax_f = cfg.lambda_flops * island_tax_mult[isl];
                let ib = (lo..hi)
                    .max_by(|&a, &b| {
                        let sa = multiplicative_fitness(raw_mean_ret[a] * ep_scale, mdl_bits[a], flops[a], cfg.lambda_genome_bits, tax_f);
                        let sb = multiplicative_fitness(raw_mean_ret[b] * ep_scale, mdl_bits[b], flops[b], cfg.lambda_genome_bits, tax_f);
                        sa.total_cmp(&sb)
                    })
                    .unwrap_or(lo);
                (isl, isl >= n_seeded, raw_mean_ret[ib], pop[ib].clone())
            })
            .collect();

        let diverged_frac = (raw_mean_ret.iter().filter(|&&v| v <= -1.0e8).count() as f64) / (pop_n as f64);
        let mut finite_sorted: Vec<f64> = raw_mean_ret.iter().copied().filter(|&v| v > -1.0e8 && v.is_finite()).collect();
        if finite_sorted.is_empty() { finite_sorted = raw_mean_ret.clone(); }
        finite_sorted.sort_by(|a, b| b.total_cmp(a));
        let top10_n = (finite_sorted.len() / 10).max(1);
        let pop_top10_ret = finite_sorted[..top10_n].iter().sum::<f64>() / (top10_n as f64);
        let pop_median_ret = finite_sorted[finite_sorted.len() / 2];

        let mean_len = pop.iter().map(|g| g.len() as f64).sum::<f64>() / (pop_n as f64);
        let mean_mdl_bits = mdl_bits.iter().sum::<f64>() / (pop_n as f64);
        let mean_flops = flops.iter().map(|&f| f as f64).sum::<f64>() / (pop_n as f64);

        let best_ep1: f64 = (0..n_lives).map(|l| all_rets[best_idx][l][0] as f64).sum::<f64>() / (n_lives as f64);
        let best_ep_last: f64 = (0..n_lives).map(|l| all_rets[best_idx][l][n_eps - 1] as f64).sum::<f64>() / (n_lives as f64);
        last_best = pop[best_idx].clone();

        let stats = BioGenStats {
            generation: gen,
            total_env_steps,
            unique_orgs,
            best_mean_ret: raw_mean_ret[best_idx],
            best_fwd_ret: raw_mean_ret[best_idx],
            best_bwd_ret: 0.0,
            best_late_ret: raw_late_ret[best_late_idx],
            best_ep1_ret: best_ep1,
            best_ep_last_ret: best_ep_last,
            best_within_life_gain: best_ep_last - best_ep1,
            pop_top10_ret,
            pop_median_ret,
            diverged_frac,
            birth_expressed_frac: prev_expressed_frac,
            birth_slip_frac: prev_slip_frac,
            mean_len,
            best_len: pop[best_idx].len(),
            mean_mdl_bits,
            best_mdl_bits: mdl_bits[best_idx],
            mean_flops,
            best_flops: flops[best_idx],
            best_genome: pop[best_idx].clone(),
            best_late_genome: pop[best_late_idx].clone(),
            island_bests,
        };
        observer(&stats);

        let births: Vec<(AlgGenome, bool, bool)> = (0..pop_n)
            .into_par_iter()
            .map(|idx| {
                let isl = idx / island_n;
                let base = isl * island_n;
                let local = idx - base;
                let x = local % grid_w;
                let y = local / grid_w;
                let lb = cell_lbits[idx];
                let lf = cell_lflops[idx];

                let mut neigh = [(0usize, f64::NEG_INFINITY); 9];
                let mut k = 0usize;
                for dy in [grid_h - 1, 0, 1] {
                    let ny = (y + dy) % grid_h;
                    for dx in [grid_w - 1, 0, 1] {
                        let nx = (x + dx) % grid_w;
                        let ni = base + ny * grid_w + nx;
                        let r = raw_mean_ret[ni];
                        let sc = multiplicative_fitness(r * ep_scale, mdl_bits[ni], flops[ni], lb, lf);
                        neigh[k] = (ni, sc);
                        k += 1;
                    }
                }
                neigh.sort_by(|a, b| b.1.total_cmp(&a.1));

                let alive_n = neigh.iter().take_while(|x| x.1 > -1.0e8).count().max(1);
                let key = (1u64 << 63) | ((gen as u64) << 32) | (idx as u64);
                let mut rng = stream_rng(cfg.seed, key);

                let pick_local = |rng: &mut rand_chacha::ChaCha8Rng| -> usize {
                    if rng.gen::<f64>() < cfg.explore_frac {
                        neigh[rng.gen_range(0..alive_n)].0
                    } else {
                        let u: f64 = rng.gen();
                        let r = local_cdf.partition_point(|&c| c < u).min(alive_n - 1);
                        neigh[r].0
                    }
                };

                let pa = pick_local(&mut rng);
                let mate = if alive_n > 1 {
                    let mut pb = pick_local(&mut rng);
                    if pb == pa { pb = neigh[rng.gen_range(0..alive_n)].0; }
                    if pb != pa { Some(&pop[pb]) } else { None }
                } else {
                    None
                };

                let eps_i = cfg.bit_flip_eps * island_eps_mult[isl];
                let rho_i = cfg.slip_rho * island_rho_mult[isl];
                let (child, did_slip) = pop[pa].replicate_polymerase(mate, eps_i, rho_i, &mut rng);
                let expressed = if cfg.tag_bound {
                    child.functional_differs_tag(&pop[pa])
                } else {
                    child.functional_differs(&pop[pa])
                };
                (child, expressed, did_slip)
            })
            .collect();

        prev_expressed_frac = (births.iter().filter(|b| b.1).count() as f64) / (pop_n as f64);
        prev_slip_frac = (births.iter().filter(|b| b.2).count() as f64) / (pop_n as f64);
        pop = births.into_iter().map(|b| b.0).collect();

        // Sparse periodic ring migration (strictly WITHIN seeded islands and WITHIN de novo islands!).
        if cfg.migrate_every > 0 && (gen + 1) % cfg.migrate_every == 0 {
            let mut mig_rng = stream_rng(cfg.seed ^ 0x4160_151A_0000_0001, gen as u64);
            let n_mig = (island_n / 50).max(2); // ~2% sparse migrants per island
            let mut migrate_ring = |lo_isl: usize, hi_isl: usize| {
                let count = hi_isl.saturating_sub(lo_isl);
                if count < 2 { return; }
                let mut outgoing: Vec<Vec<AlgGenome>> = Vec::with_capacity(count);
                for isl in lo_isl..hi_isl {
                    let mut picks = Vec::with_capacity(n_mig);
                    // Send top island champion + random sparse individuals along the ring.
                    picks.push(stats.island_bests[isl].3.clone());
                    for _ in 1..n_mig {
                        let slot = isl * island_n + mig_rng.gen_range(0..island_n);
                        picks.push(pop[slot].clone());
                    }
                    outgoing.push(picks);
                }
                for k in 0..count {
                    let dst_isl = lo_isl + ((k + 1) % count);
                    for g in &outgoing[k] {
                        let dst_slot = dst_isl * island_n + mig_rng.gen_range(0..island_n);
                        pop[dst_slot] = g.clone();
                    }
                }
            };
            migrate_ring(0, n_seeded);
            migrate_ring(n_seeded, n_islands);
        }
    }

    Ok(last_best)
}

#[cfg(test)]
#[inline]
fn gauss_f32<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let u1: f32 = rng.gen::<f32>().max(1e-7);
    let u2: f32 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Witness #1: Exact deterministic online least-squares learner in 3 typed ops (O -> H)!
    #[test]
    fn universality_witness_deterministic_online_learner() {
        let g = AlgGenome {
            prog: vec![
                AlgInst::new(8, 0, 0, 0, 0, 0, 0, 0.0),    // H[0] = M[0] @ O[0]
                AlgInst::new(0, 1, 7, 0, 0, 0, 0, -1.0),   // H[1] = H[7] - H[0]
                AlgInst::new(9, 0, 1, 0, 0, 0, 0, 0.05),   // M[0] += 0.05 * (H[1] ⊗ O[0])
            ],
        };
        let mut st = AlgCpuState::new(77);
        let mut rng = stream_rng(99, 0);
        let mut early_err = 0.0f64;
        let mut late_err = 0.0f64;
        for step in 0..400 {
            for i in 0..ALG_DO { st.o[0][i] = gauss_f32(&mut rng) * 0.5; }
            for i in 0..ALG_DH { st.h[7][i] = 0.6 * st.o[0][i] - 0.4 * st.o[0][(i + 5) % ALG_DO]; }
            assert!(st.exec_program(&g));
            let mse: f64 = (0..ALG_DH).map(|i| ((st.h[7][i] - st.h[0][i]) as f64).powi(2)).sum::<f64>() / (ALG_DH as f64);
            if step < 20 { early_err += mse / 20.0; }
            else if step >= 380 { late_err += mse / 20.0; }
        }
        assert!(late_err < early_err * 0.01, "failed: early={early_err:.5}, late={late_err:.5}");
    }

    /// Witness #2: Exact 3-factor reward-modulated eligibility-trace update in 6 typed ops!
    #[test]
    fn universality_witness_three_factor_eligibility_trace() {
        let g = AlgGenome {
            prog: vec![
                AlgInst::new(7, 2, 2, 2, 0, 0, 0, -0.1),
                AlgInst::new(7, 2, 2, 0, 0, 0, 0, 0.1),
                AlgInst::new(7, 3, 0, 2, 0, 0, 0, -1.0),
                AlgInst::new(10, 1, 1, 0, 0, 0, 0, 0.9),
                AlgInst::new(9, 1, 0, 0, 0, 0, 0, 0.5),
                AlgInst::new(10, 0, 1, 0, 0, 1, 3, 1.0),
            ],
        };
        let mut st = AlgCpuState::new(1);
        st.m[MAT_OFF[0]..MAT_OFF[0] + MAT_SIZE[0]].fill(0.0);
        st.o[0][0] = 1.0;
        st.h[0][0] = 1.0;
        st.s[0] = 5.0;
        assert!(st.exec_program(&g));
        assert!(st.m[MAT_OFF[0]] > 1.0, "expected positive reinforcement, got {}", st.m[MAT_OFF[0]]);
    }

    /// Witness #3: Exact 16-slot Scaled Dot-Product Softmax Attention with ZERO ConstVec +
    /// in-place MatMul & MatTranspose CPU/GPU parity + IEEE-754 lethal edge cases!
    #[test]
    fn universality_witness_exact_softmax_attention_and_ieee_math() {
        // M[4] = K (16x16), M[5] = V (16x16), H[0] = query q!
        // Note: VScaleAdd(s[7](=0)*H[0] + 1.0) produces permutation-invariant 1_H with ZERO ConstVec!
        let inv_sqrt_d = 1.0f32 / (ALG_DH as f32).sqrt();
        let attn_g = AlgGenome {
            prog: vec![
                AlgInst::new(8, 1, 0, 4, 0, 1, 0, 0.0),        // H[1] = K^T @ q
                AlgInst::new(6, 2, 1, 0, 0, 1, 0, 0.0),        // s[2] = max_reduce(H[1])
                AlgInst::new(2, 2, 0, 0, 0, 0, 7, 1.0),        // H[2] = 0 * H[0] + 1.0 = 1_H!
                AlgInst::new(2, 3, 2, 0, 0, 0, 2, 0.0),        // H[3] = max * 1_H
                AlgInst::new(0, 1, 1, 3, 0, 0, 0, -1.0),       // H[1] = scores - max
                AlgInst::new(5, 1, 1, 0, 0, 0, 0, inv_sqrt_d), // H[1] = exp((scores - max)/sqrt(16))
                AlgInst::new(6, 3, 1, 2, 0, 0, 0, 0.0),        // s[3] = sum(H[1])
                AlgInst::new(2, 3, 2, 0, 0, 0, 3, 0.0),        // H[3] = sum * 1_H
                AlgInst::new(3, 1, 1, 3, 0, 0, 0, 0.0),        // H[1] = exact softmax!
                AlgInst::new(8, 4, 1, 5, 0, 0, 0, 0.0),        // H[4] = V @ attn!
            ],
        };
        let mut rng = stream_rng(1337, 0);
        let mut st = AlgCpuState::new(42);
        for i in 0..ALG_DH {
            st.h[0][i] = gauss_f32(&mut rng);
            for j in 0..ALG_DH {
                st.m[MAT_OFF[4] + i * ALG_DH + j] = gauss_f32(&mut rng);
                st.m[MAT_OFF[5] + i * ALG_DH + j] = gauss_f32(&mut rng);
            }
        }
        assert!(st.exec_program(&attn_g));
        let mut logits = [0.0f64; ALG_DH];
        for c in 0..ALG_DH {
            let mut dot = 0.0f64;
            for r in 0..ALG_DH {
                dot += (st.m[MAT_OFF[4] + r * ALG_DH + c] as f64) * (st.h[0][r] as f64);
            }
            logits[c] = dot * (inv_sqrt_d as f64);
        }
        let max_l = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let mut max_err = 0.0f64;
        for r in 0..ALG_DH {
            let mut ref_out = 0.0f64;
            for c in 0..ALG_DH {
                ref_out += (st.m[MAT_OFF[5] + r * ALG_DH + c] as f64) * (exps[c] / sum_e);
            }
            max_err = max_err.max((st.h[4][r] as f64 - ref_out).abs());
        }
        assert!(max_err < 1e-5, "softmax attention max_err={max_err}");
        println!("  [PASS] 16-slot Softmax Attention (ZERO ConstVec) exact max_err = {max_err:.2e}");

        // 2. In-place MatMul + MatTranspose CPU vs GPU parity + IEEE-754 lethal edge cases!
        let mat_g = AlgGenome {
            prog: vec![
                AlgInst::new(8, 0, 0, 0, 0, 0, 0, 0.0),      // H[0] = M[0] @ O[0]
                AlgInst::new(10, 4, 4, 4, 5, 0, 0, 0.0),     // M[4] = M[4] @ M[4] (in-place!)
                AlgInst::new(10, 4, 4, 0, 6, 0, 0, 0.0),     // M[4] = M[4]^T (in-place!)
                AlgInst::new(10, 4, 4, 0, 0, 0, 0, 0.1),     // M[4] = 0.1 * M[4] (keep bounded)
                AlgInst::new(8, 1, 0, 4, 0, 0, 0, 0.0),      // H[1] = M[4] @ H[0]
                AlgInst::new(8, 0, 1, 2, 0, 0, 0, 0.0),      // A[0] = M[2] @ H[1]
            ],
        };
        let bad_sqrt = AlgGenome {
            prog: vec![
                AlgInst::new(2, 0, 0, 0, 0, 0, 7, -1.0),     // H[0] = -1.0
                AlgInst::new(5, 0, 0, 0, 2, 0, 0, 0.0),      // H[0] = sqrt(-1.0) = NaN!
            ],
        };
        let bad_div0 = AlgGenome {
            prog: vec![
                AlgInst::new(5, 0, 0, 0, 3, 0, 0, 1.0),      // H[0] = 1.0 / 0.0 = Inf!
            ],
        };
        let model = HcModel::load_default().expect("load model");
        let mut rng2 = stream_rng(2026, 0);
        let resets = vec![ResetNoise::sample(&mut rng2)];
        let mj_mat = eval_alg_real_mujoco(&model, &mat_g, &resets, 100, AlgAblation::Normal)[0];
        let mj_sq = eval_alg_real_mujoco(&model, &bad_sqrt, &resets, 10, AlgAblation::Normal)[0];
        let mj_d0 = eval_alg_real_mujoco(&model, &bad_div0, &resets, 10, AlgAblation::Normal)[0];
        assert!(mj_sq <= -1e8 && mj_d0 <= -1e8);

        let mut gpu = HipAlgEvaluator::new(32, 1, "gfx1201").expect("init HIP");
        let g_mat = gpu.eval_population(&[mat_g], &resets, 100, 6, AlgAblation::Normal).unwrap()[0][0] as f64;
        let g_bad = gpu.eval_population(&[bad_sqrt, bad_div0], &resets, 10, 6, AlgAblation::Normal).unwrap();
        assert!((mj_mat - g_mat).abs() < 2.0, "MatMul+Transpose mismatch: mj={mj_mat:.3} hip={g_mat:.3}");
        assert!(g_bad[0][0] <= -1e8 && g_bad[1][0] <= -1e8);
        println!("  [PASS] In-place MatMul+Transpose & IEEE-754 lethal edges match CPU/GPU (mj={mj_mat:.3}, hip={g_mat:.3})");
    }

    /// Witness #4: MATHEMATICAL COORDINATE-EQUIVARIANCE PROOF BY TEST!
    /// Permuting O, H, A coordinates simultaneously on inputs & W_0 produces EXACT permuted actions
    /// for ANY program in the Typed Basis-Free VM (proving ZERO index leaks!).
    #[test]
    fn typed_basis_free_exact_permutation_equivariance() {
        let g = AlgGenome::backprop_rl_seed();
        let perm_o: [usize; ALG_DO] = [5, 12, 0, 17, 3, 8, 1, 14, 7, 2, 16, 11, 4, 9, 15, 6, 10, 13];
        let perm_h: [usize; ALG_DH] = [7, 2, 15, 0, 11, 4, 9, 14, 1, 6, 12, 3, 8, 13, 5, 10];
        let perm_a: [usize; ALG_DA] = [3, 0, 5, 2, 1, 4];

        let mut s1 = AlgCpuState::new(12345);
        let mut s2 = AlgCpuState::new(12345);
        // Permute initial weights M[0] (HxO), M[2] (AxH), M[4] (HxH) in s2:
        for r in 0..ALG_DH {
            for c in 0..ALG_DO {
                s2.m[MAT_OFF[0] + perm_h[r] * ALG_DO + perm_o[c]] = s1.m[MAT_OFF[0] + r * ALG_DO + c];
            }
        }
        for r in 0..ALG_DA {
            for c in 0..ALG_DH {
                s2.m[MAT_OFF[2] + perm_a[r] * ALG_DH + perm_h[c]] = s1.m[MAT_OFF[2] + r * ALG_DH + c];
            }
        }
        for r in 0..ALG_DH {
            for c in 0..ALG_DH {
                s2.m[MAT_OFF[4] + perm_h[r] * ALG_DH + perm_h[c]] = s1.m[MAT_OFF[4] + r * ALG_DH + c];
            }
        }

        let mut rng = stream_rng(999, 0);
        for _step in 0..25 {
            let mut o_in = [0.0f32; ALG_DO];
            let mut a_in = [0.0f32; ALG_DA];
            for i in 0..ALG_DO { o_in[i] = gauss_f32(&mut rng); }
            for i in 0..ALG_DA { a_in[i] = gauss_f32(&mut rng).tanh(); }
            let rew = gauss_f32(&mut rng);

            s1.o[0] = o_in; s1.a[1] = a_in; s1.s[0] = rew;
            for i in 0..ALG_DO { s2.o[0][perm_o[i]] = o_in[i]; }
            for i in 0..ALG_DA { s2.a[1][perm_a[i]] = a_in[i]; }
            s2.s[0] = rew;

            assert!(s1.exec_program(&g));
            assert!(s2.exec_program(&g));

            for k in 0..ALG_DA {
                let err = (s1.a[0][k] - s2.a[0][perm_a[k]]).abs();
                assert!(err < 1e-5, "permutation equivariance violated at k={k}: err={err}");
            }
        }
        println!("  [PASS] Exact O/H/A coordinate permutation equivariance verified over 25 online-learning steps!");
    }

    /// Witness #5: Typed Tag-Bound Neutral Tandem Duplication, 1-Bit Isolation, and Real MuJoCo Learning!
    #[test]
    fn tag_bound_neutral_duplication_and_real_mujoco_learning() {
        let model = HcModel::load_default().expect("load half_cheetah.xml");
        let seed = AlgGenome::backprop_tag_seed();
        let comp = seed.compile_tag_bound();
        println!("\n{}", seed.disassemble_tag_report());
        assert!(comp.analysis.reward_reaches_act);
        assert!(comp.analysis.memory_reaches_act);
        assert_eq!(comp.analysis.live_mats_rw, 4);

        // 1. Neutral tandem duplication of feed-forward block 1..7 -> IDENTICAL compiled execution!
        let mut dup = seed.clone();
        let seg: Vec<AlgInst> = seed.prog[1..7].to_vec();
        dup.prog.splice(7..7, seg);
        let comp_dup = dup.compile_tag_bound();
        assert_eq!(comp_dup.exec_genome.prog.len(), comp.exec_genome.prog.len());

        // 2. Real MuJoCo 10-episode audit across 4 independent random W_0 lives!
        let eval_lives: Vec<Vec<ResetNoise>> = (0..4)
            .map(|li| {
                let mut rng = stream_rng(0xDEAD_BEEF_A160_0001, li as u64);
                (0..10).map(|_| ResetNoise::sample(&mut rng)).collect()
            })
            .collect();
        let aud = audit_on_real_mujoco(&model, &comp.exec_genome, &eval_lives, true);
        let aud_dup = audit_on_real_mujoco(&model, &comp_dup.exec_genome, &eval_lives, false);
        println!(
            "  Typed Basis-Free Backprop Seed (4 random W_0 lives x 10 eps): mean={:+.1} | ep1={:+.1} -> ep5={:+.1} -> ep10={:+.1} | gain={:+.1} | rew_abl={:+.1} | opp_rew={:+.1} | mem_abl={:+.1} | dup_delta={:.6}",
            aud.mean_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return,
            aud.within_life_gain, aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain,
            (aud.ep_last_return - aud_dup.ep_last_return).abs(),
        );
        assert!((aud.ep_last_return - aud_dup.ep_last_return).abs() < 1e-9, "duplication not neutral!");
        assert!(aud.rew_ablation_gain > 0.0 || aud.opp_rew_gap > 50.0, "expected reward-driven learning!");
    }

    /// Witness #6: End-to-End Persistent RDNA 4 (`gfx1201`) Parity + 10-Episode Speed Benchmark!
    #[test]
    fn gpu_persistent_mujoco_parity_and_speed_bench() {
        let model = HcModel::load_default().expect("load half_cheetah.xml");
        let seed_exec = AlgGenome::backprop_rl_seed();
        let mut rng = stream_rng(2026_0505, 0);
        let resets: Vec<ResetNoise> = (0..10).map(|_| ResetNoise::sample(&mut rng)).collect();

        // 0. Pure-physics constant-policy check (2 ops, zero learning!) vs full backprop seed!
        let const_pol = AlgGenome {
            prog: vec![
                AlgInst::new(8, 2, 0, 0, 0, 0, 0, 0.0), // H[2] = M[0] @ O[0]
                AlgInst::new(8, 0, 2, 2, 0, 0, 0, 0.0), // A[0] = M[2] @ H[2]
            ],
        };
        let mut gpu = HipAlgEvaluator::new(16384, 10, "gfx1201").expect("init HIP");
        for &el in &[1usize, 5, 20, 100, 500, 1000] {
            let mj_c = eval_alg_real_mujoco(&model, &const_pol, &resets[..1], el, AlgAblation::Normal)[0];
            let hip_c = gpu.eval_population(&[const_pol.clone()], &resets[..1], el, 12, AlgAblation::Normal).unwrap()[0][0] as f64;
            println!("  [PHYS-ONLY steps={el:4}] MuJoCo={mj_c:+9.4} | HIP={hip_c:+9.4} | diff={:+.4}", hip_c - mj_c);
        }
        // 1. Exact CPU real MuJoCo vs Persistent RDNA 4 GPU parity step-by-step & over FULL 10 episodes!
        let mut diff_step5 = 0.0f64;
        let mut diff_step20 = 0.0f64;
        for &el in &[1usize, 2, 3, 5, 20, 100, 500, 1000] {
            let mj_s = eval_alg_real_mujoco(&model, &seed_exec, &resets[..1], el, AlgAblation::Normal)[0];
            let hip_s = gpu.eval_population(&[seed_exec.clone()], &resets[..1], el, 12, AlgAblation::Normal).unwrap()[0][0] as f64;
            let d = (hip_s - mj_s).abs();
            if el == 5 { diff_step5 = d; }
            if el == 20 { diff_step20 = d; }
            println!("  [PARITY steps={el:4}] MuJoCo={mj_s:+9.4} | HIP={hip_s:+9.4} | diff={:+.4}", hip_s - mj_s);
        }
        assert!(diff_step5 < 1e-2, "step 5 parity drift too large: {diff_step5:.6}");
        assert!(diff_step20 < 0.1, "step 20 (100 substeps) parity drift too large: {diff_step20:.6}");
        let mj = eval_alg_real_mujoco(&model, &seed_exec, &resets, HC_EPISODE_LEN, AlgAblation::Normal);
        let hip = gpu.eval_population(&[seed_exec.clone()], &resets, HC_EPISODE_LEN, 12, AlgAblation::Normal).unwrap();
        let mj_mean = mj.iter().sum::<f64>() / 10.0;
        let hip_mean = hip[0].iter().map(|&v| v as f64).sum::<f64>() / 10.0;
        println!(
            "  [PARITY 10 eps] MuJoCo mean={mj_mean:+.1} (ep1={:+.1}..ep10={:+.1}) | HIP mean={hip_mean:+.1} (ep1={:+.1}..ep10={:+.1})",
            mj[0], mj[9], hip[0][0], hip[0][9]
        );

        // 2. Real 10-episode throughput benchmark at B_lives = 2048, 4096, 8192, 16384 (4x random W_0 lives)!
        let resets4: Vec<Vec<ResetNoise>> = (0..4)
            .map(|l| {
                let mut r = stream_rng(777, l as u64);
                (0..10).map(|_| ResetNoise::sample(&mut r)).collect()
            })
            .collect();
        let seeds4: Vec<u64> = (0..4).map(|l| splitmix64(100 + l as u64)).collect();

        // Also benchmark pure clones (raw GPU) vs deduplicated mutated pop at B=8192 & 16384!
        let clones4096: Vec<AlgGenome> = vec![seed_exec.clone(); 4096];
        let _ = gpu.eval_population_multi_life_raw(&clones4096, &resets4, &seeds4, 50, 12, 1.0, AlgAblation::Normal).unwrap();
        let tc0 = Instant::now();
        let _ = gpu.eval_population_multi_life_raw(&clones4096, &resets4, &seeds4, HC_EPISODE_LEN, 12, 1.0, AlgAblation::Normal).unwrap();
        let dtc = tc0.elapsed().as_secs_f64();
        println!(
            "  [BENCH 10 eps CLONES ] pop=4096 x 4 lives = 16384 lives (163.8M steps): {dtc:.3}s -> {:6.1}M raw GPU SPS!",
            (16384.0 * 10.0 * HC_EPISODE_LEN as f64) / dtc / 1e6
        );

        for &pop_n in &[1024usize, 4096, 8192] {
            let pop: Vec<AlgGenome> = (0..pop_n)
                .map(|i| {
                    let mut r = stream_rng(555, i as u64);
                    let mut g = AlgGenome::backprop_tag_seed();
                    if i % 4 != 0 {
                        g = g.replicate_polymerase(None, 1.8e-4, 1.5e-3, &mut r).0;
                    }
                    g.compile_tag_bound().exec_genome
                })
                .collect();
            let _ = gpu.eval_population_multi_life(&pop, &resets4, &seeds4, 100, 12, 1.0, AlgAblation::Normal).unwrap();
            let t0 = Instant::now();
            let dedup_res = gpu.eval_population_multi_life(&pop, &resets4, &seeds4, HC_EPISODE_LEN, 12, 1.0, AlgAblation::Normal).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let uniq = gpu.last_unique_orgs;
            let eff_steps = (pop_n * 4 * 10 * HC_EPISODE_LEN) as f64;
            let gpu_steps = (uniq * 4 * 10 * HC_EPISODE_LEN) as f64;
            println!(
                "  [BENCH 10 eps DEDUP  ] pop={pop_n:4} (uniq={uniq:4}, {:4.1}%) x 4 lives: {dt:.3}s -> {:6.1}M eff org-SPS ({:5.1}M GPU SPS)!",
                100.0 * (uniq as f64) / (pop_n as f64), eff_steps / dt / 1e6, gpu_steps / dt / 1e6
            );
            if pop_n == 1024 {
                // Pin exact bit-for-bit parity between deduplicated and raw GPU evaluation!
                let raw_check = gpu.eval_population_multi_life_raw(&pop[..32], &resets4[..1], &seeds4[..1], 50, 12, 1.0, AlgAblation::Normal).unwrap();
                let ded_check = gpu.eval_population_multi_life(&pop[..32], &resets4[..1], &seeds4[..1], 50, 12, 1.0, AlgAblation::Normal).unwrap();
                assert_eq!(raw_check, ded_check, "deduplicated GPU returns must be bit-for-bit identical to raw!");
                let _ = dedup_res;
            }
        }
        assert!(hip_mean > 0.0, "expected positive 10-ep mean return on HIP: {hip_mean:.2}");

        // 3. Pin sign-consistent linear-FLOPs multiplicative fitness & log12 Gray-code invariants!
        let f_pos_small = multiplicative_fitness(100.0, 200.0, 1000, 1.5e-4, 0.03);
        let f_pos_big = multiplicative_fitness(100.0, 1000.0, 8000, 1.5e-4, 0.03);
        let f_corpse = multiplicative_fitness(0.0, 20.0, 0, 1.5e-4, 0.03);
        let f_neg_small = multiplicative_fitness(-100.0, 200.0, 1000, 1.5e-4, 0.03);
        let f_neg_big = multiplicative_fitness(-100.0, 1000.0, 8000, 1.5e-4, 0.03);
        assert!(f_pos_small > f_pos_big && f_pos_big > f_corpse, "positive learner must beat bloat and corpses");
        assert!(f_neg_small > f_neg_big, "negative return must penalize bloat, never reward it");
        let f_scaled = multiplicative_fitness(10000.0, 1000.0, 8000, 1.5e-4, 0.03);
        assert!((f_scaled / f_pos_big - 100.0).abs() < 1e-9, "must be exact scale-invariant");
        // Pin log12 round-trip exact powers of two + zero + finite bounds under every single bit-flip!
        assert_eq!(AlgGenome::log12_to_f32(AlgGenome::f32_to_log12(0.0)), 0.0);
        assert_eq!(AlgGenome::log12_to_f32(AlgGenome::f32_to_log12(1.0)), 1.0);
        assert_eq!(AlgGenome::log12_to_f32(AlgGenome::f32_to_log12(-2.0)), -2.0);
        assert!((AlgGenome::log12_to_f32(AlgGenome::f32_to_log12(0.025)) - 0.025).abs() < 5e-4);
        for b in 0..12u16 {
            let v = AlgGenome::log12_to_f32(AlgGenome::f32_to_log12(0.025) ^ (1 << b));
            assert!(v.is_finite() && v.abs() <= 4096.0, "log12 bitflip {b} escaped bounds: {v}");
        }
    }
}
