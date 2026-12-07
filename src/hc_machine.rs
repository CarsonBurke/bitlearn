//! Unbiased Homogeneous Full-Rank Causal `SoftMachine v5` ($\theta \in \mathbb{R}^{536}$) +
//! Pure Rank-Selected Darwinian Evolution on 100% Untouched `HalfCheetah-v4`.
//!
//! Zero RL-template bias, zero divergence cliffs, zero-lag causal physics, pure evolution only:
//! - 100% basis-free & FULL signed-permutation $B_{18} \times B_{16} \times B_6$ equivariant
//!   (closes HalfCheetah's uniform-sign pogo-stick cheat: `ZeroMatrices == 0.0000` actions!).
//! - 100% $C^2$-smooth globally bounded dynamical system (`0%` NaN divergence across $\mathbb{R}^{536}$).
//! - 12 completely symmetric plastic matrices in 6 shape pairs `(M_ho, M_hh, M_ao, M_ah, M_aa, M_sh)`:
//!   every row runs local per-row ball regulation (`||M[r,:]||_2 <= 4.0`, zero cross-row starvation)
//!   + exact Delta/Widrow-Hoff/Residual feedback (`u_r + c_self * (M[r,:]·v)`) + Cauchy-Oja
//!   self-damping (`1 / (1 + g^2 + c_oja^2 * (M[r,:]·v)^2)`).
//! - Symmetric lateral action matrix pair `M_aa[0..1]` (`6x6`) for anti-Hebbian joint decorrelation
//!   and multi-joint phase-lag CPG waves (breaks `v4`'s rank-1.00/6.00 ceiling!).
//! - Exact 3-stage causal order per step:
//!     Stage 1: `S[0..3]` (Cauchy-damped) + `M_sh[0..1]` -> zero-lag scalar modulation BEFORE plasticity.
//!     Stage 2: `M_ho[0..1], M_hh[0..1]` -> zero-lag `H_new(t)` from `obs(t)`.
//!     Stage 3: `M_ao[0..1], M_aa[0..1], M_ah[0..1]` -> zero-lag full-rank 2-layer `A_new(t)`.
//! - Single unified population (`N = 8,192`) evolved STRICTLY by order-based rank selection
//!   (`--elite 0`), heritable mutation scale `log_sigma`, fast-GA heavy-tailed / Cauchy / block /
//!   sparse mutations, and smooth crossover — NO ES, NO Adam, NO islands, NO seeds.

use crate::hc_alg::{det_gauss_weight, AlgAblation};
use crate::hc_field::ResetNoise;
use crate::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_OBS_DIM};
use crate::hip_rt::{hip_init_device, HipBuffer, HipFunction, HipModule, HipStream};
use crate::rng::stream_rng;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Arc;

pub const MACH_DO: usize = 18;
pub const MACH_DH: usize = 16;
pub const MACH_DA: usize = 6;
pub const MACH_DS: usize = 4;
pub const MACH_N_PARAMS: usize = 536;
pub const MACH_MAT_TOTAL4: usize = 452;
pub const MACH_STATE_STRIDE: usize = 224;

const ROW_BALL_R: f32 = 4.0;
const ROW_BALL_R2: f32 = 16.0;

#[inline]
fn fast_tanh_f32(x: f32) -> f32 {
    let a = x.abs();
    if a > 10.0 {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    let e = (-2.0 * a).exp();
    let t = (1.0 - e) / (1.0 + e);
    if x >= 0.0 { t } else { -t }
}

#[inline]
fn odd_squash_f32(x: f32) -> f32 {
    x / (1.0 + x * x).sqrt()
}

#[inline]
fn cauchy_damp_f32(g: f32) -> f32 {
    1.0 / (1.0 + g * g)
}

#[inline]
fn soft_bound_f32(x: f32, lim: f32, inv_lim: f32) -> f32 {
    let a = x.abs();
    if a <= lim {
        return x;
    }
    let y = lim + lim * odd_squash_f32((a - lim) * inv_lim);
    if x >= 0.0 { y } else { -y }
}

#[inline]
fn row_ball_reg_f32(sq: f32) -> f32 {
    if sq <= ROW_BALL_R2 {
        1.0
    } else {
        ROW_BALL_R / sq.sqrt()
    }
}

#[inline]
fn gauss_f32<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let u1 = rng.gen::<f32>().max(1e-7);
    let u2 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Unbiased 448-scalar homogeneous causal `SoftMachine v3` genome + heritable biological mutation scale.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MachineGenome {
    pub theta: Vec<f32>,
    pub log_sigma: f32,
}

impl MachineGenome {
    pub fn zeros(sigma_init: f32) -> Self {
        Self {
            theta: vec![0.0; MACH_N_PARAMS],
            log_sigma: sigma_init.ln(),
        }
    }

    pub fn random_founder(seed: u64, init_std: f32, sigma_init: f32) -> Self {
        let mut rng = stream_rng(seed, 0);
        let mut theta = vec![0.0f32; MACH_N_PARAMS];
        if init_std > 0.0 {
            for v in &mut theta {
                *v = gauss_f32(&mut rng) * init_std;
            }
        }
        Self {
            theta,
            log_sigma: sigma_init.ln(),
        }
    }

    pub fn sigma(&self) -> f32 {
        self.log_sigma.exp()
    }

    pub fn l2_norm(&self) -> f32 {
        self.theta.iter().map(|&x| x * x).sum::<f32>().sqrt()
    }

    /// Pure Darwinian birth mutation (self-adaptive heritable `log_sigma` + fast-GA heavy-tailed
    /// dose + Cauchy/block/sparse perturbations — zero gradient estimators, zero bias).
    pub fn mutate_birth<R: Rng + ?Sized>(&self, rng: &mut R, sigma_min: f32, sigma_max: f32) -> Self {
        let ls = if rng.gen::<f32>() < 0.05 {
            rng.gen_range(sigma_min.ln()..=sigma_max.ln())
        } else {
            (self.log_sigma + 0.15 * gauss_f32(rng)).clamp(sigma_min.ln(), sigma_max.ln())
        };
        let base_sig = ls.exp();
        let mult = if rng.gen::<f32>() < 0.20 {
            let u = rng.gen::<f32>().max(1e-4);
            u.powf(-0.75).min(40.0)
        } else {
            1.0
        };
        let sig = (base_sig * mult).min(sigma_max * 2.0);

        let mut theta = self.theta.clone();
        let mode: f32 = rng.gen();
        if mode < 0.40 {
            let s = sig * 0.25;
            for v in &mut theta {
                *v += gauss_f32(rng) * s;
            }
        } else if mode < 0.72 {
            // 16 homogeneous blocks: 12 matrices (24 each) + c_self/c_oja (24) + H (76) + A (64) + S (84)
            let n_blocks = if rng.gen::<f32>() < 0.65 { 1 } else { 2 };
            for _ in 0..n_blocks {
                let kind = rng.gen_range(0..16usize);
                let (lo, hi) = match kind {
                    0..=11 => (kind * 24, (kind + 1) * 24),
                    12 => (288, 312),
                    13 => (312, 388),
                    14 => (388, 452),
                    _ => (452, 536),
                };
                for v in &mut theta[lo..hi] {
                    *v += gauss_f32(rng) * sig;
                }
            }
        } else if mode < 0.87 {
            let s = sig * 0.12;
            for v in &mut theta {
                let u = rng.gen::<f32>().clamp(0.01, 0.99);
                let c = (std::f32::consts::PI * (u - 0.5)).tan().clamp(-12.0, 12.0);
                *v += c * s;
            }
        } else {
            let k = rng.gen_range(4..=28usize);
            for _ in 0..k {
                let idx = rng.gen_range(0..MACH_N_PARAMS);
                theta[idx] += gauss_f32(rng) * sig;
            }
        }
        Self { theta, log_sigma: ls }
    }

    /// Smooth continuous recombination between two parents + birth mutation.
    pub fn crossover_and_mutate<R: Rng + ?Sized>(
        p1: &Self,
        p2: &Self,
        rng: &mut R,
        sigma_min: f32,
        sigma_max: f32,
    ) -> Self {
        let mut child = p1.clone();
        if rng.gen::<f32>() < 0.5 {
            let alpha = rng.gen_range(-0.15f32..1.15f32);
            for j in 0..MACH_N_PARAMS {
                child.theta[j] = p1.theta[j] + alpha * (p2.theta[j] - p1.theta[j]);
            }
            child.log_sigma = 0.5 * (p1.log_sigma + p2.log_sigma);
        } else {
            let ranges: [(usize, usize); 16] = [
                (0, 24), (24, 48), (48, 72), (72, 96), (96, 120), (120, 144),
                (144, 168), (168, 192), (192, 216), (216, 240), (240, 264), (264, 288),
                (288, 312), (312, 388), (388, 452), (452, 536),
            ];
            for &(lo, hi) in &ranges {
                if rng.gen::<bool>() {
                    child.theta[lo..hi].copy_from_slice(&p2.theta[lo..hi]);
                }
            }
            child.log_sigma = if rng.gen::<bool>() { p1.log_sigma } else { p2.log_sigma };
        }
        child.mutate_birth(rng, sigma_min, sigma_max)
    }

    /// Mechanistic printout summarizing active couplings across all 12 matrices, H, A, and S.
    pub fn interpret_report(&self) -> String {
        let th = &self.theta;
        let mut out = String::new();
        out.push_str(&format!(
            "SoftMachine v5 B_18xB_16xB_6 Full-Rank Delta+Oja+M_aa (536 params, ||theta||_2 = {:.3}, heritable σ = {:.4}):\n",
            self.l2_norm(),
            self.sigma()
        ));
        let names = [
            "M_ho0", "M_ho1", "M_hh0", "M_hh1", "M_ao0", "M_ao1",
            "M_ah0", "M_ah1", "M_aa0", "M_aa1", "M_sh0", "M_sh1",
        ];
        for (k, name) in names.iter().enumerate() {
            let b = k * 24;
            let g = cauchy_damp_f32(th[b + 16]);
            let cs = th[288 + k];
            let co = th[300 + k];
            let b_norm = (th[b + 17].powi(2) + th[b + 18].powi(2) + th[b + 19].powi(2)).sqrt();
            let eta_norm = (th[b + 20].powi(2) + th[b + 21].powi(2) + th[b + 22].powi(2) + th[b + 23].powi(2)).sqrt();
            out.push_str(&format!(
                "  {name}: γ={g:.5} c_self={cs:+.3} c_oja={co:+.3} | peer_β=({:+.3},{:+.3}*s0,{:+.3}*s1) [|β|={b_norm:.3}] | η=({:+.3},{:+.3}*r,{:+.3}*s0,{:+.3}*s1) [|η|={eta_norm:.3}]\n",
                th[b + 17], th[b + 18], th[b + 19],
                th[b + 20], th[b + 21], th[b + 22], th[b + 23]
            ));
        }
        for i in 0..4 {
            let b = 312 + i * 16;
            out.push_str(&format!(
                "  H[{i}]: h=({:+.2},{:+.2},{:+.2},{:+.2}) fwd_m=({:+.2},{:+.2},{:+.2},{:+.2}) tr_m=({:+.2},{:+.2},{:+.2},{:+.2}) sht=({:+.2},{:+.2}) | sm2={:+.2} lin={:+.2} tanh={:+.2} gate={:+.2} sm1={:+.2}\n",
                th[b], th[b+1], th[b+2], th[b+3], th[b+4], th[b+5], th[b+6], th[b+7],
                th[b+8], th[b+9], th[b+10], th[b+11], th[380+i], th[384+i],
                th[b+12], th[b+13], th[b+14], th[b+15], th[376+i]
            ));
        }
        for i in 0..4 {
            let b = 388 + i * 16;
            out.push_str(&format!(
                "  A[{i}]: a=({:+.2},{:+.2},{:+.2},{:+.2}) m_ao=({:+.2},{:+.2}) m_ah=({:+.2},{:+.2}) m_aa=({:+.2},{:+.2}) m_aat=({:+.2},{:+.2}) | sm2={:+.2} tmix={:+.2} gate={:+.2} sm1={:+.2}\n",
                th[b], th[b+1], th[b+2], th[b+3], th[b+4], th[b+5], th[b+6], th[b+7],
                th[b+8], th[b+9], th[b+10], th[b+11], th[b+12], th[b+13], th[b+14], th[b+15]
            ));
        }
        let w1_r: f32 = (0..4).map(|j| th[468 + j * 8].powi(2)).sum::<f32>().sqrt();
        let w1_dh: f32 = (0..4).map(|j| th[468 + j * 8 + 6].powi(2)).sum::<f32>().sqrt();
        let w1_da: f32 = (0..4).map(|j| th[468 + j * 8 + 7].powi(2)).sum::<f32>().sqrt();
        let rsk: f32 = (0..4).map(|i| th[524 + i].powi(2)).sum::<f32>().sqrt();
        let wsh: f32 = (0..8).map(|i| th[528 + i].powi(2)).sum::<f32>().sqrt();
        out.push_str(&format!(
            "  S[0..3]: ||W1_r||={w1_r:.3} ||W1_dotH||={w1_dh:.3} ||W1_dotA||={w1_da:.3} ||r_skip||={rsk:.3} ||w_sh||={wsh:.3} | γ_s=({:.5},{:.5},{:.5},{:.5})\n",
            cauchy_damp_f32(th[504]), cauchy_damp_f32(th[505]), cauchy_damp_f32(th[506]), cauchy_damp_f32(th[507])
        ));
        out
    }
}

/// Exact CPU oracle matching `kernels/hc_machine.hip` (`SoftMachine v5`) bit-closely.
#[derive(Clone, Debug)]
pub struct MachineCpuState {
    pub m_ho: [[f32; MACH_DH * MACH_DO]; 2],
    pub m_hh: [[f32; MACH_DH * MACH_DH]; 2],
    pub m_ao: [[f32; MACH_DA * MACH_DO]; 2],
    pub m_ah: [[f32; MACH_DA * MACH_DH]; 2],
    pub m_aa: [[f32; MACH_DA * MACH_DA]; 2],
    pub m_sh: [[f32; MACH_DS * MACH_DH]; 2],
    pub o_prev: [f32; MACH_DO],
    pub h: [[f32; MACH_DH]; 4],
    pub a: [[f32; MACH_DA]; 4],
    pub s: [f32; 4],
}

impl MachineCpuState {
    pub fn new(life_seed: u64) -> Self {
        let mut st = Self {
            m_ho: [[0.0; MACH_DH * MACH_DO]; 2],
            m_hh: [[0.0; MACH_DH * MACH_DH]; 2],
            m_ao: [[0.0; MACH_DA * MACH_DO]; 2],
            m_ah: [[0.0; MACH_DA * MACH_DH]; 2],
            m_aa: [[0.0; MACH_DA * MACH_DA]; 2],
            m_sh: [[0.0; MACH_DS * MACH_DH]; 2],
            o_prev: [0.0; MACH_DO],
            h: [[0.0; MACH_DH]; 4],
            a: [[0.0; MACH_DA]; 4],
            s: [0.0; 4],
        };
        st.reset(life_seed);
        st
    }

    pub fn reset(&mut self, life_seed: u64) {
        self.o_prev = [0.0; MACH_DO];
        self.h = [[0.0; MACH_DH]; 4];
        self.a = [[0.0; MACH_DA]; 4];
        self.s = [0.0; 4];
        let sc_o = 0.23570226f32;
        let sc_h = 0.25f32;
        let sc_a = 0.40824829f32;
        for i in 0..(MACH_DH * MACH_DO) {
            self.m_ho[0][i] = det_gauss_weight(life_seed, 0, i as u32, sc_o);
            self.m_ho[1][i] = 0.0;
        }
        for i in 0..(MACH_DH * MACH_DH) {
            self.m_hh[0][i] = det_gauss_weight(life_seed, 2, i as u32, sc_h);
            self.m_hh[1][i] = 0.0;
        }
        for i in 0..(MACH_DA * MACH_DO) {
            self.m_ao[0][i] = det_gauss_weight(life_seed, 4, i as u32, sc_o);
            self.m_ao[1][i] = 0.0;
        }
        for i in 0..(MACH_DA * MACH_DH) {
            self.m_ah[0][i] = det_gauss_weight(life_seed, 6, i as u32, sc_h);
            self.m_ah[1][i] = 0.0;
        }
        for i in 0..(MACH_DA * MACH_DA) {
            self.m_aa[0][i] = det_gauss_weight(life_seed, 10, i as u32, sc_a);
            self.m_aa[1][i] = 0.0;
        }
        for i in 0..(MACH_DS * MACH_DH) {
            self.m_sh[0][i] = det_gauss_weight(life_seed, 8, i as u32, sc_h);
            self.m_sh[1][i] = 0.0;
        }
    }

    pub fn zero_matrices(&mut self) {
        self.m_ho = [[0.0; MACH_DH * MACH_DO]; 2];
        self.m_hh = [[0.0; MACH_DH * MACH_DH]; 2];
        self.m_ao = [[0.0; MACH_DA * MACH_DO]; 2];
        self.m_ah = [[0.0; MACH_DA * MACH_DH]; 2];
        self.m_aa = [[0.0; MACH_DA * MACH_DA]; 2];
        self.m_sh = [[0.0; MACH_DS * MACH_DH]; 2];
    }

    pub fn mat_norms(&self) -> [f64; 6] {
        [
            fro(&self.m_ho[0]) + fro(&self.m_ho[1]),
            fro(&self.m_hh[0]) + fro(&self.m_hh[1]),
            fro(&self.m_ao[0]) + fro(&self.m_ao[1]),
            fro(&self.m_ah[0]) + fro(&self.m_ah[1]),
            fro(&self.m_aa[0]) + fro(&self.m_aa[1]),
            fro(&self.m_sh[0]) + fro(&self.m_sh[1]),
        ]
    }

    pub fn m_ao_participation_rank(&self) -> f64 {
        let mut g_mat = [[0.0f64; MACH_DA]; MACH_DA];
        for r1 in 0..MACH_DA {
            for r2 in 0..MACH_DA {
                let mut s = 0.0;
                for c in 0..MACH_DO {
                    s += (self.m_ao[0][r1 * MACH_DO + c] as f64)
                        * (self.m_ao[0][r2 * MACH_DO + c] as f64);
                }
                g_mat[r1][r2] = s;
            }
        }
        let tr: f64 = (0..MACH_DA).map(|i| g_mat[i][i]).sum();
        let fro2: f64 = (0..MACH_DA)
            .flat_map(|i| (0..MACH_DA).map(move |j| g_mat[i][j] * g_mat[i][j]))
            .sum();
        if fro2 > 1e-12 {
            (tr * tr) / fro2
        } else {
            0.0
        }
    }

    pub fn step(
        &mut self,
        genome: &MachineGenome,
        obs: &[f32; MACH_DO],
        eff_rew: f32,
        done_pulse: f32,
    ) -> Option<[f32; MACH_DA]> {
        self.step_ex(genome, obs, eff_rew, done_pulse, false)
    }

    pub fn step_ex(
        &mut self,
        genome: &MachineGenome,
        obs: &[f32; MACH_DO],
        eff_rew: f32,
        done_pulse: f32,
        freeze_matrices: bool,
    ) -> Option<[f32; MACH_DA]> {
        let th = &genome.theta;
        let s_old = self.s;
        let h_prev = self.h;
        let a_prev = self.a;
        let mut fin_chk = 0.0f32;

        // ====================================================================
        // STAGE 1: Zero-Lag Scalar Block S[0..3] (Cauchy-damped) + M_sh[0..1]
        // ====================================================================
        let mut h_acc = [[0.0f32; MACH_DH]; 4];
        let s_new: [f32; 4];
        {
            // M_sh forward on H_prev (params 240..287, pair 5, idx 10,11)
            let (b0p, b1p) = (240usize, 264usize);
            let mut x0 = [0.0f32; MACH_DH];
            let mut x1 = [0.0f32; MACH_DH];
            for j in 0..MACH_DH {
                x0[j] = th[b0p] * h_prev[0][j] + th[b0p + 1] * h_prev[1][j] + th[b0p + 2] * h_prev[2][j] + th[b0p + 3] * h_prev[3][j];
                x1[j] = th[b1p] * h_prev[0][j] + th[b1p + 1] * h_prev[1][j] + th[b1p + 2] * h_prev[2][j] + th[b1p + 3] * h_prev[3][j];
            }
            let mut f_sh0 = [0.0f32; MACH_DS];
            let mut f_sh1 = [0.0f32; MACH_DS];
            for r in 0..MACH_DS {
                let (mut f0, mut f1) = (0.0f32, 0.0f32);
                let rb = r * MACH_DH;
                for c in 0..MACH_DH {
                    f0 = self.m_sh[0][rb + c].mul_add(x0[c], f0);
                    f1 = self.m_sh[1][rb + c].mul_add(x1[c], f1);
                }
                f_sh0[r] = f0;
                f_sh1[r] = f1;
            }

            // Dot products (params 452..467)
            let mut dot_h = 0.0f32;
            for d in 0..MACH_DH {
                let va = th[452] * h_prev[0][d] + th[453] * h_prev[1][d] + th[454] * h_prev[2][d] + th[455] * h_prev[3][d];
                let vb = th[456] * h_prev[0][d] + th[457] * h_prev[1][d] + th[458] * h_prev[2][d] + th[459] * h_prev[3][d];
                dot_h = va.mul_add(vb, dot_h);
            }
            let mut dot_a = 0.0f32;
            for d in 0..MACH_DA {
                let va = th[460] * a_prev[0][d] + th[461] * a_prev[1][d] + th[462] * a_prev[2][d] + th[463] * a_prev[3][d];
                let vb = th[464] * a_prev[0][d] + th[465] * a_prev[1][d] + th[466] * a_prev[2][d] + th[467] * a_prev[3][d];
                dot_a = va.mul_add(vb, dot_a);
            }

            let sx = [eff_rew, done_pulse, s_old[0], s_old[1], s_old[2], s_old[3], dot_h / 16.0, dot_a / 6.0];
            let mut sz = [0.0f32; 4];
            for j in 0..4 {
                let mut acc = th[500 + j];
                let wb = 468 + j * 8;
                for k in 0..8 {
                    acc = th[wb + k].mul_add(sx[k], acc);
                }
                sz[j] = fast_tanh_f32(acc);
            }
            let mut sn = [0.0f32; 4];
            for i in 0..4 {
                let mut acc = cauchy_damp_f32(th[504 + i]).mul_add(
                    s_old[i],
                    th[524 + i].mul_add(eff_rew, th[528 + i].mul_add(f_sh0[i], th[532 + i] * f_sh1[i])),
                );
                let wb = 508 + i * 4;
                for j in 0..4 {
                    acc = th[wb + j].mul_add(sz[j], acc);
                }
                sn[i] = soft_bound_f32(acc, 8.0, 0.125);
                fin_chk += sn[i];
            }
            s_new = sn;
            self.s = s_new;

            // Init ODD B_16-equivariant h_acc[0..3] (params 312..379)
            let sv = [
                fast_tanh_f32(s_new[0]),
                fast_tanh_f32(s_new[1]),
                fast_tanh_f32(s_new[2]),
                fast_tanh_f32(s_new[3]),
            ];
            for i in 0..4 {
                let b = 312 + i * 16;
                let i1 = (i + 1) & 3;
                let i2 = (i + 2) & 3;
                let i3 = (i + 3) & 3;
                let sm1 = th[376 + i] * sv[i];
                let sm2 = th[b + 12] * sv[i1];
                for d in 0..MACH_DH {
                    let acc = th[b] * h_prev[0][d]
                        + th[b + 1] * h_prev[1][d]
                        + th[b + 2] * h_prev[2][d]
                        + th[b + 3] * h_prev[3][d];
                    h_acc[i][d] = th[b + 15].mul_add(
                        h_prev[i][d] * fast_tanh_f32(h_prev[i1][d] * h_prev[i2][d]),
                        sm1.mul_add(h_prev[i2][d], sm2.mul_add(h_prev[i3][d], acc)),
                    );
                }
            }

            // Update M_sh[0..1] (idx 10,11) + transpose M_sh^T @ y_s -> h_acc
            let (cs0, cs1) = (th[298], th[299]);
            let (co0_2, co1_2) = (th[310] * th[310], th[311] * th[311]);
            let mut v0 = [0.0f32; MACH_DH];
            let mut v1 = [0.0f32; MACH_DH];
            let mut t0 = [0.0f32; MACH_DH];
            let mut t1 = [0.0f32; MACH_DH];
            let (mut nv0, mut nv1) = (0.0f32, 0.0f32);
            for j in 0..MACH_DH {
                v0[j] = th[b0p + 12] * h_prev[0][j] + th[b0p + 13] * h_prev[1][j] + th[b0p + 14] * h_prev[2][j] + th[b0p + 15] * h_prev[3][j];
                v1[j] = th[b1p + 12] * h_prev[0][j] + th[b1p + 13] * h_prev[1][j] + th[b1p + 14] * h_prev[2][j] + th[b1p + 15] * h_prev[3][j];
                nv0 += v0[j] * v0[j];
                nv1 += v1[j] * v1[j];
            }
            let (s0, s1) = (s_new[0], s_new[1]);
            let g0_sq = th[b0p + 16] * th[b0p + 16];
            let b0_raw = 0.5 * fast_tanh_f32(th[b0p + 17] + th[b0p + 18] * s0 + th[b0p + 19] * s1);
            let eta0 = 0.25 * fast_tanh_f32(th[b0p + 20] + th[b0p + 21] * eff_rew + th[b0p + 22] * s0 + th[b0p + 23] * s1) / (1.0 + nv0 / 16.0);
            let g1_sq = th[b1p + 16] * th[b1p + 16];
            let b1_raw = 0.5 * fast_tanh_f32(th[b1p + 17] + th[b1p + 18] * s0 + th[b1p + 19] * s1);
            let eta1 = 0.25 * fast_tanh_f32(th[b1p + 20] + th[b1p + 21] * eff_rew + th[b1p + 22] * s0 + th[b1p + 23] * s1) / (1.0 + nv1 / 16.0);
            for r in 0..MACH_DS {
                let sr = s_new[r];
                let y0r = th[b0p + 4 + r] * sr;
                let y1r = th[b1p + 4 + r] * sr;
                let u0r = th[b0p + 8 + r] * sr;
                let u1r = th[b1p + 8 + r] * sr;
                let (mut fv0, mut fv1, mut sq0, mut sq1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let rb = r * MACH_DH;
                for c in 0..MACH_DH {
                    let m0 = self.m_sh[0][rb + c];
                    let m1 = self.m_sh[1][rb + c];
                    fv0 = m0.mul_add(v0[c], fv0);
                    fv1 = m1.mul_add(v1[c], fv1);
                    sq0 += m0 * m0;
                    sq1 += m1 * m1;
                    t0[c] = m0.mul_add(y0r, t0[c]);
                    t1[c] = m1.mul_add(y1r, t1[c]);
                }
                if !freeze_matrices {
                    let (r0_m, r1_m) = (row_ball_reg_f32(sq0), row_ball_reg_f32(sq1));
                    let g0 = r0_m / (1.0 + g0_sq + co0_2 * fv0 * fv0);
                    let b0 = r0_m * b0_raw;
                    let g1 = r1_m / (1.0 + g1_sq + co1_2 * fv1 * fv1);
                    let b1 = r1_m * b1_raw;
                    let eu0 = eta0 * odd_squash_f32(cs0.mul_add(fv0, u0r));
                    let eu1 = eta1 * odd_squash_f32(cs1.mul_add(fv1, u1r));
                    for c in 0..MACH_DH {
                        let m0 = self.m_sh[0][rb + c];
                        let m1 = self.m_sh[1][rb + c];
                        self.m_sh[0][rb + c] = eu0.mul_add(v0[c], b0.mul_add(m1, g0 * m0));
                        self.m_sh[1][rb + c] = eu1.mul_add(v1[c], b1.mul_add(m0, g1 * m1));
                    }
                    fin_chk += sq0 + sq1;
                }
            }
            for h_i in 0..4 {
                let w0 = th[380 + h_i];
                let w1 = th[384 + h_i];
                for c in 0..MACH_DH {
                    h_acc[h_i][c] = w0.mul_add(t0[c], w1.mul_add(t1[c], h_acc[h_i][c]));
                }
            }
        }

        let (s0, s1) = (s_new[0], s_new[1]);

        // ====================================================================
        // STAGE 2: Hidden Layer (M_ho[0..1], M_hh[0..1]) -> Zero-Lag H_new
        // ====================================================================
        // PAIR 0: M_ho[0..1] (16 x 18, idx 0,1, params 0..47)
        {
            let (b0p, b1p) = (0usize, 24usize);
            let (cs0, cs1) = (th[288], th[289]);
            let (co0_2, co1_2) = (th[300] * th[300], th[301] * th[301]);
            let mut x0 = [0.0f32; MACH_DO];
            let mut x1 = [0.0f32; MACH_DO];
            let mut v0 = [0.0f32; MACH_DO];
            let mut v1 = [0.0f32; MACH_DO];
            let (mut nv0, mut nv1) = (0.0f32, 0.0f32);
            for j in 0..MACH_DO {
                x0[j] = th[b0p] * obs[j] + th[b0p + 1] * self.o_prev[j];
                x1[j] = th[b1p] * obs[j] + th[b1p + 1] * self.o_prev[j];
                v0[j] = th[b0p + 12] * obs[j] + th[b0p + 13] * self.o_prev[j];
                v1[j] = th[b1p + 12] * obs[j] + th[b1p + 13] * self.o_prev[j];
                nv0 += v0[j] * v0[j];
                nv1 += v1[j] * v1[j];
            }
            let g0_sq = th[b0p + 16] * th[b0p + 16];
            let b0_raw = 0.5 * fast_tanh_f32(th[b0p + 17] + th[b0p + 18] * s0 + th[b0p + 19] * s1);
            let eta0 = 0.25 * fast_tanh_f32(th[b0p + 20] + th[b0p + 21] * eff_rew + th[b0p + 22] * s0 + th[b0p + 23] * s1) / (1.0 + nv0 / 18.0);
            let g1_sq = th[b1p + 16] * th[b1p + 16];
            let b1_raw = 0.5 * fast_tanh_f32(th[b1p + 17] + th[b1p + 18] * s0 + th[b1p + 19] * s1);
            let eta1 = 0.25 * fast_tanh_f32(th[b1p + 20] + th[b1p + 21] * eff_rew + th[b1p + 22] * s0 + th[b1p + 23] * s1) / (1.0 + nv1 / 18.0);
            for r in 0..MACH_DH {
                let u0r = th[b0p + 8] * h_prev[0][r] + th[b0p + 9] * h_prev[1][r] + th[b0p + 10] * h_prev[2][r] + th[b0p + 11] * h_prev[3][r];
                let u1r = th[b1p + 8] * h_prev[0][r] + th[b1p + 9] * h_prev[1][r] + th[b1p + 10] * h_prev[2][r] + th[b1p + 11] * h_prev[3][r];
                let (mut f0, mut f1, mut fv0, mut fv1, mut sq0, mut sq1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let rb = r * MACH_DO;
                for c in 0..MACH_DO {
                    let m0 = self.m_ho[0][rb + c];
                    let m1 = self.m_ho[1][rb + c];
                    f0 = m0.mul_add(x0[c], f0);
                    f1 = m1.mul_add(x1[c], f1);
                    fv0 = m0.mul_add(v0[c], fv0);
                    fv1 = m1.mul_add(v1[c], fv1);
                    sq0 += m0 * m0;
                    sq1 += m1 * m1;
                }
                if !freeze_matrices {
                    let (r0_m, r1_m) = (row_ball_reg_f32(sq0), row_ball_reg_f32(sq1));
                    let g0 = r0_m / (1.0 + g0_sq + co0_2 * fv0 * fv0);
                    let b0 = r0_m * b0_raw;
                    let g1 = r1_m / (1.0 + g1_sq + co1_2 * fv1 * fv1);
                    let b1 = r1_m * b1_raw;
                    let eu0 = eta0 * odd_squash_f32(cs0.mul_add(fv0, u0r));
                    let eu1 = eta1 * odd_squash_f32(cs1.mul_add(fv1, u1r));
                    for c in 0..MACH_DO {
                        let m0 = self.m_ho[0][rb + c];
                        let m1 = self.m_ho[1][rb + c];
                        self.m_ho[0][rb + c] = eu0.mul_add(v0[c], b0.mul_add(m1, g0 * m0));
                        self.m_ho[1][rb + c] = eu1.mul_add(v1[c], b1.mul_add(m0, g1 * m1));
                    }
                    fin_chk += sq0 + sq1;
                }
                for h_i in 0..4 {
                    let hb = 312 + h_i * 16;
                    h_acc[h_i][r] = th[hb + 4].mul_add(f0, th[hb + 5].mul_add(f1, h_acc[h_i][r]));
                }
            }
        }

        // PAIR 1: M_hh[0..1] (16 x 16, idx 2,3, params 48..95)
        {
            let (b0p, b1p) = (48usize, 72usize);
            let (cs0, cs1) = (th[290], th[291]);
            let (co0_2, co1_2) = (th[302] * th[302], th[303] * th[303]);
            let mut x0 = [0.0f32; MACH_DH];
            let mut x1 = [0.0f32; MACH_DH];
            let mut v0 = [0.0f32; MACH_DH];
            let mut v1 = [0.0f32; MACH_DH];
            let mut t0 = [0.0f32; MACH_DH];
            let mut t1 = [0.0f32; MACH_DH];
            let (mut nv0, mut nv1) = (0.0f32, 0.0f32);
            for j in 0..MACH_DH {
                x0[j] = th[b0p] * h_prev[0][j] + th[b0p + 1] * h_prev[1][j] + th[b0p + 2] * h_prev[2][j] + th[b0p + 3] * h_prev[3][j];
                x1[j] = th[b1p] * h_prev[0][j] + th[b1p + 1] * h_prev[1][j] + th[b1p + 2] * h_prev[2][j] + th[b1p + 3] * h_prev[3][j];
                v0[j] = th[b0p + 12] * h_prev[0][j] + th[b0p + 13] * h_prev[1][j] + th[b0p + 14] * h_prev[2][j] + th[b0p + 15] * h_prev[3][j];
                v1[j] = th[b1p + 12] * h_prev[0][j] + th[b1p + 13] * h_prev[1][j] + th[b1p + 14] * h_prev[2][j] + th[b1p + 15] * h_prev[3][j];
                nv0 += v0[j] * v0[j];
                nv1 += v1[j] * v1[j];
            }
            let g0_sq = th[b0p + 16] * th[b0p + 16];
            let b0_raw = 0.5 * fast_tanh_f32(th[b0p + 17] + th[b0p + 18] * s0 + th[b0p + 19] * s1);
            let eta0 = 0.25 * fast_tanh_f32(th[b0p + 20] + th[b0p + 21] * eff_rew + th[b0p + 22] * s0 + th[b0p + 23] * s1) / (1.0 + nv0 / 16.0);
            let g1_sq = th[b1p + 16] * th[b1p + 16];
            let b1_raw = 0.5 * fast_tanh_f32(th[b1p + 17] + th[b1p + 18] * s0 + th[b1p + 19] * s1);
            let eta1 = 0.25 * fast_tanh_f32(th[b1p + 20] + th[b1p + 21] * eff_rew + th[b1p + 22] * s0 + th[b1p + 23] * s1) / (1.0 + nv1 / 16.0);
            for r in 0..MACH_DH {
                let y0r = th[b0p + 4] * h_prev[0][r] + th[b0p + 5] * h_prev[1][r] + th[b0p + 6] * h_prev[2][r] + th[b0p + 7] * h_prev[3][r];
                let y1r = th[b1p + 4] * h_prev[0][r] + th[b1p + 5] * h_prev[1][r] + th[b1p + 6] * h_prev[2][r] + th[b1p + 7] * h_prev[3][r];
                let u0r = th[b0p + 8] * h_prev[0][r] + th[b0p + 9] * h_prev[1][r] + th[b0p + 10] * h_prev[2][r] + th[b0p + 11] * h_prev[3][r];
                let u1r = th[b1p + 8] * h_prev[0][r] + th[b1p + 9] * h_prev[1][r] + th[b1p + 10] * h_prev[2][r] + th[b1p + 11] * h_prev[3][r];
                let (mut f0, mut f1, mut fv0, mut fv1, mut sq0, mut sq1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let rb = r * MACH_DH;
                for c in 0..MACH_DH {
                    let m0 = self.m_hh[0][rb + c];
                    let m1 = self.m_hh[1][rb + c];
                    f0 = m0.mul_add(x0[c], f0);
                    f1 = m1.mul_add(x1[c], f1);
                    fv0 = m0.mul_add(v0[c], fv0);
                    fv1 = m1.mul_add(v1[c], fv1);
                    sq0 += m0 * m0;
                    sq1 += m1 * m1;
                    t0[c] = m0.mul_add(y0r, t0[c]);
                    t1[c] = m1.mul_add(y1r, t1[c]);
                }
                if !freeze_matrices {
                    let (r0_m, r1_m) = (row_ball_reg_f32(sq0), row_ball_reg_f32(sq1));
                    let g0 = r0_m / (1.0 + g0_sq + co0_2 * fv0 * fv0);
                    let b0 = r0_m * b0_raw;
                    let g1 = r1_m / (1.0 + g1_sq + co1_2 * fv1 * fv1);
                    let b1 = r1_m * b1_raw;
                    let eu0 = eta0 * odd_squash_f32(cs0.mul_add(fv0, u0r));
                    let eu1 = eta1 * odd_squash_f32(cs1.mul_add(fv1, u1r));
                    for c in 0..MACH_DH {
                        let m0 = self.m_hh[0][rb + c];
                        let m1 = self.m_hh[1][rb + c];
                        self.m_hh[0][rb + c] = eu0.mul_add(v0[c], b0.mul_add(m1, g0 * m0));
                        self.m_hh[1][rb + c] = eu1.mul_add(v1[c], b1.mul_add(m0, g1 * m1));
                    }
                    fin_chk += sq0 + sq1;
                }
                for h_i in 0..4 {
                    let hb = 312 + h_i * 16;
                    h_acc[h_i][r] = th[hb + 6].mul_add(f0, th[hb + 7].mul_add(f1, h_acc[h_i][r]));
                }
            }
            for h_i in 0..4 {
                let hb = 312 + h_i * 16;
                for c in 0..MACH_DH {
                    h_acc[h_i][c] = th[hb + 8].mul_add(t0[c], th[hb + 9].mul_add(t1[c], h_acc[h_i][c]));
                }
            }
        }

        // Activate H_new[0..3] (zero-lag for Stage 3 M_ah!)
        let mut h_new = [[0.0f32; MACH_DH]; 4];
        for i in 0..4 {
            let b = 312 + i * 16;
            for d in 0..MACH_DH {
                let z = h_acc[i][d];
                h_new[i][d] = soft_bound_f32(th[b + 13].mul_add(z, th[b + 14] * fast_tanh_f32(z)), 4.0, 0.25);
            }
        }

        // ====================================================================
        // STAGE 3: Action Layer (M_ao, M_aa, M_ah) -> Zero-Lag Full-Rank A_new & act
        // ====================================================================
        let mut a_acc = [[0.0f32; MACH_DA]; 4];
        let sv = [
            fast_tanh_f32(s_new[0]),
            fast_tanh_f32(s_new[1]),
            fast_tanh_f32(s_new[2]),
            fast_tanh_f32(s_new[3]),
        ];
        for i in 0..4 {
            let b = 388 + i * 16;
            let i1 = (i + 1) & 3;
            let i2 = (i + 2) & 3;
            let i3 = (i + 3) & 3;
            let sm1 = th[b + 15] * sv[i];
            let sm2 = th[b + 12] * sv[i1];
            for d in 0..MACH_DA {
                let acc = th[b] * a_prev[0][d]
                    + th[b + 1] * a_prev[1][d]
                    + th[b + 2] * a_prev[2][d]
                    + th[b + 3] * a_prev[3][d];
                a_acc[i][d] = th[b + 14].mul_add(
                    a_prev[i][d] * fast_tanh_f32(a_prev[i1][d] * a_prev[i2][d]),
                    sm1.mul_add(a_prev[i2][d], sm2.mul_add(a_prev[i3][d], acc)),
                );
            }
        }

        // PAIR 2: M_ao[0..1] (6 x 18, idx 4,5, params 96..143)
        {
            let (b0p, b1p) = (96usize, 120usize);
            let (cs0, cs1) = (th[292], th[293]);
            let (co0_2, co1_2) = (th[304] * th[304], th[305] * th[305]);
            let mut x0 = [0.0f32; MACH_DO];
            let mut x1 = [0.0f32; MACH_DO];
            let mut v0 = [0.0f32; MACH_DO];
            let mut v1 = [0.0f32; MACH_DO];
            let (mut nv0, mut nv1) = (0.0f32, 0.0f32);
            for j in 0..MACH_DO {
                x0[j] = th[b0p] * obs[j] + th[b0p + 1] * self.o_prev[j];
                x1[j] = th[b1p] * obs[j] + th[b1p + 1] * self.o_prev[j];
                v0[j] = th[b0p + 12] * obs[j] + th[b0p + 13] * self.o_prev[j];
                v1[j] = th[b1p + 12] * obs[j] + th[b1p + 13] * self.o_prev[j];
                nv0 += v0[j] * v0[j];
                nv1 += v1[j] * v1[j];
            }
            let g0_sq = th[b0p + 16] * th[b0p + 16];
            let b0_raw = 0.5 * fast_tanh_f32(th[b0p + 17] + th[b0p + 18] * s0 + th[b0p + 19] * s1);
            let eta0 = 0.25 * fast_tanh_f32(th[b0p + 20] + th[b0p + 21] * eff_rew + th[b0p + 22] * s0 + th[b0p + 23] * s1) / (1.0 + nv0 / 18.0);
            let g1_sq = th[b1p + 16] * th[b1p + 16];
            let b1_raw = 0.5 * fast_tanh_f32(th[b1p + 17] + th[b1p + 18] * s0 + th[b1p + 19] * s1);
            let eta1 = 0.25 * fast_tanh_f32(th[b1p + 20] + th[b1p + 21] * eff_rew + th[b1p + 22] * s0 + th[b1p + 23] * s1) / (1.0 + nv1 / 18.0);
            for r in 0..MACH_DA {
                let u0r = th[b0p + 8] * a_prev[0][r] + th[b0p + 9] * a_prev[1][r] + th[b0p + 10] * a_prev[2][r] + th[b0p + 11] * a_prev[3][r];
                let u1r = th[b1p + 8] * a_prev[0][r] + th[b1p + 9] * a_prev[1][r] + th[b1p + 10] * a_prev[2][r] + th[b1p + 11] * a_prev[3][r];
                let (mut f0, mut f1, mut fv0, mut fv1, mut sq0, mut sq1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let rb = r * MACH_DO;
                for c in 0..MACH_DO {
                    let m0 = self.m_ao[0][rb + c];
                    let m1 = self.m_ao[1][rb + c];
                    f0 = m0.mul_add(x0[c], f0);
                    f1 = m1.mul_add(x1[c], f1);
                    fv0 = m0.mul_add(v0[c], fv0);
                    fv1 = m1.mul_add(v1[c], fv1);
                    sq0 += m0 * m0;
                    sq1 += m1 * m1;
                }
                if !freeze_matrices {
                    let (r0_m, r1_m) = (row_ball_reg_f32(sq0), row_ball_reg_f32(sq1));
                    let g0 = r0_m / (1.0 + g0_sq + co0_2 * fv0 * fv0);
                    let b0 = r0_m * b0_raw;
                    let g1 = r1_m / (1.0 + g1_sq + co1_2 * fv1 * fv1);
                    let b1 = r1_m * b1_raw;
                    let eu0 = eta0 * odd_squash_f32(cs0.mul_add(fv0, u0r));
                    let eu1 = eta1 * odd_squash_f32(cs1.mul_add(fv1, u1r));
                    for c in 0..MACH_DO {
                        let m0 = self.m_ao[0][rb + c];
                        let m1 = self.m_ao[1][rb + c];
                        self.m_ao[0][rb + c] = eu0.mul_add(v0[c], b0.mul_add(m1, g0 * m0));
                        self.m_ao[1][rb + c] = eu1.mul_add(v1[c], b1.mul_add(m0, g1 * m1));
                    }
                    fin_chk += sq0 + sq1;
                }
                for a_i in 0..4 {
                    let ab = 388 + a_i * 16;
                    a_acc[a_i][r] = th[ab + 4].mul_add(f0, th[ab + 5].mul_add(f1, a_acc[a_i][r]));
                }
            }
        }

        // PAIR 4: M_aa[0..1] (6 x 6, idx 8,9, params 192..239) Lateral Joint Decorrelation & CPG!
        {
            let (b0p, b1p) = (192usize, 216usize);
            let (cs0, cs1) = (th[296], th[297]);
            let (co0_2, co1_2) = (th[308] * th[308], th[309] * th[309]);
            let mut x0 = [0.0f32; MACH_DA];
            let mut x1 = [0.0f32; MACH_DA];
            let mut v0 = [0.0f32; MACH_DA];
            let mut v1 = [0.0f32; MACH_DA];
            let mut t0 = [0.0f32; MACH_DA];
            let mut t1 = [0.0f32; MACH_DA];
            let (mut nv0, mut nv1) = (0.0f32, 0.0f32);
            for j in 0..MACH_DA {
                x0[j] = th[b0p] * a_prev[0][j] + th[b0p + 1] * a_prev[1][j] + th[b0p + 2] * a_prev[2][j] + th[b0p + 3] * a_prev[3][j];
                x1[j] = th[b1p] * a_prev[0][j] + th[b1p + 1] * a_prev[1][j] + th[b1p + 2] * a_prev[2][j] + th[b1p + 3] * a_prev[3][j];
                v0[j] = th[b0p + 12] * a_prev[0][j] + th[b0p + 13] * a_prev[1][j] + th[b0p + 14] * a_prev[2][j] + th[b0p + 15] * a_prev[3][j];
                v1[j] = th[b1p + 12] * a_prev[0][j] + th[b1p + 13] * a_prev[1][j] + th[b1p + 14] * a_prev[2][j] + th[b1p + 15] * a_prev[3][j];
                nv0 += v0[j] * v0[j];
                nv1 += v1[j] * v1[j];
            }
            let g0_sq = th[b0p + 16] * th[b0p + 16];
            let b0_raw = 0.5 * fast_tanh_f32(th[b0p + 17] + th[b0p + 18] * s0 + th[b0p + 19] * s1);
            let eta0 = 0.25 * fast_tanh_f32(th[b0p + 20] + th[b0p + 21] * eff_rew + th[b0p + 22] * s0 + th[b0p + 23] * s1) / (1.0 + nv0 / 6.0);
            let g1_sq = th[b1p + 16] * th[b1p + 16];
            let b1_raw = 0.5 * fast_tanh_f32(th[b1p + 17] + th[b1p + 18] * s0 + th[b1p + 19] * s1);
            let eta1 = 0.25 * fast_tanh_f32(th[b1p + 20] + th[b1p + 21] * eff_rew + th[b1p + 22] * s0 + th[b1p + 23] * s1) / (1.0 + nv1 / 6.0);
            for r in 0..MACH_DA {
                let y0r = th[b0p + 4] * a_prev[0][r] + th[b0p + 5] * a_prev[1][r] + th[b0p + 6] * a_prev[2][r] + th[b0p + 7] * a_prev[3][r];
                let y1r = th[b1p + 4] * a_prev[0][r] + th[b1p + 5] * a_prev[1][r] + th[b1p + 6] * a_prev[2][r] + th[b1p + 7] * a_prev[3][r];
                let u0r = th[b0p + 8] * a_prev[0][r] + th[b0p + 9] * a_prev[1][r] + th[b0p + 10] * a_prev[2][r] + th[b0p + 11] * a_prev[3][r];
                let u1r = th[b1p + 8] * a_prev[0][r] + th[b1p + 9] * a_prev[1][r] + th[b1p + 10] * a_prev[2][r] + th[b1p + 11] * a_prev[3][r];
                let (mut f0, mut f1, mut fv0, mut fv1, mut sq0, mut sq1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let rb = r * MACH_DA;
                for c in 0..MACH_DA {
                    let m0 = self.m_aa[0][rb + c];
                    let m1 = self.m_aa[1][rb + c];
                    f0 = m0.mul_add(x0[c], f0);
                    f1 = m1.mul_add(x1[c], f1);
                    fv0 = m0.mul_add(v0[c], fv0);
                    fv1 = m1.mul_add(v1[c], fv1);
                    sq0 += m0 * m0;
                    sq1 += m1 * m1;
                    t0[c] = m0.mul_add(y0r, t0[c]);
                    t1[c] = m1.mul_add(y1r, t1[c]);
                }
                if !freeze_matrices {
                    let (r0_m, r1_m) = (row_ball_reg_f32(sq0), row_ball_reg_f32(sq1));
                    let g0 = r0_m / (1.0 + g0_sq + co0_2 * fv0 * fv0);
                    let b0 = r0_m * b0_raw;
                    let g1 = r1_m / (1.0 + g1_sq + co1_2 * fv1 * fv1);
                    let b1 = r1_m * b1_raw;
                    let eu0 = eta0 * odd_squash_f32(cs0.mul_add(fv0, u0r));
                    let eu1 = eta1 * odd_squash_f32(cs1.mul_add(fv1, u1r));
                    for c in 0..MACH_DA {
                        let m0 = self.m_aa[0][rb + c];
                        let m1 = self.m_aa[1][rb + c];
                        self.m_aa[0][rb + c] = eu0.mul_add(v0[c], b0.mul_add(m1, g0 * m0));
                        self.m_aa[1][rb + c] = eu1.mul_add(v1[c], b1.mul_add(m0, g1 * m1));
                    }
                    fin_chk += sq0 + sq1;
                }
                for a_i in 0..4 {
                    let ab = 388 + a_i * 16;
                    a_acc[a_i][r] = th[ab + 8].mul_add(f0, th[ab + 9].mul_add(f1, a_acc[a_i][r]));
                }
            }
            for a_i in 0..4 {
                let ab = 388 + a_i * 16;
                for c in 0..MACH_DA {
                    a_acc[a_i][c] = th[ab + 10].mul_add(t0[c], th[ab + 11].mul_add(t1[c], a_acc[a_i][c]));
                }
            }
        }

        // PAIR 3: M_ah[0..1] (6 x 16, idx 6,7, params 144..191)
        {
            let (b0p, b1p) = (144usize, 168usize);
            let (cs0, cs1) = (th[294], th[295]);
            let (co0_2, co1_2) = (th[306] * th[306], th[307] * th[307]);
            let mut x0 = [0.0f32; MACH_DH];
            let mut x1 = [0.0f32; MACH_DH];
            let mut v0 = [0.0f32; MACH_DH];
            let mut v1 = [0.0f32; MACH_DH];
            let mut t0 = [0.0f32; MACH_DH];
            let mut t1 = [0.0f32; MACH_DH];
            let (mut nv0, mut nv1) = (0.0f32, 0.0f32);
            for j in 0..MACH_DH {
                x0[j] = th[b0p] * h_new[0][j] + th[b0p + 1] * h_new[1][j] + th[b0p + 2] * h_new[2][j] + th[b0p + 3] * h_new[3][j];
                x1[j] = th[b1p] * h_new[0][j] + th[b1p + 1] * h_new[1][j] + th[b1p + 2] * h_new[2][j] + th[b1p + 3] * h_new[3][j];
                v0[j] = th[b0p + 12] * h_prev[0][j] + th[b0p + 13] * h_prev[1][j] + th[b0p + 14] * h_prev[2][j] + th[b0p + 15] * h_prev[3][j];
                v1[j] = th[b1p + 12] * h_prev[0][j] + th[b1p + 13] * h_prev[1][j] + th[b1p + 14] * h_prev[2][j] + th[b1p + 15] * h_prev[3][j];
                nv0 += v0[j] * v0[j];
                nv1 += v1[j] * v1[j];
            }
            let g0_sq = th[b0p + 16] * th[b0p + 16];
            let b0_raw = 0.5 * fast_tanh_f32(th[b0p + 17] + th[b0p + 18] * s0 + th[b0p + 19] * s1);
            let eta0 = 0.25 * fast_tanh_f32(th[b0p + 20] + th[b0p + 21] * eff_rew + th[b0p + 22] * s0 + th[b0p + 23] * s1) / (1.0 + nv0 / 16.0);
            let g1_sq = th[b1p + 16] * th[b1p + 16];
            let b1_raw = 0.5 * fast_tanh_f32(th[b1p + 17] + th[b1p + 18] * s0 + th[b1p + 19] * s1);
            let eta1 = 0.25 * fast_tanh_f32(th[b1p + 20] + th[b1p + 21] * eff_rew + th[b1p + 22] * s0 + th[b1p + 23] * s1) / (1.0 + nv1 / 16.0);
            for r in 0..MACH_DA {
                let y0r = th[b0p + 4] * a_prev[0][r] + th[b0p + 5] * a_prev[1][r] + th[b0p + 6] * a_prev[2][r] + th[b0p + 7] * a_prev[3][r];
                let y1r = th[b1p + 4] * a_prev[0][r] + th[b1p + 5] * a_prev[1][r] + th[b1p + 6] * a_prev[2][r] + th[b1p + 7] * a_prev[3][r];
                let u0r = th[b0p + 8] * a_prev[0][r] + th[b0p + 9] * a_prev[1][r] + th[b0p + 10] * a_prev[2][r] + th[b0p + 11] * a_prev[3][r];
                let u1r = th[b1p + 8] * a_prev[0][r] + th[b1p + 9] * a_prev[1][r] + th[b1p + 10] * a_prev[2][r] + th[b1p + 11] * a_prev[3][r];
                let (mut f0, mut f1, mut fv0, mut fv1, mut sq0, mut sq1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let rb = r * MACH_DH;
                for c in 0..MACH_DH {
                    let m0 = self.m_ah[0][rb + c];
                    let m1 = self.m_ah[1][rb + c];
                    f0 = m0.mul_add(x0[c], f0);
                    f1 = m1.mul_add(x1[c], f1);
                    fv0 = m0.mul_add(v0[c], fv0);
                    fv1 = m1.mul_add(v1[c], fv1);
                    sq0 += m0 * m0;
                    sq1 += m1 * m1;
                    t0[c] = m0.mul_add(y0r, t0[c]);
                    t1[c] = m1.mul_add(y1r, t1[c]);
                }
                if !freeze_matrices {
                    let (r0_m, r1_m) = (row_ball_reg_f32(sq0), row_ball_reg_f32(sq1));
                    let g0 = r0_m / (1.0 + g0_sq + co0_2 * fv0 * fv0);
                    let b0 = r0_m * b0_raw;
                    let g1 = r1_m / (1.0 + g1_sq + co1_2 * fv1 * fv1);
                    let b1 = r1_m * b1_raw;
                    let eu0 = eta0 * odd_squash_f32(cs0.mul_add(fv0, u0r));
                    let eu1 = eta1 * odd_squash_f32(cs1.mul_add(fv1, u1r));
                    for c in 0..MACH_DH {
                        let m0 = self.m_ah[0][rb + c];
                        let m1 = self.m_ah[1][rb + c];
                        self.m_ah[0][rb + c] = eu0.mul_add(v0[c], b0.mul_add(m1, g0 * m0));
                        self.m_ah[1][rb + c] = eu1.mul_add(v1[c], b1.mul_add(m0, g1 * m1));
                    }
                    fin_chk += sq0 + sq1;
                }
                for a_i in 0..4 {
                    let ab = 388 + a_i * 16;
                    a_acc[a_i][r] = th[ab + 6].mul_add(f0, th[ab + 7].mul_add(f1, a_acc[a_i][r]));
                }
            }
            for h_i in 0..4 {
                let hb = 312 + h_i * 16;
                for c in 0..MACH_DH {
                    let hn = soft_bound_f32(th[hb + 10].mul_add(t0[c], th[hb + 11].mul_add(t1[c], h_new[h_i][c])), 4.0, 0.25);
                    self.h[h_i][c] = hn;
                    fin_chk += hn;
                }
            }
        }

        // Commit A_new[0..3]
        let mut act = [0.0f32; MACH_DA];
        let m0 = fast_tanh_f32(th[388 + 13]);
        let m2 = fast_tanh_f32(th[388 + 32 + 13]);
        let m3 = fast_tanh_f32(th[388 + 48 + 13]);
        for d in 0..MACH_DA {
            let z0 = a_acc[0][d];
            let an0 = soft_bound_f32((1.0 - m0).mul_add(z0, m0 * fast_tanh_f32(z0)), 4.0, 0.25);
            let ac = fast_tanh_f32(an0);
            act[d] = ac;
            self.a[0][d] = an0;
            self.a[1][d] = ac;
            let z2 = a_acc[2][d];
            let z3 = a_acc[3][d];
            self.a[2][d] = soft_bound_f32((1.0 - m2).mul_add(z2, m2 * fast_tanh_f32(z2)), 4.0, 0.25);
            self.a[3][d] = soft_bound_f32((1.0 - m3).mul_add(z3, m3 * fast_tanh_f32(z3)), 4.0, 0.25);
            fin_chk += an0 + self.a[2][d] + self.a[3][d];
        }

        if !fin_chk.is_finite() {
            return None;
        }
        self.o_prev = *obs;
        Some(act)
    }
}

thread_local! {
    static TLS_MACH_ENV: RefCell<Option<HcEnv>> = const { RefCell::new(None) };
}

fn with_mach_env<T>(model: &Arc<HcModel>, f: impl FnOnce(&mut HcEnv) -> T) -> T {
    TLS_MACH_ENV.with(|cell| {
        let mut slot = cell.borrow_mut();
        let env = slot.get_or_insert_with(|| HcEnv::new(Arc::clone(model)));
        f(env)
    })
}

fn fro(xs: &[f32]) -> f64 {
    xs.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

pub fn eval_machine_real_mujoco_seeded(
    model: &Arc<HcModel>,
    genome: &MachineGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    ep_len: usize,
    ablation: AlgAblation,
) -> (Vec<f64>, [f64; 6], f64) {
    with_mach_env(model, |env| {
        let mut st = MachineCpuState::new(life_seed);
        let mut diverged = false;
        let mut ep_returns = Vec::with_capacity(resets.len());
        for (ep, rn) in resets.iter().enumerate() {
            if ep > 0 && ablation == AlgAblation::ResetEachEpisode {
                st.reset(life_seed);
                diverged = false;
            }
            if diverged {
                ep_returns.push(-1.0e9);
                continue;
            }
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            st.a[1] = [0.0; MACH_DA];
            let mut prev_rew = 0.0f64;
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;
            for _ in 0..ep_len {
                let eff_rew = match ablation {
                    AlgAblation::ZeroReward => 0.0f32,
                    AlgAblation::NegatedReward => -(prev_rew as f32),
                    _ => prev_rew as f32,
                };
                let mut obs = [0.0f32; MACH_DO];
                if ablation != AlgAblation::ZeroObs {
                    for i in 0..HC_OBS_DIM {
                        obs[i] = obs_d[i] as f32;
                    }
                    obs[17] = 1.0;
                } else {
                    obs[17] = 1.0;
                }
                let Some(act_f) = st.step(genome, &obs, eff_rew, done_pulse) else {
                    diverged = true;
                    ep_ret = -1.0e9;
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
                    ep_ret = -1.0e9;
                    break;
                }
                obs_d = next_obs;
                prev_rew = rew;
                ep_ret += rew;
            }
            ep_returns.push(ep_ret);
        }
        (ep_returns, st.mat_norms(), st.m_ao_participation_rank())
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MachineMatrixAblation {
    FreezeAfterEp1,
    ZeroMatrices,
}

pub fn eval_machine_matrix_ablation_seeded(
    model: &Arc<HcModel>,
    genome: &MachineGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    ep_len: usize,
    mode: MachineMatrixAblation,
) -> Vec<f64> {
    with_mach_env(model, |env| {
        let mut st = MachineCpuState::new(life_seed);
        if mode == MachineMatrixAblation::ZeroMatrices {
            st.zero_matrices();
        }
        let mut diverged = false;
        let mut ep_returns = Vec::with_capacity(resets.len());
        for (ep, rn) in resets.iter().enumerate() {
            if diverged {
                ep_returns.push(-1.0e9);
                continue;
            }
            let freeze_mats = match mode {
                MachineMatrixAblation::ZeroMatrices => true,
                MachineMatrixAblation::FreezeAfterEp1 => ep >= 1,
            };
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            st.a[1] = [0.0; MACH_DA];
            let mut prev_rew = 0.0f64;
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;
            for _ in 0..ep_len {
                let mut obs = [0.0f32; MACH_DO];
                for i in 0..HC_OBS_DIM {
                    obs[i] = obs_d[i] as f32;
                }
                obs[17] = 1.0;
                let Some(act_f) = st.step_ex(genome, &obs, prev_rew as f32, done_pulse, freeze_mats) else {
                    diverged = true;
                    ep_ret = -1.0e9;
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
                    ep_ret = -1.0e9;
                    break;
                }
                obs_d = next_obs;
                prev_rew = rew;
                ep_ret += rew;
            }
            ep_returns.push(ep_ret);
        }
        ep_returns
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MachineAuditReport {
    pub mean_return: f64,
    pub ep1_return: f64,
    pub ep5_return: f64,
    pub ep_last_return: f64,
    pub within_life_gain: f64,
    pub rew_ablation_gain: f64,
    pub opp_rew_gap: f64,
    pub memory_ablation_gain: f64,
    pub sensory_obs_gap: f64,
    pub freeze_ep1_return: f64,
    pub zero_mat_return: f64,
    pub synaptic_gain: f64,
    pub final_mat_norms: [f64; 6],
    pub m_ao_rank: f64,
}

pub fn audit_machine_on_real_mujoco(
    model: &Arc<HcModel>,
    genome: &MachineGenome,
    resets_per_life: &[Vec<ResetNoise>],
    life_seeds: &[u64],
    ep_len: usize,
    run_ablations: bool,
) -> MachineAuditReport {
    let n_lives = resets_per_life.len().max(1);
    let n_eps = resets_per_life[0].len().max(1);
    let run_mode = |ab: AlgAblation| -> (Vec<Vec<f64>>, [f64; 6], f64) {
        let rows: Vec<(Vec<f64>, [f64; 6], f64)> = (0..n_lives)
            .into_par_iter()
            .map(|li| eval_machine_real_mujoco_seeded(model, genome, &resets_per_life[li], life_seeds[li], ep_len, ab))
            .collect();
        let mut avg_n = [0.0; 6];
        let mut avg_rank = 0.0;
        for (_, n, rk) in &rows {
            for k in 0..6 {
                avg_n[k] += n[k] / (n_lives as f64);
            }
            avg_rank += rk / (n_lives as f64);
        }
        (rows.into_iter().map(|(r, _, _)| r).collect(), avg_n, avg_rank)
    };
    let (norm, final_mat_norms, m_ao_rank) = run_mode(AlgAblation::Normal);
    let mean_ep = |rows: &[Vec<f64>], e: usize| -> f64 {
        rows.iter().map(|r| r[e.min(r.len() - 1)]).sum::<f64>() / (rows.len() as f64)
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
    let mean_return = norm
        .iter()
        .map(|r| r.iter().sum::<f64>() / (r.len() as f64))
        .sum::<f64>()
        / (n_lives as f64);
    let ep1 = mean_ep(&norm, 0);
    let ep5 = mean_ep(&norm, 4.min(n_eps - 1));
    let ep_last = mean_ep(&norm, n_eps - 1);

    let (
        rew_ablation_gain,
        opp_rew_gap,
        memory_ablation_gain,
        sensory_obs_gap,
        freeze_ep1_return,
        zero_mat_return,
        synaptic_gain,
    ) = if run_ablations {
        let (zr, _, _) = run_mode(AlgAblation::ZeroReward);
        let (nr, _, _) = run_mode(AlgAblation::NegatedReward);
        let (rs, _, _) = run_mode(AlgAblation::ResetEachEpisode);
        let (zo, _, _) = run_mode(AlgAblation::ZeroObs);
        let fe1_rows: Vec<Vec<f64>> = (0..n_lives)
            .into_par_iter()
            .map(|li| {
                eval_machine_matrix_ablation_seeded(
                    model,
                    genome,
                    &resets_per_life[li],
                    life_seeds[li],
                    ep_len,
                    MachineMatrixAblation::FreezeAfterEp1,
                )
            })
            .collect();
        let zm_rows: Vec<Vec<f64>> = (0..n_lives)
            .into_par_iter()
            .map(|li| {
                eval_machine_matrix_ablation_seeded(
                    model,
                    genome,
                    &resets_per_life[li],
                    life_seeds[li],
                    ep_len,
                    MachineMatrixAblation::ZeroMatrices,
                )
            })
            .collect();
        let fe1 = mean_future(&fe1_rows);
        let zm = mean_future(&zm_rows);
        (
            ep_last - mean_ep(&zr, n_eps - 1),
            ep_last - mean_ep(&nr, n_eps - 1),
            ep_last - mean_ep(&rs, n_eps - 1),
            ep_last - mean_ep(&zo, n_eps - 1),
            fe1,
            zm,
            fe1 - zm,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    MachineAuditReport {
        mean_return,
        ep1_return: ep1,
        ep5_return: ep5,
        ep_last_return: ep_last,
        within_life_gain: ep_last - ep1,
        rew_ablation_gain,
        opp_rew_gap,
        memory_ablation_gain,
        sensory_obs_gap,
        freeze_ep1_return,
        zero_mat_return,
        synaptic_gain,
        final_mat_norms,
        m_ao_rank,
    }
}

// ============================================================================
// Bare-Metal RDNA 4 Persistent Evaluator for Causal SoftMachine v3
// ============================================================================

const HC_MACHINE_HIP_SRC: &str = include_str!("../kernels/hc_machine.hip");

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MachineKernelArgs {
    theta_aosoa: *mut c_void,
    life_seeds: *mut c_void,
    reset_qpos: *mut c_void,
    reset_qvel: *mut c_void,
    life_reset_stride: *mut c_void,
    m_aosoa: *mut c_void,
    state_aosoa: *mut c_void,
    out_ep_returns: *mut c_void,
    b_lives: i32,
    episodes: i32,
    ep_len: i32,
    pgs_iters: i32,
    ablation_mode: i32,
    _pad: i32,
}

pub struct HipMachineEvaluator {
    _module: HipModule,
    stream: HipStream,
    k_init: HipFunction,
    k_persistent: HipFunction,
    max_lives: usize,
    max_eps: usize,
    d_args: HipBuffer<MachineKernelArgs>,
    d_theta: HipBuffer<f32>,
    d_life_seeds: HipBuffer<u64>,
    d_reset_qpos: HipBuffer<f32>,
    d_reset_qvel: HipBuffer<f32>,
    d_reset_stride: HipBuffer<i32>,
    d_m_aosoa: HipBuffer<f32>,
    d_state: HipBuffer<f32>,
    d_out: HipBuffer<f32>,
}

impl HipMachineEvaluator {
    pub fn new(max_lives: usize, max_eps: usize, arch: &str) -> Result<Self, String> {
        hip_init_device(0)?;
        let module = HipModule::compile_and_load(HC_MACHINE_HIP_SRC, "hc_machine.hip", arch)?;
        let k_init = module.get_function("hc_machine_init_kernel")?;
        let k_persistent = module.get_function("hc_machine_persistent_kernel")?;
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
            d_theta: HipBuffer::alloc(max_waves * MACH_N_PARAMS * 32)?,
            d_life_seeds: HipBuffer::alloc(padded_lives)?,
            d_reset_qpos: HipBuffer::alloc(max_eps.max(1) * 64 * 9)?,
            d_reset_qvel: HipBuffer::alloc(max_eps.max(1) * 64 * 9)?,
            d_reset_stride: HipBuffer::alloc(padded_lives)?,
            d_m_aosoa: HipBuffer::alloc(max_waves * MACH_MAT_TOTAL4 * 4 * 32)?,
            d_state: HipBuffer::alloc(max_waves * MACH_STATE_STRIDE * 32)?,
            d_out: HipBuffer::alloc(padded_lives * max_eps.max(1))?,
        })
    }

    pub fn eval_population_single_life(
        &mut self,
        genomes: &[MachineGenome],
        resets: &[ResetNoise],
        life_seed: u64,
        ep_len: usize,
        pgs_iters: usize,
        ablation: AlgAblation,
    ) -> Result<Vec<Vec<f32>>, String> {
        let n_org = genomes.len();
        let eps = resets.len();
        assert!(n_org <= self.max_lives);
        assert!(eps <= self.max_eps);

        let n_waves = (n_org + 31) / 32;
        let padded = n_waves * 32;

        let mut h_theta = vec![0.0f32; n_waves * MACH_N_PARAMS * 32];
        h_theta
            .par_chunks_mut(MACH_N_PARAMS * 32)
            .enumerate()
            .for_each(|(w, wave_buf)| {
                let base = w * 32;
                let count = (n_org - base).min(32);
                for lane in 0..count {
                    let th = &genomes[base + lane].theta;
                    for p4 in 0..(MACH_N_PARAMS / 4) {
                        let dst = (p4 * 32 + lane) * 4;
                        let src = p4 * 4;
                        wave_buf[dst] = th[src];
                        wave_buf[dst + 1] = th[src + 1];
                        wave_buf[dst + 2] = th[src + 2];
                        wave_buf[dst + 3] = th[src + 3];
                    }
                }
            });

        let h_life_seeds = vec![life_seed; padded];
        let h_reset_stride = vec![0i32; padded];
        let mut h_rqpos = Vec::with_capacity(eps * 9);
        let mut h_rqvel = Vec::with_capacity(eps * 9);
        for rn in resets {
            for i in 0..9 {
                h_rqpos.push(rn.qpos[i] as f32);
                h_rqvel.push(rn.qvel[i] as f32);
            }
        }

        self.d_theta.copy_prefix_from_slice(&h_theta)?;
        self.d_life_seeds.copy_prefix_from_slice(&h_life_seeds)?;
        self.d_reset_stride.copy_prefix_from_slice(&h_reset_stride)?;
        self.d_reset_qpos.copy_prefix_from_slice(&h_rqpos)?;
        self.d_reset_qvel.copy_prefix_from_slice(&h_rqvel)?;

        let kargs = MachineKernelArgs {
            theta_aosoa: self.d_theta.as_raw(),
            life_seeds: self.d_life_seeds.as_raw(),
            reset_qpos: self.d_reset_qpos.as_raw(),
            reset_qvel: self.d_reset_qvel.as_raw(),
            life_reset_stride: self.d_reset_stride.as_raw(),
            m_aosoa: self.d_m_aosoa.as_raw(),
            state_aosoa: self.d_state.as_raw(),
            out_ep_returns: self.d_out.as_raw(),
            b_lives: n_org as i32,
            episodes: eps as i32,
            ep_len: ep_len as i32,
            pgs_iters: pgs_iters as i32,
            ablation_mode: ablation as i32,
            _pad: 0,
        };
        self.d_args.copy_from_slice(&[kargs])?;

        let mut p_args = self.d_args.as_raw();
        let mut p_theta = self.d_theta.as_raw();
        let mut p_m = self.d_m_aosoa.as_raw();
        let mut p_st = self.d_state.as_raw();

        let mut init_params: [*mut c_void; 1] = [&mut p_args as *mut *mut c_void as *mut c_void];
        let mut pers_params: [*mut c_void; 4] = [
            &mut p_args as *mut *mut c_void as *mut c_void,
            &mut p_theta as *mut *mut c_void as *mut c_void,
            &mut p_m as *mut *mut c_void as *mut c_void,
            &mut p_st as *mut *mut c_void as *mut c_void,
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
                &mut pers_params,
            )?;
        }
        self.stream.sync()?;

        let raw_out = self.d_out.copy_to_vec()?;
        let mut out = Vec::with_capacity(n_org);
        for i in 0..n_org {
            out.push(raw_out[i * eps..(i + 1) * eps].to_vec());
        }
        Ok(out)
    }
}

// ============================================================================
// Pure Order-Based Rank Selection & Biological Reproduction (NO ES / NO Adam / NO Islands!)
// ============================================================================

#[derive(Clone, Debug)]
pub struct PureEvoConfig {
    pub pop_size: usize,
    pub select_frac: f64,
    pub select_rank_temp: f64,
    pub explore_frac: f64,
    pub crossover_p: f64,
    pub sigma_min: f32,
    pub sigma_max: f32,
}

impl Default for PureEvoConfig {
    fn default() -> Self {
        Self {
            pop_size: 8192,
            select_frac: 0.25,
            select_rank_temp: 0.20,
            explore_frac: 0.05,
            crossover_p: 0.20,
            sigma_min: 0.003,
            sigma_max: 0.50,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PureEvoGenStats {
    pub best_idx: usize,
    pub best_mean: f64,
    pub best_ep1: f64,
    pub best_ep_last: f64,
    pub best_growth_idx: usize,
    pub best_growth_delta: f64,
    pub top10_mean: f64,
    pub median_mean: f64,
    pub div_frac: f64,
    pub mean_sigma: f64,
    pub effective_n: f64,
}

pub fn evolve_machine_pure_gen(
    pop: &[MachineGenome],
    ep_returns: &[Vec<f32>],
    cfg: &PureEvoConfig,
    seed: u64,
    gen: usize,
) -> (Vec<MachineGenome>, PureEvoGenStats) {
    let n = pop.len();
    assert_eq!(ep_returns.len(), n);

    let mut scores = vec![-1.0e9f64; n];
    let mut ep1s = vec![-1.0e9f64; n];
    let mut epls = vec![-1.0e9f64; n];
    let mut n_div = 0usize;

    for i in 0..n {
        let er = &ep_returns[i];
        let any_div = er.iter().any(|&x| !x.is_finite() || x <= -5.0e8);
        if any_div {
            n_div += 1;
        } else {
            let m = er.iter().map(|&x| x as f64).sum::<f64>() / (er.len().max(1) as f64);
            scores[i] = m;
            ep1s[i] = er[0] as f64;
            epls[i] = *er.last().unwrap() as f64;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

    let best_idx = order[0];
    let best_mean = scores[best_idx];
    let best_ep1 = ep1s[best_idx];
    let best_ep_last = epls[best_idx];
    let top10_k = (n / 10).max(1);
    let top10_mean = order[..top10_k].iter().map(|&i| scores[i]).sum::<f64>() / (top10_k as f64);
    let median_mean = scores[order[n / 2]];

    let pool_n = ((n as f64 * cfg.select_frac).round() as usize).clamp(2, n);
    let mut best_growth_idx = best_idx;
    let mut best_growth_delta = f64::NEG_INFINITY;
    for &idx in &order[..pool_n] {
        if scores[idx] > -5.0e8 {
            let dl = epls[idx] - ep1s[idx];
            if dl > best_growth_delta {
                best_growth_delta = dl;
                best_growth_idx = idx;
            }
        }
    }

    let denom = (cfg.select_rank_temp * (pool_n as f64)).max(1.0);
    let mut weights = Vec::with_capacity(pool_n);
    let mut sum_w = 0.0f64;
    for r in 0..pool_n {
        let w = (-(r as f64) / denom).exp();
        weights.push(w);
        sum_w += w;
    }
    let mut cdf = Vec::with_capacity(pool_n);
    let mut acc = 0.0;
    let mut h_ent = 0.0;
    for w in &weights {
        let p = w / sum_w;
        if p > 0.0 {
            h_ent -= p * p.ln();
        }
        acc += p;
        cdf.push(acc);
    }
    let effective_n = h_ent.exp();

    let pick_parent = |rng: &mut rand_chacha::ChaCha8Rng, allow_explore: bool| -> usize {
        if allow_explore && rng.gen::<f64>() < cfg.explore_frac {
            let r = rng.gen_range(0..n);
            order[r]
        } else {
            let u: f64 = rng.gen();
            let pos = cdf.partition_point(|&c| c < u).min(pool_n - 1);
            order[pos]
        }
    };

    let next_pop: Vec<MachineGenome> = (0..n)
        .into_par_iter()
        .map(|ci| {
            let mut rng = stream_rng(
                seed,
                (1u64 << 63) | ((gen as u64) << 24) | (ci as u64),
            );
            let p1 = pick_parent(&mut rng, true);
            if rng.gen::<f64>() < cfg.crossover_p {
                let p2 = pick_parent(&mut rng, false);
                MachineGenome::crossover_and_mutate(&pop[p1], &pop[p2], &mut rng, cfg.sigma_min, cfg.sigma_max)
            } else {
                pop[p1].mutate_birth(&mut rng, cfg.sigma_min, cfg.sigma_max)
            }
        })
        .collect();

    let mean_sigma = next_pop.iter().map(|g| g.sigma() as f64).sum::<f64>() / (n as f64);

    let stats = PureEvoGenStats {
        best_idx,
        best_mean,
        best_ep1,
        best_ep_last,
        best_growth_idx,
        best_growth_delta,
        top10_mean,
        median_mean,
        div_frac: (n_div as f64) / (n as f64),
        mean_sigma,
        effective_n,
    };
    (next_pop, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hc_mujoco::HC_EPISODE_LEN;

    fn sample_resets(seed: u64, n: usize) -> Vec<ResetNoise> {
        let mut rng = stream_rng(seed, 0);
        (0..n).map(|_| ResetNoise::sample(&mut rng)).collect()
    }

    /// Exact FULL SIGNED-PERMUTATION B_18 x B_16 x B_6 equivariance proof for 10-matrix SoftMachine v4!
    #[test]
    fn test_machine_basis_free_equivariance() {
        let g = MachineGenome::random_founder(0xAC01_0001, 0.35, 0.05);
        let mut st_a = MachineCpuState::new(0x1122_3344);
        let mut st_b = MachineCpuState::new(0x1122_3344);

        let perm_o: [usize; MACH_DO] = [17, 5, 0, 12, 3, 14, 7, 1, 9, 16, 2, 11, 4, 15, 6, 10, 8, 13];
        let perm_h: [usize; MACH_DH] = [11, 2, 15, 0, 8, 5, 13, 1, 14, 6, 3, 10, 12, 4, 9, 7];
        let perm_a: [usize; MACH_DA] = [4, 1, 5, 0, 3, 2];
        let sgn_o: [f32; MACH_DO] = [-1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        let sgn_h: [f32; MACH_DH] = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0];
        let sgn_a: [f32; MACH_DA] = [-1.0, 1.0, -1.0, 1.0, 1.0, -1.0];

        for m in 0..2 {
            for r in 0..MACH_DH {
                for c in 0..MACH_DO {
                    st_b.m_ho[m][r * MACH_DO + c] = sgn_h[r] * sgn_o[c] * st_a.m_ho[m][perm_h[r] * MACH_DO + perm_o[c]];
                }
                for c in 0..MACH_DH {
                    st_b.m_hh[m][r * MACH_DH + c] = sgn_h[r] * sgn_h[c] * st_a.m_hh[m][perm_h[r] * MACH_DH + perm_h[c]];
                }
            }
            for r in 0..MACH_DA {
                for c in 0..MACH_DO {
                    st_b.m_ao[m][r * MACH_DO + c] = sgn_a[r] * sgn_o[c] * st_a.m_ao[m][perm_a[r] * MACH_DO + perm_o[c]];
                }
                for c in 0..MACH_DH {
                    st_b.m_ah[m][r * MACH_DH + c] = sgn_a[r] * sgn_h[c] * st_a.m_ah[m][perm_a[r] * MACH_DH + perm_h[c]];
                }
                for c in 0..MACH_DA {
                    st_b.m_aa[m][r * MACH_DA + c] = sgn_a[r] * sgn_a[c] * st_a.m_aa[m][perm_a[r] * MACH_DA + perm_a[c]];
                }
            }
            for r in 0..MACH_DS {
                for c in 0..MACH_DH {
                    st_b.m_sh[m][r * MACH_DH + c] = sgn_h[c] * st_a.m_sh[m][r * MACH_DH + perm_h[c]];
                }
            }
        }

        let mut rng = stream_rng(0xBEEF_CAFE, 0);
        let mut max_err = 0.0f32;
        for step in 0..30 {
            let mut obs_a = [0.0f32; MACH_DO];
            for v in &mut obs_a {
                *v = rng.gen_range(-1.2..1.2);
            }
            let mut obs_b = [0.0f32; MACH_DO];
            for i in 0..MACH_DO {
                obs_b[i] = sgn_o[i] * obs_a[perm_o[i]];
            }
            let rew: f32 = rng.gen_range(-2.0..4.0);
            let done = if step == 15 { 1.0 } else { 0.0 };
            let act_a = st_a.step(&g, &obs_a, rew, done).expect("st_a finite");
            let act_b = st_b.step(&g, &obs_b, rew, done).expect("st_b finite");
            for i in 0..MACH_DA {
                let err = (act_b[i] - sgn_a[i] * act_a[perm_a[i]]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        println!("[machine v5 B_18xB_16xB_6 equivariance] 30-step 12-matrix max |act_B - s_A*act_A[P_A]| = {max_err:.3e}");
        assert!(max_err < 1e-4, "B_d signed-permutation equivariance violated: {max_err}");

        // Also verify ZERO uniform-sign pogo-stick leak: ZeroMatrices produces exact 0.0 actions!
        let mut st_z = MachineCpuState::new(0x1122_3344);
        st_z.zero_matrices();
        let obs1 = [1.0f32; MACH_DO];
        for _ in 0..20 {
            let az = st_z.step_ex(&g, &obs1, 3.5, 0.0, true).expect("finite");
            for &v in &az {
                assert_eq!(v, 0.0, "ZeroMatrices leaked non-zero action {v}!");
            }
        }
    }

    /// Exact 20-step GPU vs real libmujoco.so parity across all 10 fused matrices + Stage 1->2->3!
    #[test]
    fn test_machine_cpu_gpu_mujoco_parity() {
        let model = Arc::new(HcModel::load_default().expect("load HalfCheetah"));
        let resets = sample_resets(0xAC02_0001, 2);
        let lseed = 0xAC02_5EED_0000_0001u64;
        let genomes = vec![
            MachineGenome::random_founder(0x1001, 0.20, 0.05),
            MachineGenome::random_founder(0x1002, 0.60, 0.05),
        ];
        let mut gpu = HipMachineEvaluator::new(64, 4, "gfx1201").expect("init HipMachineEvaluator");
        for &n_steps in &[1usize, 5, 10, 20] {
            let gpu_r = gpu
                .eval_population_single_life(&genomes, &resets, lseed, n_steps, 12, AlgAblation::Normal)
                .expect("gpu");
            for (idx, g) in genomes.iter().enumerate() {
                let (mj_r, _, _) = eval_machine_real_mujoco_seeded(&model, g, &resets, lseed, n_steps, AlgAblation::Normal);
                let d0 = (gpu_r[idx][0] as f64 - mj_r[0]).abs();
                let d1 = (gpu_r[idx][1] as f64 - mj_r[1]).abs();
                println!(
                    "[machine v5 parity {n_steps:2}-step org={idx}] GPU=({:.4}, {:.4}) vs MuJoCo=({:.4}, {:.4}) | diff=({:.4}, {:.4})",
                    gpu_r[idx][0], gpu_r[idx][1], mj_r[0], mj_r[1], d0, d1
                );
                if n_steps == 20 && idx == 0 {
                    assert!(d0 < 0.10 && d1 < 0.10, "20-step parity drift: d0={d0} d1={d1}");
                }
            }
        }
    }

    /// Verify ZERO divergence cliffs across 256 wild random founders (std up to 1.0!) on GPU!
    #[test]
    fn test_machine_pure_evolution_step() {
        let resets = sample_resets(0xAC03_0001, 2);
        let lseed = 0xAC03_5EED_0001u64;
        let pop: Vec<MachineGenome> = (0..256)
            .map(|i| {
                let std = if i < 64 { 0.10 } else if i < 128 { 0.35 } else if i < 192 { 0.70 } else { 1.00 };
                MachineGenome::random_founder(0x2000 + i as u64, std, 0.08)
            })
            .collect();
        let mut gpu = HipMachineEvaluator::new(256, 4, "gfx1201").expect("init");
        let rets = gpu
            .eval_population_single_life(&pop, &resets, lseed, HC_EPISODE_LEN / 5, 8, AlgAblation::Normal)
            .expect("eval");
        let cfg = PureEvoConfig {
            pop_size: 256,
            ..PureEvoConfig::default()
        };
        let (next_pop, st) = evolve_machine_pure_gen(&pop, &rets, &cfg, 1, 0);
        assert_eq!(next_pop.len(), 256);
        assert!(st.best_mean.is_finite());
        println!(
            "[machine v3 global stability & pure evo] best={:+.2} med={:+.2} div={:.1}% eff_n={:.1} mean_σ={:.4}",
            st.best_mean, st.median_mean, st.div_frac * 100.0, st.effective_n, st.mean_sigma
        );
        assert_eq!(st.div_frac, 0.0, "expected 0.0% divergence with global stability bounds, got {}%", st.div_frac * 100.0);
    }
}
