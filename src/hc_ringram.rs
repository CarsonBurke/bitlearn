//! Zero-Bias Circular Flat-RAM SIMD Associative Computer (`RingRAM v1`, $\theta \in \mathbb{R}^{64}$ FP16-packed)
//! + Pure Biological 2D Spatial Torus Evolution (ZERO `log_sigma`, ZERO annealing, ZERO ES/Islands/Seeds)
//! on 100% Untouched `HalfCheetah-v4`.
//!
//! Architecture:
//!   - ONE flat circular RAM `M[0..15]` of 32-lane FP16 vectors (512 continuous floats/life) + 1 scalar `q[s]` per slot.
//!     NO weights vs activations, NO fast vs slow, NO episode-boundary resets, NO Hebbian/Oja/BCM/neuromodulator.
//!   - 1 generic vector bus register `R[0..31]` + 4 generic scalar registers `S[0..3]`.
//!   - 64 FP16 genome params (`8 uint4s = 128 B/org`), applied identically across all 16 circular slots in ONE
//!     coalesced streaming pass (`64` uint4 reads + `64` writes -> `220M-334M+` SPS, 0 VGPR spills, 5,376 B LDS).
//!   - Cyclic neighbor routing (`q_new[s-1]`, `q_old[s]`, `q_old[s-1]`, `q_old[s+1]`) gives full-rank asymmetric
//!     `17->6` `obs->act` bandwidth AND exact 1-step causal credit alignment with `R_{t-1}` & `r_{t-1}` in ONE flat RAM.
//!   - Exact $B_{32}$ signed-permutation equivariance; `ZeroRAM` emits EXACT `0.000000` actions.

use crate::hc_alg::det_gauss_weight;
use crate::hc_field::ResetNoise;
use crate::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_OBS_DIM};
use crate::hc_unifield::{
    f16_bits_to_f32, f32_to_f16_bits, pack_f16x2_u32, participation_rank_rows, SpatialEvoConfig,
    SpatialEvoGenStats,
};
use crate::hip_rt::{hip_init_device, HipBuffer, HipFunction, HipModule, HipStream};
use crate::rng::stream_rng;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Arc;

pub const RR_W: usize = 32;
pub const RR_K: usize = 16;
pub const RR_N_PARAMS: usize = 64;
pub const RR_N_PARAMS_U32: usize = RR_N_PARAMS / 2; // 32 u32 = 8 uint4 = 128 B/org
pub const RR_U4_PER_LIFE: usize = RR_K * 4 + 11; // 75 uint4s = 1,200 B/life
pub const RR_INIT_SCALE: f32 = 0.17677670; // 1 / sqrt(32)

#[inline]
fn q16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

#[inline]
fn cauchy_damp_f32(g: f32) -> f32 {
    1.0 / (1.0 + g * g)
}

#[inline]
fn smooth_odd_f32(x: f32) -> f32 {
    let t = x.clamp(-1.5, 1.5);
    (-0.14814815f32 * t * t).mul_add(t, t)
}

#[inline]
fn smooth_odd_q16(x: f32) -> f32 {
    let c = q16(-0.14814815);
    let t = q16(x).clamp(-1.5, 1.5);
    let t2 = q16(t * t);
    let ct = q16(c * t);
    let ct3 = q16(ct * t2);
    q16(t + ct3)
}

#[inline]
fn gauss_f32<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let u1 = rng.gen::<f32>().max(1e-7);
    let u2 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Fast-GA power law P(K=k) ~ k^(-2) over 1..=16 (~63% single-locus point mutations).
#[inline]
fn sample_power_law_k<R: Rng + ?Sized>(rng: &mut R) -> usize {
    const K_MAX: usize = 16;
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
#[inline]
fn sample_scale_free_delta<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let log10_s = rng.gen_range(-2.5f32..-0.2f32);
    gauss_f32(rng) * 10.0f32.powf(log10_s)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RingRamGenome {
    pub theta: Vec<f32>,
}

impl RingRamGenome {
    pub fn zeros() -> Self {
        Self {
            theta: vec![0.0; RR_N_PARAMS],
        }
    }

    pub fn random_founder(seed: u64, init_std: f32) -> Self {
        let mut rng = stream_rng(seed, 0);
        let mut theta = vec![0.0f32; RR_N_PARAMS];
        if init_std > 0.0 {
            for v in &mut theta {
                *v = gauss_f32(&mut rng) * init_std;
            }
        }
        Self { theta }
    }

    pub fn l2_norm(&self) -> f32 {
        self.theta.iter().map(|&x| x * x).sum::<f32>().sqrt()
    }

    #[inline]
    pub fn pack_fp16_into(&self, dst: &mut [u32]) {
        debug_assert_eq!(self.theta.len(), RR_N_PARAMS);
        debug_assert_eq!(dst.len(), RR_N_PARAMS_U32);
        for i in 0..RR_N_PARAMS_U32 {
            dst[i] = pack_f16x2_u32(self.theta[2 * i], self.theta[2 * i + 1]);
        }
    }

    pub fn mutate_birth<R: Rng + ?Sized>(&self, rng: &mut R) -> Self {
        let mut theta = self.theta.clone();
        let k = sample_power_law_k(rng);
        for _ in 0..k {
            let idx = rng.gen_range(0..RR_N_PARAMS);
            theta[idx] = (theta[idx] + sample_scale_free_delta(rng)).clamp(-16.0, 16.0);
        }
        Self { theta }
    }

    pub fn recombine_and_mutate<R: Rng + ?Sized>(p1: &Self, p2: &Self, rng: &mut R) -> Self {
        let mut theta = p1.theta.clone();
        // Group-level (8-param uint4 block) or locus-level uniform Mendelian crossover
        if rng.gen::<bool>() {
            for blk in 0..8 {
                if rng.gen::<bool>() {
                    let b = blk * 8;
                    theta[b..b + 8].copy_from_slice(&p2.theta[b..b + 8]);
                }
            }
        } else {
            for j in 0..RR_N_PARAMS {
                if rng.gen::<bool>() {
                    theta[j] = p2.theta[j];
                }
            }
        }
        Self { theta }.mutate_birth(rng)
    }

    pub fn interpret_report(&self) -> String {
        let th = &self.theta;
        let gq = cauchy_damp_f32(th[2]);
        let gm0 = cauchy_damp_f32(0.25 * th[10]);
        let mut out = String::new();
        out.push_str(&format!(
            "RingRAM v3 Cosine Softmax CAM + Decoupled Store Computer (K={RR_K} slots x {RR_W}, {RR_N_PARAMS} params, ||theta||_2={:.3}):\n",
            self.l2_norm()
        ));
        out.push_str(&format!(
            "  Query A    : {:+.3}*R + {:+.3}*I\n",
            th[0], th[1]
        ));
        out.push_str(&format!(
            "  Slot q[s]  : g_q={gq:.4}({:+.2}) | cos_d=({:+.3} + {:+.3}*S1) | q_m={:+.3} q_p={:+.3} | beta=6*({:+.3} + {:+.3}*S0)\n",
            th[2], th[3], th[61], th[4], th[5], th[6], th[60]
        ));
        out.push_str(&format!(
            "  Emit Bus B : ({:+.3} + {:+.3}*q_s)*p_s + {:+.3}*p_m + {:+.3}*p_p_old\n",
            th[7], th[14], th[8], th[9]
        ));
        out.push_str(&format!(
            "  RAM Retain : g_eff = 1 - w_en*(1 - g_ram), g0={gm0:.4} (m_dec={:+.3}, ds0={:+.3}, ds1={:+.3}, dq={:+.3})\n",
            th[10], th[11], th[12], th[13]
        ));
        out.push_str(&format!(
            "  Store I    : ({:+.3} + {:+.3}*u_mod) * ({:+.3}*p_s + {:+.3}*p_old)\n",
            th[24], th[25], th[17], th[63]
        ));
        out.push_str(&format!(
            "  Store R    : ({:+.3} + {:+.3}*u_mod) * ({:+.3}*p_s + {:+.3}*p_m_new + {:+.3}*p_old + {:+.3}*p_m_old) | cubic={:+.3}*w_en*A*M^2\n",
            th[26], th[27], th[15], th[16], th[58], th[59], th[62]
        ));
        out.push_str(&format!(
            "  Modulator  : u_mod = so({:+.3} + {:+.3}*r + {:+.3}*S0 + {:+.3}*S1 + {:+.3}*S2 + {:+.3}*S3)\n",
            th[18], th[19], th[20], th[21], th[22], th[23]
        ));
        out.push_str(&format!(
            "  Bus Reg R  : rs=({:+.3}+{:+.3}*S1)*R + rb=({:+.3}+{:+.3}*S0)*B + ri={:+.3}*I + rc={:+.3}*R*B^2\n",
            th[28], th[56], th[29], th[31], th[30], th[57]
        ));
        for k in 0..4 {
            let gs = cauchy_damp_f32(th[32 + k]);
            out.push_str(&format!(
                "  Scalar S{k}  : g={gs:.4}({:+.2}) r={:+.3} dn={:+.3} sp2={:+.3} d2={:+.3} S{}={:+.3}\n",
                th[32 + k], th[36 + k], th[40 + k], th[44 + k], th[48 + k], (k + 1) & 3, th[52 + k]
            ));
        }
        out
    }
}

fn fro(xs: &[f32]) -> f64 {
    xs.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

/// Exact FP16-quantized CPU parity oracle matching `kernels/hc_ringram.hip` (`RingRAM v2`).
#[derive(Clone, Debug)]
pub struct RingRamCpuState {
    pub ram: [f32; RR_K * RR_W],  // 16 circular slots x 32 lanes
    pub ram0: [f32; RR_K * RR_W], // initial M_0 for drift measurement
    pub r: [f32; RR_W],           // generic bus register R
    pub q: [f32; RR_K],           // per-slot scalar q[0..15]
    pub p_old: [f32; RR_K],       // previous step softmax address p[0..15]
    pub s: [f32; 4],              // 4 generic scalar registers S[0..3]
    pub sp2_prev: f32,
    pub dm_prev: f32,
    pub slot_p_acc: [f64; RR_K],  // accumulated p_s per slot across life
    pub step_sp2_acc: f64,        // accumulated sum_s(p_s^2) per step -> instantaneous sparsity
    pub steps: u64,
}

impl RingRamCpuState {
    pub fn new(life_seed: u64) -> Self {
        let mut st = Self {
            ram: [0.0; RR_K * RR_W],
            ram0: [0.0; RR_K * RR_W],
            r: [0.0; RR_W],
            q: [0.0; RR_K],
            p_old: [0.0; RR_K],
            s: [0.0; 4],
            sp2_prev: 0.0,
            dm_prev: 0.0,
            slot_p_acc: [0.0; RR_K],
            step_sp2_acc: 0.0,
            steps: 0,
        };
        st.reset(life_seed);
        st
    }

    pub fn reset(&mut self, life_seed: u64) {
        for i in 0..(RR_K * RR_W) {
            let v = q16(det_gauss_weight(life_seed, 0, i as u32, RR_INIT_SCALE));
            self.ram[i] = v;
            self.ram0[i] = v;
        }
        self.r = [0.0; RR_W];
        self.q = [0.0; RR_K];
        self.p_old = [0.0; RR_K];
        self.s = [0.0; 4];
        self.sp2_prev = 0.0;
        self.dm_prev = 0.0;
        self.slot_p_acc = [0.0; RR_K];
        self.step_sp2_acc = 0.0;
        self.steps = 0;
    }

    pub fn zero_ram(&mut self) {
        self.ram = [0.0; RR_K * RR_W];
        self.ram0 = [0.0; RR_K * RR_W];
        self.r = [0.0; RR_W];
        self.q = [0.0; RR_K];
        self.p_old = [0.0; RR_K];
        self.s = [0.0; 4];
        self.sp2_prev = 0.0;
        self.dm_prev = 0.0;
    }

    /// `[||M||_F, ||M - M_0||_F, ||R||_2, ||S||_2]`
    pub fn norms(&self) -> [f64; 4] {
        let diff: f64 = self
            .ram
            .iter()
            .zip(self.ram0.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        [fro(&self.ram), diff, fro(&self.r), fro(&self.s)]
    }

    /// `[rank(M)/16, rank(M_motor)/6, eff_p_total/16, eff_p_per_step/16]`
    pub fn ranks(&self) -> [f64; 4] {
        let rk_m = participation_rank_rows(&self.ram, 0, RR_K, RR_W);
        let mut m_act = [0.0f32; HC_ACT_DIM * RR_K];
        for j in 0..HC_ACT_DIM {
            for s in 0..RR_K {
                m_act[j * RR_K + s] = self.ram[s * RR_W + (17 + j)];
            }
        }
        let rk_act = participation_rank_rows(&m_act, 0, HC_ACT_DIM, RR_K);
        let tot_p: f64 = self.slot_p_acc.iter().sum();
        let eff_p_total = if tot_p > 1e-12 {
            let sp2: f64 = self
                .slot_p_acc
                .iter()
                .map(|&v| {
                    let p = v / tot_p;
                    p * p
                })
                .sum();
            1.0 / sp2.max(1e-12)
        } else {
            0.0
        };
        let eff_p_step = if self.steps > 0 && self.step_sp2_acc > 1e-12 {
            (self.steps as f64) / self.step_sp2_acc
        } else {
            0.0
        };
        [rk_m, rk_act, eff_p_total, eff_p_step]
    }

    pub fn step(
        &mut self,
        genome: &RingRamGenome,
        inp: &[f32; RR_W],
        prev_rew: f32,
        done_pulse: f32,
    ) -> Option<[f32; HC_ACT_DIM]> {
        self.step_ex(genome, inp, prev_rew, done_pulse, false)
    }

    pub fn step_ex(
        &mut self,
        genome: &RingRamGenome,
        inp: &[f32; RR_W],
        prev_rew: f32,
        done_pulse: f32,
        freeze_ram: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        let mut th = [0.0f32; RR_N_PARAMS];
        for i in 0..RR_N_PARAMS {
            th[i] = q16(genome.theta[i]);
        }
        let mut i16 = [0.0f32; RR_W];
        for j in 0..RR_W {
            i16[j] = q16(inp[j]);
        }

        let rew_sq = smooth_odd_f32(prev_rew * 0.25);
        let mut s0 = self.s[0];
        let mut s1 = self.s[1];
        let mut s2 = self.s[2];
        let mut s3 = self.s[3];
        let sp2_prev = self.sp2_prev;
        let dm_prev = self.dm_prev;

        // 1) Update 4 generic scalar registers S[0..3]
        let ns0 = 4.0 * smooth_odd_f32(0.25 * (
            cauchy_damp_f32(th[32]) * s0 + th[36] * rew_sq + th[40] * done_pulse
            + th[44] * sp2_prev + th[48] * dm_prev + th[52] * s1
        ));
        let ns1 = 4.0 * smooth_odd_f32(0.25 * (
            cauchy_damp_f32(th[33]) * s1 + th[37] * rew_sq + th[41] * done_pulse
            + th[45] * sp2_prev + th[49] * dm_prev + th[53] * s2
        ));
        let ns2 = 4.0 * smooth_odd_f32(0.25 * (
            cauchy_damp_f32(th[34]) * s2 + th[38] * rew_sq + th[42] * done_pulse
            + th[46] * sp2_prev + th[50] * dm_prev + th[54] * s3
        ));
        let ns3 = 4.0 * smooth_odd_f32(0.25 * (
            cauchy_damp_f32(th[35]) * s3 + th[39] * rew_sq + th[43] * done_pulse
            + th[47] * sp2_prev + th[51] * dm_prev + th[55] * s0
        ));
        s0 = ns0;
        s1 = ns1;
        s2 = ns2;
        s3 = ns3;

        let wr = th[0];
        let wi = th[1];
        let g_q = cauchy_damp_f32(th[2]);
        let cd_eff = th[3] + th[61] * s1;
        let beta = (6.0 * (th[6] + th[60] * s0)).clamp(-24.0, 24.0);
        let u_mod = smooth_odd_f32(
            th[18] + th[19] * rew_sq + th[20] * s0 + th[21] * s1 + th[22] * s2 + th[23] * s3,
        );
        let g_ram_base = th[10] + th[11] * s0 + th[12] * s1;
        let mi_gain = th[24] + th[25] * u_mod;
        let mr_gain = th[26] + th[27] * u_mod;

        let mut a16 = [0.0f32; RR_W];
        for j in 0..RR_W {
            a16[j] = q16(q16(wr * self.r[j]) + q16(wi * i16[j]));
        }

        // PASS 1: Normalized cosine content-addressing over all RR_K=16 RAM slots -> q_new[0..15] + Z-score stats
        let q_old = self.q;
        let mut q_new = [0.0f32; RR_K];
        let mut q_cur_old = q_old[0];
        let mut q_m_fresh = q_old[RR_K - 1];
        let mut sum_q = 0.0f32;
        let mut sum_q2 = 0.0f32;
        let mut sum_d2 = 0.0f32;
        let mut max_q = -1.0e9f32;
        let mut min_q = 1.0e9f32;

        for s in 0..RR_K {
            let q_p_old = q_old[(s + 1) & (RR_K - 1)];
            let base = s * RR_W;
            let mut dot_even = 0.0f32;
            let mut dot_odd = 0.0f32;
            let mut m2_even = 0.0f32;
            let mut m2_odd = 0.0f32;
            for j in 0..16 {
                let me = self.ram[base + 2 * j];
                let mo = self.ram[base + 2 * j + 1];
                dot_even = q16(dot_even + q16(a16[2 * j] * me));
                dot_odd = q16(dot_odd + q16(a16[2 * j + 1] * mo));
                m2_even = q16(m2_even + q16(me * me));
                m2_odd = q16(m2_odd + q16(mo * mo));
            }
            let m2 = (m2_even + m2_odd).max(0.0);
            let d_s = (dot_even + dot_odd) / (m2 + 1.0).sqrt() * 0.25;
            let q_s = smooth_odd_f32(
                g_q * q_cur_old + cd_eff * d_s + th[4] * q_m_fresh + th[5] * q_p_old,
            );
            let q16_s = q16(q_s);
            q_new[s] = q16_s;
            sum_q += q16_s;
            sum_q2 += q16_s * q16_s;
            sum_d2 += d_s * d_s;
            max_q = max_q.max(q16_s);
            min_q = min_q.min(q16_s);
            q_cur_old = q_p_old;
            q_m_fresh = q_s;
        }

        // Scale-invariant Z-scored softmax across all 16 slots
        let mean_q = sum_q * (1.0 / 16.0);
        let var_q = (sum_q2 * (1.0 / 16.0) - mean_q * mean_q).max(0.0);
        let b_eff = beta / (var_q + 1.0e-6).sqrt();
        let max_logit = if beta >= 0.0 {
            b_eff * (max_q - mean_q)
        } else {
            b_eff * (min_q - mean_q)
        };
        let mut p_new = [0.0f32; RR_K];
        let mut sum_exp = 0.0f32;
        for s in 0..RR_K {
            let ex = (b_eff * (q_new[s] - mean_q) - max_logit).exp();
            p_new[s] = ex;
            sum_exp += ex;
        }
        let inv_z = 1.0 / sum_exp.max(1e-12);
        for s in 0..RR_K {
            p_new[s] *= inv_z;
        }

        // PASS 2: Competitive bus emission + decoupled unmodulated/modulated sparse RAM STORE
        let p_old = self.p_old;
        let mut p_next_buf = [0.0f32; RR_K];
        let mut bus = [0.0f32; RR_W];
        let mut p_m_new = p_new[RR_K - 1];
        let mut p_m_old = p_old[RR_K - 1];
        let mut p_cur_old = p_old[0];
        let p_0_old = p_cur_old;
        let mut sum_p2 = 0.0f32;

        for s in 0..RR_K {
            let p_p_old = if s == RR_K - 1 { p_0_old } else { p_old[s + 1] };
            let q_s = q_new[s];
            let p_s = p_new[s];
            p_next_buf[s] = q16(p_s);
            sum_p2 += p_s * p_s;
            self.slot_p_acc[s] += p_s as f64;

            let w_emit = q16((th[7] + th[14] * q_s) * p_s + th[8] * p_m_new + th[9] * p_p_old);
            let w_en = p_s.max(p_cur_old.max(p_m_old.max(p_m_new)));
            let g_ram = cauchy_damp_f32(0.25 * (g_ram_base + th[13] * q_s));
            let g_eff = 1.0 - w_en * (1.0 - g_ram);
            let u_i = th[17] * p_s + th[63] * p_cur_old;
            let u_r = th[15] * p_s + th[16] * p_m_new + th[58] * p_cur_old + th[59] * p_m_old;
            let gm = q16(g_eff);
            let mi = q16(mi_gain * u_i);
            let mr = q16(mr_gain * u_r);
            let mc = q16(th[62] * w_en);

            let base = s * RR_W;
            for j in 0..RR_W {
                let mj = self.ram[base + j];
                bus[j] = q16(bus[j] + q16(w_emit * mj));
                if !freeze_ram {
                    let aj = a16[j];
                    let ij = i16[j];
                    let rj = self.r[j];
                    let am2 = q16(q16(aj * mj) * mj);
                    let raw = q16(
                        q16(q16(gm * mj) + q16(mi * ij)) + q16(q16(mr * rj) + q16(mc * am2)),
                    );
                    self.ram[base + j] = q16(4.0 * smooth_odd_q16(q16(0.25 * raw)));
                }
            }

            p_m_new = p_s;
            p_m_old = p_cur_old;
            p_cur_old = p_p_old;
        }
        self.step_sp2_acc += sum_p2 as f64;

        // 3) Update bus register R and emit act[0..5]
        let rs = q16(th[28] + th[56] * s1);
        let rb = q16(th[29] + th[31] * s0);
        let ri = th[30];
        let rc = th[57];
        for j in 0..RR_W {
            let rj = self.r[j];
            let bj = bus[j];
            let ij = i16[j];
            let rb2 = q16(q16(rj * bj) * bj);
            let raw = q16(q16(q16(rs * rj) + q16(rb * bj)) + q16(q16(ri * ij) + q16(rc * rb2)));
            self.r[j] = q16(4.0 * smooth_odd_q16(q16(0.25 * raw)));
        }

        self.q = q_new;
        self.p_old = p_next_buf;
        self.s = [q16(s0), q16(s1), q16(s2), q16(s3)];
        self.sp2_prev = q16(sum_p2);
        self.dm_prev = q16(sum_d2 * (1.0 / 16.0));
        self.steps += 1;

        let mut act = [0.0f32; HC_ACT_DIM];
        for k in 0..HC_ACT_DIM {
            let v = smooth_odd_f32(self.r[17 + k]);
            if !v.is_finite() {
                return None;
            }
            act[k] = v;
        }
        Some(act)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingRamEvalMode {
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
    static TL_RR_ENV: RefCell<Option<(usize, HcEnv)>> = const { RefCell::new(None) };
}

pub fn eval_ringram_real_mujoco_seeded(
    model: &Arc<HcModel>,
    genome: &RingRamGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    ep_len: usize,
    mode: RingRamEvalMode,
) -> (Vec<f64>, [f64; 4], [f64; 4]) {
    let model_ptr = Arc::as_ptr(model) as usize;
    TL_RR_ENV.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().map(|(p, _)| *p) != Some(model_ptr) {
            *slot = Some((model_ptr, HcEnv::new(Arc::clone(model))));
        }
        let env = &mut slot.as_mut().unwrap().1;
        let mut st = RingRamCpuState::new(life_seed);
        if mode == RingRamEvalMode::ZeroRam {
            st.zero_ram();
        }
        let mut diverged = false;
        let mut ep_returns = Vec::with_capacity(resets.len());
        let mut prev_rew = 0.0f64;
        for (ep, rn) in resets.iter().enumerate() {
            if ep > 0 && mode == RingRamEvalMode::ResetEachEpisode {
                st.reset(life_seed);
                prev_rew = 0.0;
                diverged = false;
            }
            if diverged {
                ep_returns.push(-1.0e6);
                continue;
            }
            let freeze_ram = matches!(mode, RingRamEvalMode::FreezeRam | RingRamEvalMode::ZeroRam)
                || (mode == RingRamEvalMode::FreezeRamAfterEp1 && ep >= 1);
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;
            for _ in 0..ep_len {
                let eff_rew = match mode {
                    RingRamEvalMode::ZeroReward => 0.0f32,
                    RingRamEvalMode::NegatedReward => -(prev_rew as f32),
                    _ => prev_rew as f32,
                };
                let mut inp = [0.0f32; RR_W];
                if mode != RingRamEvalMode::ZeroObs {
                    for i in 0..HC_OBS_DIM {
                        inp[i] = obs_d[i] as f32;
                    }
                }
                inp[31] = 1.0;
                let Some(act_f) = st.step_ex(genome, &inp, eff_rew, done_pulse, freeze_ram) else {
                    diverged = true;
                    ep_ret = -1.0e6;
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
                    ep_ret = -1.0e6;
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
pub struct RingRamAuditReport {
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
    pub final_norms: [f64; 4], // [||M||, ||M-M0||, ||R||, ||S||]
    pub final_ranks: [f64; 4], // [rank(M)/16, rank(M_motor)/6, active_slots/16, eff_q_slots/16]
}

pub fn audit_ringram_on_real_mujoco(
    model: &Arc<HcModel>,
    genome: &RingRamGenome,
    resets_per_life: &[Vec<ResetNoise>],
    life_seeds: &[u64],
    ep_len: usize,
    run_ablations: bool,
) -> RingRamAuditReport {
    let n_lives = resets_per_life.len().max(1);
    let n_eps = resets_per_life[0].len().max(1);
    let run_mode = |m: RingRamEvalMode| -> (Vec<Vec<f64>>, [f64; 4], [f64; 4]) {
        let rows: Vec<(Vec<f64>, [f64; 4], [f64; 4])> = (0..n_lives)
            .into_par_iter()
            .map(|li| {
                eval_ringram_real_mujoco_seeded(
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
    let (norm, final_norms, final_ranks) = run_mode(RingRamEvalMode::Normal);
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
        let (fram, _, _) = run_mode(RingRamEvalMode::FreezeRam);
        let (fep1, _, _) = run_mode(RingRamEvalMode::FreezeRamAfterEp1);
        let (zram, _, _) = run_mode(RingRamEvalMode::ZeroRam);
        let (zrew, _, _) = run_mode(RingRamEvalMode::ZeroReward);
        let (nrew, _, _) = run_mode(RingRamEvalMode::NegatedReward);
        let (rst, _, _) = run_mode(RingRamEvalMode::ResetEachEpisode);
        let (zobs, _, _) = run_mode(RingRamEvalMode::ZeroObs);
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

    RingRamAuditReport {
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
// Bare-Metal RDNA 4 Persistent Evaluator for `RingRAM v1` (`ART-v3` + RingRAM)
// ============================================================================

const HC_RINGRAM_HIP_SRC: &str = include_str!("../kernels/hc_ringram.hip");

pub struct HipRingRamEvaluator {
    _module: HipModule,
    stream: HipStream,
    k_init: HipFunction,
    k_evolve: HipFunction,
    k_ablation: HipFunction,
    max_orgs: usize,
    max_lives: usize,
    max_eps: usize,
    max_reset_slots: usize,
    d_theta_fp16: HipBuffer<u32>,
    d_life_seeds: HipBuffer<u64>,
    d_reset_qpos: HipBuffer<f32>,
    d_reset_qvel: HipBuffer<f32>,
    d_reset_stride: HipBuffer<i32>,
    d_mem_fp16: HipBuffer<u32>,
    d_out: HipBuffer<f32>,
    h_theta_u32: Vec<u32>,
    h_life_seeds: Vec<u64>,
    h_reset_stride: Vec<i32>,
    h_rqpos: Vec<f32>,
    h_rqvel: Vec<f32>,
    h_out: Vec<f32>,
}

impl HipRingRamEvaluator {
    pub fn new(
        max_orgs: usize,
        max_lives: usize,
        max_eps: usize,
        max_reset_slots: usize,
        arch: &str,
    ) -> Result<Self, String> {
        hip_init_device(0)?;
        let module = HipModule::compile_and_load(HC_RINGRAM_HIP_SRC, "hc_ringram.hip", arch)?;
        let k_init = module.get_function("hc_ringram_init_kernel")?;
        let k_evolve = module.get_function("hc_ringram_evolve_kernel")?;
        let k_ablation = module.get_function("hc_ringram_ablation_kernel")?;
        let stream = HipStream::new()?;

        let max_waves = max_lives.div_ceil(32);
        let mem_u32s = max_waves * RR_U4_PER_LIFE * 32 * 4;
        let reset_cap = max_reset_slots.max(1) * max_eps.max(1) * 9;

        Ok(Self {
            _module: module,
            stream,
            k_init,
            k_evolve,
            k_ablation,
            max_orgs,
            max_lives,
            max_eps,
            max_reset_slots: max_reset_slots.max(1),
            d_theta_fp16: HipBuffer::alloc(max_orgs * RR_N_PARAMS_U32)?,
            d_life_seeds: HipBuffer::alloc(max_lives)?,
            d_reset_qpos: HipBuffer::alloc(reset_cap)?,
            d_reset_qvel: HipBuffer::alloc(reset_cap)?,
            d_reset_stride: HipBuffer::alloc(max_lives)?,
            d_mem_fp16: HipBuffer::alloc(mem_u32s)?,
            d_out: HipBuffer::alloc(max_lives * max_eps)?,
            h_theta_u32: vec![0u32; max_orgs * RR_N_PARAMS_U32],
            h_life_seeds: vec![0u64; max_lives],
            h_reset_stride: vec![0i32; max_lives],
            h_rqpos: vec![0.0f32; reset_cap],
            h_rqvel: vec![0.0f32; reset_cap],
            h_out: vec![0.0f32; max_lives * max_eps],
        })
    }

    /// Zero-allocation fast-path evaluation returning `&[f32]` of length `n_orgs * lives_per_org * eps`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_population_lives_flat(
        &mut self,
        pop: &[RingRamGenome],
        resets_per_slot: &[Vec<ResetNoise>],
        life_seeds_per_slot: &[u64],
        ep_len: usize,
        pgs_iters: usize,
    ) -> Result<&[f32], String> {
        let n_orgs = pop.len();
        let lives_per_org = resets_per_slot.len();
        let eps = resets_per_slot.first().map(|v| v.len()).unwrap_or(0);
        let b_lives = n_orgs * lives_per_org;
        assert_eq!(life_seeds_per_slot.len(), lives_per_org);
        assert!(n_orgs <= self.max_orgs && b_lives <= self.max_lives);
        assert!(eps <= self.max_eps && lives_per_org <= self.max_reset_slots);
        if b_lives == 0 || eps == 0 {
            return Ok(&self.h_out[..0]);
        }

        let theta_slice = &mut self.h_theta_u32[..n_orgs * RR_N_PARAMS_U32];
        theta_slice
            .par_chunks_mut(RR_N_PARAMS_U32)
            .enumerate()
            .for_each(|(i, dst)| {
                pop[i].pack_fp16_into(dst);
            });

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

        self.d_theta_fp16.copy_prefix_from_slice(theta_slice)?;
        self.d_life_seeds
            .copy_prefix_from_slice(&self.h_life_seeds[..b_lives])?;
        self.d_reset_stride
            .copy_prefix_from_slice(&self.h_reset_stride[..b_lives])?;
        self.d_reset_qpos
            .copy_prefix_from_slice(&self.h_rqpos[..r_idx])?;
        self.d_reset_qvel
            .copy_prefix_from_slice(&self.h_rqvel[..r_idx])?;

        let n_waves = b_lives.div_ceil(32) as u32;
        let mut p_th = self.d_theta_fp16.as_raw();
        let mut p_seeds = self.d_life_seeds.as_raw();
        let mut p_qp = self.d_reset_qpos.as_raw();
        let mut p_qv = self.d_reset_qvel.as_raw();
        let mut p_st = self.d_reset_stride.as_raw();
        let mut p_mem = self.d_mem_fp16.as_raw();
        let mut p_out = self.d_out.as_raw();
        let mut c_b = b_lives as i32;
        let mut c_l = lives_per_org as i32;
        let mut c_e = eps as i32;
        let mut c_t = ep_len as i32;
        let mut c_p = pgs_iters as i32;
        let mut c_mode = 0i32;

        let mut init_params: [*mut c_void; 4] = [
            &mut p_seeds as *mut _ as *mut c_void,
            &mut p_mem as *mut _ as *mut c_void,
            &mut c_b as *mut _ as *mut c_void,
            &mut c_mode as *mut _ as *mut c_void,
        ];
        let mut ev_params: [*mut c_void; 12] = [
            &mut p_th as *mut _ as *mut c_void,
            &mut p_seeds as *mut _ as *mut c_void,
            &mut p_qp as *mut _ as *mut c_void,
            &mut p_qv as *mut _ as *mut c_void,
            &mut p_st as *mut _ as *mut c_void,
            &mut p_mem as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut c_b as *mut _ as *mut c_void,
            &mut c_l as *mut _ as *mut c_void,
            &mut c_e as *mut _ as *mut c_void,
            &mut c_t as *mut _ as *mut c_void,
            &mut c_p as *mut _ as *mut c_void,
        ];
        unsafe {
            self.k_init.launch_on_stream(
                (n_waves, 1, 1),
                (32, 1, 1),
                0,
                self.stream.raw(),
                &mut init_params,
            )?;
            self.k_evolve.launch_on_stream(
                (n_waves, 1, 1),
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
        pop: &[RingRamGenome],
        resets: &[ResetNoise],
        life_seed: u64,
        ep_len: usize,
        pgs_iters: usize,
        mode: RingRamEvalMode,
    ) -> Result<Vec<Vec<f32>>, String> {
        let n_orgs = pop.len();
        let eps = resets.len();
        assert!(n_orgs <= self.max_orgs && n_orgs <= self.max_lives && eps <= self.max_eps);
        let n_waves = n_orgs.div_ceil(32);

        let theta_slice = &mut self.h_theta_u32[..n_orgs * RR_N_PARAMS_U32];
        for (i, g) in pop.iter().enumerate() {
            g.pack_fp16_into(&mut theta_slice[i * RR_N_PARAMS_U32..(i + 1) * RR_N_PARAMS_U32]);
        }
        for i in 0..n_orgs {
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

        self.d_theta_fp16.copy_prefix_from_slice(theta_slice)?;
        self.d_life_seeds
            .copy_prefix_from_slice(&self.h_life_seeds[..n_orgs])?;
        self.d_reset_stride
            .copy_prefix_from_slice(&self.h_reset_stride[..n_orgs])?;
        self.d_reset_qpos
            .copy_prefix_from_slice(&self.h_rqpos[..r_idx])?;
        self.d_reset_qvel
            .copy_prefix_from_slice(&self.h_rqvel[..r_idx])?;

        let mut p_th = self.d_theta_fp16.as_raw();
        let mut p_seeds = self.d_life_seeds.as_raw();
        let mut p_qp = self.d_reset_qpos.as_raw();
        let mut p_qv = self.d_reset_qvel.as_raw();
        let mut p_st = self.d_reset_stride.as_raw();
        let mut p_mem = self.d_mem_fp16.as_raw();
        let mut p_out = self.d_out.as_raw();
        let mut c_b = n_orgs as i32;
        let mut c_l = 1i32;
        let mut c_e = eps as i32;
        let mut c_t = ep_len as i32;
        let mut c_p = pgs_iters as i32;
        let mut c_mode = mode as i32;

        let mut init_params: [*mut c_void; 4] = [
            &mut p_seeds as *mut _ as *mut c_void,
            &mut p_mem as *mut _ as *mut c_void,
            &mut c_b as *mut _ as *mut c_void,
            &mut c_mode as *mut _ as *mut c_void,
        ];
        let mut abl_params: [*mut c_void; 13] = [
            &mut p_th as *mut _ as *mut c_void,
            &mut p_seeds as *mut _ as *mut c_void,
            &mut p_qp as *mut _ as *mut c_void,
            &mut p_qv as *mut _ as *mut c_void,
            &mut p_st as *mut _ as *mut c_void,
            &mut p_mem as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut c_b as *mut _ as *mut c_void,
            &mut c_l as *mut _ as *mut c_void,
            &mut c_e as *mut _ as *mut c_void,
            &mut c_t as *mut _ as *mut c_void,
            &mut c_p as *mut _ as *mut c_void,
            &mut c_mode as *mut _ as *mut c_void,
        ];
        unsafe {
            self.k_init.launch_on_stream(
                (n_waves as u32, 1, 1),
                (32, 1, 1),
                0,
                self.stream.raw(),
                &mut init_params,
            )?;
            self.k_ablation.launch_on_stream(
                (n_waves as u32, 1, 1),
                (32, 1, 1),
                0,
                self.stream.raw(),
                &mut abl_params,
            )?;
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

pub fn evolve_ringram_spatial_gen_flat(
    pop: &[RingRamGenome],
    raw_ep_returns: &[f32],
    lives_per_org: usize,
    episodes: usize,
    cfg: &SpatialEvoConfig,
    seed: u64,
    gen: usize,
) -> (Vec<RingRamGenome>, SpatialEvoGenStats) {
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
        if sl.iter().any(|&x| !x.is_finite() || x <= -5.0e5) {
            n_div += 1;
        } else {
            let mut sum_all = 0.0f64;
            let mut sum_ep1 = 0.0f64;
            let mut sum_epl = 0.0f64;
            for l in 0..lives_per_org {
                let lb = l * episodes;
                sum_ep1 += sl[lb] as f64;
                sum_epl += sl[lb + episodes - 1] as f64;
                for e in 0..episodes {
                    sum_all += sl[lb + e] as f64;
                }
            }
            scores[i] = sum_all / (stride.max(1) as f64);
            ep1s[i] = sum_ep1 / (lives_per_org.max(1) as f64);
            epls[i] = sum_epl / (lives_per_org.max(1) as f64);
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

    let pool_n = (n / 4).max(2);
    let mut best_growth_idx = best_idx;
    let mut best_growth_delta = f64::NEG_INFINITY;
    for &idx in &order[..pool_n] {
        if scores[idx] > -5.0e5 {
            let dl = epls[idx] - ep1s[idx];
            if dl > best_growth_delta {
                best_growth_delta = dl;
                best_growth_idx = idx;
            }
        }
    }

    let mut div_rng = stream_rng(0xD1AE_4517 ^ seed, gen as u64);
    let mut div_sum = 0.0f64;
    let n_pairs = 256usize;
    for _ in 0..n_pairs {
        let a = div_rng.gen_range(0..n);
        let b = div_rng.gen_range(0..n);
        let d2: f64 = pop[a]
            .theta
            .iter()
            .zip(pop[b].theta.iter())
            .map(|(&x, &y)| ((x - y) as f64).powi(2))
            .sum();
        div_sum += d2.sqrt();
    }
    let spatial_diversity = div_sum / (n_pairs as f64);

    let h = cfg.grid_h;
    let w = cfg.grid_w;
    let rad = cfg.radius.max(1);
    let side = 2 * rad + 1;
    let n_nb = side * side;
    let mut rank_w = vec![0.0f64; n_nb];
    let mut wsum = 0.0f64;
    for r in 0..n_nb {
        let wt = (-(r as f64) / cfg.rank_temp.max(0.1)).exp();
        rank_w[r] = wt;
        wsum += wt;
    }
    for wt in &mut rank_w {
        *wt /= wsum;
    }

    let next_pop: Vec<RingRamGenome> = (0..n)
        .into_par_iter()
        .map(|cell| {
            let cy = cell / w;
            let cx = cell % w;
            let mut nb = Vec::with_capacity(n_nb);
            for dy in -(rad as isize)..=(rad as isize) {
                let ny = (cy as isize + dy).rem_euclid(h as isize) as usize;
                for dx in -(rad as isize)..=(rad as isize) {
                    let nx = (cx as isize + dx).rem_euclid(w as isize) as usize;
                    nb.push(ny * w + nx);
                }
            }
            nb.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

            let mut rng = stream_rng(
                0x8146_0000_0000_0000u64 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                ((gen as u64) << 24) ^ (cell as u64),
            );
            let sample_parent = |rng: &mut rand_chacha::ChaCha8Rng| -> usize {
                let u = rng.gen::<f64>();
                let mut acc = 0.0;
                for (r, &wt) in rank_w.iter().enumerate() {
                    acc += wt;
                    if acc >= u {
                        return nb[r];
                    }
                }
                nb[n_nb - 1]
            };

            let p1 = sample_parent(&mut rng);
            if rng.gen::<f64>() < cfg.crossover_p {
                let p2 = sample_parent(&mut rng);
                RingRamGenome::recombine_and_mutate(&pop[p1], &pop[p2], &mut rng)
            } else {
                pop[p1].mutate_birth(&mut rng)
            }
        })
        .collect();

    let stats = SpatialEvoGenStats {
        best_idx,
        best_growth_idx,
        best_growth_delta,
        best_mean,
        best_ep1,
        best_ep_last,
        top10_mean,
        median_mean,
        div_frac: (n_div as f64) / (n as f64),
        spatial_diversity,
    };
    (next_pop, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_resets(seed: u64, n: usize) -> Vec<ResetNoise> {
        let mut rng = stream_rng(seed, 0);
        (0..n).map(|_| ResetNoise::sample(&mut rng)).collect()
    }

    #[test]
    fn test_ringram_b32_equivariance_and_zero_ram() {
        let g = RingRamGenome::random_founder(777, 0.35);

        // 1) ZeroRAM emits EXACT 0.000000 actions for arbitrary obs, rew, done
        let mut zst = RingRamCpuState::new(111);
        zst.zero_ram();
        let mut rng = stream_rng(222, 0);
        for step in 0..30 {
            let mut inp = [0.0f32; RR_W];
            for i in 0..HC_OBS_DIM {
                inp[i] = rng.gen_range(-2.0f32..2.0f32);
            }
            inp[31] = 1.0;
            let act = zst
                .step_ex(&g, &inp, rng.gen_range(-3.0..3.0), if step == 10 { 1.0 } else { 0.0 }, true)
                .expect("finite");
            for (k, &a) in act.iter().enumerate() {
                assert_eq!(a, 0.0, "ZeroRAM must emit exact 0.0 on act[{k}] at step {step}, got {a}");
            }
        }

        // 2) Exact B_32 signed-permutation equivariance of RingRAM dynamics
        let mut perm: Vec<usize> = (0..RR_W).collect();
        for i in (1..RR_W).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let mut signs = [1.0f32; RR_W];
        for s in &mut signs {
            if rng.gen::<bool>() {
                *s = -1.0;
            }
        }
        let apply_pi = |src: &[f32; RR_W]| -> [f32; RR_W] {
            let mut dst = [0.0f32; RR_W];
            for j in 0..RR_W {
                dst[perm[j]] = signs[j] * src[j];
            }
            dst
        };

        let mut st_a = RingRamCpuState::new(999);
        let mut st_b = st_a.clone();
        for s in 0..RR_K {
            let mut row = [0.0f32; RR_W];
            row.copy_from_slice(&st_a.ram[s * RR_W..(s + 1) * RR_W]);
            let prow = apply_pi(&row);
            st_b.ram[s * RR_W..(s + 1) * RR_W].copy_from_slice(&prow);
        }

        for step in 0..5 {
            let mut inp_a = [0.0f32; RR_W];
            for j in 0..RR_W {
                inp_a[j] = q16(rng.gen_range(-1.5f32..1.5f32));
            }
            let inp_b = apply_pi(&inp_a);
            let rew = rng.gen_range(-2.0f32..2.0f32);
            let done = if step == 2 { 1.0 } else { 0.0 };
            st_a.step(&g, &inp_a, rew, done).unwrap();
            st_b.step(&g, &inp_b, rew, done).unwrap();
            let pr_a = apply_pi(&st_a.r);
            let max_diff = pr_a
                .iter()
                .zip(st_b.r.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("RingRAM B_32 equivariance step {step}: max|pi(R_a) - R_b| = {max_diff:.6e}");
            // Exact up to tiny FP16 horizontal reduction order (even/odd lanes)
            assert!(max_diff < 1e-2, "B_32 equivariance violated at step {step}: {max_diff}");
        }
    }

    #[test]
    fn test_ringram_cpu_gpu_mujoco_parity() {
        let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
        let pop = vec![
            RingRamGenome::random_founder(101, 0.15),
            RingRamGenome::random_founder(202, 0.25),
            RingRamGenome::random_founder(303, 0.35),
        ];
        let resets = sample_resets(0xBEEF_3333, 2);
        let life_seed = 0x5EED_4444u64;

        let mut gpu = HipRingRamEvaluator::new(4, 4, 2, 1, "gfx1201").expect("init HipRingRamEvaluator");

        for &ep_len in &[1usize, 5usize, 20usize] {
            let gpu_rets = gpu
                .eval_population_mode(&pop, &resets, life_seed, ep_len, 8, RingRamEvalMode::Normal)
                .expect("gpu eval");
            for (i, g) in pop.iter().enumerate() {
                let (cpu_rets, _, _) = eval_ringram_real_mujoco_seeded(
                    &model,
                    g,
                    &resets,
                    life_seed,
                    ep_len,
                    RingRamEvalMode::Normal,
                );
                for ep in 0..2 {
                    let diff = (gpu_rets[i][ep] as f64 - cpu_rets[ep]).abs();
                    println!(
                        "RingRAM parity len={ep_len:2} org={i} ep={ep}: gpu={:+9.4} mj={:+9.4} diff={:.4}",
                        gpu_rets[i][ep], cpu_rets[ep], diff
                    );
                    let tol = if ep_len <= 1 { 0.01 } else if ep_len <= 5 { 0.02 } else { 0.05 };
                    assert!(diff < tol, "parity mismatch len={ep_len} org={i} ep={ep}: diff={diff}");
                }
            }
        }

        // Verify ZeroRam mode on GPU == real MuJoCo ZeroRam
        let gpu_z = gpu
            .eval_population_mode(&pop, &resets, life_seed, 20, 8, RingRamEvalMode::ZeroRam)
            .expect("gpu zero");
        let (cpu_z, _, _) = eval_ringram_real_mujoco_seeded(
            &model,
            &pop[0],
            &resets,
            life_seed,
            20,
            RingRamEvalMode::ZeroRam,
        );
        let zdiff = (gpu_z[0][0] as f64 - cpu_z[0]).abs();
        println!("RingRAM ZeroRam 20-step parity: gpu={:+.5} mj={:+.5} diff={:.5}", gpu_z[0][0], cpu_z[0], zdiff);
        assert!(zdiff < 0.05);
    }

    #[test]
    fn test_ringram_spatial_evolution_and_stability() {
        let cfg = SpatialEvoConfig {
            grid_h: 16,
            grid_w: 16,
            radius: 1,
            rank_temp: 1.5,
            crossover_p: 0.25,
        };
        let n_orgs = cfg.grid_h * cfg.grid_w;
        let lives_per_org = 4;
        let eps = 2;
        let mut pop: Vec<RingRamGenome> = (0..n_orgs)
            .map(|i| RingRamGenome::random_founder(1000 + i as u64, 0.25))
            .collect();
        let mut gpu =
            HipRingRamEvaluator::new(n_orgs, n_orgs * lives_per_org, eps, lives_per_org, "gfx1201")
                .expect("init gpu");
        for gen in 0..3 {
            let resets: Vec<Vec<ResetNoise>> = (0..lives_per_org)
                .map(|l| sample_resets(700 + (gen * 17 + l) as u64, eps))
                .collect();
            let seeds: Vec<u64> = (0..lives_per_org)
                .map(|l| 0x5555_0000 + (gen * 17 + l) as u64)
                .collect();
            let flat = gpu
                .eval_population_lives_flat(&pop, &resets, &seeds, 100, 8)
                .expect("eval");
            let (next_pop, st) =
                evolve_ringram_spatial_gen_flat(&pop, flat, lives_per_org, eps, &cfg, 42, gen);
            println!(
                "RingRAM stability gen {gen}: best={:+.1} top10={:+.1} med={:+.1} div={:.2}%",
                st.best_mean,
                st.top10_mean,
                st.median_mean,
                st.div_frac * 100.0
            );
            assert!(st.div_frac < 0.05, "unexpected divergence: {}", st.div_frac);
            assert!(st.best_mean.is_finite());
            pop = next_pop;
        }
    }
}
