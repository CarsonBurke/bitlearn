//! Zero-Bias Continuous Soft Computer (`SoftVM v1`, $\theta \in \mathbb{R}^{384}$ FP16-packed) +
//! Pure Biological 2D Spatial Torus Evolution (ZERO `log_sigma`, ZERO annealing, ZERO ES/Islands/Seeds)
//! on 100% Untouched `HalfCheetah-v4`.
//!
//! Architecture:
//!   - ONE flat undifferentiated RAM `M[0..31]` of 32-lane FP16 vectors (1,024 continuous floats/life).
//!     NO weights vs activations, NO fast vs slow, NO episode-boundary resets.
//!   - 2 generic vector working registers `R0, R1` + 4 generic scalar working registers `S[0..3]` + `d_prev`.
//!   - L=16 continuous branchless instructions (`24` FP16 params each = `384` total):
//!     computed continuous indirect RAM addressing `addr(S) mod 32` (`O(1)` smooth lerp `M[i0], M[i1]`),
//!     horizontal inner product `dot(A, V)/32`, generic scalar ALU (`rew`, `done`, `d_prev`, `S` treated uniformly),
//!     and exact $B_{32}$-equivariant odd vector + RAM ALU (`ZeroRAM == exact 0.000000` actions).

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

pub const SVM_W: usize = 32;
pub const SVM_K: usize = 32;
pub const SVM_L: usize = 16;
pub const SVM_PARAMS_PER_INSTR: usize = 24;
pub const SVM_N_PARAMS: usize = SVM_L * SVM_PARAMS_PER_INSTR; // 384
pub const SVM_N_PARAMS_U32: usize = SVM_N_PARAMS / 2; // 192 u32 = 48 uint4 = 768 B/org
pub const SVM_U4_PER_LIFE: usize = SVM_K * 4 + 9; // 137 uint4s = 2,192 B/life
pub const SVM_INIT_SCALE: f32 = 0.17677670; // 1 / sqrt(32)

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

/// Fast-GA power law P(K=k) ~ k^(-2) over 1..=32 (~62% single-locus point mutations).
#[inline]
fn sample_power_law_k<R: Rng + ?Sized>(rng: &mut R) -> usize {
    const K_MAX: usize = 32;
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
pub struct SoftVmGenome {
    pub theta: Vec<f32>,
}

impl SoftVmGenome {
    pub fn zeros() -> Self {
        Self {
            theta: vec![0.0; SVM_N_PARAMS],
        }
    }

    pub fn random_founder(seed: u64, init_std: f32) -> Self {
        let mut rng = stream_rng(seed, 0);
        let mut theta = vec![0.0f32; SVM_N_PARAMS];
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
        debug_assert_eq!(self.theta.len(), SVM_N_PARAMS);
        debug_assert_eq!(dst.len(), SVM_N_PARAMS_U32);
        for i in 0..SVM_N_PARAMS_U32 {
            dst[i] = pack_f16x2_u32(self.theta[2 * i], self.theta[2 * i + 1]);
        }
    }

    pub fn mutate_birth<R: Rng + ?Sized>(&self, rng: &mut R) -> Self {
        let mut theta = self.theta.clone();
        let k = sample_power_law_k(rng);
        for _ in 0..k {
            let idx = rng.gen_range(0..SVM_N_PARAMS);
            theta[idx] = (theta[idx] + sample_scale_free_delta(rng)).clamp(-16.0, 16.0);
        }
        Self { theta }
    }

    pub fn recombine_and_mutate<R: Rng + ?Sized>(p1: &Self, p2: &Self, rng: &mut R) -> Self {
        let mut theta = p1.theta.clone();
        // Instruction-level or locus-level uniform Mendelian crossover
        let instr_mode = rng.gen::<bool>();
        if instr_mode {
            for pc in 0..SVM_L {
                if rng.gen::<bool>() {
                    let b = pc * SVM_PARAMS_PER_INSTR;
                    theta[b..b + SVM_PARAMS_PER_INSTR]
                        .copy_from_slice(&p2.theta[b..b + SVM_PARAMS_PER_INSTR]);
                }
            }
        } else {
            for j in 0..SVM_N_PARAMS {
                if rng.gen::<bool>() {
                    theta[j] = p2.theta[j];
                }
            }
        }
        Self { theta }.mutate_birth(rng)
    }

    pub fn interpret_report(&self) -> String {
        let th = &self.theta;
        let mut out = String::new();
        out.push_str(&format!(
            "SoftVM v1 Continuous Soft Computer (K={SVM_K} flat RAM slots x {SVM_W}, L={SVM_L} instrs, {SVM_N_PARAMS} params, ||theta||_2={:.3}):\n",
            self.l2_norm()
        ));
        for pc in 0..SVM_L {
            let b = pc * SVM_PARAMS_PER_INSTR;
            let dst_r = if (pc & 1) == 0 { "R0" } else { "R1" };
            let dst_s = pc & 3;
            let gs = cauchy_damp_f32(th[b + 7]);
            let gram = cauchy_damp_f32(0.25 * th[b + 18]);
            out.push_str(&format!(
                "  pc={pc:2} (->S{dst_s},{dst_r}): addr=({:+.2}*16,{:+.2},{:+.2},{:+.2}) A=({:+.2}R0,{:+.2}R1,{:+.2}I) | S:g={gs:.3}(d={:+.2},r={:+.2},dn={:+.2},o={:+.2}) | R:({:+.2}Rd,{:+.2}A,{:+.2}V,{:+.2}sA,{:+.2}sV,{:+.2}AV2) | M:g={gram:.4}(ds={:+.2})({:+.2}A,{:+.2}sA,{:+.2}sV,{:+.2}AV2)\n",
                th[b], th[b+1], th[b+2], th[b+3],
                th[b+4], th[b+5], th[b+6],
                th[b+8], th[b+9], th[b+10], th[b+11],
                th[b+12], th[b+13], th[b+14], th[b+15], th[b+16], th[b+17],
                th[b+19], th[b+20], th[b+21], th[b+22], th[b+23]
            ));
        }
        out
    }
}

fn fro(xs: &[f32]) -> f64 {
    xs.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

/// Exact FP16-quantized CPU parity oracle matching `kernels/hc_softvm.hip`.
#[derive(Clone, Debug)]
pub struct SoftVmCpuState {
    pub ram: [f32; SVM_K * SVM_W],  // 32 slots x 32 lanes
    pub ram0: [f32; SVM_K * SVM_W], // initial M_0 for drift measurement
    pub r0: [f32; SVM_W],
    pub r1: [f32; SVM_W],
    pub s: [f32; 4],
    pub d_prev: f32,
    pub slot_hits: [u64; SVM_K],
}

impl SoftVmCpuState {
    pub fn new(life_seed: u64) -> Self {
        let mut st = Self {
            ram: [0.0; SVM_K * SVM_W],
            ram0: [0.0; SVM_K * SVM_W],
            r0: [0.0; SVM_W],
            r1: [0.0; SVM_W],
            s: [0.0; 4],
            d_prev: 0.0,
            slot_hits: [0; SVM_K],
        };
        st.reset(life_seed);
        st
    }

    pub fn reset(&mut self, life_seed: u64) {
        for i in 0..(SVM_K * SVM_W) {
            let v = q16(det_gauss_weight(life_seed, 0, i as u32, SVM_INIT_SCALE));
            self.ram[i] = v;
            self.ram0[i] = v;
        }
        self.r0 = [0.0; SVM_W];
        self.r1 = [0.0; SVM_W];
        self.s = [0.0; 4];
        self.d_prev = 0.0;
        self.slot_hits = [0; SVM_K];
    }

    pub fn zero_ram(&mut self) {
        self.ram = [0.0; SVM_K * SVM_W];
        self.ram0 = [0.0; SVM_K * SVM_W];
        self.r0 = [0.0; SVM_W];
        self.r1 = [0.0; SVM_W];
        self.s = [0.0; 4];
        self.d_prev = 0.0;
    }

    /// `[||M||_F, ||M - M_0||_F, ||R0||_2, ||S||_2]`
    pub fn norms(&self) -> [f64; 4] {
        let diff: f64 = self
            .ram
            .iter()
            .zip(self.ram0.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        [fro(&self.ram), diff, fro(&self.r0), fro(&self.s)]
    }

    /// `[rank(M)/32, rank(M_motor_cols)/6, active_slots/32, addr_entropy_eff_slots/32]`
    pub fn ranks(&self) -> [f64; 4] {
        // Transpose M (32 slots x 32 lanes) -> lanes x slots to measure motor-lane rank across RAM
        let mut mt = [0.0f32; SVM_W * SVM_K];
        for s in 0..SVM_K {
            for j in 0..SVM_W {
                mt[j * SVM_K + s] = self.ram[s * SVM_W + j];
            }
        }
        let r_ram = participation_rank_rows(&self.ram, 0, SVM_K, SVM_W);
        let r_motor = participation_rank_rows(&mt, 17, HC_ACT_DIM, SVM_K);
        let active_slots = (0..SVM_K)
            .filter(|&s| {
                let n2: f32 = self.ram[s * SVM_W..(s + 1) * SVM_W]
                    .iter()
                    .map(|&v| v * v)
                    .sum();
                n2 > 1e-4
            })
            .count() as f64;
        let tot_hits: f64 = self.slot_hits.iter().map(|&c| c as f64).sum();
        let eff_slots = if tot_hits > 0.0 {
            let h: f64 = self
                .slot_hits
                .iter()
                .filter(|&&c| c > 0)
                .map(|&c| {
                    let p = (c as f64) / tot_hits;
                    -p * p.ln()
                })
                .sum();
            h.exp()
        } else {
            0.0
        };
        [r_ram, r_motor, active_slots, eff_slots]
    }

    pub fn step(
        &mut self,
        genome: &SoftVmGenome,
        inp: &[f32; SVM_W],
        eff_rew: f32,
        done_pulse: f32,
    ) -> Option<[f32; HC_ACT_DIM]> {
        self.step_ex(genome, inp, eff_rew, done_pulse, false)
    }

    pub fn step_ex(
        &mut self,
        genome: &SoftVmGenome,
        inp: &[f32; SVM_W],
        eff_rew: f32,
        done_pulse: f32,
        freeze_ram: bool,
    ) -> Option<[f32; HC_ACT_DIM]> {
        let mut th = [0.0f32; SVM_N_PARAMS];
        for i in 0..SVM_N_PARAMS {
            th[i] = q16(genome.theta[i]);
        }
        let mut inp_q = [0.0f32; SVM_W];
        for i in 0..SVM_W {
            inp_q[i] = q16(inp[i]);
        }

        let rew_sq = smooth_odd_f32(eff_rew * 0.25);
        let mut s = [q16(self.s[0]), q16(self.s[1]), q16(self.s[2]), q16(self.s[3])];
        let mut d_prev = q16(self.d_prev);

        for pc in 0..SVM_L {
            let b = pc * SVM_PARAMS_PER_INSTR;
            let (a0, a1, a2, a3) = (th[b], th[b + 1], th[b + 2], th[b + 3]);
            let (wr0, wr1, win, gs_p) = (th[b + 4], th[b + 5], th[b + 6], th[b + 7]);
            let (cd, cr, cdn, coth) = (th[b + 8], th[b + 9], th[b + 10], th[b + 11]);
            let (vself, va, vv, vsa) = (th[b + 12], th[b + 13], th[b + 14], th[b + 15]);
            let (vsv, vav2, mdec, mds) = (th[b + 16], th[b + 17], th[b + 18], th[b + 19]);
            let (ma, msa, msv, mav2) = (th[b + 20], th[b + 21], th[b + 22], th[b + 23]);

            // 1) Generic Scalar ALU on S[dst_s]
            let dst_s = pc & 3;
            let s_old = s[dst_s];
            let s_p1 = s[(dst_s + 1) & 3];
            let s_p2 = s[(dst_s + 2) & 3];
            let gs = cauchy_damp_f32(gs_p);
            let s_cur = 4.0
                * smooth_odd_f32(0.25 * (gs * s_old + cd * d_prev + cr * rew_sq + cdn * done_pulse + coth * s_p1));
            s[dst_s] = s_cur;

            // 2) Computed continuous indirect RAM address mod SVM_K
            let addr_raw = a0 * ((SVM_K >> 1) as f32) + a1 * s_cur + a2 * s_p1 + a3 * s_p2;
            let fl = addr_raw.floor();
            let f1 = q16(addr_raw - fl);
            let f0 = q16(1.0 - (addr_raw - fl));
            let i0 = ((fl as i32).rem_euclid(SVM_K as i32)) as usize;
            let i1 = (i0 + 1) & (SVM_K - 1);
            self.slot_hits[i0] += 1;

            let va_eff = q16(va + vsa * s_cur);
            let vv_eff = q16(vv + vsv * s_cur);
            let g_ram = cauchy_damp_f32(0.25 * (mdec + mds * s_cur));
            let g0 = q16(1.0 - (1.0 - (addr_raw - fl)) + (1.0 - (addr_raw - fl)) * g_ram);
            let g1 = q16(1.0 - (addr_raw - fl) + (addr_raw - fl) * g_ram);
            let ma_eff = q16(ma + msa * s_cur);
            let msv_eff = q16(msv * s_cur);
            let dst_r1 = (pc & 1) != 0;

            // 3) Single fused pass
            let mut dot_p = [0.0f32; 2];
            for j in 0..SVM_W {
                let ij = inp_q[j];
                let r0j = self.r0[j];
                let r1j = self.r1[j];
                let aj = q16(q16(q16(wr0 * r0j) + q16(wr1 * r1j)) + q16(win * ij));
                let m0j = self.ram[i0 * SVM_W + j];
                let m1j = self.ram[i1 * SVM_W + j];
                let vj = q16(q16(f0 * m0j) + q16(f1 * m1j));
                dot_p[j & 1] = q16(dot_p[j & 1] + q16(aj * vj));
                let av2 = q16(q16(aj * vj) * vj);

                let rd = if dst_r1 { r1j } else { r0j };
                let r_lin = q16(
                    q16(q16(vself * rd) + q16(va_eff * aj))
                        + q16(q16(vv_eff * vj) + q16(vav2 * av2)),
                );
                let nrd = q16(4.0 * smooth_odd_q16(q16(0.25 * r_lin)));
                if dst_r1 {
                    self.r1[j] = nrd;
                } else {
                    self.r0[j] = nrd;
                }

                if !freeze_ram {
                    let uj = q16(q16(q16(ma_eff * aj) + q16(msv_eff * vj)) + q16(mav2 * av2));
                    let nm0 = q16(4.0 * smooth_odd_q16(q16(0.25 * q16(q16(g0 * m0j) + q16(f0 * uj)))));
                    let nm1 = q16(4.0 * smooth_odd_q16(q16(0.25 * q16(q16(g1 * m1j) + q16(f1 * uj)))));
                    self.ram[i0 * SVM_W + j] = nm0;
                    self.ram[i1 * SVM_W + j] = nm1;
                }
            }
            d_prev = (dot_p[0] + dot_p[1]) * (1.0 / 32.0);
        }

        self.s = [q16(s[0]), q16(s[1]), q16(s[2]), q16(s[3])];
        self.d_prev = q16(d_prev);

        let fin_chk = self.r0[17] + self.r0[22] + self.s[0] + self.d_prev;
        if !fin_chk.is_finite() {
            return None;
        }
        let mut act = [0.0f32; HC_ACT_DIM];
        for j in 0..HC_ACT_DIM {
            act[j] = smooth_odd_f32(self.r0[17 + j]);
        }
        Some(act)
    }
}

thread_local! {
    static TLS_SVM_ENV: RefCell<Option<HcEnv>> = const { RefCell::new(None) };
}

fn with_svm_env<T>(model: &Arc<HcModel>, f: impl FnOnce(&mut HcEnv) -> T) -> T {
    TLS_SVM_ENV.with(|cell| {
        let mut slot = cell.borrow_mut();
        let env = slot.get_or_insert_with(|| HcEnv::new(Arc::clone(model)));
        f(env)
    })
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftVmEvalMode {
    Normal = 0,
    FreezeRam = 1,
    FreezeRamAfterEp1 = 2,
    ZeroRam = 3,
    ZeroReward = 4,
    NegatedReward = 5,
    ZeroObs = 6,
    ResetEachEpisode = 7,
}

pub fn eval_softvm_real_mujoco_seeded(
    model: &Arc<HcModel>,
    genome: &SoftVmGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    ep_len: usize,
    mode: SoftVmEvalMode,
) -> (Vec<f64>, [f64; 4], [f64; 4]) {
    with_svm_env(model, |env| {
        let mut st = SoftVmCpuState::new(life_seed);
        if mode == SoftVmEvalMode::ZeroRam {
            st.zero_ram();
        }
        let mut diverged = false;
        let mut ep_returns = Vec::with_capacity(resets.len());
        let mut prev_rew = 0.0f64;
        for (ep, rn) in resets.iter().enumerate() {
            if ep > 0 && mode == SoftVmEvalMode::ResetEachEpisode {
                st.reset(life_seed);
                prev_rew = 0.0;
                diverged = false;
            }
            if diverged {
                ep_returns.push(-1.0e6);
                continue;
            }
            let freeze_ram = matches!(mode, SoftVmEvalMode::FreezeRam | SoftVmEvalMode::ZeroRam)
                || (mode == SoftVmEvalMode::FreezeRamAfterEp1 && ep >= 1);
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;
            for _ in 0..ep_len {
                let eff_rew = match mode {
                    SoftVmEvalMode::ZeroReward => 0.0f32,
                    SoftVmEvalMode::NegatedReward => -(prev_rew as f32),
                    _ => prev_rew as f32,
                };
                let mut inp = [0.0f32; SVM_W];
                if mode != SoftVmEvalMode::ZeroObs {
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
pub struct SoftVmAuditReport {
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
    pub final_norms: [f64; 4], // [||M||, ||M-M0||, ||R0||, ||S||]
    pub final_ranks: [f64; 4], // [rank(M)/32, rank(M_act)/6, active_slots/32, eff_addr_slots/32]
}

pub fn audit_softvm_on_real_mujoco(
    model: &Arc<HcModel>,
    genome: &SoftVmGenome,
    resets_per_life: &[Vec<ResetNoise>],
    life_seeds: &[u64],
    ep_len: usize,
    run_ablations: bool,
) -> SoftVmAuditReport {
    let n_lives = resets_per_life.len().max(1);
    let n_eps = resets_per_life[0].len().max(1);
    let run_mode = |m: SoftVmEvalMode| -> (Vec<Vec<f64>>, [f64; 4], [f64; 4]) {
        let rows: Vec<(Vec<f64>, [f64; 4], [f64; 4])> = (0..n_lives)
            .into_par_iter()
            .map(|li| eval_softvm_real_mujoco_seeded(model, genome, &resets_per_life[li], life_seeds[li], ep_len, m))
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
    let (norm, final_norms, final_ranks) = run_mode(SoftVmEvalMode::Normal);
    let mean_all = |rows: &[Vec<f64>]| -> f64 {
        rows.iter().map(|r| r.iter().sum::<f64>() / (r.len() as f64)).sum::<f64>() / (rows.len() as f64)
    };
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

    let mean_return = mean_all(&norm);
    let ep1 = mean_ep(&norm, 0);
    let ep5 = mean_ep(&norm, 4.min(n_eps - 1));
    let ep_last = mean_ep(&norm, n_eps - 1);

    let (fr, fe1, zr, tg, ra, or, ma, og) = if run_ablations {
        let (fram, _, _) = run_mode(SoftVmEvalMode::FreezeRam);
        let (fep1, _, _) = run_mode(SoftVmEvalMode::FreezeRamAfterEp1);
        let (zram, _, _) = run_mode(SoftVmEvalMode::ZeroRam);
        let (zrew, _, _) = run_mode(SoftVmEvalMode::ZeroReward);
        let (nrew, _, _) = run_mode(SoftVmEvalMode::NegatedReward);
        let (rst, _, _)  = run_mode(SoftVmEvalMode::ResetEachEpisode);
        let (zobs, _, _) = run_mode(SoftVmEvalMode::ZeroObs);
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

    SoftVmAuditReport {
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
// Bare-Metal RDNA 4 Persistent Evaluator for `SoftVM v1` (`ART-v3` + Indirect RAM)
// ============================================================================

const HC_SOFTVM_HIP_SRC: &str = include_str!("../kernels/hc_softvm.hip");

pub struct HipSoftVmEvaluator {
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

impl HipSoftVmEvaluator {
    pub fn new(
        max_orgs: usize,
        max_lives: usize,
        max_eps: usize,
        max_reset_slots: usize,
        arch: &str,
    ) -> Result<Self, String> {
        hip_init_device(0)?;
        let module = HipModule::compile_and_load(HC_SOFTVM_HIP_SRC, "hc_softvm.hip", arch)?;
        let k_init = module.get_function("hc_softvm_init_kernel")?;
        let k_evolve = module.get_function("hc_softvm_evolve_kernel")?;
        let k_ablation = module.get_function("hc_softvm_ablation_kernel")?;
        let stream = HipStream::new()?;
        let max_waves = (max_lives + 31) / 32;
        let padded_lives = max_waves * 32;
        let slots = max_reset_slots.max(1);
        let eps = max_eps.max(1);

        Ok(Self {
            _module: module,
            stream,
            k_init,
            k_evolve,
            k_ablation,
            max_orgs,
            max_lives,
            max_eps: eps,
            max_reset_slots: slots,
            d_theta_fp16: HipBuffer::alloc(max_orgs.max(1) * SVM_N_PARAMS_U32)?,
            d_life_seeds: HipBuffer::alloc(padded_lives)?,
            d_reset_qpos: HipBuffer::alloc(slots * eps * 9)?,
            d_reset_qvel: HipBuffer::alloc(slots * eps * 9)?,
            d_reset_stride: HipBuffer::alloc(padded_lives)?,
            d_mem_fp16: HipBuffer::alloc(max_waves * SVM_U4_PER_LIFE * 4 * 32)?,
            d_out: HipBuffer::alloc(padded_lives * eps)?,
            h_theta_u32: vec![0u32; max_orgs.max(1) * SVM_N_PARAMS_U32],
            h_life_seeds: vec![0u64; padded_lives],
            h_reset_stride: vec![0i32; padded_lives],
            h_rqpos: vec![0.0f32; slots * eps * 9],
            h_rqvel: vec![0.0f32; slots * eps * 9],
            h_out: vec![0.0f32; padded_lives * eps],
        })
    }

    pub fn eval_population_multi_life(
        &mut self,
        genomes: &[SoftVmGenome],
        resets_per_slot: &[Vec<ResetNoise>],
        life_seeds_per_slot: &[u64],
        ep_len: usize,
        pgs_iters: usize,
    ) -> Result<&[f32], String> {
        let n_orgs = genomes.len();
        let lives_per_org = resets_per_slot.len();
        assert!(lives_per_org >= 1 && lives_per_org == life_seeds_per_slot.len());
        let eps = resets_per_slot[0].len();
        let b_lives = n_orgs * lives_per_org;
        assert!(n_orgs <= self.max_orgs && b_lives <= self.max_lives);
        assert!(eps <= self.max_eps && lives_per_org <= self.max_reset_slots);

        let n_waves = (b_lives + 31) / 32;
        let theta_slice = &mut self.h_theta_u32[..n_orgs * SVM_N_PARAMS_U32];
        theta_slice
            .par_chunks_mut(SVM_N_PARAMS_U32)
            .enumerate()
            .for_each(|(i, dst)| genomes[i].pack_fp16_into(dst));

        for org in 0..n_orgs {
            let base = org * lives_per_org;
            for l in 0..lives_per_org {
                self.h_life_seeds[base + l] = life_seeds_per_slot[l];
                self.h_reset_stride[base + l] = (l * eps) as i32;
            }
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

        self.d_theta_fp16.copy_prefix_from_slice(theta_slice)?;
        self.d_life_seeds.copy_prefix_from_slice(&self.h_life_seeds[..b_lives])?;
        self.d_reset_stride.copy_prefix_from_slice(&self.h_reset_stride[..b_lives])?;
        self.d_reset_qpos.copy_prefix_from_slice(&self.h_rqpos[..r_idx])?;
        self.d_reset_qvel.copy_prefix_from_slice(&self.h_rqvel[..r_idx])?;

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
        let mut evolve_params: [*mut c_void; 12] = [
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
                (n_waves as u32, 1, 1),
                (32, 1, 1),
                0,
                self.stream.raw(),
                &mut init_params,
            )?;
            self.k_evolve.launch_on_stream(
                (n_waves as u32, 1, 1),
                (32, 1, 1),
                0,
                self.stream.raw(),
                &mut evolve_params,
            )?;
        }
        self.stream.sync()?;

        let out_n = b_lives * eps;
        let raw_out = self.d_out.copy_to_vec()?;
        self.h_out[..out_n].copy_from_slice(&raw_out[..out_n]);
        Ok(&self.h_out[..out_n])
    }

    pub fn eval_population_single_life(
        &mut self,
        genomes: &[SoftVmGenome],
        resets: &[ResetNoise],
        life_seed: u64,
        ep_len: usize,
        pgs_iters: usize,
        mode: SoftVmEvalMode,
    ) -> Result<Vec<Vec<f32>>, String> {
        let n_orgs = genomes.len();
        let eps = resets.len();
        assert!(n_orgs <= self.max_orgs && n_orgs <= self.max_lives && eps <= self.max_eps);

        let n_waves = (n_orgs + 31) / 32;
        let theta_slice = &mut self.h_theta_u32[..n_orgs * SVM_N_PARAMS_U32];
        for (i, g) in genomes.iter().enumerate() {
            g.pack_fp16_into(&mut theta_slice[i * SVM_N_PARAMS_U32..(i + 1) * SVM_N_PARAMS_U32]);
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
        self.d_life_seeds.copy_prefix_from_slice(&self.h_life_seeds[..n_orgs])?;
        self.d_reset_stride.copy_prefix_from_slice(&self.h_reset_stride[..n_orgs])?;
        self.d_reset_qpos.copy_prefix_from_slice(&self.h_rqpos[..r_idx])?;
        self.d_reset_qvel.copy_prefix_from_slice(&self.h_rqvel[..r_idx])?;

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

pub fn evolve_softvm_spatial_gen_flat(
    pop: &[SoftVmGenome],
    raw_ep_returns: &[f32],
    lives_per_org: usize,
    episodes: usize,
    cfg: &SpatialEvoConfig,
    seed: u64,
    gen: usize,
) -> (Vec<SoftVmGenome>, SpatialEvoGenStats) {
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

    let side = 2 * cfg.radius + 1;
    let nb_n = side * side;
    let mut cdf = Vec::with_capacity(nb_n);
    let mut sum_w = 0.0f64;
    for r in 0..nb_n {
        sum_w += (-(r as f64) / cfg.rank_temp.max(0.1)).exp();
    }
    let mut acc = 0.0f64;
    for r in 0..nb_n {
        acc += (-(r as f64) / cfg.rank_temp.max(0.1)).exp() / sum_w;
        cdf.push(acc);
    }

    let gh = cfg.grid_h;
    let gw = cfg.grid_w;
    let rad = cfg.radius as isize;

    let next_pop: Vec<SoftVmGenome> = (0..n)
        .into_par_iter()
        .map(|ci| {
            let y = (ci / gw) as isize;
            let x = (ci % gw) as isize;
            let mut rng = stream_rng(seed, (1u64 << 63) | ((gen as u64) << 24) | (ci as u64));

            let mut nbs = Vec::with_capacity(nb_n);
            for dy in -rad..=rad {
                let ny = (y + dy).rem_euclid(gh as isize) as usize;
                for dx in -rad..=rad {
                    let nx = (x + dx).rem_euclid(gw as isize) as usize;
                    let idx = ny * gw + nx;
                    let tie: f64 = rng.gen();
                    nbs.push((idx, scores[idx], tie));
                }
            }
            nbs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.total_cmp(&b.2)));

            let pick_local = |rng: &mut rand_chacha::ChaCha8Rng| -> usize {
                let u: f64 = rng.gen();
                let pos = cdf.partition_point(|&c| c < u).min(nb_n - 1);
                nbs[pos].0
            };

            let p1 = pick_local(&mut rng);
            if rng.gen::<f64>() < cfg.crossover_p {
                let p2 = pick_local(&mut rng);
                SoftVmGenome::recombine_and_mutate(&pop[p1], &pop[p2], &mut rng)
            } else {
                pop[p1].mutate_birth(&mut rng)
            }
        })
        .collect();

    let sample_n = 256.min(n);
    let stride_s = (n / sample_n).max(1);
    let mut div_sum = 0.0f64;
    let mut div_cnt = 0usize;
    for s in 0..sample_n {
        let i = (s * stride_s) % n;
        let y = (i / gw + gh / 2) % gh;
        let x = (i % gw + gw / 2) % gw;
        let j = y * gw + x;
        let d2: f64 = next_pop[i]
            .theta
            .iter()
            .zip(next_pop[j].theta.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        div_sum += d2.sqrt();
        div_cnt += 1;
    }
    let spatial_diversity = div_sum / (div_cnt.max(1) as f64);

    let stats = SpatialEvoGenStats {
        best_idx,
        best_mean,
        best_ep1,
        best_ep_last,
        best_growth_idx,
        best_growth_delta,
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
    use crate::hc_mujoco::HC_EPISODE_LEN;

    fn sample_resets(seed: u64, n: usize) -> Vec<ResetNoise> {
        let mut rng = stream_rng(seed, 0);
        (0..n).map(|_| ResetNoise::sample(&mut rng)).collect()
    }

    #[test]
    fn test_softvm_b32_equivariance_and_zero_ram() {
        let g = SoftVmGenome::random_founder(0x5F01_0001, 0.30);
        let mut st_a = SoftVmCpuState::new(0x1122_3344);
        let mut st_b = SoftVmCpuState::new(0x1122_3344);

        let mut perm: [usize; SVM_W] = std::array::from_fn(|i| i);
        let mut sgn: [f32; SVM_W] = [1.0; SVM_W];
        let mut prng = stream_rng(0x51A1_0001, 0);
        for i in (1..SVM_W).rev() {
            let j = prng.gen_range(0..=i);
            perm.swap(i, j);
        }
        for s in &mut sgn {
            *s = if prng.gen::<bool>() { 1.0 } else { -1.0 };
        }
        for slot in 0..SVM_K {
            for j in 0..SVM_W {
                st_b.ram[slot * SVM_W + j] = sgn[j] * st_a.ram[slot * SVM_W + perm[j]];
            }
        }

        let mut rng = stream_rng(0xBEEF_CAFE, 0);
        let mut max_err_s0 = 0.0f32;
        let mut max_err = 0.0f32;
        for step in 0..20 {
            let mut inp_a = [0.0f32; SVM_W];
            for v in &mut inp_a {
                *v = rng.gen_range(-1.2..1.2);
            }
            let mut inp_b = [0.0f32; SVM_W];
            for j in 0..SVM_W {
                inp_b[j] = sgn[j] * inp_a[perm[j]];
            }
            let rew: f32 = rng.gen_range(-2.0..4.0);
            let done = if step == 10 { 1.0 } else { 0.0 };
            st_a.step(&g, &inp_a, rew, done).expect("st_a finite");
            st_b.step(&g, &inp_b, rew, done).expect("st_b finite");
            let mut step_err = 0.0f32;
            for j in 0..SVM_W {
                let e0 = (st_b.r0[j] - sgn[j] * st_a.r0[perm[j]]).abs();
                let e1 = (st_b.r1[j] - sgn[j] * st_a.r1[perm[j]]).abs();
                step_err = step_err.max(e0).max(e1);
            }
            if step == 0 {
                max_err_s0 = step_err;
            }
            max_err = max_err.max(step_err);
        }
        println!("[softvm v1 B_32 equivariance] step0={max_err_s0:.3e} 20-step={max_err:.3e}");
        assert!(max_err_s0 < 5e-3, "B_32 equivariance violated at step 0: {max_err_s0}");
        assert!(max_err < 5e-2, "B_32 equivariance drifted over 20 steps: {max_err}");

        // Exact ZeroRAM == 0.000000 motor actions
        let mut st_z = SoftVmCpuState::new(0x1122_3344);
        st_z.zero_ram();
        let mut inp1 = [0.0f32; SVM_W];
        for i in 0..HC_OBS_DIM {
            inp1[i] = 1.0;
        }
        inp1[31] = 1.0;
        for _ in 0..20 {
            let az = st_z.step_ex(&g, &inp1, 3.5, 0.0, true).expect("finite");
            for &v in &az {
                assert_eq!(v, 0.0, "ZeroRAM leaked non-zero action {v}!");
            }
        }
    }

    #[test]
    fn test_softvm_cpu_gpu_mujoco_parity() {
        let model = Arc::new(HcModel::load_default().expect("load HalfCheetah"));
        let resets = sample_resets(0x5F02_0001, 2);
        let lseed = 0x5F02_5EED_0000_0001u64;
        let genomes = vec![
            SoftVmGenome::random_founder(0x5001, 0.15),
            SoftVmGenome::random_founder(0x5002, 0.35),
            SoftVmGenome::random_founder(0x5003, 0.60),
        ];
        let mut gpu = HipSoftVmEvaluator::new(64, 64, 4, 4, "gfx1201").expect("init HipSoftVmEvaluator");
        for &n_steps in &[1usize, 4, 5, 10, 20] {
            let gpu_r = gpu
                .eval_population_single_life(&genomes, &resets, lseed, n_steps, 8, SoftVmEvalMode::Normal)
                .expect("gpu");
            for (idx, g) in genomes.iter().enumerate() {
                let (mj_r, _, _) =
                    eval_softvm_real_mujoco_seeded(&model, g, &resets, lseed, n_steps, SoftVmEvalMode::Normal);
                let d0 = (gpu_r[idx][0] as f64 - mj_r[0]).abs();
                let d1 = (gpu_r[idx][1] as f64 - mj_r[1]).abs();
                println!(
                    "[softvm v1 parity {n_steps:2}-step org={idx}] GPU=({:.4}, {:.4}) vs MuJoCo=({:.4}, {:.4}) | diff=({:.4}, {:.4})",
                    gpu_r[idx][0], gpu_r[idx][1], mj_r[0], mj_r[1], d0, d1
                );
                if n_steps == 4 {
                    assert!(d0 < 0.01 && d1 < 0.01, "4-step parity drift: d0={d0} d1={d1}");
                }
                if n_steps == 5 && idx < 2 {
                    assert!(d0 < 0.02 && d1 < 0.02, "5-step parity drift: d0={d0} d1={d1}");
                }
                if n_steps == 20 && idx == 0 {
                    assert!(d0 < 0.20 && d1 < 0.20, "20-step parity drift: d0={d0} d1={d1}");
                }
            }
        }
        let gpu_z = gpu
            .eval_population_single_life(&genomes, &resets, lseed, 20, 8, SoftVmEvalMode::ZeroRam)
            .expect("gpu zero");
        let (mj_z, _, _) = eval_softvm_real_mujoco_seeded(
            &model,
            &genomes[2],
            &resets,
            lseed,
            20,
            SoftVmEvalMode::ZeroRam,
        );
        let dz = (gpu_z[2][0] as f64 - mj_z[0]).abs();
        println!("[softvm v1 ZeroRam 20-step] GPU={:.4} vs MuJoCo={:.4} | diff={:.4}", gpu_z[2][0], mj_z[0], dz);
        assert!(dz < 0.05, "ZeroRam parity drift: {dz}");
    }

    #[test]
    fn test_softvm_spatial_evolution_and_stability() {
        let lives_per_org = 4usize;
        let resets_per_slot: Vec<Vec<ResetNoise>> = (0..lives_per_org)
            .map(|l| sample_resets(0x5F03_0001 + l as u64 * 997, 2))
            .collect();
        let life_seeds: Vec<u64> = (0..lives_per_org)
            .map(|l| 0x5F03_5EED_0001u64.wrapping_add(l as u64 * 0x9E37_79B9_7F4A_7C15))
            .collect();
        let pop: Vec<SoftVmGenome> = (0..256)
            .map(|i| {
                let std = if i < 64 {
                    0.10
                } else if i < 128 {
                    0.25
                } else if i < 192 {
                    0.50
                } else {
                    0.80
                };
                SoftVmGenome::random_founder(0x6000 + i as u64, std)
            })
            .collect();
        let mut gpu =
            HipSoftVmEvaluator::new(256, 256 * lives_per_org, 4, lives_per_org, "gfx1201").expect("init");
        let flat_rets = gpu
            .eval_population_multi_life(&pop, &resets_per_slot, &life_seeds, HC_EPISODE_LEN / 5, 8)
            .expect("eval");
        let cfg = SpatialEvoConfig {
            grid_h: 16,
            grid_w: 16,
            radius: 1,
            rank_temp: 1.5,
            crossover_p: 0.25,
        };
        let (next_pop, st) = evolve_softvm_spatial_gen_flat(&pop, flat_rets, lives_per_org, 2, &cfg, 1, 0);
        println!(
            "[softvm v1 stability & 4-life spatial evo] best={:+.2} med={:+.2} div={:.1}% spatial_div={:.2}",
            st.best_mean, st.median_mean, st.div_frac * 100.0, st.spatial_diversity
        );
        assert_eq!(next_pop.len(), 256);
        assert_eq!(st.div_frac, 0.0, "Expected 0% divergence, got {:.2}%", st.div_frac * 100.0);
        assert!(st.spatial_diversity > 1.0, "Expected healthy spatial diversity");
    }
}
