//! Mechanistic interpretation of a `TcpuGenome` on HalfCheetah.
//!
//! Re-implements the TensorCPU interpreter with *taps* so that reward, noise and memory can be
//! perturbed per pathway (plasticity gate vs forward path), which the library eval modes cannot
//! separate. A bit-exact check against `TcpuState::step` runs first; every other number is only
//! meaningful if it passes.
//!
//! usage: hc_tcpu_interp <genome.json> [episodes=16] [lives=4]

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_EPISODE_LEN, HC_OBS_DIM};
use bitlearn::hc_tcpu::{
    det_step_z, eval_tcpu_real_mujoco_seeded, TcpuEvalMode, TcpuGenome, TcpuInstr, TcpuState,
    OP_M_READ, OP_M_WRITE, OP_S_BILIN, OP_S_DAMP, OP_V_DAMP, OP_V_DOT, OP_V_LIN, OP_V_NL,
    OP_V_NORM, TCPU_K, TCPU_NS, TCPU_NV, TCPU_W,
};
use bitlearn::hc_unifield::{f16_bits_to_f32, f32_to_f16_bits};
use bitlearn::rng::stream_rng;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;

const RMS_EPS: f32 = 1e-8;
const RMS_CLIP: f32 = 10.0;
const OBS_NAMES: [&str; HC_OBS_DIM] = [
    "rootz", "pitch", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot", "vx", "vz", "vpitch",
    "v_bthigh", "v_bshin", "v_bfoot", "v_fthigh", "v_fshin", "v_ffoot",
];
const ACT_NAMES: [&str; HC_ACT_DIM] = ["bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"];

#[inline]
fn q16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}
#[inline]
fn cauchy(g: f32) -> f32 {
    1.0 / (1.0 + g * g)
}

/// What a pathway sees in place of the true normalized reward.
#[derive(Clone, Copy, PartialEq)]
enum Rew {
    Real,
    Zero,
    Neg,
    /// The true reward from `k` steps earlier (same marginal, broken timing).
    Lag(usize),
    /// A constant in place of reward (plasticity without reward information).
    Const(f32),
    Abs,
}

/// What a pathway sees in place of the true per-step noise port `Z_t`.
#[derive(Clone, Copy, PartialEq)]
enum Noise {
    Real,
    Zero,
    /// An independent stream with identical statistics (breaks write/forward noise identity).
    Foreign,
    /// The same sequence every episode (indexed by step within the episode).
    Replay,
}

#[derive(Clone, Copy)]
struct Taps {
    rew_s: Rew,
    rew_v: Rew,
    rew_mw: Rew,
    z_fwd: Noise,
    z_mw: Noise,
    freeze: bool,
}

impl Taps {
    const NORMAL: Self = Self {
        rew_s: Rew::Real,
        rew_v: Rew::Real,
        rew_mw: Rew::Real,
        z_fwd: Noise::Real,
        z_mw: Noise::Real,
        freeze: false,
    };
    fn rew_all(r: Rew) -> Self {
        Self { rew_s: r, rew_v: r, rew_mw: r, ..Self::NORMAL }
    }
}

/// Per-pathway (S, V, MW) reward/done context.
#[derive(Clone, Copy)]
struct Ctx {
    rew: [f32; 3],
    done: f32,
}

struct Vm<'a> {
    g: &'a TcpuGenome,
    st: TcpuState,
    rew_hist: VecDeque<f32>,
}

impl<'a> Vm<'a> {
    fn new(g: &'a TcpuGenome, seed: u64) -> Self {
        Self { g, st: TcpuState::new(seed), rew_hist: VecDeque::new() }
    }

    fn norm_obs(&mut self, raw: &[f32]) -> [f32; TCPU_W] {
        let st = &mut self.st;
        let count = st.obs_count;
        let total = count + 1.0;
        let mut out = [0.0f32; TCPU_W];
        for j in 0..HC_OBS_DIM {
            let x = raw[j];
            let delta = x - st.obs_mean[j];
            let m = st.obs_mean[j] + delta / total;
            let v = ((st.obs_var[j] * count + delta * delta * count / total) / total).max(0.0);
            st.obs_mean[j] = m;
            st.obs_var[j] = v;
            out[j] = q16(((x - m) / (v + RMS_EPS).sqrt()).clamp(-RMS_CLIP, RMS_CLIP));
        }
        st.obs_count = total;
        out[23] = 1.0;
        out
    }

    fn norm_rew(&mut self, r: f32) -> f32 {
        let st = &mut self.st;
        let count = st.rew_count;
        let total = count + 1.0;
        st.rew_msq = ((st.rew_msq * count + r * r) / total).max(0.0);
        st.rew_count = total;
        (r / (st.rew_msq + RMS_EPS).sqrt()).clamp(-RMS_CLIP, RMS_CLIP)
    }

    fn tap_rew(&self, t: Rew, r: f32) -> f32 {
        match t {
            Rew::Real => r,
            Rew::Zero => 0.0,
            Rew::Neg => -r,
            Rew::Lag(k) => self.rew_hist.get(k).copied().unwrap_or(0.0),
            Rew::Const(c) => c,
            Rew::Abs => r.abs(),
        }
    }

    fn dot_s7(&self, c: &[f32; 7], rew: f32, done: f32) -> f32 {
        let s = &self.st.s;
        q16(c[0]) * s[0]
            + q16(c[1]) * s[1]
            + q16(c[2]) * s[2]
            + q16(c[3]) * s[3]
            + q16(c[4]) * rew
            + q16(c[5]) * done
            + q16(c[6])
    }

    fn mix_v6(&self, c: &[f32; 7], i: &[f32; TCPU_W], z: &[f32; TCPU_W]) -> [f32; TCPU_W] {
        let k: [f32; 6] = std::array::from_fn(|n| q16(c[n]));
        let v = &self.st.v;
        std::array::from_fn(|j| {
            let mut acc = q16(k[0] * v[0][j]);
            acc = q16(acc + q16(k[1] * v[1][j]));
            acc = q16(acc + q16(k[2] * v[2][j]));
            acc = q16(acc + q16(k[3] * v[3][j]));
            acc = q16(acc + q16(k[4] * i[j]));
            if k[5] != 0.0 {
                acc = q16(acc + q16(k[5] * z[j]));
            }
            acc
        })
    }

    fn scatter(&mut self, tmp: &[f32; TCPU_W], w: &[f32; 4]) {
        for d in 0..TCPU_NV {
            if w[d] == 0.0 {
                continue;
            }
            let wd = q16(w[d]);
            for j in 0..TCPU_W {
                self.st.v[d][j] = q16(self.st.v[d][j] + q16(wd * tmp[j]));
            }
        }
    }

    /// One VM step. `gates` receives the M_WRITE gate value per program counter.
    fn exec(
        &mut self,
        i16: &[f32; TCPU_W],
        z_fwd: &[f32; TCPU_W],
        z_mw: &[f32; TCPU_W],
        ctx: Ctx,
        freeze: bool,
        gates: &mut Vec<(usize, f32)>,
    ) -> Option<[f32; HC_ACT_DIM]> {
        let [rs, rv, rmw] = ctx.rew;
        let dn = ctx.done;
        let g = self.g;
        for (pc, ins) in g.ops.iter().enumerate() {
            let ins: &TcpuInstr = ins;
            let w = ins.w.map(q16);
            let m_idx = (ins.m_idx as usize) % TCPU_K;
            let m_src = (ins.m_src as usize) % TCPU_K;
            match ins.op {
                OP_S_BILIN => {
                    let pq = self.dot_s7(&ins.p, rs, dn) * self.dot_s7(&ins.q, rs, dn);
                    for d in 0..TCPU_NS {
                        self.st.s[d] += w[d] * pq;
                    }
                }
                OP_S_DAMP => {
                    let gv = self.dot_s7(&ins.g, rs, dn);
                    for d in 0..TCPU_NS {
                        self.st.s[d] *= cauchy(w[d] * gv);
                    }
                }
                OP_V_LIN => {
                    let gv = self.dot_s7(&ins.g, rv, dn);
                    let x = self.mix_v6(&ins.p, i16, z_fwd);
                    self.scatter(&x, &w.map(|wd| wd * gv));
                }
                OP_V_NL => {
                    let x = self.mix_v6(&ins.p, i16, z_fwd);
                    let y = self.mix_v6(&ins.q, i16, z_fwd);
                    let (g0, g1) = (q16(ins.g[0]), q16(ins.g[1]));
                    let tmp = std::array::from_fn(|j| {
                        let y2 = q16(y[j] * y[j]);
                        q16(x[j] * q16(q16(g0 + q16(g1 * y2)) / q16(1.0 + y2)))
                    });
                    self.scatter(&tmp, &w);
                }
                OP_V_DAMP => {
                    let gv = self.dot_s7(&ins.g, rv, dn);
                    for d in 0..TCPU_NV {
                        if w[d] == 0.0 {
                            continue;
                        }
                        let dg = q16(cauchy(w[d] * gv));
                        for j in 0..TCPU_W {
                            self.st.v[d][j] = q16(dg * self.st.v[d][j]);
                        }
                    }
                }
                OP_V_NORM => {
                    let x = self.mix_v6(&ins.p, i16, z_fwd);
                    let (mut de, mut do_) = (0.0f32, 0.0f32);
                    for j in 0..12 {
                        de = q16(de + q16(x[2 * j] * x[2 * j]));
                        do_ = q16(do_ + q16(x[2 * j + 1] * x[2 * j + 1]));
                    }
                    let inv = q16(1.0 / (((de + do_) * (1.0 / 24.0)).max(0.0) + 0.01).sqrt());
                    self.scatter(&x.map(|v| q16(inv * v)), &w);
                }
                OP_V_DOT => {
                    let x = self.mix_v6(&ins.p, i16, z_fwd);
                    let y = self.mix_v6(&ins.q, i16, z_fwd);
                    let (mut de, mut do_) = (0.0f32, 0.0f32);
                    for j in 0..12 {
                        de = q16(de + q16(x[2 * j] * y[2 * j]));
                        do_ = q16(do_ + q16(x[2 * j + 1] * y[2 * j + 1]));
                    }
                    let dt = (de + do_) * (1.0 / 24.0);
                    for d in 0..TCPU_NS {
                        self.st.s[d] += w[d] * dt;
                    }
                }
                OP_M_READ => {
                    let (qa, qb) = (q16(ins.q[0]), q16(ins.q[1]));
                    let (do_f, do_t) = (qa != 0.0, qb != 0.0);
                    if (do_f || do_t) && w.iter().any(|&x| x != 0.0) {
                        let x = self.mix_v6(&ins.p, i16, z_fwd);
                        let mk = &self.st.m[m_idx];
                        let mut yt = [0.0f32; TCPU_W];
                        let mut yf = [0.0f32; TCPU_W];
                        for r in 0..TCPU_W {
                            let base = r * TCPU_W;
                            if do_f {
                                let (mut de, mut do_) = (0.0f32, 0.0f32);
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
                        self.scatter(&yt, &w);
                    }
                }
                OP_M_WRITE => {
                    if !freeze && w.iter().any(|&x| x != 0.0) {
                        let gv = self.dot_s7(&ins.g, rmw, dn);
                        gates.push((pc, gv));
                        let dg = q16(cauchy(0.05 * w[1]) * cauchy(0.05 * w[2] * gv));
                        let sc_out = 0.05 * w[0] * gv;
                        let sc_mix = q16(0.05 * w[3] * gv);
                        let a_s = q16(ins.q[6]);
                        let (do_out, do_mix) = (w[0] != 0.0, w[3] != 0.0);
                        let do_adapt = a_s != 0.0 && (do_out || do_mix);
                        let zero = [0.0f32; TCPU_W];
                        let u = if do_out { self.mix_v6(&ins.p, i16, z_mw) } else { zero };
                        let v = if do_out { self.mix_v6(&ins.q, i16, z_mw) } else { zero };
                        let src = self.st.m[m_src];
                        let md = &mut self.st.m[m_idx];
                        for r in 0..TCPU_W {
                            let sr = if do_out { q16(sc_out * u[r]) } else { 0.0 };
                            let base = r * TCPU_W;
                            for j in 0..TCPU_W {
                                let mut upd = 0.0f32;
                                if do_out {
                                    upd = q16(upd + q16(sr * v[j]));
                                }
                                if do_mix {
                                    upd = q16(upd + q16(sc_mix * src[base + j]));
                                }
                                if do_adapt {
                                    let am = q16(a_s * src[base + j]);
                                    upd = q16(upd / q16(1.0 + q16(am * am)));
                                }
                                md[base + j] = q16(q16(dg * md[base + j]) + upd);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if !self.st.s.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut act = [0.0f32; HC_ACT_DIM];
        for k in 0..HC_ACT_DIM {
            let v = self.st.v[0][17 + k];
            if !v.is_finite() {
                return None;
            }
            act[k] = v.clamp(-1.0, 1.0);
        }
        for d in 0..TCPU_NS {
            self.st.s[d] *= cauchy(q16(g.s_damp[d]));
        }
        for d in 0..TCPU_NV {
            let vk = cauchy(q16(g.v_damp[d]));
            if vk != 1.0 {
                let vk = q16(vk);
                for j in 0..TCPU_W {
                    self.st.v[d][j] = q16(vk * self.st.v[d][j]);
                }
            }
        }
        Some(act)
    }

    /// Full environment-facing step with taps. `ep_step` indexes replayed noise.
    fn step(
        &mut self,
        obs: &[f32; HC_OBS_DIM],
        prev_rew: f32,
        done: f32,
        taps: Taps,
        ep_step: u64,
        gates: &mut Vec<(usize, f32)>,
    ) -> Option<([f32; HC_ACT_DIM], f32)> {
        let i16 = self.norm_obs(obs);
        let rn = if self.st.steps_done > 0 { self.norm_rew(prev_rew) } else { 0.0 };
        let seed = self.st.life_seed;
        let t = self.st.steps_done;
        let real = det_step_z(seed, t);
        let pick = |n: Noise| match n {
            Noise::Real => real,
            Noise::Zero => [0.0; TCPU_W],
            Noise::Foreign => det_step_z(seed ^ 0xF0E1_D2C3_B4A5_9687, t),
            Noise::Replay => det_step_z(seed, ep_step),
        };
        let (zf, zm) = (pick(taps.z_fwd), pick(taps.z_mw));
        let ctx = Ctx {
            rew: [
                self.tap_rew(taps.rew_s, rn),
                self.tap_rew(taps.rew_v, rn),
                self.tap_rew(taps.rew_mw, rn),
            ],
            done,
        };
        self.rew_hist.push_front(rn);
        self.rew_hist.truncate(64);
        let out = self.exec(&i16, &zf, &zm, ctx, taps.freeze, gates)?;
        self.st.steps_done += 1;
        Some((out, rn))
    }
}

#[derive(Default, Clone)]
struct Trace {
    ep_ret: Vec<f64>,
    /// ep1 return per 100-step block
    ep1_blocks: Vec<f64>,
    /// last-episode actions, vx, rew_norm, gate(pc of first M_WRITE)
    acts: Vec<[f64; HC_ACT_DIM]>,
    vx: Vec<f64>,
    rn: Vec<f64>,
    gate: Vec<f64>,
}

struct Life<'a> {
    model: &'a Arc<HcModel>,
    resets: &'a [ResetNoise],
}

impl Life<'_> {
    /// Run a full life from whatever state `vm` holds (callers may pre-install a transplanted M).
    fn run(
        &self,
        vm: &mut Vm,
        taps: Taps,
        reset_each_ep: bool,
        record_last: bool,
        freeze_after: Option<usize>,
    ) -> Trace {
        let mut env = HcEnv::new(Arc::clone(self.model));
        let mut tr = Trace::default();
        let mut prev_rew = 0.0f64;
        let n = self.resets.len();
        let mut gates = Vec::new();
        for (ep, rn) in self.resets.iter().enumerate() {
            if ep > 0 && reset_each_ep {
                vm.st = TcpuState::new(vm.st.life_seed);
                vm.rew_hist.clear();
                prev_rew = 0.0;
            }
            let mut taps = taps;
            if freeze_after.is_some_and(|k| ep >= k) {
                taps.freeze = true;
            }
            let mut obs = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done = if ep > 0 { 1.0f32 } else { 0.0 };
            let mut ret = 0.0f64;
            let mut block = 0.0f64;
            let mut dead = false;
            for t in 0..HC_EPISODE_LEN {
                let o: [f32; HC_OBS_DIM] = obs.map(|x| x as f32);
                gates.clear();
                let Some((a, rnorm)) = vm.step(&o, prev_rew as f32, done, taps, t as u64, &mut gates)
                else {
                    dead = true;
                    break;
                };
                done = 0.0;
                let act = a.map(|x| x as f64);
                let (nobs, r) = env.step(&act);
                if !r.is_finite() {
                    dead = true;
                    break;
                }
                if record_last && ep == n - 1 {
                    tr.acts.push(act);
                    tr.vx.push(nobs[8]);
                    tr.rn.push(rnorm as f64);
                    tr.gate.push(gates.first().map_or(0.0, |&(_, g)| g as f64));
                }
                obs = nobs;
                prev_rew = r;
                ret += r;
                block += r;
                if ep == 0 && t % 100 == 99 {
                    tr.ep1_blocks.push(block);
                    block = 0.0;
                }
            }
            tr.ep_ret.push(if dead { -100.0 } else { ret });
            if dead {
                break;
            }
        }
        while tr.ep_ret.len() < n {
            tr.ep_ret.push(-100.0);
        }
        tr
    }
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len().max(1) as f64
}
fn corr(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        c += (x - ma) * (y - mb);
        va += (x - ma).powi(2);
        vb += (y - mb).powi(2);
    }
    c / (va * vb).sqrt().max(1e-12)
}

/// Effective learned obs→action gain from all M_READ ops on matrix `k`, using `dm` (24x24)
/// as the matrix and assuming the query is its `I` component only.
fn read_gain(g: &TcpuGenome, k: usize, dm: &[f32]) -> [[f64; HC_OBS_DIM]; HC_ACT_DIM] {
    let mut out = [[0.0; HC_OBS_DIM]; HC_ACT_DIM];
    for ins in &g.ops {
        if ins.op != OP_M_READ || (ins.m_idx as usize) % TCPU_K != k || ins.w[0] == 0.0 {
            continue;
        }
        let (qa, qb, ci, w0) = (ins.q[0] as f64, ins.q[1] as f64, ins.p[4] as f64, ins.w[0] as f64);
        for a in 0..HC_ACT_DIM {
            let r = 17 + a;
            for o in 0..HC_OBS_DIM {
                // y[r] = qa * sum_j M[r][j] x[j] + qb * sum_j M[j][r] x[j]
                let m_f = dm[r * TCPU_W + o] as f64;
                let m_t = dm[o * TCPU_W + r] as f64;
                out[a][o] += w0 * ci * (qa * m_f + qb * m_t);
            }
        }
    }
    out
}

fn flat(k: &[[f64; HC_OBS_DIM]; HC_ACT_DIM]) -> Vec<f64> {
    k.iter().flat_map(|r| r.iter().copied()).collect()
}
fn cos(a: &[f64], b: &[f64]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    d / (na * nb).max(1e-12)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: hc_tcpu_interp <genome.json> [episodes] [lives]");
    let episodes: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let lives: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
    let g: TcpuGenome =
        serde_json::from_str(&std::fs::read_to_string(path).expect("read")).expect("json");
    let model = HcModel::load_default().expect("load HalfCheetah");
    let resets: Vec<Vec<ResetNoise>> = (0..lives)
        .map(|li| {
            let mut rng = stream_rng(0x888B_0001 + li as u64, 0);
            (0..episodes).map(|_| ResetNoise::sample(&mut rng)).collect()
        })
        .collect();
    let seeds: Vec<u64> = (0..lives).map(|li| 0x6669_0001 + li as u64).collect();
    let life = |li: usize| Life { model: &model, resets: &resets[li] };

    // --- 0. bit-exact check against the library interpreter ---
    let lib: Vec<Vec<f64>> = (0..lives)
        .into_par_iter()
        .map(|li| {
            eval_tcpu_real_mujoco_seeded(
                &model,
                &g,
                &resets[li],
                seeds[li],
                HC_EPISODE_LEN,
                TcpuEvalMode::Normal,
            )
            .0
        })
        .collect();
    let mine: Vec<Trace> = (0..lives)
        .into_par_iter()
        .map(|li| life(li).run(&mut Vm::new(&g, seeds[li]), Taps::NORMAL, false, true, None))
        .collect();
    let exact = lib.iter().zip(&mine).all(|(a, b)| a == &b.ep_ret);
    println!("=== 0. reimplementation check: bit-exact vs library = {exact} ===");
    assert!(exact, "tapped interpreter diverges from library; nothing below is valid");

    let summarize = |rows: &[Trace]| -> (f64, f64, f64, f64) {
        let ep = |e: usize| mean(&rows.iter().map(|r| r.ep_ret[e]).collect::<Vec<_>>());
        let all = mean(&rows.iter().map(|r| mean(&r.ep_ret)).collect::<Vec<_>>());
        (all, ep(0), ep(1.min(episodes - 1)), ep(episodes - 1))
    };
    let run_all = |taps: Taps, reset_each: bool, freeze_after: Option<usize>| -> Vec<Trace> {
        (0..lives)
            .into_par_iter()
            .map(|li| life(li).run(&mut Vm::new(&g, seeds[li]), taps, reset_each, false, freeze_after))
            .collect()
    };
    let print_row = |name: &str, rows: &[Trace]| {
        let (all, e1, e2, en) = summarize(rows);
        println!("  {name:<44} mean={all:+7.1}  ep1={e1:+7.1}  ep2={e2:+7.1}  ep{episodes}={en:+7.1}");
    };

    // --- 1. reward routing ---
    println!("\n=== 1. REWARD ROUTING (S = scalar regs, V = V_LIN/V_DAMP gates, MW = M_WRITE gate) ===");
    print_row("normal", &mine);
    let rew_cases: Vec<(&str, Taps)> = vec![
        ("all zero", Taps::rew_all(Rew::Zero)),
        ("all negated", Taps::rew_all(Rew::Neg)),
        ("MW only zero", Taps { rew_mw: Rew::Zero, ..Taps::NORMAL }),
        ("MW only negated", Taps { rew_mw: Rew::Neg, ..Taps::NORMAL }),
        ("S only zero", Taps { rew_s: Rew::Zero, ..Taps::NORMAL }),
        ("S only negated", Taps { rew_s: Rew::Neg, ..Taps::NORMAL }),
        ("V only zero", Taps { rew_v: Rew::Zero, ..Taps::NORMAL }),
        ("V only negated", Taps { rew_v: Rew::Neg, ..Taps::NORMAL }),
        ("S+V negated (plasticity sees truth)", Taps { rew_s: Rew::Neg, rew_v: Rew::Neg, ..Taps::NORMAL }),
        ("S+MW negated (forward V sees truth)", Taps { rew_s: Rew::Neg, rew_mw: Rew::Neg, ..Taps::NORMAL }),
        ("all lag 1", Taps::rew_all(Rew::Lag(1))),
        ("all lag 5", Taps::rew_all(Rew::Lag(5))),
        ("all lag 50", Taps::rew_all(Rew::Lag(50))),
        ("MW lag 50", Taps { rew_mw: Rew::Lag(50), ..Taps::NORMAL }),
        ("MW const +1.05 (no reward info)", Taps { rew_mw: Rew::Const(1.05), ..Taps::NORMAL }),
        ("MW const +0.5", Taps { rew_mw: Rew::Const(0.5), ..Taps::NORMAL }),
        ("MW |rew|", Taps { rew_mw: Rew::Abs, ..Taps::NORMAL }),
        ("all |rew| (sign blind)", Taps::rew_all(Rew::Abs)),
    ];
    for (name, taps) in &rew_cases {
        print_row(name, &run_all(*taps, false, None));
    }

    // --- 2. noise ---
    println!("\n=== 2. NOISE PORT Z (fwd = V ops + M_READ query, MW = M_WRITE outer-product factors) ===");
    let z_cases: Vec<(&str, Taps)> = vec![
        ("Z zero everywhere", Taps { z_fwd: Noise::Zero, z_mw: Noise::Zero, ..Taps::NORMAL }),
        ("Z zero in fwd only", Taps { z_fwd: Noise::Zero, ..Taps::NORMAL }),
        ("Z zero in MW only", Taps { z_mw: Noise::Zero, ..Taps::NORMAL }),
        ("MW sees foreign Z (credit link cut)", Taps { z_mw: Noise::Foreign, ..Taps::NORMAL }),
        ("Z replayed per episode (both)", Taps { z_fwd: Noise::Replay, z_mw: Noise::Replay, ..Taps::NORMAL }),
    ];
    for (name, taps) in &z_cases {
        print_row(name, &run_all(*taps, false, None));
    }

    // --- 3. memory: what is stored, and is it the policy? ---
    println!("\n=== 3. MEMORY CONTENT (which matrices are written / read, and transplant tests) ===");
    for (pc, ins) in g.ops.iter().enumerate() {
        if ins.op == OP_M_READ || ins.op == OP_M_WRITE {
            let kind = if ins.op == OP_M_READ { "READ " } else { "WRITE" };
            println!(
                "  pc={pc:2} {kind} M{} (src M{})  w=[{:+.4},{:+.4},{:+.4},{:+.4}]",
                ins.m_idx % 4,
                ins.m_src % 4,
                ins.w[0],
                ins.w[1],
                ins.w[2],
                ins.w[3]
            );
        }
    }
    // End-of-life matrices per life (normal and negated reward).
    let end_state = |taps: Taps, li: usize| -> TcpuState {
        let mut vm = Vm::new(&g, seeds[li]);
        life(li).run(&mut vm, taps, false, false, None);
        vm.st
    };
    let normal_end: Vec<TcpuState> = (0..lives).into_par_iter().map(|li| end_state(Taps::NORMAL, li)).collect();
    let neg_end: Vec<TcpuState> =
        (0..lives).into_par_iter().map(|li| end_state(Taps::rew_all(Rew::Neg), li)).collect();
    for k in 0..TCPU_K {
        let d: f64 = mean(
            &normal_end
                .iter()
                .map(|s| {
                    s.m[k].iter().zip(&s.m0[k]).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt()
                })
                .collect::<Vec<_>>(),
        );
        let read = g.ops.iter().any(|o| o.op == OP_M_READ && o.m_idx as usize % 4 == k && o.w.iter().any(|&w| w != 0.0))
            || g.ops.iter().any(|o| o.op == OP_M_WRITE && o.m_src as usize % 4 == k && o.w[3] != 0.0);
        println!("  M{k}: mean ||M-M0||_F at end of life = {d:8.2}   read by program: {read}");
    }

    // Transplant: install a learned M into a fresh life (fresh V/S/normalizers), frozen or plastic.
    let transplant = |src: &[TcpuState], dst_seed_shift: usize, freeze: bool, taps: Taps| -> Vec<Trace> {
        (0..lives)
            .into_par_iter()
            .map(|li| {
                let s = (li + dst_seed_shift) % lives;
                let mut vm = Vm::new(&g, seeds[li]);
                vm.st.m = src[s].m;
                vm.st.m0 = src[s].m0;
                life(li).run(&mut vm, Taps { freeze, ..taps }, false, false, None)
            })
            .collect()
    };
    print_row("fresh life, init M, frozen (=FreezeRam)", &run_all(Taps { freeze: true, ..Taps::NORMAL }, false, None));
    print_row("own learned M, frozen", &transplant(&normal_end, 0, true, Taps::NORMAL));
    print_row("other life's learned M, frozen", &transplant(&normal_end, 1, true, Taps::NORMAL));
    print_row("own NEG-learned M, frozen", &transplant(&neg_end, 0, true, Taps::NORMAL));
    print_row("own NEG-learned M, plastic (relearn)", &transplant(&neg_end, 0, false, Taps::NORMAL));
    print_row("own learned M, plastic, reward negated", &transplant(&normal_end, 0, false, Taps::rew_all(Rew::Neg)));
    print_row("freeze after ep 1", &run_all(Taps::NORMAL, false, Some(1)));
    print_row("freeze after ep 4", &run_all(Taps::NORMAL, false, Some(4)));

    // Learned read gain (obs -> action) on the plastic matrices.
    for k in 0..TCPU_K {
        let any_write = g.ops.iter().any(|o| o.op == OP_M_WRITE && o.m_idx as usize % 4 == k && o.w[0] != 0.0);
        let any_read = g.ops.iter().any(|o| o.op == OP_M_READ && o.m_idx as usize % 4 == k && o.w[0] != 0.0);
        if !(any_write && any_read) {
            continue;
        }
        let gain = |s: &TcpuState| {
            let dm: Vec<f32> = s.m[k].iter().zip(&s.m0[k]).map(|(a, b)| a - b).collect();
            flat(&read_gain(&g, k, &dm))
        };
        let init_gain = |s: &TcpuState| flat(&read_gain(&g, k, &s.m0[k]));
        let gn: Vec<Vec<f64>> = normal_end.iter().map(gain).collect();
        let gneg: Vec<Vec<f64>> = neg_end.iter().map(gain).collect();
        let g0: Vec<Vec<f64>> = normal_end.iter().map(init_gain).collect();
        let nrm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        println!("\n  M{k} learned obs->action gain via V0 (query = I component only):");
        println!(
            "    ||K_learned||={:.3}  ||K_init||={:.3}  (mean over lives)",
            mean(&gn.iter().map(|v| nrm(v)).collect::<Vec<_>>()),
            mean(&g0.iter().map(|v| nrm(v)).collect::<Vec<_>>())
        );
        let mut cross = Vec::new();
        for a in 0..lives {
            for b in (a + 1)..lives {
                cross.push(cos(&gn[a], &gn[b]));
            }
        }
        let negc: Vec<f64> = (0..lives).map(|l| cos(&gn[l], &gneg[l])).collect();
        println!(
            "    cos(K_life_a, K_life_b) mean={:+.3}  |  cos(K_normal, K_negreward) same life mean={:+.3}",
            mean(&cross),
            mean(&negc)
        );
        let avg: Vec<f64> = (0..gn[0].len()).map(|i| mean(&gn.iter().map(|v| v[i]).collect::<Vec<_>>())).collect();
        let mut idx: Vec<usize> = (0..avg.len()).collect();
        idx.sort_by(|&a, &b| avg[b].abs().partial_cmp(&avg[a].abs()).unwrap());
        println!("    top life-averaged entries (action <- obs):");
        for &i in idx.iter().take(10) {
            println!("      {:>7} <- {:<9} {:+.3}", ACT_NAMES[i / HC_OBS_DIM], OBS_NAMES[i % HC_OBS_DIM], avg[i]);
        }
    }

    // --- 4. learning dynamics ---
    println!("\n=== 4. DYNAMICS ===");
    let blocks = |rows: &[Trace]| -> String {
        (0..rows[0].ep1_blocks.len())
            .map(|b| format!("{:+5.0}", mean(&rows.iter().map(|r| r.ep1_blocks[b]).collect::<Vec<_>>())))
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!("  ep1 return per 100-step block:");
    println!("    normal      {}", blocks(&mine));
    println!("    frozen M    {}", blocks(&run_all(Taps { freeze: true, ..Taps::NORMAL }, false, None)));
    println!("    reward zero {}", blocks(&run_all(Taps::rew_all(Rew::Zero), false, None)));
    println!("    MW rew zero {}", blocks(&run_all(Taps { rew_mw: Rew::Zero, ..Taps::NORMAL }, false, None)));
    println!("  per-episode return (normal, mean over lives):");
    let per_ep: Vec<String> = (0..episodes)
        .map(|e| format!("{:+.0}", mean(&mine.iter().map(|r| r.ep_ret[e]).collect::<Vec<_>>())))
        .collect();
    println!("    {}", per_ep.join(" "));

    // Last-episode behaviour, life 0.
    let tr = &mine[0];
    let n = tr.acts.len();
    println!("\n  last episode, life 0 ({n} steps): mean vx={:+.3}", mean(&tr.vx));
    let ac0: Vec<f64> = tr.acts.iter().map(|a| a[0]).collect();
    let mut best = (0usize, -1.0f64);
    for lag in 2..40 {
        let c = corr(&ac0[..n - lag], &ac0[lag..]);
        if c > best.1 {
            best = (lag, c);
        }
    }
    println!(
        "  gait: act[bthigh] autocorr peak at lag {} steps ({:.2} s, {:.1} Hz), r={:.3}",
        best.0,
        best.0 as f64 * 0.05,
        1.0 / (best.0 as f64 * 0.05),
        best.1
    );
    // Gate analysis: is the plasticity gate a reward-prediction-error-like signal?
    let rn = &tr.rn;
    let gate = &tr.gate;
    println!("  M_WRITE gate g (first write op): mean={:+.3} sd={:.3}", mean(gate), {
        let m = mean(gate);
        (gate.iter().map(|x| (x - m).powi(2)).sum::<f64>() / gate.len() as f64).sqrt()
    });
    println!("    corr(g, rew_norm_t)            = {:+.3}", corr(gate, rn));
    for tau in [2.0, 10.0, 50.0, 200.0] {
        let mut ema = rn[0];
        let rpe: Vec<f64> = rn
            .iter()
            .map(|&r| {
                let d = r - ema;
                ema += (r - ema) / tau;
                d
            })
            .collect();
        println!("    corr(g, rew - EMA_{tau:<5}(rew))   = {:+.3}", corr(gate, &rpe));
    }
    println!("    mean rew_norm={:+.3}  corr(rew_norm, vx)={:+.3}", mean(rn), corr(rn, &tr.vx));
}
