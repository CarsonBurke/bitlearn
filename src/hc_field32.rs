//! Pure bilinear self-routing field computer (`D = 32`, AVX-512 aligned) on
//! 100% real MuJoCo `HalfCheetah-v4` with Multi-Island Antithetic ARS/Rank-ES
//! and persistent-memory sequential lifetimes.
//!
//! Exact same pure bilinear equation as `src/field/mod.rs`:
//!   `a = field[pos_a[p]]`, `b = field[pos_b[p]]` (smooth ring_lerp)
//!   `[s'_p, deposit] = W_0 + W_s*s_p + W_a*a + W_b*b + W_ab*(a ⊙ b) + W_sa*(s_p ⊙ a)`
//!   `pos_a[p] += POS_SCALE * s'_p[0]`, `pos_b[p] += POS_SCALE * s'_p[1]`
//!   `field[pos_b_old[p]] += deposit` (clamped to `[-5, 5]`, unaddressed cells conserved).
//!
//! Why `D = 32` (instead of `D = 8`) for `HalfCheetah-v4`:
//! Just as `src/field/mod.rs` injects `CH_IN` directly onto `particles[0]` and reads
//! `CH_PRED` from `particles[0]` so the organism NEVER loses its eyes when `pos_a`/`pos_b`
//! roam the 256-cell persistent ring field, `D = 32` puts all 17 raw observations +
//! `prev_rew` + `done` + `1.0` directly on `particles[0][12..32]` and reads all 6 motor
//! torques from `particles[0][2..8]`, giving:
//!   1) Zero-lag 1-hop closed-loop feedback on Gen 0 (impossible to go blind!)
//!   2) Full 256 x 32 = 8,192-float conserved self-routed persistent field memory
//!   3) Exact 4 x 16-wide AVX-512 `zmm` register alignment (`N_OUTPUTS = 64`).

use crate::field::{CLAMP, POS_SCALE};
use crate::hc_field::{AblationMode, FitnessShaping, HeldOutEval, OuterOpt, ResetNoise};
use crate::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_EPISODE_LEN, HC_OBS_DIM};
use crate::rng::stream_rng;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::sync::Arc;

pub const D32: usize = 32;
pub const N_IN32: usize = 5 * D32; // 160: s, a, b, a*b, s*a
pub const STRIDE32: usize = 1 + N_IN32; // 161
pub const N_OUT32: usize = 2 * D32; // 64: s' (0..32), deposit (32..64)
pub const N_PARAMS32: usize = N_OUT32 * STRIDE32; // 10,304 floats (41.2 KB -> L1D resident!)

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Field32Layout {
    pub n_cells: usize,
    pub n_particles: usize,
    pub ticks_per_step: usize,
    pub n_rules: usize,
}

impl Default for Field32Layout {
    fn default() -> Self {
        Self {
            n_cells: 256,
            n_particles: 2,
            ticks_per_step: 2,
            n_rules: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Field32Genome {
    /// Each rule has length `N_PARAMS32 = 10_304` laid out as `[STRIDE32][N_OUT32]`.
    pub rules: Vec<Vec<f32>>,
    #[serde(default)]
    pub particle_rule: Vec<u8>,
}

impl Field32Genome {
    pub fn scaled_identity(diag: f32, n_rules: usize, n_particles: usize) -> Self {
        let nr = n_rules.max(1);
        let mut base = vec![0.0f32; N_PARAMS32];
        // Feature row `1 + o` corresponds to `s_p[o]`; output column `o` is `s'_p[o]`.
        for o in 0..D32 {
            base[(1 + o) * N_OUT32 + o] = diag;
        }
        let rules = (0..nr).map(|_| base.clone()).collect();
        let particle_rule = if nr == 1 {
            Vec::new()
        } else {
            (0..n_particles).map(|p| (p % nr) as u8).collect()
        };
        Self {
            rules,
            particle_rule,
        }
    }

    pub fn init_perturbed<R: Rng + ?Sized>(
        layout: &Field32Layout,
        diag: f32,
        init_noise: f32,
        rng: &mut R,
    ) -> Self {
        let mut g = Self::scaled_identity(diag, layout.n_rules, layout.n_particles);
        if init_noise > 0.0 {
            for r in &mut g.rules {
                for w in r {
                    *w += gauss_f32(rng) * init_noise;
                }
            }
        }
        g
    }

    pub fn add_noise_gauss<R: Rng + ?Sized>(&self, rng: &mut R, sigma: f32, sign: f32) -> Self {
        let mut out = self.clone();
        let s = sigma * sign;
        for rule in &mut out.rules {
            for w in rule {
                *w += gauss_f32(rng) * s;
            }
        }
        out
    }

    pub fn total_params(&self) -> usize {
        self.rules.len() * N_PARAMS32
    }
}

#[repr(C, align(64))]
pub struct CompiledRule32 {
    w: [[f32; N_OUT32]; STRIDE32],
}

pub struct CompiledField32 {
    rules: Vec<CompiledRule32>,
    particle_rule: Vec<usize>,
}

impl CompiledField32 {
    pub fn compile(genome: &Field32Genome) -> Self {
        assert!(!genome.rules.is_empty());
        let rules: Vec<CompiledRule32> = genome
            .rules
            .iter()
            .map(|params| {
                assert_eq!(params.len(), N_PARAMS32);
                let mut w = [[0.0f32; N_OUT32]; STRIDE32];
                for r in 0..STRIDE32 {
                    w[r].copy_from_slice(&params[r * N_OUT32..(r + 1) * N_OUT32]);
                }
                CompiledRule32 { w }
            })
            .collect();
        let nr = rules.len();
        let particle_rule = genome
            .particle_rule
            .iter()
            .map(|&r| (r as usize) % nr)
            .collect();
        Self {
            rules,
            particle_rule,
        }
    }

    #[inline(always)]
    pub fn step_particles(
        &self,
        field: &mut [[f32; D32]],
        particles: &mut [[f32; D32]],
        pos_a: &mut [f32],
        pos_b: &mut [f32],
    ) {
        let n = field.len();
        let np = particles.len();
        debug_assert!(n.is_power_of_two() && np > 0 && np <= 8);
        let mask = n - 1;
        let n_f = n as f32;
        let single_rule = self.rules.len() == 1;
        let pr_len = self.particle_rule.len();

        let mut deposits = [([0.0f32; D32], 0usize, 0usize, 0.0f32, 0.0f32); 8];

        for p in 0..np {
            let s = particles[p];
            let pa = pos_a[p];
            let pb = pos_b[p];
            let (ia0, ia1, wa0, wa1) = ring_taps_pow2(pa, mask);
            let (ib0, ib1, wb0, wb1) = ring_taps_pow2(pb, mask);
            let a = read_cell32(field, ia0, ia1, wa0, wa1);
            let b = read_cell32(field, ib0, ib1, wb0, wb1);

            let mut ab = [0.0f32; D32];
            let mut sa = [0.0f32; D32];
            for k in 0..D32 {
                ab[k] = a[k] * b[k];
                sa[k] = s[k] * a[k];
            }

            let rw = if single_rule || pr_len == 0 {
                &self.rules[0].w
            } else {
                &self.rules[self.particle_rule[p % pr_len]].w
            };

            let mut out0 = rw[0];
            let mut out1 = [0.0f32; N_OUT32];
            let mut out2 = [0.0f32; N_OUT32];
            let mut out3 = [0.0f32; N_OUT32];

            let groups: [&[f32; D32]; 5] = [&s, &a, &b, &ab, &sa];
            for (g_idx, grp) in groups.iter().enumerate() {
                let base = 1 + g_idx * D32;
                for k in (0..D32).step_by(4) {
                    let f0 = grp[k];
                    let f1 = grp[k + 1];
                    let f2 = grp[k + 2];
                    let f3 = grp[k + 3];
                    let w0 = &rw[base + k];
                    let w1 = &rw[base + k + 1];
                    let w2 = &rw[base + k + 2];
                    let w3 = &rw[base + k + 3];
                    for o in 0..N_OUT32 {
                        out0[o] = f0.mul_add(w0[o], out0[o]);
                        out1[o] = f1.mul_add(w1[o], out1[o]);
                        out2[o] = f2.mul_add(w2[o], out2[o]);
                        out3[o] = f3.mul_add(w3[o], out3[o]);
                    }
                }
            }

            let mut next_s = [0.0f32; D32];
            let mut dep = [0.0f32; D32];
            for o in 0..D32 {
                let v = (out0[o] + out1[o]) + (out2[o] + out3[o]);
                next_s[o] = if v.is_finite() {
                    v.clamp(-CLAMP, CLAMP)
                } else {
                    0.0
                };
                let dv = (out0[D32 + o] + out1[D32 + o]) + (out2[D32 + o] + out3[D32 + o]);
                dep[o] = if dv.is_finite() {
                    dv.clamp(-CLAMP, CLAMP)
                } else {
                    0.0
                };
            }

            particles[p] = next_s;
            pos_a[p] = (pa + POS_SCALE * next_s[0]).rem_euclid(n_f);
            pos_b[p] = (pb + POS_SCALE * next_s[1]).rem_euclid(n_f);
            deposits[p] = (dep, ib0, ib1, wb0, wb1);
        }

        for &(dep, ib0, ib1, wb0, wb1) in &deposits[..np] {
            let dst0 = &mut field[ib0];
            for o in 0..D32 {
                dst0[o] = wb0.mul_add(dep[o], dst0[o]).clamp(-CLAMP, CLAMP);
            }
            let dst1 = &mut field[ib1];
            for o in 0..D32 {
                dst1[o] = wb1.mul_add(dep[o], dst1[o]).clamp(-CLAMP, CLAMP);
            }
        }
    }
}

#[inline(always)]
fn ring_taps_pow2(addr: f32, mask: usize) -> (usize, usize, f32, f32) {
    let ac = if addr.is_finite() {
        addr.clamp(-1.0e5, 1.0e5)
    } else {
        0.0
    };
    let base = ac.floor();
    let frac = ac - base;
    let i0 = (base as i64 as usize) & mask;
    let i1 = (i0 + 1) & mask;
    (i0, i1, 1.0 - frac, frac)
}

#[inline(always)]
fn read_cell32(field: &[[f32; D32]], i0: usize, i1: usize, w0: f32, w1: f32) -> [f32; D32] {
    let c0 = &field[i0];
    let c1 = &field[i1];
    let mut out = [0.0f32; D32];
    for k in 0..D32 {
        out[k] = w0 * c0[k] + w1 * c1[k];
    }
    out
}

pub struct Field32Runtime {
    pub field: Vec<[f32; D32]>,
    pub particles: Vec<[f32; D32]>,
    pub pos_a: Vec<f32>,
    pub pos_b: Vec<f32>,
}

impl Field32Runtime {
    pub fn new(layout: &Field32Layout) -> Self {
        let mut rt = Self {
            field: vec![[0.0; D32]; layout.n_cells],
            particles: vec![[0.0; D32]; layout.n_particles],
            pos_a: vec![0.0; layout.n_particles],
            pos_b: vec![0.0; layout.n_particles],
        };
        rt.reset(layout);
        rt
    }

    pub fn reset(&mut self, layout: &Field32Layout) {
        self.field.fill([0.0; D32]);
        self.particles.fill([0.0; D32]);
        for p in 0..layout.n_particles {
            self.pos_a[p] = p as f32;
            self.pos_b[p] = ((p + 1) % layout.n_cells) as f32;
        }
    }

    #[inline(always)]
    fn inject_sensors(
        &mut self,
        obs: &[f64; HC_OBS_DIM],
        prev_rew: f64,
        done_pulse: f32,
    ) {
        const VEL_SCALE: f32 = 0.2;
        let p0 = &mut self.particles[0];
        // Channels 0..2: routing pointers; 2..8: 6 motor torques; 8..12: recurrent state.
        // Channels 12..32 (20 ports): raw HalfCheetah sensors directly on particle 0.
        for k in 0..8 {
            p0[12 + k] = (obs[k] as f32).clamp(-CLAMP, CLAMP);
        }
        for k in 0..9 {
            p0[20 + k] = ((obs[8 + k] as f32) * VEL_SCALE).clamp(-CLAMP, CLAMP);
        }
        p0[29] = ((prev_rew as f32) * VEL_SCALE).clamp(-CLAMP, CLAMP);
        p0[30] = done_pulse;
        p0[31] = 1.0;
    }

    #[inline(always)]
    fn read_action(&self) -> [f64; HC_ACT_DIM] {
        let p0 = &self.particles[0];
        let mut act = [0.0f64; HC_ACT_DIM];
        for k in 0..HC_ACT_DIM {
            act[k] = (p0[2 + k] as f64).tanh();
        }
        act
    }
}

thread_local! {
    static TLS_ENV32: RefCell<Option<HcEnv>> = const { RefCell::new(None) };
}

fn with_thread_env<T>(model: &Arc<HcModel>, f: impl FnOnce(&mut HcEnv) -> T) -> T {
    TLS_ENV32.with(|cell| {
        let mut slot = cell.borrow_mut();
        let env = slot.get_or_insert_with(|| HcEnv::new(Arc::clone(model)));
        f(env)
    })
}

pub fn eval_sequential_life32(
    model: &Arc<HcModel>,
    layout: &Field32Layout,
    compiled: &CompiledField32,
    resets: &[ResetNoise],
    episode_len: usize,
    mode: AblationMode,
) -> Vec<f64> {
    with_thread_env(model, |env| {
        let mut rt = Field32Runtime::new(layout);
        let mut ep_returns = Vec::with_capacity(resets.len());
        let mut prev_rew = 0.0f64;

        for (ep_idx, rn) in resets.iter().enumerate() {
            if ep_idx > 0 && mode == AblationMode::ResetFieldEachEpisode {
                rt.reset(layout);
                prev_rew = 0.0;
            }
            let mut obs = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done_pulse = if ep_idx > 0 { 1.0f32 } else { 0.0f32 };
            let mut ep_ret = 0.0f64;

            for _ in 0..episode_len {
                let eff_obs = if mode == AblationMode::BlindZeroObs {
                    [0.0f64; HC_OBS_DIM]
                } else {
                    obs
                };
                let eff_rew = if mode == AblationMode::BlindZeroObs {
                    0.0
                } else {
                    prev_rew
                };
                rt.inject_sensors(&eff_obs, eff_rew, done_pulse);
                done_pulse = 0.0;

                for _ in 0..layout.ticks_per_step {
                    compiled.step_particles(
                        &mut rt.field,
                        &mut rt.particles,
                        &mut rt.pos_a,
                        &mut rt.pos_b,
                    );
                    if mode == AblationMode::NoFieldMemory {
                        rt.field.fill([0.0; D32]);
                    }
                }
                let act = rt.read_action();
                let (next_obs, rew) = env.step(&act);
                ep_ret += rew;
                obs = next_obs;
                prev_rew = rew;
            }
            ep_returns.push(ep_ret);
        }
        ep_returns
    })
}

pub fn evaluate_held_out32(
    model: &Arc<HcModel>,
    layout: &Field32Layout,
    genome: &Field32Genome,
    eval_lives: &[Vec<ResetNoise>],
    run_ablations: bool,
) -> HeldOutEval {
    let compiled = CompiledField32::compile(genome);
    let n_lives = eval_lives.len().max(1) as f64;
    let normal_res: Vec<Vec<f64>> = eval_lives
        .par_iter()
        .map(|resets| {
            eval_sequential_life32(
                model,
                layout,
                &compiled,
                resets,
                HC_EPISODE_LEN,
                AblationMode::Normal,
            )
        })
        .collect();

    let n_eps = eval_lives[0].len();
    let mut ep_means = vec![0.0f64; n_eps];
    for life in &normal_res {
        for (e, &v) in life.iter().enumerate() {
            ep_means[e] += v / n_lives;
        }
    }
    let mean_return = ep_means.iter().sum::<f64>() / (n_eps.max(1) as f64);
    let ep1 = ep_means.first().copied().unwrap_or(0.0);
    let ep2 = ep_means.get(1).copied().unwrap_or(ep1);
    let ep3 = ep_means.last().copied().unwrap_or(ep1);
    let within_life_gain = ep3 - ep1;

    if !run_ablations {
        return HeldOutEval {
            mean_return,
            ep1_return: ep1,
            ep2_return: ep2,
            ep3_return: ep3,
            within_life_gain,
            memory_ablation_gain: 0.0,
            closed_loop_gain: 0.0,
            field_routing_gain: 0.0,
        };
    }

    let reset_mean: f64 = eval_lives
        .par_iter()
        .map(|resets| {
            let rs = eval_sequential_life32(
                model,
                layout,
                &compiled,
                resets,
                HC_EPISODE_LEN,
                AblationMode::ResetFieldEachEpisode,
            );
            rs.iter().sum::<f64>() / (rs.len().max(1) as f64)
        })
        .sum::<f64>()
        / n_lives;

    let blind_ep1: f64 = eval_lives
        .par_iter()
        .map(|resets| {
            eval_sequential_life32(
                model,
                layout,
                &compiled,
                &resets[..1],
                HC_EPISODE_LEN,
                AblationMode::BlindZeroObs,
            )[0]
        })
        .sum::<f64>()
        / n_lives;

    let no_field_ep1: f64 = eval_lives
        .par_iter()
        .map(|resets| {
            eval_sequential_life32(
                model,
                layout,
                &compiled,
                &resets[..1],
                HC_EPISODE_LEN,
                AblationMode::NoFieldMemory,
            )[0]
        })
        .sum::<f64>()
        / n_lives;

    HeldOutEval {
        mean_return,
        ep1_return: ep1,
        ep2_return: ep2,
        ep3_return: ep3,
        within_life_gain,
        memory_ablation_gain: mean_return - reset_mean,
        closed_loop_gain: ep1 - blind_ep1,
        field_routing_gain: ep1 - no_field_ep1,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Field32EsConfig {
    pub islands: usize,
    pub pairs_per_island: usize,
    pub episodes_per_life: usize,
    pub episode_len: usize,
    pub generations: usize,
    pub sigmas: Vec<f32>,
    pub lr: f32,
    pub momentum: f32,
    pub elite_pair_frac: f32,
    pub outer_opt: OuterOpt,
    pub shaping: FitnessShaping,
    pub init_diag: f32,
    pub weight_decay: f32,
    pub migrate_every: usize,
    pub seed: u64,
}

impl Default for Field32EsConfig {
    fn default() -> Self {
        Self {
            islands: 4,
            pairs_per_island: 64,
            episodes_per_life: 2,
            episode_len: HC_EPISODE_LEN,
            generations: 2000,
            sigmas: vec![0.005, 0.01, 0.018, 0.03],
            lr: 0.025,
            momentum: 0.5,
            elite_pair_frac: 0.5,
            outer_opt: OuterOpt::Momentum,
            shaping: FitnessShaping::ArsZscore,
            init_diag: 0.5,
            weight_decay: 0.0,
            migrate_every: 80,
            seed: 1,
        }
    }
}

struct Island32 {
    center: Field32Genome,
    sigma: f32,
    m: Vec<f32>,
    v: Vec<f32>,
    step_t: u64,
    last_center_ret: f64,
    best_center_ret: f64,
    stale_gens: usize,
}

impl Island32 {
    fn new(center: Field32Genome, sigma: f32) -> Self {
        let total = center.total_params();
        Self {
            center,
            sigma,
            m: vec![0.0; total],
            v: vec![0.0; total],
            step_t: 0,
            last_center_ret: f64::NEG_INFINITY,
            best_center_ret: f64::NEG_INFINITY,
            stale_gens: 0,
        }
    }

    fn reset_opt(&mut self) {
        self.m.fill(0.0);
        self.v.fill(0.0);
        self.step_t = 0;
        self.stale_gens = 0;
    }
}

#[derive(Clone, Debug)]
pub struct GenReport32 {
    pub generation: usize,
    pub total_env_steps: u64,
    pub best_island: usize,
    pub best_center_ret: f64,
    pub worst_center_ret: f64,
    pub pop_best_ret: f64,
    pub pop_median_ret: f64,
    pub pop_mean_ret: f64,
    pub island_returns: Vec<f64>,
    pub island_genomes: Vec<Field32Genome>,
    pub best_center_genome: Field32Genome,
}

fn eval_genome32_mean_ep(
    model: &Arc<HcModel>,
    layout: &Field32Layout,
    g: &Field32Genome,
    resets: &[ResetNoise],
    episode_len: usize,
) -> f64 {
    let compiled = CompiledField32::compile(g);
    let rs = eval_sequential_life32(
        model,
        layout,
        &compiled,
        resets,
        episode_len,
        AblationMode::Normal,
    );
    rs.iter().sum::<f64>() / (rs.len().max(1) as f64)
}

pub fn evolve_hc_field32_es(
    model: &Arc<HcModel>,
    layout: &Field32Layout,
    cfg: &Field32EsConfig,
    init_genome: Option<&Field32Genome>,
    observer: &mut dyn FnMut(&GenReport32),
) -> Field32Genome {
    let n_islands = cfg.islands.max(1);
    let pairs = cfg.pairs_per_island.max(2);
    let mut islands: Vec<Island32> = (0..n_islands)
        .map(|k| {
            let sigma = cfg.sigmas[k % cfg.sigmas.len()];
            let g = if let Some(seed_g) = init_genome {
                seed_g.clone()
            } else {
                let mut rng = stream_rng(cfg.seed ^ 0x3232_A1B2_0000_0001, k as u64);
                Field32Genome::init_perturbed(layout, cfg.init_diag, 0.002, &mut rng)
            };
            Island32::new(g, sigma)
        })
        .collect();

    let total_params = islands[0].center.total_params();
    let mut total_env_steps: u64 = 0;

    for gen in 0..cfg.generations {
        let mut env_rng = stream_rng(cfg.seed ^ 0xE11F_3200_0000_0001, gen as u64);
        let gen_resets: Vec<ResetNoise> = (0..cfg.episodes_per_life.max(1))
            .map(|_| ResetNoise::sample(&mut env_rng))
            .collect();

        let tasks_per_island = 1 + 2 * pairs;
        let total_tasks = n_islands * tasks_per_island;
        let island_centers: Vec<&Field32Genome> = islands.iter().map(|i| &i.center).collect();
        let island_sigmas: Vec<f32> = islands.iter().map(|i| i.sigma).collect();

        let scores: Vec<f64> = (0..total_tasks)
            .into_par_iter()
            .map(|tid| {
                let isl = tid / tasks_per_island;
                let local = tid % tasks_per_island;
                if local == 0 {
                    eval_genome32_mean_ep(
                        model,
                        layout,
                        island_centers[isl],
                        &gen_resets,
                        cfg.episode_len,
                    )
                } else {
                    let pair_idx = (local - 1) / 2;
                    let sign = if (local - 1) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                    let key = ((gen as u64) << 24) | ((isl as u64) << 16) | (pair_idx as u64);
                    let mut rng = stream_rng(cfg.seed ^ 0xF1E1_D320_0000_0007, key);
                    let cand =
                        island_centers[isl].add_noise_gauss(&mut rng, island_sigmas[isl], sign);
                    eval_genome32_mean_ep(model, layout, &cand, &gen_resets, cfg.episode_len)
                }
            })
            .collect();

        total_env_steps +=
            (total_tasks as u64) * (gen_resets.len() as u64) * (cfg.episode_len as u64);

        let mut all_cand_scores = Vec::with_capacity(n_islands * 2 * pairs);
        let mut pop_best_ret = f64::NEG_INFINITY;
        let mut island_returns = Vec::with_capacity(n_islands);

        for isl in 0..n_islands {
            let base = isl * tasks_per_island;
            let c_ret = scores[base];
            island_returns.push(c_ret);
            pop_best_ret = pop_best_ret.max(c_ret);
            for local in 1..tasks_per_island {
                let s = scores[base + local];
                all_cand_scores.push(s);
                pop_best_ret = pop_best_ret.max(s);
            }
        }
        all_cand_scores.sort_by(|a, b| a.total_cmp(b));
        let pop_median_ret = all_cand_scores[all_cand_scores.len() / 2];
        let pop_mean_ret = all_cand_scores.iter().sum::<f64>() / (all_cand_scores.len() as f64);

        let mut best_island = 0usize;
        let mut worst_island = 0usize;
        for isl in 1..n_islands {
            if island_returns[isl] > island_returns[best_island] {
                best_island = isl;
            }
            if island_returns[isl] < island_returns[worst_island] {
                worst_island = isl;
            }
        }

        let report = GenReport32 {
            generation: gen,
            total_env_steps,
            best_island,
            best_center_ret: island_returns[best_island],
            worst_center_ret: island_returns[worst_island],
            pop_best_ret,
            pop_median_ret,
            pop_mean_ret,
            island_returns: island_returns.clone(),
            island_genomes: islands.iter().map(|i| i.center.clone()).collect(),
            best_center_genome: islands[best_island].center.clone(),
        };
        observer(&report);

        let keep_pairs = ((pairs as f32 * cfg.elite_pair_frac).round() as usize).clamp(1, pairs);
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps_adam = 1e-8f32;

        let mut deltas: Vec<Vec<f32>> = Vec::with_capacity(n_islands);
        for (isl, state) in islands.iter_mut().enumerate() {
            let base = isl * tasks_per_island;
            let c_ret = scores[base];
            state.last_center_ret = c_ret;
            if c_ret > state.best_center_ret + 5.0 {
                state.best_center_ret = c_ret;
                state.stale_gens = 0;
            } else {
                state.stale_gens += 1;
            }

            let m = 2 * pairs;
            let mut pair_order: Vec<(usize, f64)> = (0..pairs)
                .map(|p| {
                    let rp = scores[base + 1 + 2 * p];
                    let rm = scores[base + 1 + 2 * p + 1];
                    (p, rp.max(rm))
                })
                .collect();
            pair_order.sort_by(|a, b| b.1.total_cmp(&a.1));

            let mut utilities = vec![0.0f32; m];
            match cfg.shaping {
                FitnessShaping::Rank => {
                    let mut flat: Vec<(usize, f64)> = Vec::with_capacity(m);
                    for p in 0..pairs {
                        flat.push((2 * p, scores[base + 1 + 2 * p]));
                        flat.push((2 * p + 1, scores[base + 1 + 2 * p + 1]));
                    }
                    flat.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let denom = (m - 1).max(1) as f32;
                    for (rank, &(idx, _)) in flat.iter().enumerate() {
                        utilities[idx] = 0.5 - (rank as f32) / denom;
                    }
                }
                FitnessShaping::ArsZscore => {
                    let mut mean = 0.0f64;
                    let cnt = (2 * keep_pairs) as f64;
                    for &(p, _) in &pair_order[..keep_pairs] {
                        mean += scores[base + 1 + 2 * p] + scores[base + 1 + 2 * p + 1];
                    }
                    mean /= cnt;
                    let mut var = 0.0f64;
                    for &(p, _) in &pair_order[..keep_pairs] {
                        let dp = scores[base + 1 + 2 * p] - mean;
                        let dm = scores[base + 1 + 2 * p + 1] - mean;
                        var += dp * dp + dm * dm;
                    }
                    let std = (var / cnt).sqrt().max(1e-6);
                    for &(p, _) in &pair_order[..keep_pairs] {
                        utilities[2 * p] =
                            ((scores[base + 1 + 2 * p] - mean) / std).clamp(-3.0, 3.0) as f32;
                        utilities[2 * p + 1] =
                            ((scores[base + 1 + 2 * p + 1] - mean) / std).clamp(-3.0, 3.0) as f32;
                    }
                }
            }

            let mut grad = vec![0.0f32; total_params];
            for &(p, _) in &pair_order[..keep_pairs] {
                let diff = utilities[2 * p] - utilities[2 * p + 1];
                if diff == 0.0 {
                    continue;
                }
                let key = ((gen as u64) << 24) | ((isl as u64) << 16) | (p as u64);
                let mut rng = stream_rng(cfg.seed ^ 0xF1E1_D320_0000_0007, key);
                for g_i in &mut grad {
                    *g_i += diff * gauss_f32(&mut rng);
                }
            }
            let inv_k = 1.0 / (keep_pairs as f32);
            for g_i in &mut grad {
                *g_i *= inv_k;
            }

            state.step_t += 1;
            let mut delta = vec![0.0f32; total_params];
            match cfg.outer_opt {
                OuterOpt::Adam => {
                    let bc1 = 1.0 - beta1.powi(state.step_t.min(100_000) as i32);
                    let bc2 = 1.0 - beta2.powi(state.step_t.min(100_000) as i32);
                    for i in 0..total_params {
                        let gi = grad[i];
                        state.m[i] = beta1 * state.m[i] + (1.0 - beta1) * gi;
                        state.v[i] = beta2 * state.v[i] + (1.0 - beta2) * gi * gi;
                        let mh = state.m[i] / bc1;
                        let vh = state.v[i] / bc2;
                        delta[i] = cfg.lr * mh / (vh.sqrt() + eps_adam);
                    }
                }
                OuterOpt::Momentum => {
                    let mom = cfg.momentum.clamp(0.0, 0.98);
                    for i in 0..total_params {
                        state.m[i] = mom * state.m[i] + (1.0 - mom) * grad[i];
                        delta[i] = cfg.lr * state.m[i];
                    }
                }
            }
            deltas.push(delta);
        }

        // Parallel backtracking stability guard across all islands simultaneously.
        let apply_delta = |center: &Field32Genome, delta: &[f32], mult: f32| -> Field32Genome {
            let mut cand = center.clone();
            let mut idx = 0usize;
            for rule in &mut cand.rules {
                for w in rule.iter_mut() {
                    let wd = if cfg.weight_decay > 0.0 {
                        cfg.weight_decay * *w
                    } else {
                        0.0
                    };
                    *w = (*w + mult * delta[idx] - wd).clamp(-20.0, 20.0);
                    idx += 1;
                }
            }
            cand
        };

        let mut active: Vec<usize> = (0..n_islands).collect();
        let mut mult = 1.0f32;
        for _attempt in 0..3 {
            if active.is_empty() {
                break;
            }
            let cands: Vec<(usize, Field32Genome)> = active
                .iter()
                .map(|&isl| (isl, apply_delta(&islands[isl].center, &deltas[isl], mult)))
                .collect();
            let cand_rets: Vec<f64> = cands
                .par_iter()
                .map(|(_, cand)| {
                    eval_genome32_mean_ep(model, layout, cand, &gen_resets, cfg.episode_len)
                })
                .collect();
            total_env_steps +=
                (cands.len() as u64) * (gen_resets.len() as u64) * (cfg.episode_len as u64);
            let mut still_bad = Vec::new();
            for ((isl, cand), cand_ret) in cands.into_iter().zip(cand_rets.into_iter()) {
                let c_ret = islands[isl].last_center_ret;
                if cand_ret >= c_ret - 300.0 {
                    islands[isl].center = cand;
                } else {
                    still_bad.push(isl);
                }
            }
            active = still_bad;
            mult *= 0.25;
        }

        if n_islands > 1
            && cfg.migrate_every > 0
            && (gen + 1) % cfg.migrate_every == 0
            && best_island != worst_island
        {
            let best_r = island_returns[best_island];
            let worst_r = island_returns[worst_island];
            if (best_r - worst_r) > 800.0
                || (islands[worst_island].stale_gens >= cfg.migrate_every / 2
                    && (best_r - worst_r) > 300.0)
            {
                let mut mig_rng = stream_rng(cfg.seed ^ 0x4D49_4752, gen as u64);
                let donor = islands[best_island].center.clone();
                let sigma = islands[worst_island].sigma;
                islands[worst_island].center =
                    donor.add_noise_gauss(&mut mig_rng, sigma * 0.5, 1.0);
                islands[worst_island].reset_opt();
                islands[worst_island].best_center_ret = best_r;
            }
        }
    }

    let best_isl = (0..n_islands)
        .max_by(|&a, &b| islands[a].last_center_ret.total_cmp(&islands[b].last_center_ret))
        .unwrap_or(0);
    islands[best_isl].center.clone()
}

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

    #[test]
    fn field32_eval_and_throughput() {
        let model = HcModel::load_default().expect("load half_cheetah.xml");
        let layout = Field32Layout::default();
        let mut rng = stream_rng(1, 0);
        let g = Field32Genome::init_perturbed(&layout, 0.5, 0.01, &mut rng);
        let compiled = CompiledField32::compile(&g);
        let resets = vec![ResetNoise::sample(&mut rng)];

        let t0 = Instant::now();
        let n_rollouts = 128usize;
        let ep_len = 1000usize;
        let rets: Vec<f64> = (0..n_rollouts)
            .into_par_iter()
            .map(|_| {
                eval_sequential_life32(
                    &model,
                    &layout,
                    &compiled,
                    &resets,
                    ep_len,
                    AblationMode::Normal,
                )[0]
            })
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let sps = (n_rollouts * ep_len) as f64 / dt;
        println!(
            "32-thread REAL MuJoCo + AVX-512 Field32 (D=32, P={}, R={}, ticks={}): {:.2}M env-SPS ({:.3}s for {}k steps)",
            layout.n_particles,
            layout.n_rules,
            layout.ticks_per_step,
            sps / 1e6,
            dt,
            (n_rollouts * ep_len) / 1000
        );
        assert!(rets.iter().all(|v| v.is_finite()));
    }
}
