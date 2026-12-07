//! Pure bilinear self-routing field computer (`crate::field::CompiledField`) on
//! exact real MuJoCo `HalfCheetah-v4` (`crate::hc_mujoco`) with Multi-Island
//! Antithetic Rank-ES and scattered sequential persistent-memory lifetimes.
//!
//! Zero backprop, zero TD critics, zero TBPTT truncation bias, zero hand-crafted
//! exploration bonuses, zero running observation normalization.

use crate::field::{CompiledField, FieldGenome, CLAMP, D, N_PARAMS, POS_SCALE};
use crate::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_EPISODE_LEN, HC_OBS_DIM};
use crate::rng::stream_rng;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::sync::Arc;

/// Configuration for the bilinear self-routing field on HalfCheetah-v4.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct HcFieldLayout {
    pub n_cells: usize,
    pub n_particles: usize,
    pub ticks_per_step: usize,
    pub n_rules: usize,
    /// Sensory interface:
    /// - `true`: direct particle sensory ports (`particles[0..7][5..8]`), motor on `particles[7][2..8]`
    /// - `false`: boundary field cells `field[0..4]` (v1 legacy mode for A/B comparison)
    pub direct_ports: bool,
    /// Initial pointer bus width: 2 = split even/odd sensory particles onto `field[0]` and `field[1]`
    /// with motor reading `pos_a=0, pos_b=1`; 1 = all start at `0.0`.
    pub init_bus_width: usize,
    /// Home-relative smooth self-routing (`pos_a[p] = home_a[p] + POS_SCALE * s_p[0]`,
    /// exact `src/field/mod.rs` line 9), eliminating ballistic pointer drift off sensory cells.
    pub home_relative: bool,
}

impl Default for HcFieldLayout {
    fn default() -> Self {
        Self {
            n_cells: 32,
            n_particles: 4,
            ticks_per_step: 2,
            n_rules: 4,
            direct_ports: false,
            init_bus_width: 2,
            home_relative: true,
        }
    }
}

/// Build an initial `FieldGenome` with `n_rules` specialized-capable particle rules
/// all starting at the neutral spectral disk (`scaled_identity(diag)`) plus tiny
/// zero-mean symmetry-breaking noise.
pub fn init_hc_genome<R: Rng + ?Sized>(
    layout: &HcFieldLayout,
    diag: f32,
    init_noise: f32,
    rng: &mut R,
) -> FieldGenome {
    let nr = layout.n_rules.max(1);
    let base = FieldGenome::scaled_identity(diag);
    let mut rules = Vec::with_capacity(nr);
    for _ in 0..nr {
        let mut r = base.rules[0].clone();
        if init_noise > 0.0 {
            for w in &mut r {
                *w += gauss_f32(rng) * init_noise;
            }
        }
        rules.push(r);
    }
    let cell_rule: Vec<u8> = if nr == 1 {
        Vec::new()
    } else {
        (0..layout.n_particles).map(|p| (p % nr) as u8).collect()
    };
    FieldGenome { rules, cell_rule }
}

/// Pre-sampled deterministic initial MuJoCo reset states (Common Random Numbers).
#[derive(Clone, Copy, Debug)]
pub struct ResetNoise {
    pub qpos: [f64; 9],
    pub qvel: [f64; 9],
}

impl ResetNoise {
    pub fn sample<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let mut qpos = [0.0f64; 9];
        let mut qvel = [0.0f64; 9];
        for i in 0..9 {
            qpos[i] = rng.gen_range(-0.1..0.1);
            qvel[i] = 0.1 * gauss_f64(rng);
        }
        Self { qpos, qvel }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AblationMode {
    Normal,
    /// Reset persistent field/particles/pointers between sequential episodes.
    ResetFieldEachEpisode,
    /// Zero all sensory observations (proves closed-loop feedback vs open-loop oscillator).
    BlindZeroObs,
    /// Zero the 256-cell field after every tick (proves reliance on persistent self-routed field).
    NoFieldMemory,
}

/// Persistent lifetime state of the pure bilinear self-routing field computer.
pub struct FieldRuntime {
    pub field: Vec<[f32; D]>,
    pub particles: Vec<[f32; D]>,
    pub pos_a: Vec<f32>,
    pub pos_b: Vec<f32>,
}

impl FieldRuntime {
    pub fn new(layout: &HcFieldLayout) -> Self {
        let mut rt = Self {
            field: vec![[0.0; D]; layout.n_cells],
            particles: vec![[0.0; D]; layout.n_particles],
            pos_a: vec![0.0; layout.n_particles],
            pos_b: vec![0.0; layout.n_particles],
        };
        rt.reset(layout);
        rt
    }

    pub fn reset(&mut self, layout: &HcFieldLayout) {
        self.field.fill([0.0; D]);
        self.particles.fill([0.0; D]);
        let np = layout.n_particles;
        let bus = layout.init_bus_width.max(1);
        for p in 0..np {
            if layout.direct_ports {
                if p + 1 == np && bus >= 2 {
                    // Motor particle starts reading both bus cells `field[0]` and `field[1]`.
                    self.pos_a[p] = 0.0;
                    self.pos_b[p] = 1.0;
                } else {
                    self.pos_a[p] = 0.0;
                    self.pos_b[p] = (p % bus) as f32;
                }
            } else {
                // Boundary-cell mode: stagger initial pointers over cells 0..4.
                self.pos_a[p] = (p % 4) as f32;
                self.pos_b[p] = ((p + 1) % 4) as f32;
            }
        }
    }

    #[inline(always)]
    fn inject_sensors(
        &mut self,
        layout: &HcFieldLayout,
        obs: &[f64; HC_OBS_DIM],
        prev_act: &[f64; HC_ACT_DIM],
        prev_rew: f64,
        done_pulse: f32,
    ) {
        const VEL_SCALE: f32 = 0.2;
        if layout.direct_ports {
            // Direct particle sensory ports on channels 5..8 of sensory particles 0..np-1.
            // Motor particle is `np - 1`, whose channels 2..8 are NEVER overwritten.
            let s = |v: f64| (v as f32).clamp(-CLAMP, CLAMP);
            let sv = |v: f64| ((v as f32) * VEL_SCALE).clamp(-CLAMP, CLAMP);
            let np = self.particles.len();
            if np >= 8 {
                self.particles[0][5] = s(obs[0]);
                self.particles[0][6] = s(obs[1]);
                self.particles[0][7] = s(obs[2]);

                self.particles[1][5] = s(obs[3]);
                self.particles[1][6] = s(obs[4]);
                self.particles[1][7] = s(obs[5]);

                self.particles[2][5] = s(obs[6]);
                self.particles[2][6] = s(obs[7]);
                self.particles[2][7] = sv(obs[8]);

                self.particles[3][5] = sv(obs[9]);
                self.particles[3][6] = sv(obs[10]);
                self.particles[3][7] = sv(obs[11]);

                self.particles[4][5] = sv(obs[12]);
                self.particles[4][6] = sv(obs[13]);
                self.particles[4][7] = sv(obs[14]);

                self.particles[5][5] = sv(obs[15]);
                self.particles[5][6] = sv(obs[16]);
                self.particles[5][7] = sv(prev_rew);

                self.particles[6][5] = done_pulse;
                self.particles[6][6] = 1.0;
                self.particles[6][7] = 0.0;
            } else {
                // Fallback for smaller particle counts: pack into field[0..4].
                self.inject_boundary_cells(obs, prev_act, prev_rew, done_pulse);
            }
        } else {
            self.inject_boundary_cells(obs, prev_act, prev_rew, done_pulse);
        }
    }

    #[inline(always)]
    fn inject_boundary_cells(
        &mut self,
        obs: &[f64; HC_OBS_DIM],
        prev_act: &[f64; HC_ACT_DIM],
        prev_rew: f64,
        done_pulse: f32,
    ) {
        const VEL_SCALE: f32 = 0.2;
        for k in 0..8 {
            self.field[0][k] = (obs[k] as f32).clamp(-CLAMP, CLAMP);
            self.field[1][k] = ((obs[8 + k] as f32) * VEL_SCALE).clamp(-CLAMP, CLAMP);
        }
        self.field[2][0] = ((obs[16] as f32) * VEL_SCALE).clamp(-CLAMP, CLAMP);
        for k in 0..6 {
            self.field[2][1 + k] = (prev_act[k] as f32).clamp(-CLAMP, CLAMP);
        }
        self.field[2][7] = ((prev_rew as f32) * VEL_SCALE).clamp(-CLAMP, CLAMP);
        self.field[3] = [done_pulse, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    }

    #[inline(always)]
    fn read_action(&self, layout: &HcFieldLayout) -> [f64; HC_ACT_DIM] {
        let motor_p = if layout.direct_ports && self.particles.len() >= 8 {
            self.particles.len() - 1
        } else {
            0
        };
        let p = &self.particles[motor_p];
        let mut act = [0.0f64; HC_ACT_DIM];
        for k in 0..HC_ACT_DIM {
            act[k] = (p[2 + k] as f64).tanh();
        }
        act
    }
}

thread_local! {
    static TLS_ENV: RefCell<Option<HcEnv>> = const { RefCell::new(None) };
}

fn with_thread_env<T>(model: &Arc<HcModel>, f: impl FnOnce(&mut HcEnv) -> T) -> T {
    TLS_ENV.with(|cell| {
        let mut slot = cell.borrow_mut();
        let env = slot.get_or_insert_with(|| HcEnv::new(Arc::clone(model)));
        f(env)
    })
}

/// Evaluate one organism across `resets.len()` sequential full 1,000-step
/// `HalfCheetah-v4` episodes with persistent field state surviving episode resets.
/// Returns the per-episode returns `Vec<f64>` (length = `resets.len()`).
pub fn eval_sequential_life(
    model: &Arc<HcModel>,
    layout: &HcFieldLayout,
    compiled: &CompiledField,
    resets: &[ResetNoise],
    episode_len: usize,
    mode: AblationMode,
) -> Vec<f64> {
    with_thread_env(model, |env| {
        let mut rt = FieldRuntime::new(layout);
        let mut ep_returns = Vec::with_capacity(resets.len());
        let mut prev_act = [0.0f64; HC_ACT_DIM];
        let mut prev_rew = 0.0f64;

        for (ep_idx, rn) in resets.iter().enumerate() {
            if ep_idx > 0 && mode == AblationMode::ResetFieldEachEpisode {
                rt.reset(layout);
                prev_act = [0.0; HC_ACT_DIM];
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
                rt.inject_sensors(layout, &eff_obs, &prev_act, eff_rew, done_pulse);
                done_pulse = 0.0;

                for _ in 0..layout.ticks_per_step {
                    if layout.home_relative && !layout.direct_ports {
                        let n_f = layout.n_cells as f32;
                        for p in 0..layout.n_particles {
                            let ha = (p % 4) as f32;
                            let hb = ((p + 1) % 4) as f32;
                            rt.pos_a[p] = (ha + POS_SCALE * rt.particles[p][0]).rem_euclid(n_f);
                            rt.pos_b[p] = (hb + POS_SCALE * rt.particles[p][1]).rem_euclid(n_f);
                        }
                    }
                    compiled.step_particles(
                        &mut rt.field,
                        &mut rt.particles,
                        &mut rt.pos_a,
                        &mut rt.pos_b,
                    );
                    if mode == AblationMode::NoFieldMemory {
                        rt.field.fill([0.0; D]);
                    }
                }
                let act = rt.read_action(layout);
                let (next_obs, rew) = env.step(&act);
                ep_ret += rew;
                obs = next_obs;
                prev_act = act;
                prev_rew = rew;
            }
            ep_returns.push(ep_ret);
        }
        ep_returns
    })
}

/// Complete deterministic held-out evaluation + causal ablation readout.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeldOutEval {
    pub mean_return: f64,
    pub ep1_return: f64,
    pub ep2_return: f64,
    pub ep3_return: f64,
    pub within_life_gain: f64,
    pub memory_ablation_gain: f64,
    pub closed_loop_gain: f64,
    pub field_routing_gain: f64,
}

pub fn evaluate_held_out(
    model: &Arc<HcModel>,
    layout: &HcFieldLayout,
    genome: &FieldGenome,
    eval_lives: &[Vec<ResetNoise>],
    run_ablations: bool,
) -> HeldOutEval {
    let compiled = CompiledField::compile(genome);
    let n_lives = eval_lives.len().max(1) as f64;
    let normal_res: Vec<Vec<f64>> = eval_lives
        .par_iter()
        .map(|resets| {
            eval_sequential_life(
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

    // 1) Memory ablation: reset field between episodes across all lives.
    let reset_mean: f64 = eval_lives
        .par_iter()
        .map(|resets| {
            let rs = eval_sequential_life(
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

    // 2) Closed-loop sensory ablation (ep1 only): zero obs/rew.
    let blind_ep1: f64 = eval_lives
        .par_iter()
        .map(|resets| {
            eval_sequential_life(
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

    // 3) Field-routing ablation (ep1 only): zero 256-cell field after every tick.
    let no_field_ep1: f64 = eval_lives
        .par_iter()
        .map(|resets| {
            eval_sequential_life(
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OuterOpt {
    /// Clean SNR-preserving ES step with optional Heavy-Ball momentum (`m = beta*m + g; delta = lr*m`).
    Momentum,
    /// Coordinate-wise Adam (for A/B comparison).
    Adam,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitnessShaping {
    /// ARS clipped z-score: `(r - mean) / std` clamped to `[-3, +3]` (outlier-safe + magnitude-sensitive).
    ArsZscore,
    /// Scale-invariant centered ranks in `[-0.5, +0.5]`.
    Rank,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiIslandEsConfig {
    pub islands: usize,
    pub pairs_per_island: usize,
    pub episodes_per_life: usize,
    pub episode_len: usize,
    pub generations: usize,
    pub sigmas: Vec<f32>,
    pub lr: f32,
    /// If > 0.0, each island uses trust-region matched `lr_k = lr_sigma_ratio * sigma_k`.
    pub lr_sigma_ratio: f32,
    /// Separable Natural Evolution Strategies (sNES): per-parameter adaptive `sigma_i`
    /// updated via exact antithetic Fisher curvature `(u_+ + u_-) * (eps^2 - 1)`.
    pub snes: bool,
    pub sigma_lr: f32,
    pub momentum: f32,
    pub elite_pair_frac: f32,
    pub outer_opt: OuterOpt,
    pub shaping: FitnessShaping,
    pub weight_decay: f32,
    pub migrate_every: usize,
    pub seed: u64,
}

impl Default for MultiIslandEsConfig {
    fn default() -> Self {
        Self {
            islands: 4,
            pairs_per_island: 32,
            episodes_per_life: 2,
            episode_len: HC_EPISODE_LEN,
            generations: 2000,
            sigmas: vec![0.012, 0.025, 0.04, 0.06],
            lr: 0.04,
            lr_sigma_ratio: 1.0,
            snes: true,
            sigma_lr: 0.08,
            momentum: 0.5,
            elite_pair_frac: 0.5,
            outer_opt: OuterOpt::Momentum,
            shaping: FitnessShaping::ArsZscore,
            weight_decay: 0.0,
            migrate_every: 80,
            seed: 1,
        }
    }
}

pub struct IslandState {
    pub center: FieldGenome,
    pub sigma: f32,
    pub sigmas_vec: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step_t: u64,
    pub last_center_ret: f64,
    pub best_center_ret: f64,
    pub stale_gens: usize,
}

impl IslandState {
    fn new(center: FieldGenome, sigma: f32) -> Self {
        let total = center.rules.len() * N_PARAMS;
        Self {
            center,
            sigma,
            sigmas_vec: vec![sigma; total],
            m: vec![0.0; total],
            v: vec![0.0; total],
            step_t: 0,
            last_center_ret: f64::NEG_INFINITY,
            best_center_ret: f64::NEG_INFINITY,
            stale_gens: 0,
        }
    }

    fn reset_opt(&mut self) {
        self.sigmas_vec.fill(self.sigma);
        self.m.fill(0.0);
        self.v.fill(0.0);
        self.step_t = 0;
        self.stale_gens = 0;
    }
}

#[derive(Clone, Debug)]
pub struct GenReport {
    pub generation: usize,
    pub total_env_steps: u64,
    pub best_island: usize,
    pub best_center_ret: f64,
    pub worst_center_ret: f64,
    pub pop_best_ret: f64,
    pub pop_median_ret: f64,
    pub pop_mean_ret: f64,
    pub island_returns: Vec<f64>,
    pub island_genomes: Vec<FieldGenome>,
    pub best_center_genome: FieldGenome,
    pub pop_best_genome: FieldGenome,
}

fn eval_genome_mean_ep(
    model: &Arc<HcModel>,
    layout: &HcFieldLayout,
    g: &FieldGenome,
    resets: &[ResetNoise],
    episode_len: usize,
) -> f64 {
    let compiled = CompiledField::compile(g);
    let rs = eval_sequential_life(
        model,
        layout,
        &compiled,
        resets,
        episode_len,
        AblationMode::Normal,
    );
    rs.iter().sum::<f64>() / (rs.len().max(1) as f64)
}

fn add_noise_gauss_vec<R: Rng + ?Sized>(
    base: &FieldGenome,
    rng: &mut R,
    sigmas: &[f32],
    sign: f32,
) -> FieldGenome {
    let mut out = base.clone();
    let mut idx = 0usize;
    for rule in &mut out.rules {
        for p in rule {
            *p += gauss_f32(rng) * sigmas[idx] * sign;
            idx += 1;
        }
    }
    out
}

/// Pure black-box Multi-Island Antithetic Rank-ES optimizing sequential lifetime
/// return `W = sum_e R_e` on 100% real `HalfCheetah-v4` with Common Random Numbers
/// per generation and zero critics / zero backprop / zero TBPTT.
pub fn evolve_hc_multi_island_es(
    model: &Arc<HcModel>,
    layout: &HcFieldLayout,
    cfg: &MultiIslandEsConfig,
    init_genome: Option<&FieldGenome>,
    observer: &mut dyn FnMut(&GenReport),
) -> FieldGenome {
    let n_islands = cfg.islands.max(1);
    let pairs = cfg.pairs_per_island.max(2);
    let mut islands: Vec<IslandState> = (0..n_islands)
        .map(|k| {
            let sigma = cfg.sigmas[k % cfg.sigmas.len()];
            let g = if let Some(seed_g) = init_genome {
                seed_g.clone()
            } else {
                let mut rng = stream_rng(cfg.seed ^ 0xA1B2_C3D4_0000_0001, k as u64);
                init_hc_genome(layout, 0.85, 0.005, &mut rng)
            };
            IslandState::new(g, sigma)
        })
        .collect();

    let total_params = islands[0].center.rules.len() * N_PARAMS;
    let mut total_env_steps: u64 = 0;

    for gen in 0..cfg.generations {
        // Common Random Numbers for this generation: every island and every antithetic pair
        // experiences the EXACT same sequence of real MuJoCo initial states.
        let mut env_rng = stream_rng(cfg.seed ^ 0xE11F_0000_0000_0001, gen as u64);
        let gen_resets: Vec<ResetNoise> = (0..cfg.episodes_per_life.max(1))
            .map(|_| ResetNoise::sample(&mut env_rng))
            .collect();

        // Build all work items: `n_islands` centers + `n_islands * 2 * pairs` antithetic candidates.
        // Flatten into a single Rayon parallel dispatch for perfect 32-thread load balancing!
        let tasks_per_island = 1 + 2 * pairs;
        let total_tasks = n_islands * tasks_per_island;
        let island_centers: Vec<&FieldGenome> = islands.iter().map(|i| &i.center).collect();
        let island_sigmas: Vec<&[f32]> = islands.iter().map(|i| i.sigmas_vec.as_slice()).collect();

        let scores: Vec<f64> = (0..total_tasks)
            .into_par_iter()
            .map(|tid| {
                let isl = tid / tasks_per_island;
                let local = tid % tasks_per_island;
                if local == 0 {
                    eval_genome_mean_ep(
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
                    let mut rng = stream_rng(cfg.seed ^ 0xF1E1_D000_0000_0007, key);
                    let cand =
                        add_noise_gauss_vec(island_centers[isl], &mut rng, island_sigmas[isl], sign);
                    eval_genome_mean_ep(model, layout, &cand, &gen_resets, cfg.episode_len)
                }
            })
            .collect();

        let steps_this_gen =
            (total_tasks as u64) * (gen_resets.len() as u64) * (cfg.episode_len as u64);
        total_env_steps += steps_this_gen;

        // Collect global stats and find best candidate before updating centers.
        let mut all_cand_scores = Vec::with_capacity(n_islands * 2 * pairs);
        let mut pop_best_ret = f64::NEG_INFINITY;
        let mut pop_best_tid = 0usize;
        let mut island_returns = Vec::with_capacity(n_islands);

        for isl in 0..n_islands {
            let base = isl * tasks_per_island;
            let c_ret = scores[base];
            island_returns.push(c_ret);
            if c_ret > pop_best_ret {
                pop_best_ret = c_ret;
                pop_best_tid = base;
            }
            for local in 1..tasks_per_island {
                let s = scores[base + local];
                all_cand_scores.push(s);
                if s > pop_best_ret {
                    pop_best_ret = s;
                    pop_best_tid = base + local;
                }
            }
        }
        all_cand_scores.sort_by(|a, b| a.total_cmp(b));
        let pop_median_ret = all_cand_scores[all_cand_scores.len() / 2];
        let pop_mean_ret = all_cand_scores.iter().sum::<f64>() / (all_cand_scores.len() as f64);

        // Reconstruct pop_best_genome (only 1 reconstruction, zero overhead).
        let pop_best_genome = {
            let isl = pop_best_tid / tasks_per_island;
            let local = pop_best_tid % tasks_per_island;
            if local == 0 {
                islands[isl].center.clone()
            } else {
                let pair_idx = (local - 1) / 2;
                let sign = if (local - 1) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                let key = ((gen as u64) << 24) | ((isl as u64) << 16) | (pair_idx as u64);
                let mut rng = stream_rng(cfg.seed ^ 0xF1E1_D000_0000_0007, key);
                add_noise_gauss_vec(&islands[isl].center, &mut rng, &islands[isl].sigmas_vec, sign)
            }
        };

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

        let report = GenReport {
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
            pop_best_genome,
        };
        observer(&report);

        // Compute centered-rank antithetic ES update vector per island.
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
                    // ARS: select top `keep_pairs` first, then normalize by their std!
                    let mut pair_order_tmp: Vec<(usize, f64)> = (0..pairs)
                        .map(|p| {
                            let rp = scores[base + 1 + 2 * p];
                            let rm = scores[base + 1 + 2 * p + 1];
                            (p, rp.max(rm))
                        })
                        .collect();
                    pair_order_tmp.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let mut mean = 0.0f64;
                    let cnt = (2 * keep_pairs) as f64;
                    for &(p, _) in &pair_order_tmp[..keep_pairs] {
                        mean += scores[base + 1 + 2 * p] + scores[base + 1 + 2 * p + 1];
                    }
                    mean /= cnt;
                    let mut var = 0.0f64;
                    for &(p, _) in &pair_order_tmp[..keep_pairs] {
                        let dp = scores[base + 1 + 2 * p] - mean;
                        let dm = scores[base + 1 + 2 * p + 1] - mean;
                        var += dp * dp + dm * dm;
                    }
                    let std = (var / cnt).sqrt().max(1e-6);
                    for &(p, _) in &pair_order_tmp[..keep_pairs] {
                        utilities[2 * p] =
                            ((scores[base + 1 + 2 * p] - mean) / std).clamp(-3.0, 3.0) as f32;
                        utilities[2 * p + 1] =
                            ((scores[base + 1 + 2 * p + 1] - mean) / std).clamp(-3.0, 3.0) as f32;
                    }
                }
            }

            let mut pair_order: Vec<(usize, f64)> = (0..pairs)
                .map(|p| {
                    let rp = scores[base + 1 + 2 * p];
                    let rm = scores[base + 1 + 2 * p + 1];
                    (p, rp.max(rm))
                })
                .collect();
            pair_order.sort_by(|a, b| b.1.total_cmp(&a.1));

            let mut grad = vec![0.0f32; total_params];
            for &(p, _) in &pair_order[..keep_pairs] {
                let diff = utilities[2 * p] - utilities[2 * p + 1];
                if diff == 0.0 {
                    continue;
                }
                let key = ((gen as u64) << 24) | ((isl as u64) << 16) | (p as u64);
                let mut rng = stream_rng(cfg.seed ^ 0xF1E1_D000_0000_0007, key);
                for g_i in &mut grad {
                    *g_i += diff * gauss_f32(&mut rng);
                }
            }
            let inv_k = 1.0 / (keep_pairs as f32);
            for g_i in &mut grad {
                *g_i *= inv_k;
            }

            // Unbiased sNES per-parameter Fisher scale adaptation across ALL pairs:
            // centered rank utilities across all `2 * pairs` have exact zero mean,
            // so `E[(u_+ + u_-) * (eps^2 - 1)] = 0` on pure noise and adapts each
            // weight's exploration radius to its true local curvature!
            if cfg.snes && cfg.sigma_lr > 0.0 {
                let mut flat_all: Vec<(usize, f64)> = Vec::with_capacity(m);
                for p in 0..pairs {
                    flat_all.push((2 * p, scores[base + 1 + 2 * p]));
                    flat_all.push((2 * p + 1, scores[base + 1 + 2 * p + 1]));
                }
                flat_all.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut r_util = vec![0.0f32; m];
                let denom = (m - 1).max(1) as f32;
                for (rank, &(idx, _)) in flat_all.iter().enumerate() {
                    r_util[idx] = 0.5 - (rank as f32) / denom;
                }
                let mut grad_sig = vec![0.0f32; total_params];
                for p in 0..pairs {
                    let s_u = r_util[2 * p] + r_util[2 * p + 1];
                    if s_u == 0.0 {
                        continue;
                    }
                    let key = ((gen as u64) << 24) | ((isl as u64) << 16) | (p as u64);
                    let mut rng = stream_rng(cfg.seed ^ 0xF1E1_D000_0000_0007, key);
                    for gs in &mut grad_sig {
                        let e = gauss_f32(&mut rng);
                        *gs += s_u * (e * e - 1.0);
                    }
                }
                let scale_s = cfg.sigma_lr / (2.0 * pairs as f32);
                for i in 0..total_params {
                    let step_log = (scale_s * grad_sig[i]).clamp(-0.25, 0.25);
                    state.sigmas_vec[i] = (state.sigmas_vec[i] * step_log.exp()).clamp(0.002, 0.40);
                }
            }

            state.step_t += 1;
            let eff_lr = if cfg.lr_sigma_ratio > 0.0 {
                cfg.lr_sigma_ratio * state.sigma
            } else {
                cfg.lr
            };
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
                        delta[i] = eff_lr * mh / (vh.sqrt() + eps_adam);
                    }
                }
                OuterOpt::Momentum => {
                    // Natural ES / ARS step: when `snes=true`, each coordinate steps
                    // scaled by its own learned trust-region `sigmas_vec[i]`!
                    let mom = cfg.momentum.clamp(0.0, 0.98);
                    let ratio = if cfg.lr_sigma_ratio > 0.0 {
                        cfg.lr_sigma_ratio
                    } else {
                        cfg.lr / state.sigma.max(1e-6)
                    };
                    for i in 0..total_params {
                        state.m[i] = mom * state.m[i] + (1.0 - mom) * grad[i];
                        let step_scale = if cfg.snes {
                            ratio * state.sigmas_vec[i]
                        } else {
                            eff_lr
                        };
                        delta[i] = step_scale * state.m[i];
                    }
                }
            }
            deltas.push(delta);
        }

        // Parallel backtracking stability guard across all islands simultaneously!
        let apply_delta = |center: &FieldGenome, delta: &[f32], mult: f32| -> FieldGenome {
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
            let cands: Vec<(usize, FieldGenome)> = active
                .iter()
                .map(|&isl| (isl, apply_delta(&islands[isl].center, &deltas[isl], mult)))
                .collect();
            let cand_rets: Vec<f64> = cands
                .par_iter()
                .map(|(_, cand)| {
                    eval_genome_mean_ep(model, layout, cand, &gen_resets, cfg.episode_len)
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

        // Periodic island rescue: cleanly clone `best_island` (ZERO destructive noise —
        // the rescued island's own `sigma` explores naturally from the very next step!).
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
                let donor = islands[best_island].center.clone();
                islands[worst_island].center = donor;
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

#[inline]
fn gauss_f64<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    let u1: f64 = rng.gen::<f64>().max(1e-12);
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn field_eval_and_32thread_throughput_sanity() {
        let model = HcModel::load_default().expect("load half_cheetah.xml");
        let layout = HcFieldLayout::default();
        let mut rng = stream_rng(1, 0);
        let g = init_hc_genome(&layout, 0.85, 0.02, &mut rng);
        let compiled = CompiledField::compile(&g);
        let resets = vec![ResetNoise::sample(&mut rng)];

        let t0 = Instant::now();
        let n_rollouts = 128usize;
        let ep_len = 1000usize;
        let rets: Vec<f64> = (0..n_rollouts)
            .into_par_iter()
            .map(|_| {
                eval_sequential_life(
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
            "32-thread REAL MuJoCo + AVX-512 CompiledField (P={}, R={}, ticks={}): {:.2}M env-SPS ({:.3}s for {}k steps)",
            layout.n_particles,
            layout.n_rules,
            layout.ticks_per_step,
            sps / 1e6,
            dt,
            (n_rollouts * ep_len) / 1000
        );
        assert!(rets.iter().all(|v| v.is_finite()));
        assert!(sps > 200_000.0, "expected fast parallel throughput, got {sps}");
    }
}
