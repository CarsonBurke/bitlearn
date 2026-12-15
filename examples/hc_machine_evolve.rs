//! Pure Rank-Selected Darwinian Evolution of the Unbiased Homogeneous Continuous `SoftMachine`
//! ($\theta \in \mathbb{R}^{384}$) on 100% Untouched `HalfCheetah-v4`.
//!
//! - ZERO RL-template bias (no designated critic, eligibility trace, backprop wire, or init hacks).
//! - ZERO ES, ZERO Adam, ZERO islands, ZERO migration, ZERO learning seeds, `--elite 0`.
//! - Single unified population of `N = 8,192` continuous organisms starting 100% from scratch.
//! - Pure order-based rank selection (`95%` exp-rank over top `select_frac` + `5%` full-support
//!   exploration reserve) + heritable mutation scale `log_sigma` + dense/sparse mutation + crossover.
//! - Exact CRN per generation rotating across unseen random `W_0` seeds; periodic 4-unseen-`W_0`
//!   real `libmujoco.so` causal audits (`rew_abl`, `opp_rew`, `mem_abl`, `sensory_obs_gap`, `||M||_F`).

use bitlearn::hc_alg::AlgAblation;
use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_machine::{
    audit_machine_on_real_mujoco, evolve_machine_pure_gen, HipMachineEvaluator, MachineGenome,
    PureEvoConfig,
};
use bitlearn::hc_mujoco::{HcModel, HC_EPISODE_LEN};
use bitlearn::rng::stream_rng;
use bitlearn::tb::TbLogger;
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn flag_str(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn sample_resets(seed: u64, n: usize) -> Vec<ResetNoise> {
    let mut rng = stream_rng(seed, 0);
    (0..n).map(|_| ResetNoise::sample(&mut rng)).collect()
}

#[derive(Serialize)]
struct MachineMetricRow {
    gen: usize,
    total_env_steps: u64,
    wall_secs: f64,
    env_sps: f64,
    sec_per_gen: f64,
    gpu_best_mean: f64,
    gpu_best_ep1: f64,
    gpu_best_ep_last: f64,
    gpu_top10: f64,
    gpu_median: f64,
    div_frac: f64,
    mean_sigma: f64,
    effective_n: f64,
    mujoco_mean: Option<f64>,
    mujoco_ep1: Option<f64>,
    mujoco_ep5: Option<f64>,
    mujoco_ep_last: Option<f64>,
    mujoco_rew_abl: Option<f64>,
    mujoco_opp_rew: Option<f64>,
    mujoco_mem_abl: Option<f64>,
    mujoco_obs_gap: Option<f64>,
    mujoco_syn_gain: Option<f64>,
    mujoco_m_ao_rank: Option<f64>,
    mujoco_best_overall: f64,
    mujoco_best_learner: f64,
}

fn save_genome(dir: &PathBuf, stem: &str, g: &MachineGenome, header: &str) {
    if let Ok(s) = serde_json::to_string_pretty(g) {
        let _ = fs::write(dir.join(format!("{stem}.json")), s);
    }
    let txt = format!("{header}\n\n{}\n", g.interpret_report());
    let _ = fs::write(dir.join(format!("{stem}.txt")), txt);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_machine_v1".to_string()),
    );
    let arch = flag_str(&args, "--arch").unwrap_or_else(|| "gfx1201".to_string());
    let pop_size: usize = flag(&args, "--pop", 8192);
    let gens: usize = flag(&args, "--gens", 5000);
    let episodes: usize = flag(&args, "--episodes", 10);
    let ep_len: usize = flag(&args, "--ep-len", HC_EPISODE_LEN);
    let pgs_iters: usize = flag(&args, "--pgs", 8);
    let rotate_every: usize = flag(&args, "--rotate-every", 1).max(1);
    let eval_every: usize = flag(&args, "--eval-every", 50);
    let eval_lives_n: usize = flag(&args, "--eval-lives", 4);
    let log_every: usize = flag(&args, "--log-every", 10);
    let seed: u64 = flag(&args, "--seed", 1);
    let no_tb = has_flag(&args, "--no-tb");

    let cfg = PureEvoConfig {
        pop_size,
        select_frac: flag(&args, "--select-frac", 0.25),
        select_rank_temp: flag(&args, "--select-rank-temp", 0.20),
        explore_frac: flag(&args, "--explore-frac", 0.05),
        crossover_p: flag(&args, "--crossover-p", 0.20),
        sigma_min: flag(&args, "--sigma-min", 0.003),
        sigma_max: flag(&args, "--sigma-max", 0.50),
    };

    fs::create_dir_all(&out_dir).expect("create out_dir");
    let metrics_path = out_dir.join("metrics.jsonl");
    let _ = fs::write(&metrics_path, "");
    let mut tb = if no_tb {
        None
    } else {
        TbLogger::create(out_dir.join("tb"), 0).ok()
    };

    println!(
        "=== HC-MACHINE v5 Pure Darwinian Evolution of B_18xB_16xB_6 Full-Rank Delta+Oja+M_aa SoftMachine (536 params, 0-spill 16KB LDS, ZERO ES/Islands/Seeds) ==="
    );
    println!(
        "out_dir={} arch={} pop={} eps={} ep_len={} pgs={} select_frac={} temp={} explore={} cx={} gens={} seed={}",
        out_dir.display(), arch, pop_size, episodes, ep_len, pgs_iters,
        cfg.select_frac, cfg.select_rank_temp, cfg.explore_frac, cfg.crossover_p, gens, seed
    );

    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
    let mut gpu = HipMachineEvaluator::new(pop_size, episodes, &arch).expect("init HipMachineEvaluator");

    // Fixed unseen real-MuJoCo audit set (4 unseen random W_0 seeds + resets)
    let audit_resets: Vec<Vec<ResetNoise>> = (0..eval_lives_n)
        .map(|li| sample_resets(0xA0D1_8000_0000_0000 ^ (seed.wrapping_mul(997)) ^ (li as u64 + 1), episodes))
        .collect();
    let audit_life_seeds: Vec<u64> = (0..eval_lives_n)
        .map(|li| 0xA0D1_6EED_0000_0000 ^ (seed.wrapping_mul(1315423911)) ^ (li as u64 + 1))
        .collect();

    // 100% pure from-scratch random founders across a broad spectrum of initial scales & heritable sigmas (ZERO learning seeds!)
    let mut pop: Vec<MachineGenome> = (0..pop_size)
        .map(|i| {
            let fseed = 0xF00D_0000_0000_0000u64 ^ (seed << 24) ^ (i as u64 + 1);
            let frac = (i as f32) / (pop_size as f32);
            let init_std = if frac < 0.10 {
                0.0
            } else if frac < 0.35 {
                0.10
            } else if frac < 0.65 {
                0.30
            } else if frac < 0.88 {
                0.60
            } else {
                1.00
            };
            let sig0 = 0.02 + 0.18 * ((i % 16) as f32 / 15.0);
            MachineGenome::random_founder(fseed, init_std, sig0)
        })
        .collect();

    let t_start = Instant::now();
    let mut total_env_steps: u64 = 0;
    let mut best_mujoco_overall = f64::NEG_INFINITY;
    let mut best_mujoco_learner = f64::NEG_INFINITY;

    let mut cur_rot_id = usize::MAX;
    let mut cur_resets: Vec<ResetNoise> = Vec::new();
    let mut cur_life_seed: u64 = 0;

    for gen in 0..gens {
        let t_gen = Instant::now();
        let rot_id = gen / rotate_every;
        if rot_id != cur_rot_id {
            cur_rot_id = rot_id;
            let rseed = 0xAC10_0000_0000_0000u64
                ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (rot_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            cur_resets = sample_resets(rseed, episodes);
            cur_life_seed = rseed ^ 0xCAFE_BABE_1234_5678u64;
        }

        let ep_rets = gpu
            .eval_population_single_life(
                &pop,
                &cur_resets,
                cur_life_seed,
                ep_len,
                pgs_iters,
                AlgAblation::Normal,
            )
            .expect("GPU eval");

        let (next_pop, st) = evolve_machine_pure_gen(&pop, &ep_rets, &cfg, seed, gen);

        let gen_steps = (pop_size * episodes * ep_len) as u64;
        total_env_steps += gen_steps;
        let gen_dt = t_gen.elapsed().as_secs_f64();
        let wall_secs = t_start.elapsed().as_secs_f64();
        let env_sps = (gen_steps as f64) / gen_dt.max(1e-9);

        let do_audit = gen == 0 || (gen + 1) % eval_every == 0 || gen + 1 == gens;
        let mut mj_mean = None;
        let mut mj_ep1 = None;
        let mut mj_ep5 = None;
        let mut mj_epl = None;
        let mut mj_rew_abl = None;
        let mut mj_opp_rew = None;
        let mut mj_mem_abl = None;
        let mut mj_obs_gap = None;
        let mut mj_syn_gain = None;
        let mut mj_m_ao_rank = None;

        if do_audit {
            // Audit population champion + highest within-life grower among top 25% (purely observational!)
            let mut audit_idxs = vec![("CHAMP ", st.best_idx)];
            if st.best_growth_idx != st.best_idx {
                audit_idxs.push(("GROWER", st.best_growth_idx));
            }
            for (tag, idx) in audit_idxs {
                let g = &pop[idx];
                let aud = audit_machine_on_real_mujoco(
                    &model,
                    g,
                    &audit_resets,
                    &audit_life_seeds,
                    ep_len,
                    true,
                );
                println!(
                    "  [AUDIT gen={gen:4} {tag}] MUJOCO(4 unseen W0): mean={:+7.1} ep1={:+7.1} ep5={:+7.1} epN={:+7.1} Δlife={:+6.1} | rew_abl={:+7.1} opp_rew={:+7.1} mem_abl={:+7.1} obs_gap={:+7.1} syn_gain={:+7.1} rank_ao={:.2} | ||M||=({:.2},{:.2},{:.2},{:.2},{:.2},{:.2}) σ={:.4} ||θ||={:.2}",
                    aud.mean_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return, aud.within_life_gain,
                    aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap, aud.synaptic_gain, aud.m_ao_rank,
                    aud.final_mat_norms[0], aud.final_mat_norms[1], aud.final_mat_norms[2], aud.final_mat_norms[3], aud.final_mat_norms[4], aud.final_mat_norms[5],
                    g.sigma(), g.l2_norm()
                );
                let header = format!(
                    "gen={gen} ({tag}) mujoco_mean={:+.2} ep1={:+.2} epN={:+.2} Δlife={:+.2} rew_abl={:+.2} opp_rew={:+.2} mem_abl={:+.2} obs_gap={:+.2} syn_gain={:+.2} (fe1={:+.2} zmat={:+.2}) rank_ao={:.2} ||M||=({:.2},{:.2},{:.2},{:.2},{:.2},{:.2})",
                    aud.mean_return, aud.ep1_return, aud.ep_last_return, aud.within_life_gain,
                    aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                    aud.synaptic_gain, aud.freeze_ep1_return, aud.zero_mat_return, aud.m_ao_rank,
                    aud.final_mat_norms[0], aud.final_mat_norms[1], aud.final_mat_norms[2], aud.final_mat_norms[3], aud.final_mat_norms[4], aud.final_mat_norms[5]
                );
                if tag == "CHAMP " {
                    mj_mean = Some(aud.mean_return);
                    mj_ep1 = Some(aud.ep1_return);
                    mj_ep5 = Some(aud.ep5_return);
                    mj_epl = Some(aud.ep_last_return);
                    mj_rew_abl = Some(aud.rew_ablation_gain);
                    mj_opp_rew = Some(aud.opp_rew_gap);
                    mj_mem_abl = Some(aud.memory_ablation_gain);
                    mj_obs_gap = Some(aud.sensory_obs_gap);
                    mj_syn_gain = Some(aud.synaptic_gain);
                    mj_m_ao_rank = Some(aud.m_ao_rank);
                }
                if aud.mean_return > best_mujoco_overall {
                    best_mujoco_overall = aud.mean_return;
                    save_genome(&out_dir, "best_mujoco_genome", g, &header);
                }
                if aud.rew_ablation_gain > 100.0 && aud.opp_rew_gap > 100.0 && aud.mean_return > best_mujoco_learner {
                    best_mujoco_learner = aud.mean_return;
                    save_genome(&out_dir, "best_learner_genome", g, &header);
                }
            }
        }

        if gen == 0 || (gen + 1) % log_every == 0 || do_audit {
            println!(
                "gen={gen:4} | {:.1}M SPS ({gen_dt:.2}s/g, {:.1} g/m) | best={:+7.1} (ep1={:+6.1}->epN={:+6.1}) top10={:+7.1} med={:+7.1} | div={:.1}% effN={:.0} σ={:.4} maxΔlife={:+.1}",
                env_sps / 1e6,
                60.0 / gen_dt.max(1e-6),
                st.best_mean, st.best_ep1, st.best_ep_last,
                st.top10_mean, st.median_mean,
                st.div_frac * 100.0, st.effective_n, st.mean_sigma, st.best_growth_delta
            );
        }

        let row = MachineMetricRow {
            gen,
            total_env_steps,
            wall_secs,
            env_sps,
            sec_per_gen: gen_dt,
            gpu_best_mean: st.best_mean,
            gpu_best_ep1: st.best_ep1,
            gpu_best_ep_last: st.best_ep_last,
            gpu_top10: st.top10_mean,
            gpu_median: st.median_mean,
            div_frac: st.div_frac,
            mean_sigma: st.mean_sigma,
            effective_n: st.effective_n,
            mujoco_mean: mj_mean,
            mujoco_ep1: mj_ep1,
            mujoco_ep5: mj_ep5,
            mujoco_ep_last: mj_epl,
            mujoco_rew_abl: mj_rew_abl,
            mujoco_opp_rew: mj_opp_rew,
            mujoco_mem_abl: mj_mem_abl,
            mujoco_obs_gap: mj_obs_gap,
            mujoco_syn_gain: mj_syn_gain,
            mujoco_m_ao_rank: mj_m_ao_rank,
            mujoco_best_overall: best_mujoco_overall,
            mujoco_best_learner: best_mujoco_learner,
        };
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&metrics_path) {
            let _ = writeln!(f, "{}", serde_json::to_string(&row).unwrap_or_default());
        }

        if let Some(logger) = tb.as_mut() {
            let s = gen as i64;
            let _ = logger.add_scalar("perf/env_sps", env_sps, s);
            let _ = logger.add_scalar("perf/sec_per_gen", gen_dt, s);
            let _ = logger.add_scalar("gpu/best_mean", st.best_mean, s);
            let _ = logger.add_scalar("gpu/top10_mean", st.top10_mean, s);
            let _ = logger.add_scalar("gpu/median_mean", st.median_mean, s);
            let _ = logger.add_scalar("gpu/div_frac", st.div_frac, s);
            let _ = logger.add_scalar("evo/mean_sigma", st.mean_sigma, s);
            let _ = logger.add_scalar("evo/effective_n", st.effective_n, s);
            if let Some(v) = mj_mean { let _ = logger.add_scalar("mujoco/champ_mean", v, s); }
            if let Some(v) = mj_epl { let _ = logger.add_scalar("mujoco/champ_ep_last", v, s); }
            if let Some(v) = mj_rew_abl { let _ = logger.add_scalar("mujoco/champ_rew_abl", v, s); }
            if let Some(v) = mj_opp_rew { let _ = logger.add_scalar("mujoco/champ_opp_rew", v, s); }
            if let Some(v) = mj_obs_gap { let _ = logger.add_scalar("mujoco/champ_obs_gap", v, s); }
            if let Some(v) = mj_syn_gain { let _ = logger.add_scalar("mujoco/champ_syn_gain", v, s); }
            if let Some(v) = mj_m_ao_rank { let _ = logger.add_scalar("mujoco/champ_m_ao_rank", v, s); }
            if best_mujoco_learner.is_finite() {
                let _ = logger.add_scalar("mujoco/best_learner", best_mujoco_learner, s);
            }
        }

        pop = next_pop;
    }

    println!(
        "=== DONE: wall={:.1}s | best_overall={best_mujoco_overall:+.1} best_learner={best_mujoco_learner:+.1} ===",
        t_start.elapsed().as_secs_f64()
    );
}
