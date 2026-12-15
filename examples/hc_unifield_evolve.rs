//! Principled Spatial Biological Evolution of `UniField v2` ($\theta \in \mathbb{R}^{128}$ FP16,
//! $N=32, R=8, C=2$, exact $B_{32} \times B_8$-equivariant continuous plastic field + `ART-v3`
//! exact MuJoCo Euler 5-substep physics) on 100% Untouched `HalfCheetah-v4`.
//!
//! - ZERO `log_sigma`, ZERO annealing, ZERO 4-way mutation hacks, ZERO ES/Adam/Islands/Seeds.
//! - Continuous 2D spatial torus (`grid_h x grid_w`, default `128 x 128 = 16,384` orgs x `4`
//!   independent random $W_0$ lives/org = `65,536` concurrent lives) with local `5x5` order-based
//!   rank reproduction (Sewall Wright Isolation-by-Distance).
//! - Sparse Fast-GA power-law point mutation (`P(K=k) ~ k^-2`, 62% single-locus) with stationary
//!   scale-free log-uniform Gaussian perturbations (`s in [0.003, 0.63]`) + local Mendelian crossover.

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcModel, HC_EPISODE_LEN};
use bitlearn::hc_unifield::{
    audit_unifield_on_real_mujoco, evolve_unifield_spatial_gen_flat, HipUniFieldEvaluator,
    SpatialEvoConfig, UniFieldGenome,
};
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
struct UniFieldMetricRow {
    gen: usize,
    total_env_steps: u64,
    wall_secs: f64,
    env_sps: f64,
    sec_per_gen: f64,
    gpu_sec: f64,
    evo_sec: f64,
    gpu_best_mean: f64,
    gpu_best_ep1: f64,
    gpu_best_ep_last: f64,
    gpu_top10: f64,
    gpu_median: f64,
    div_frac: f64,
    spatial_diversity: f64,
    mujoco_mean: Option<f64>,
    mujoco_ep1: Option<f64>,
    mujoco_ep5: Option<f64>,
    mujoco_ep_last: Option<f64>,
    mujoco_freeze_mat: Option<f64>,
    mujoco_syn_gain: Option<f64>,
    mujoco_rew_abl: Option<f64>,
    mujoco_opp_rew: Option<f64>,
    mujoco_mem_abl: Option<f64>,
    mujoco_obs_gap: Option<f64>,
    mujoco_rank_u: Option<f64>,
    mujoco_rank_act: Option<f64>,
    mujoco_rank_uv: Option<f64>,
    mujoco_best_overall: f64,
    mujoco_best_learner: f64,
}

fn save_genome(dir: &PathBuf, stem: &str, g: &UniFieldGenome, header: &str) {
    if let Ok(s) = serde_json::to_string_pretty(g) {
        let _ = fs::write(dir.join(format!("{stem}.json")), s);
    }
    let txt = format!("{header}\n\n{}\n", g.interpret_report());
    let _ = fs::write(dir.join(format!("{stem}.txt")), txt);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_unifield_v2".to_string()),
    );
    let arch = flag_str(&args, "--arch").unwrap_or_else(|| "gfx1201".to_string());
    let grid_h: usize = flag(&args, "--grid-h", 128);
    let grid_w: usize = flag(&args, "--grid-w", 128);
    let lives_per_org: usize = flag(&args, "--lives-per-org", 4);
    let pop_size = grid_h * grid_w;
    let total_lives = pop_size * lives_per_org;
    let gens: usize = flag(&args, "--gens", 2000);
    let episodes: usize = flag(&args, "--episodes", 8);
    let ep_len: usize = flag(&args, "--ep-len", HC_EPISODE_LEN);
    let pgs_iters: usize = flag(&args, "--pgs", 8);
    let eval_every: usize = flag(&args, "--eval-every", 25);
    let eval_lives_n: usize = flag(&args, "--eval-lives", 4);
    let log_every: usize = flag(&args, "--log-every", 5);
    let seed: u64 = flag(&args, "--seed", 1);
    let no_tb = has_flag(&args, "--no-tb");
    let no_audit = has_flag(&args, "--no-audit");

    let cfg = SpatialEvoConfig {
        grid_h,
        grid_w,
        radius: flag(&args, "--radius", 2),
        rank_temp: flag(&args, "--rank-temp", 2.0),
        crossover_p: flag(&args, "--crossover-p", 0.25),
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
        "=== HC-UNIFIELD v2 (UF32-R8 + ART-v3): 2D Spatial Torus ({grid_h}x{grid_w}={pop_size} orgs x {lives_per_org}L = {total_lives} lives) ==="
    );
    println!(
        "out_dir={} arch={} eps={} ep_len={} pgs={} radius={} rank_temp={} cx={} gens={} seed={}",
        out_dir.display(),
        arch,
        episodes,
        ep_len,
        pgs_iters,
        cfg.radius,
        cfg.rank_temp,
        cfg.crossover_p,
        gens,
        seed
    );

    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
    let mut gpu = HipUniFieldEvaluator::new(pop_size, total_lives, episodes, lives_per_org, &arch)
        .expect("init HipUniFieldEvaluator");

    let audit_resets: Vec<Vec<ResetNoise>> = (0..eval_lives_n)
        .map(|li| {
            sample_resets(
                0xA0D1_8000_0000_0000 ^ (seed.wrapping_mul(997)) ^ (li as u64 + 1),
                episodes,
            )
        })
        .collect();
    let audit_life_seeds: Vec<u64> = (0..eval_lives_n)
        .map(|li| 0xA0D1_6EED_0000_0000 ^ (seed.wrapping_mul(1315423911)) ^ (li as u64 + 1))
        .collect();

    // Pure from-scratch random founders scattered across the 2D torus (ZERO learning seeds!)
    let mut pop: Vec<UniFieldGenome> = (0..pop_size)
        .map(|i| {
            let fseed = 0xF00D_0000_0000_0000u64 ^ (seed << 24) ^ (i as u64 + 1);
            let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48;
            let frac = (h as f32) / 65536.0;
            let init_std = if frac < 0.10 {
                0.0
            } else if frac < 0.35 {
                0.15
            } else if frac < 0.65 {
                0.35
            } else if frac < 0.88 {
                0.60
            } else {
                0.90
            };
            UniFieldGenome::random_founder(fseed, init_std)
        })
        .collect();

    let t_start = Instant::now();
    let mut total_env_steps: u64 = 0;
    let mut best_mujoco_overall = f64::NEG_INFINITY;
    let mut best_mujoco_learner = f64::NEG_INFINITY;

    for gen in 0..gens {
        let t_gen = Instant::now();
        let gbase = 0xDF20_0000_0000_0000u64
            ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (gen as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let resets_per_slot: Vec<Vec<ResetNoise>> = (0..lives_per_org)
            .map(|l| sample_resets(gbase ^ ((l as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB)), episodes))
            .collect();
        let life_seeds_per_slot: Vec<u64> = (0..lives_per_org)
            .map(|l| gbase ^ 0xCAFE_BABE_1234_5678u64 ^ ((l as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93)))
            .collect();

        let t_gpu = Instant::now();
        let flat_rets = gpu
            .eval_population_multi_life(&pop, &resets_per_slot, &life_seeds_per_slot, ep_len, pgs_iters)
            .expect("GPU eval");
        let gpu_sec = t_gpu.elapsed().as_secs_f64();

        let t_evo = Instant::now();
        let (next_pop, st) =
            evolve_unifield_spatial_gen_flat(&pop, flat_rets, lives_per_org, episodes, &cfg, seed, gen);
        let evo_sec = t_evo.elapsed().as_secs_f64();

        let gen_steps = (total_lives * episodes * ep_len) as u64;
        total_env_steps += gen_steps;
        let gen_dt = t_gen.elapsed().as_secs_f64();
        let wall_secs = t_start.elapsed().as_secs_f64();
        let env_sps = (gen_steps as f64) / gen_dt.max(1e-9);

        let do_audit = !no_audit && (gen == 0 || (gen + 1) % eval_every == 0 || gen + 1 == gens);
        let mut mj_mean = None;
        let mut mj_ep1 = None;
        let mut mj_ep5 = None;
        let mut mj_epl = None;
        let mut mj_fm = None;
        let mut mj_sg = None;
        let mut mj_ra = None;
        let mut mj_or = None;
        let mut mj_ma = None;
        let mut mj_og = None;
        let mut mj_ru = None;
        let mut mj_ract = None;
        let mut mj_ruv = None;

        if do_audit {
            let mut audit_idxs = vec![("CHAMP ", st.best_idx)];
            if st.best_growth_idx != st.best_idx {
                audit_idxs.push(("GROWER", st.best_growth_idx));
            }
            for (tag, idx) in audit_idxs {
                let g = &pop[idx];
                let aud = audit_unifield_on_real_mujoco(
                    &model,
                    g,
                    &audit_resets,
                    &audit_life_seeds,
                    ep_len,
                    true,
                );
                println!(
                    "  [AUDIT gen={gen:4} {tag}] MUJOCO({eval_lives_n} unseen W0): mean={:+7.1} ep1={:+7.1} ep5={:+7.1} epN={:+7.1} Δlife={:+6.1} | fmat={:+7.1} syn={:+7.1} rew={:+7.1} opp={:+7.1} mem={:+7.1} obs={:+7.1} | rank(U={:.2}/8 V={:.2}/8 act={:.2}/6 UV={:.2}/8) ||M||=({:.1},{:.1},{:.1},{:.1})",
                    aud.mean_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return, aud.within_life_gain,
                    aud.freeze_mat_return, aud.synaptic_gain, aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                    aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_ranks[3],
                    aud.final_mat_norms[0], aud.final_mat_norms[1], aud.final_mat_norms[2], aud.final_mat_norms[3],
                );
                let header = format!(
                    "gen={gen} ({tag}) mujoco_mean={:+.2} ep1={:+.2} epN={:+.2} Δlife={:+.2} fmat={:+.2} syn_gain={:+.2} (fe1={:+.2} zmat={:+.2}) rew_abl={:+.2} opp_rew={:+.2} mem_abl={:+.2} obs_gap={:+.2} ranks(U,V,act,UV)=({:.2},{:.2},{:.2},{:.2}) ||M||=({:.2},{:.2},{:.2},{:.2})",
                    aud.mean_return, aud.ep1_return, aud.ep_last_return, aud.within_life_gain,
                    aud.freeze_mat_return, aud.synaptic_gain, aud.freeze_ep1_return, aud.zero_mat_return,
                    aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                    aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_ranks[3],
                    aud.final_mat_norms[0], aud.final_mat_norms[1], aud.final_mat_norms[2], aud.final_mat_norms[3]
                );
                if tag == "CHAMP " {
                    mj_mean = Some(aud.mean_return);
                    mj_ep1 = Some(aud.ep1_return);
                    mj_ep5 = Some(aud.ep5_return);
                    mj_epl = Some(aud.ep_last_return);
                    mj_fm = Some(aud.freeze_mat_return);
                    mj_sg = Some(aud.synaptic_gain);
                    mj_ra = Some(aud.rew_ablation_gain);
                    mj_or = Some(aud.opp_rew_gap);
                    mj_ma = Some(aud.memory_ablation_gain);
                    mj_og = Some(aud.sensory_obs_gap);
                    mj_ru = Some(aud.final_ranks[0]);
                    mj_ract = Some(aud.final_ranks[2]);
                    mj_ruv = Some(aud.final_ranks[3]);
                    save_genome(&out_dir, "latest_champ_genome", g, &header);
                }
                if aud.mean_return > best_mujoco_overall {
                    best_mujoco_overall = aud.mean_return;
                    save_genome(&out_dir, "best_mujoco_genome", g, &header);
                }
                if aud.rew_ablation_gain > 100.0
                    && aud.opp_rew_gap > 100.0
                    && aud.mean_return > best_mujoco_learner
                {
                    best_mujoco_learner = aud.mean_return;
                    save_genome(&out_dir, "best_learner_genome", g, &header);
                }
            }
        }

        if gen == 0 || (gen + 1) % log_every == 0 || do_audit {
            println!(
                "gen={gen:4} | {:.1}M SPS ({gen_dt:.2}s/g: gpu={gpu_sec:.2}s evo={evo_sec:.3}s, {:.1} g/m) | best={:+7.1} (ep1={:+6.1}->epN={:+6.1}) top10={:+7.1} med={:+7.1} | div={:.1}% sdiv={:.2} maxΔlife={:+.1}",
                env_sps / 1e6,
                60.0 / gen_dt.max(1e-6),
                st.best_mean, st.best_ep1, st.best_ep_last,
                st.top10_mean, st.median_mean,
                st.div_frac * 100.0, st.spatial_diversity, st.best_growth_delta
            );
        }

        let row = UniFieldMetricRow {
            gen,
            total_env_steps,
            wall_secs,
            env_sps,
            sec_per_gen: gen_dt,
            gpu_sec,
            evo_sec,
            gpu_best_mean: st.best_mean,
            gpu_best_ep1: st.best_ep1,
            gpu_best_ep_last: st.best_ep_last,
            gpu_top10: st.top10_mean,
            gpu_median: st.median_mean,
            div_frac: st.div_frac,
            spatial_diversity: st.spatial_diversity,
            mujoco_mean: mj_mean,
            mujoco_ep1: mj_ep1,
            mujoco_ep5: mj_ep5,
            mujoco_ep_last: mj_epl,
            mujoco_freeze_mat: mj_fm,
            mujoco_syn_gain: mj_sg,
            mujoco_rew_abl: mj_ra,
            mujoco_opp_rew: mj_or,
            mujoco_mem_abl: mj_ma,
            mujoco_obs_gap: mj_og,
            mujoco_rank_u: mj_ru,
            mujoco_rank_act: mj_ract,
            mujoco_rank_uv: mj_ruv,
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
            let _ = logger.add_scalar("evo/spatial_diversity", st.spatial_diversity, s);
            if let Some(v) = mj_mean { let _ = logger.add_scalar("mujoco/champ_mean", v, s); }
            if let Some(v) = mj_epl { let _ = logger.add_scalar("mujoco/champ_ep_last", v, s); }
            if let Some(v) = mj_sg { let _ = logger.add_scalar("mujoco/champ_syn_gain", v, s); }
            if let Some(v) = mj_ra { let _ = logger.add_scalar("mujoco/champ_rew_abl", v, s); }
            if let Some(v) = mj_or { let _ = logger.add_scalar("mujoco/champ_opp_rew", v, s); }
            if let Some(v) = mj_ru { let _ = logger.add_scalar("mujoco/rank_u", v, s); }
            if let Some(v) = mj_ract { let _ = logger.add_scalar("mujoco/rank_act", v, s); }
            if let Some(v) = mj_ruv { let _ = logger.add_scalar("mujoco/rank_uv", v, s); }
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
