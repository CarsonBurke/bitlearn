//! Pure Biological Spatial Evolution of `RingRAM v1` (Zero-Bias Circular Flat-RAM SIMD Associative
//! Computer: K=16 circular RAM slots x 32 lanes, 64 FP16 params, 1 coalesced pass + ART-v3 exact
//! MuJoCo physics) on 100% Untouched `HalfCheetah-v4`.
//!
//! - ZERO neural layers, ZERO weights-vs-activations, ZERO fast/slow split, ZERO Hebbian/Oja/BCM,
//!   ZERO neuromodulator, ZERO episode resets.
//! - ZERO `log_sigma`, ZERO annealing, ZERO ES/Adam/SNES/islands/seeds, `--elite 0`.

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcModel, HC_EPISODE_LEN};
use bitlearn::hc_ringram::{
    audit_ringram_on_real_mujoco, evolve_ringram_spatial_gen_flat, HipRingRamEvaluator,
    RingRamGenome,
};
use bitlearn::hc_unifield::SpatialEvoConfig;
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
struct RingRamMetricRow {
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
    mujoco_freeze_ram: Option<f64>,
    mujoco_ram_transfer: Option<f64>,
    mujoco_rew_abl: Option<f64>,
    mujoco_opp_rew: Option<f64>,
    mujoco_mem_abl: Option<f64>,
    mujoco_obs_gap: Option<f64>,
    mujoco_rank_ram: Option<f64>,
    mujoco_rank_act: Option<f64>,
    mujoco_eff_q_slots: Option<f64>,
    mujoco_ram_drift: Option<f64>,
    mujoco_best_overall: f64,
    mujoco_best_learner: f64,
}

fn save_genome(dir: &PathBuf, stem: &str, g: &RingRamGenome, header: &str) {
    if let Ok(s) = serde_json::to_string_pretty(g) {
        let _ = fs::write(dir.join(format!("{stem}.json")), s);
    }
    let txt = format!("{header}\n\n{}\n", g.interpret_report());
    let _ = fs::write(dir.join(format!("{stem}.txt")), txt);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_ringram_v1".to_string()),
    );
    let arch = flag_str(&args, "--arch").unwrap_or_else(|| "gfx1201".to_string());
    let grid_h: usize = flag(&args, "--grid-h", 128);
    let grid_w: usize = flag(&args, "--grid-w", 128);
    let lives_per_org: usize = flag(&args, "--lives-per-org", 4);
    let pop_size = grid_h * grid_w;
    let total_lives = pop_size * lives_per_org;
    let gens: usize = flag(&args, "--gens", 150);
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
        radius: flag(&args, "--radius", 1),
        rank_temp: flag(&args, "--rank-temp", 1.5),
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
        "=== HC-RINGRAM v3 (K=16 Cosine Softmax CAM + Decoupled Store RAM x 32, 64 FP16 params + ART-v3): Torus ({grid_h}x{grid_w}={pop_size} orgs x {lives_per_org}L = {total_lives} lives) ==="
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
    let mut gpu = HipRingRamEvaluator::new(pop_size, total_lives, episodes, lives_per_org, &arch)
        .expect("init HipRingRamEvaluator");

    let audit_resets: Vec<Vec<ResetNoise>> = (0..eval_lives_n)
        .map(|li| {
            sample_resets(
                0xA0D3_8000_0000_0000 ^ (seed.wrapping_mul(997)) ^ (li as u64 + 1),
                episodes,
            )
        })
        .collect();
    let audit_life_seeds: Vec<u64> = (0..eval_lives_n)
        .map(|li| 0xA0D3_6EED_0000_0000 ^ (seed.wrapping_mul(1315423911)) ^ (li as u64 + 1))
        .collect();

    // Pure from-scratch random 64-param circular-RAM rules scattered across the 2D torus
    let mut pop: Vec<RingRamGenome> = (0..pop_size)
        .map(|i| {
            let fseed = 0x8146_0000_0000_0000u64 ^ (seed << 24) ^ (i as u64 + 1);
            let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48;
            let frac = (h as f32) / 65536.0;
            let init_std = if frac < 0.10 {
                0.0
            } else if frac < 0.35 {
                0.06
            } else if frac < 0.65 {
                0.12
            } else if frac < 0.88 {
                0.22
            } else {
                0.35
            };
            RingRamGenome::random_founder(fseed, init_std)
        })
        .collect();

    let t_start = Instant::now();
    let mut total_env_steps: u64 = 0;
    let mut best_mujoco_overall = f64::NEG_INFINITY;
    let mut best_mujoco_learner = f64::NEG_INFINITY;

    for gen in 0..gens {
        let t_gen = Instant::now();
        let gbase = 0x8147_0000_0000_0000u64
            ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (gen as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let resets_per_slot: Vec<Vec<ResetNoise>> = (0..lives_per_org)
            .map(|l| {
                sample_resets(
                    gbase ^ ((l as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB)),
                    episodes,
                )
            })
            .collect();
        let life_seeds_per_slot: Vec<u64> = (0..lives_per_org)
            .map(|l| {
                gbase
                    ^ 0xCAFE_BABE_1234_5678u64
                    ^ ((l as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93))
            })
            .collect();

        let t_gpu = Instant::now();
        let flat_rets = gpu
            .eval_population_lives_flat(&pop, &resets_per_slot, &life_seeds_per_slot, ep_len, pgs_iters)
            .expect("GPU eval");
        let gpu_sec = t_gpu.elapsed().as_secs_f64();

        let t_evo = Instant::now();
        let (next_pop, st) =
            evolve_ringram_spatial_gen_flat(&pop, flat_rets, lives_per_org, episodes, &cfg, seed, gen);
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
        let mut mj_fr = None;
        let mut mj_tg = None;
        let mut mj_ra = None;
        let mut mj_or = None;
        let mut mj_ma = None;
        let mut mj_og = None;
        let mut mj_rram = None;
        let mut mj_ract = None;
        let mut mj_eq = None;
        let mut mj_drift = None;

        if do_audit {
            let mut audit_idxs = vec![("CHAMP ", st.best_idx)];
            if st.best_growth_idx != st.best_idx {
                audit_idxs.push(("GROWER", st.best_growth_idx));
            }
            for (tag, idx) in audit_idxs {
                let g = &pop[idx];
                let aud = audit_ringram_on_real_mujoco(
                    &model,
                    g,
                    &audit_resets,
                    &audit_life_seeds,
                    ep_len,
                    true,
                );
                println!(
                    "  [AUDIT gen={gen:4} {tag}] MUJOCO({eval_lives_n} unseen M0): mean={:+7.1} ep1={:+7.1} ep5={:+7.1} epN={:+7.1} Δlife={:+6.1} | fram={:+7.1} trf={:+7.1} rew={:+7.1} opp={:+7.1} mem={:+7.1} obs={:+7.1} | RAM(rk={:.2}/16 act={:.2}/6 totS={:.1}/16 stpS={:.1}/16 ||M||={:.1} ΔM={:.1})",
                    aud.mean_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return, aud.within_life_gain,
                    aud.freeze_ram_return, aud.ram_transfer_gain, aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                    aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_ranks[3],
                    aud.final_norms[0], aud.final_norms[1],
                );
                let header = format!(
                    "gen={gen} ({tag}) mujoco_mean={:+.2} ep1={:+.2} epN={:+.2} Δlife={:+.2} fram={:+.2} ram_trf={:+.2} (fe1={:+.2} zram={:+.2}) rew_abl={:+.2} opp_rew={:+.2} mem_abl={:+.2} obs_gap={:+.2} RAM(rk={:.2},act={:.2},live={:.1},effq={:.2}) norms=(||M||={:.2},ΔM={:.2},||R||={:.2},||S||={:.2})",
                    aud.mean_return, aud.ep1_return, aud.ep_last_return, aud.within_life_gain,
                    aud.freeze_ram_return, aud.ram_transfer_gain, aud.freeze_ep1_return, aud.zero_ram_return,
                    aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                    aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_ranks[3],
                    aud.final_norms[0], aud.final_norms[1], aud.final_norms[2], aud.final_norms[3]
                );
                if tag == "CHAMP " {
                    mj_mean = Some(aud.mean_return);
                    mj_ep1 = Some(aud.ep1_return);
                    mj_ep5 = Some(aud.ep5_return);
                    mj_epl = Some(aud.ep_last_return);
                    mj_fr = Some(aud.freeze_ram_return);
                    mj_tg = Some(aud.ram_transfer_gain);
                    mj_ra = Some(aud.rew_ablation_gain);
                    mj_or = Some(aud.opp_rew_gap);
                    mj_ma = Some(aud.memory_ablation_gain);
                    mj_og = Some(aud.sensory_obs_gap);
                    mj_rram = Some(aud.final_ranks[0]);
                    mj_ract = Some(aud.final_ranks[1]);
                    mj_eq = Some(aud.final_ranks[3]);
                    mj_drift = Some(aud.final_norms[1]);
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

        let row = RingRamMetricRow {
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
            mujoco_freeze_ram: mj_fr,
            mujoco_ram_transfer: mj_tg,
            mujoco_rew_abl: mj_ra,
            mujoco_opp_rew: mj_or,
            mujoco_mem_abl: mj_ma,
            mujoco_obs_gap: mj_og,
            mujoco_rank_ram: mj_rram,
            mujoco_rank_act: mj_ract,
            mujoco_eff_q_slots: mj_eq,
            mujoco_ram_drift: mj_drift,
            mujoco_best_overall: best_mujoco_overall,
            mujoco_best_learner: best_mujoco_learner,
        };
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&metrics_path)
        {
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
            if let Some(v) = mj_mean {
                let _ = logger.add_scalar("mujoco/champ_mean", v, s);
            }
            if let Some(v) = mj_epl {
                let _ = logger.add_scalar("mujoco/champ_ep_last", v, s);
            }
            if let Some(v) = mj_tg {
                let _ = logger.add_scalar("mujoco/champ_ram_transfer", v, s);
            }
            if let Some(v) = mj_ra {
                let _ = logger.add_scalar("mujoco/champ_rew_abl", v, s);
            }
            if let Some(v) = mj_or {
                let _ = logger.add_scalar("mujoco/champ_opp_rew", v, s);
            }
            if let Some(v) = mj_og {
                let _ = logger.add_scalar("mujoco/champ_obs_gap", v, s);
            }
            if let Some(v) = mj_rram {
                let _ = logger.add_scalar("mujoco/rank_ram", v, s);
            }
            if let Some(v) = mj_ract {
                let _ = logger.add_scalar("mujoco/rank_act", v, s);
            }
            if let Some(v) = mj_eq {
                let _ = logger.add_scalar("mujoco/eff_q_slots", v, s);
            }
            if let Some(v) = mj_drift {
                let _ = logger.add_scalar("mujoco/ram_drift", v, s);
            }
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
