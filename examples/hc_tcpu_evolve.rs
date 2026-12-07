//! Pure Biological Spatial Evolution of `TensorCPU v1` (Zero-Bias Residual $B_{24}$-Equivariant
//! Register Machine: K=4 undifferentiated 24x24 FP16 matrices, V[0..7], S[0..7], 13 residual
//! identity-at-0 opcodes, wave-uniform 1 wave32 = 1 org x 32 unseen M_0 lives + ART-v3 exact
//! MuJoCo physics) on 100% Untouched `HalfCheetah-v4`.
//!
//! - ZERO neural layers, ZERO weights-vs-activations, ZERO fast/slow split, ZERO Hebbian/Oja/BCM,
//!   ZERO softmax/cosine/attention, ZERO `p_old`/`w_en`, ZERO episode resets.
//! - ZERO `log_sigma`, ZERO annealing, ZERO ES/Adam/SNES/islands/seeds, `--elite 0`.

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcModel, HC_EPISODE_LEN};
use bitlearn::hc_tcpu::{
    audit_tcpu_on_real_mujoco, evolve_tcpu_spatial_gen_flat, HipTcpuEvaluator, TcpuGenome, TCPU_K,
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
struct TcpuMetricRow {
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
    pop_mean_len: f64,
    pop_mean_mat_ops: f64,
    champ_len: usize,
    champ_mat_ops: usize,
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
    mujoco_rank_m: Option<f64>,
    mujoco_motor_rank: Option<f64>,
    mujoco_changed_m: Option<f64>,
    mujoco_m_drift: Option<f64>,
    mujoco_best_overall: f64,
    mujoco_best_learner: f64,
}

fn save_genome(dir: &PathBuf, stem: &str, g: &TcpuGenome, header: &str) {
    if let Ok(s) = serde_json::to_string_pretty(g) {
        let _ = fs::write(dir.join(format!("{stem}.json")), s);
    }
    let txt = format!("{header}\n\n{}\n", g.disassemble());
    let _ = fs::write(dir.join(format!("{stem}.txt")), txt);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_tcpu_v6".to_string()),
    );
    let arch = flag_str(&args, "--arch").unwrap_or_else(|| "gfx1201".to_string());
    let grid_h: usize = flag(&args, "--grid-h", 16);
    let grid_w: usize = flag(&args, "--grid-w", 32);
    let lives_per_org: usize = flag(&args, "--lives", 32);
    assert!(
        lives_per_org >= 32 && lives_per_org % 32 == 0,
        "--lives must be a positive multiple of 32 (1 W32-L3 wave32 = 32 unseen lives), got {lives_per_org}"
    );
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
        crossover_p: flag(&args, "--crossover-p", 0.0),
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
        "=== HC-TCPU v6 W32-L3 (K={TCPU_K} + Z_t Excitation + Complete B_24 Rational Gate + Adaptive M_WRITE + CleanRL Welford + ART-v3): Torus ({grid_h}x{grid_w}={pop_size} orgs x {lives_per_org}L = {total_lives} lives) ==="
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
    let mut gpu = HipTcpuEvaluator::new(pop_size, total_lives, episodes, lives_per_org, &arch)
        .expect("init HipTcpuEvaluator");

    let audit_resets: Vec<Vec<ResetNoise>> = (0..eval_lives_n)
        .map(|li| {
            sample_resets(
                0xA0D4_8000_0000_0000 ^ (seed.wrapping_mul(997)) ^ (li as u64 + 1),
                episodes,
            )
        })
        .collect();
    let audit_life_seeds: Vec<u64> = (0..eval_lives_n)
        .map(|li| 0xA0D4_6EED_0000_0000 ^ (seed.wrapping_mul(1315423911)) ^ (li as u64 + 1))
        .collect();

    // Pure from-scratch random soft-wired residual programs scattered across the 2D torus
    let w_stds = [0.08f32, 0.16, 0.28, 0.45];
    let mut pop: Vec<TcpuGenome> = (0..pop_size)
        .map(|i| {
            let fseed = 0x7C90_0000_0000_0000u64 ^ (seed << 24) ^ (i as u64 + 1);
            let h1 = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48;
            let h2 = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 48;
            let n_ops = 3 + ((h1 as usize) % 4); // 3..=6 ops
            let w_std = w_stds[(h2 as usize) % w_stds.len()];
            TcpuGenome::random_founder(fseed, n_ops, w_std)
        })
        .collect();

    let t_start = Instant::now();
    let mut total_env_steps: u64 = 0;
    let mut best_mujoco_overall = f64::NEG_INFINITY;
    let mut best_mujoco_learner = f64::NEG_INFINITY;

    for gen in 0..gens {
        let t_gen = Instant::now();
        let gbase = 0x7C91_0000_0000_0000u64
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
            .eval_population_wave_flat(
                &pop,
                &resets_per_slot,
                &life_seeds_per_slot,
                ep_len,
                pgs_iters,
            )
            .expect("GPU eval");
        let gpu_sec = t_gpu.elapsed().as_secs_f64();

        let t_evo = Instant::now();
        let (next_pop, st) =
            evolve_tcpu_spatial_gen_flat(&pop, flat_rets, lives_per_org, episodes, &cfg, seed, gen);
        let evo_sec = t_evo.elapsed().as_secs_f64();

        let pop_mean_len =
            pop.iter().map(|g| g.ops.len() as f64).sum::<f64>() / (pop_size as f64);
        let pop_mean_mat_ops =
            pop.iter().map(|g| g.mat_op_count() as f64).sum::<f64>() / (pop_size as f64);
        let champ_len = pop[st.best_idx].ops.len();
        let champ_mat_ops = pop[st.best_idx].mat_op_count();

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
        let mut mj_rkm = None;
        let mut mj_ract = None;
        let mut mj_chm = None;
        let mut mj_drift = None;

        if do_audit {
            let mut audit_idxs = vec![("CHAMP ", st.best_idx)];
            if st.best_growth_idx != st.best_idx {
                audit_idxs.push(("GROWER", st.best_growth_idx));
            }
            for (tag, idx) in audit_idxs {
                let g = &pop[idx];
                let aud = audit_tcpu_on_real_mujoco(
                    &model,
                    g,
                    &audit_resets,
                    &audit_life_seeds,
                    ep_len,
                    true,
                );
                println!(
                    "  [AUDIT gen={gen:4} {tag} len={:2} mat={}] MUJOCO({eval_lives_n} unseen M0): mean={:+7.1} ep1={:+7.1} ep5={:+7.1} epN={:+7.1} Δlife={:+6.1} | fram={:+7.1} fe1={:+7.1} trf={:+7.1} rew={:+7.1} opp={:+7.1} mem={:+7.1} obs={:+7.1} | M(rk={:.2}/24 act={:.2}/6 chg={:.1}/{TCPU_K} ||M||={:.1} ΔM={:.1})",
                    g.ops.len(), g.mat_op_count(),
                    aud.mean_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return, aud.within_life_gain,
                    aud.freeze_ram_return, aud.freeze_ep1_return, aud.ram_transfer_gain,
                    aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                    aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2],
                    aud.final_norms[0], aud.final_norms[1],
                );
                let header = format!(
                    "gen={gen} ({tag}) len={} mat={} mujoco_mean={:+.2} ep1={:+.2} epN={:+.2} Δlife={:+.2} fram={:+.2} ram_trf={:+.2} (fe1={:+.2} zram={:+.2}) rew_abl={:+.2} opp_rew={:+.2} mem_abl={:+.2} obs_gap={:+.2} M(rk={:.2}/24,act={:.2}/6,chg={:.1}/{TCPU_K},max_d={:.2}) norms=(||M||={:.2},ΔM={:.2},||V||={:.2},||S||={:.2})",
                    g.ops.len(), g.mat_op_count(),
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
                    mj_rkm = Some(aud.final_ranks[0]);
                    mj_ract = Some(aud.final_ranks[1]);
                    mj_chm = Some(aud.final_ranks[2]);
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
                "gen={gen:4} | {:.1}M SPS ({gen_dt:.2}s/g: gpu={gpu_sec:.2}s evo={evo_sec:.3}s, {:.1} g/m) | best={:+7.1} (ep1={:+6.1}->epN={:+6.1}) top10={:+7.1} med={:+7.1} | len={:.1}(mat={:.1},ch={champ_len}/{champ_mat_ops}) div={:.1}% sdiv={:.2} maxΔlife={:+.1}",
                env_sps / 1e6,
                60.0 / gen_dt.max(1e-6),
                st.best_mean, st.best_ep1, st.best_ep_last,
                st.top10_mean, st.median_mean,
                pop_mean_len, pop_mean_mat_ops,
                st.div_frac * 100.0, st.spatial_diversity, st.best_growth_delta
            );
        }

        let row = TcpuMetricRow {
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
            pop_mean_len,
            pop_mean_mat_ops,
            champ_len,
            champ_mat_ops,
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
            mujoco_rank_m: mj_rkm,
            mujoco_motor_rank: mj_ract,
            mujoco_changed_m: mj_chm,
            mujoco_m_drift: mj_drift,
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
            let _ = logger.add_scalar("evo/pop_mean_len", pop_mean_len, s);
            let _ = logger.add_scalar("evo/pop_mean_mat_ops", pop_mean_mat_ops, s);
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
            if let Some(v) = mj_rkm {
                let _ = logger.add_scalar("mujoco/rank_m", v, s);
            }
            if let Some(v) = mj_ract {
                let _ = logger.add_scalar("mujoco/motor_rank", v, s);
            }
            if let Some(v) = mj_chm {
                let _ = logger.add_scalar("mujoco/changed_m", v, s);
            }
            if let Some(v) = mj_drift {
                let _ = logger.add_scalar("mujoco/m_drift", v, s);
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
