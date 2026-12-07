//! Multi-Island Antithetic Centered-Rank OpenAI-ES + SNES Evolution of Continuous
//! Basis-Free `SoftCircuit` ($\theta \in \mathbb{R}^{256}$) on 100% Untouched `HalfCheetah-v4`.
//!
//! - 16 parallel islands x 256 antithetic pairs = 8,192 COMPLETELY UNIQUE continuous organisms/gen
//!   in ONE zero-divergence RDNA 4 persistent GPU launch (fits in 64 MB Infinity Cache!).
//! - Exact Common Random Numbers (CRN) within every generation (`life_seed(g), resets(g)`) for
//!   zero-noise directional derivatives, rotating deterministically across generations to prevent
//!   overfitting to any single `W_0`.
//! - Periodic 4-unseen-seed real `libmujoco.so` causal audits (`rew_abl`, `opp_rew`, `mem_abl`,
//!   `cls_abl`, `within_life_gain`) on BOTH pure de novo islands and isolated seeded controls.

use bitlearn::hc_alg::AlgAblation;
use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcModel, HC_EPISODE_LEN};
use bitlearn::hc_soft::{
    audit_soft_on_real_mujoco, EsIsland, HipSoftEvaluator, SoftGenome, SOFT_N_PARAMS,
};
use bitlearn::rng::stream_rng;
use bitlearn::tb::TbLogger;
use rayon::prelude::*;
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
struct SoftMetricRow {
    gen: usize,
    total_env_steps: u64,
    wall_secs: f64,
    env_sps: f64,
    sec_per_gen: f64,
    denovo_gpu_best_mean: f64,
    denovo_gpu_ep1: f64,
    denovo_gpu_ep_last: f64,
    seeded_gpu_best_mean: f64,
    seeded_gpu_ep1: f64,
    seeded_gpu_ep_last: f64,
    mean_div_frac: f64,
    mujoco_best_mean: Option<f64>,
    mujoco_denovo_mean: Option<f64>,
    mujoco_denovo_ep1: Option<f64>,
    mujoco_denovo_ep_last: Option<f64>,
    mujoco_denovo_rew_abl: Option<f64>,
    mujoco_denovo_opp_rew: Option<f64>,
    mujoco_denovo_mem_abl: Option<f64>,
    mujoco_denovo_cls_abl: Option<f64>,
    mujoco_seeded_mean: Option<f64>,
    mujoco_seeded_ep1: Option<f64>,
    mujoco_seeded_ep_last: Option<f64>,
    mujoco_seeded_rew_abl: Option<f64>,
    mujoco_seeded_opp_rew: Option<f64>,
    mujoco_best_learner: f64,
    mujoco_best_denovo_learner: f64,
}

fn save_genome_files(dir: &PathBuf, stem: &str, g: &SoftGenome, header: &str) {
    let json_path = dir.join(format!("{stem}.json"));
    let txt_path = dir.join(format!("{stem}.txt"));
    if let Ok(s) = serde_json::to_string_pretty(g) {
        let _ = fs::write(&json_path, s);
    }
    let txt = format!("{header}\n\n{}\n", g.interpret_report());
    let _ = fs::write(&txt_path, txt);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_soft_v1".to_string()),
    );
    let arch = flag_str(&args, "--arch").unwrap_or_else(|| "gfx1201".to_string());
    let n_islands: usize = flag(&args, "--islands", 16);
    let seeded_islands: usize = flag(&args, "--seeded-islands", 4).min(n_islands);
    let pairs_per_island: usize = flag(&args, "--pairs-per-island", 256);
    let gens: usize = flag(&args, "--gens", 3000);
    let episodes: usize = flag(&args, "--episodes", 10);
    let ep_len: usize = flag(&args, "--ep-len", HC_EPISODE_LEN);
    let pgs_iters: usize = flag(&args, "--pgs", 8);
    let rotate_every: usize = flag(&args, "--rotate-every", 1).max(1);
    let eval_every: usize = flag(&args, "--eval-every", 50);
    let eval_lives_n: usize = flag(&args, "--eval-lives", 4);
    let log_every: usize = flag(&args, "--log-every", 10);
    let seed: u64 = flag(&args, "--seed", 1);
    let no_tb = has_flag(&args, "--no-tb");
    let resume_path = flag_str(&args, "--resume-genome");

    fs::create_dir_all(&out_dir).expect("create out_dir");
    let metrics_path = out_dir.join("metrics.jsonl");
    let _ = fs::write(&metrics_path, "");
    let mut tb = if no_tb {
        None
    } else {
        let tb_dir = out_dir.join("tb");
        TbLogger::create(&tb_dir, 0).ok()
    };

    let total_orgs = n_islands * pairs_per_island * 2;
    let denovo_n = n_islands - seeded_islands;

    println!(
        "=== HC-SOFT Continuous Basis-Free SoftCircuit Evolution (256-dim R^256, 100% Untouched HalfCheetah-v4) ==="
    );
    println!(
        "out_dir={} arch={} islands={} (denovo={} seeded={}) pairs/isl={} total_unique_orgs={} eps={} ep_len={} pgs={} rotate_every={} gens={}",
        out_dir.display(), arch, n_islands, denovo_n, seeded_islands, pairs_per_island, total_orgs, episodes, ep_len, pgs_iters, rotate_every, gens
    );

    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4 MuJoCo model"));
    let mut gpu = HipSoftEvaluator::new(total_orgs, episodes, &arch).expect("init HipSoftEvaluator");

    // Fixed unseen real-MuJoCo audit benchmark (4 independent unseen W_0 seeds & resets)
    let audit_resets: Vec<Vec<ResetNoise>> = (0..eval_lives_n)
        .map(|li| sample_resets(0xA0D1_7000_0000_0000 ^ (seed.wrapping_mul(997)) ^ (li as u64 + 1), episodes))
        .collect();
    let audit_life_seeds: Vec<u64> = (0..eval_lives_n)
        .map(|li| 0xA0D1_5EED_0000_0000 ^ (seed.wrapping_mul(1315423911)) ^ (li as u64 + 1))
        .collect();

    let resume_genome: Option<SoftGenome> = resume_path.as_ref().map(|p| {
        let s = fs::read_to_string(p).expect("read resume genome");
        let g: SoftGenome = serde_json::from_str(&s).expect("parse resume genome");
        assert_eq!(g.theta.len(), SOFT_N_PARAMS);
        g
    });

    // Build diverse parallel islands:
    //   0..denovo_n        : 100% PURE FROM-SCRATCH de novo islands (strictly isolated!)
    //   denovo_n..n_islands: isolated seeded control islands (backprop_point or resume_genome)
    let mut islands: Vec<EsIsland> = Vec::with_capacity(n_islands);
    let denovo_specs: [(f32, f32, f32, f32, &str); 12] = [
        (0.00, 0.05, 0.010, 0.0,    "dn_zero_s05_lr10"),
        (0.00, 0.08, 0.015, 0.0,    "dn_zero_s08_lr15"),
        (0.00, 0.12, 0.025, 0.0,    "dn_zero_s12_lr25"),
        (0.00, 0.18, 0.018, 1e-4,   "dn_zero_s18_lr18"),
        (0.03, 0.05, 0.010, 0.0,    "dn_r03_s05_lr10"),
        (0.03, 0.08, 0.015, 0.0,    "dn_r03_s08_lr15"),
        (0.03, 0.12, 0.025, 0.0,    "dn_r03_s12_lr25"),
        (0.03, 0.16, 0.018, 1e-4,   "dn_r03_s16_lr18"),
        (0.08, 0.06, 0.012, 0.0,    "dn_r08_s06_lr12"),
        (0.08, 0.10, 0.020, 0.0,    "dn_r08_s10_lr20"),
        (0.08, 0.15, 0.030, 1e-4,   "dn_r08_s15_lr30"),
        (0.12, 0.10, 0.015, 5e-4,   "dn_r12_s10_l2"),
    ];
    for i in 0..denovo_n {
        let (init_std, sig0, lr, l2, tag) = denovo_specs[i % denovo_specs.len()];
        let g0 = if init_std == 0.0 {
            SoftGenome::zeros()
        } else {
            SoftGenome::random_small(0xDE00_0000 ^ (seed << 16) ^ (i as u64 + 1), init_std)
        };
        islands.push(EsIsland::new(
            i,
            true,
            format!("I{i:02}_{tag}"),
            g0.theta,
            sig0,
            lr,
            0.12,
            l2,
            0.003,
            0.35,
        ));
    }

    let seed_base = resume_genome.unwrap_or_else(SoftGenome::backprop_point);
    let seeded_specs: [(f32, f32, f32, &str); 4] = [
        (0.015, 0.005, 0.0,   "bp_s015_lr05"),
        (0.030, 0.010, 0.0,   "bp_s030_lr10"),
        (0.050, 0.018, 0.0,   "bp_s050_lr18"),
        (0.080, 0.025, 1e-4,  "bp_s080_lr25"),
    ];
    for s_idx in 0..seeded_islands {
        let i = denovo_n + s_idx;
        let (sig0, lr, l2, tag) = seeded_specs[s_idx % seeded_specs.len()];
        islands.push(EsIsland::new(
            i,
            false,
            format!("I{i:02}_{tag}"),
            seed_base.theta.clone(),
            sig0,
            lr,
            0.12,
            l2,
            0.002,
            0.30,
        ));
    }

    let t_start = Instant::now();
    let mut total_env_steps: u64 = 0;
    let mut best_mujoco_overall = f64::NEG_INFINITY;
    let mut best_mujoco_denovo = f64::NEG_INFINITY;
    let mut best_mujoco_learner = f64::NEG_INFINITY;
    let mut best_mujoco_denovo_learner = f64::NEG_INFINITY;

    let mut cur_rot_id = usize::MAX;
    let mut cur_resets: Vec<ResetNoise> = Vec::new();
    let mut cur_life_seed: u64 = 0;

    for gen in 0..gens {
        let t_gen = Instant::now();
        let rot_id = gen / rotate_every;
        if rot_id != cur_rot_id {
            cur_rot_id = rot_id;
            let rseed = 0x50F7_A000_0000_0000u64
                ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (rot_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            cur_resets = sample_resets(rseed, episodes);
            cur_life_seed = rseed ^ 0xCAFE_BABE_1234_5678u64;
        }

        // Sample all 16 islands' antithetic perturbations in parallel
        let sampled: Vec<(Vec<SoftGenome>, Vec<Vec<f32>>)> = islands
            .par_iter()
            .map(|isl| {
                let s = 0xE500_0000_0000_0000u64
                    ^ (seed << 40)
                    ^ ((gen as u64) << 16)
                    ^ (isl.id as u64);
                isl.sample_antithetic(pairs_per_island, s)
            })
            .collect();

        // Flatten into ONE 8,192-organism GPU batch
        let mut flat_genomes: Vec<SoftGenome> = Vec::with_capacity(total_orgs);
        for (gs, _) in &sampled {
            flat_genomes.extend(gs.iter().cloned());
        }

        let flat_rets = gpu
            .eval_population_single_life(
                &flat_genomes,
                &cur_resets,
                cur_life_seed,
                ep_len,
                pgs_iters,
                AlgAblation::Normal,
            )
            .expect("GPU eval_population_single_life");

        let chunk = pairs_per_island * 2;
        islands
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, isl)| {
                let slice = &flat_rets[idx * chunk..(idx + 1) * chunk];
                isl.update_from_returns(slice, &sampled[idx].1);
            });

        let gen_steps = (total_orgs * episodes * ep_len) as u64;
        total_env_steps += gen_steps;
        let gen_dt = t_gen.elapsed().as_secs_f64();
        let wall_secs = t_start.elapsed().as_secs_f64();
        let env_sps = (gen_steps as f64) / gen_dt.max(1e-9);

        // Best de novo & seeded islands by current mean GPU return
        let best_dn = islands
            .iter()
            .filter(|i| i.is_denovo)
            .max_by(|a, b| a.last_mean_ret.total_cmp(&b.last_mean_ret));
        let best_sd = islands
            .iter()
            .filter(|i| !i.is_denovo)
            .max_by(|a, b| a.last_mean_ret.total_cmp(&b.last_mean_ret));
        let mean_div_frac = islands.iter().map(|i| i.last_div_frac).sum::<f64>() / (n_islands as f64);

        let dn_mean = best_dn.map(|i| i.last_mean_ret).unwrap_or(f64::NEG_INFINITY);
        let dn_ep1 = best_dn.map(|i| i.last_ep1).unwrap_or(0.0);
        let dn_epl = best_dn.map(|i| i.last_ep_last).unwrap_or(0.0);
        let dn_sig = best_dn.map(|i| i.mean_sigma()).unwrap_or(0.0);
        let dn_id = best_dn.map(|i| i.id).unwrap_or(0);

        let sd_mean = best_sd.map(|i| i.last_mean_ret).unwrap_or(f64::NEG_INFINITY);
        let sd_ep1 = best_sd.map(|i| i.last_ep1).unwrap_or(0.0);
        let sd_epl = best_sd.map(|i| i.last_ep_last).unwrap_or(0.0);
        let sd_sig = best_sd.map(|i| i.mean_sigma()).unwrap_or(0.0);
        let sd_id = best_sd.map(|i| i.id).unwrap_or(0);

        let do_audit = gen == 0 || (gen + 1) % eval_every == 0 || gen + 1 == gens;
        let mut mj_best_mean = None;
        let mut mj_dn_mean = None;
        let mut mj_dn_ep1 = None;
        let mut mj_dn_epl = None;
        let mut mj_dn_rew_abl = None;
        let mut mj_dn_opp_rew = None;
        let mut mj_dn_mem_abl = None;
        let mut mj_dn_cls_abl = None;
        let mut mj_sd_mean = None;
        let mut mj_sd_ep1 = None;
        let mut mj_sd_epl = None;
        let mut mj_sd_rew_abl = None;
        let mut mj_sd_opp_rew = None;

        if do_audit {
            // Audit top-2 de novo islands + top-2 seeded islands (exact 4-unseen-W_0 real MuJoCo + 4 causal ablations!)
            let mut dn_sorted: Vec<&EsIsland> = islands.iter().filter(|i| i.is_denovo).collect();
            dn_sorted.sort_by(|a, b| b.last_mean_ret.total_cmp(&a.last_mean_ret));
            let mut sd_sorted: Vec<&EsIsland> = islands.iter().filter(|i| !i.is_denovo).collect();
            sd_sorted.sort_by(|a, b| b.last_mean_ret.total_cmp(&a.last_mean_ret));

            let mut audit_list: Vec<&EsIsland> = Vec::new();
            for isl in dn_sorted.into_iter().take(2) {
                audit_list.push(isl);
            }
            for isl in sd_sorted.into_iter().take(2) {
                audit_list.push(isl);
            }

            for isl in audit_list {
                let g = isl.mean_genome();
                let aud = audit_soft_on_real_mujoco(
                    &model,
                    &g,
                    &audit_resets,
                    &audit_life_seeds,
                    ep_len,
                    true,
                );
                let tag = if isl.is_denovo { "DENOVO" } else { "SEEDED" };
                println!(
                    "  [AUDIT gen={gen:4} {tag} {:18}] MUJOCO(4 unseen W0): mean={:+7.1} ep1={:+7.1} ep5={:+7.1} epN={:+7.1} Δlife={:+6.1} | rew_abl={:+7.1} opp_rew={:+7.1} mem_abl={:+7.1} cls_abl={:+7.1} | σ={:.4} ||θ||={:.2}",
                    isl.name,
                    aud.mean_return,
                    aud.ep1_return,
                    aud.ep5_return,
                    aud.ep_last_return,
                    aud.within_life_gain,
                    aud.rew_ablation_gain,
                    aud.opp_rew_gap,
                    aud.memory_ablation_gain,
                    aud.closed_loop_gain,
                    isl.mean_sigma(),
                    g.l2_norm()
                );

                let header = format!(
                    "gen={gen} island={} ({tag}) mujoco_mean={:+.2} ep1={:+.2} epN={:+.2} Δlife={:+.2} rew_abl={:+.2} opp_rew={:+.2} mem_abl={:+.2} cls_abl={:+.2}",
                    isl.name, aud.mean_return, aud.ep1_return, aud.ep_last_return, aud.within_life_gain,
                    aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.closed_loop_gain
                );

                if mj_best_mean.map_or(true, |v| aud.mean_return > v) {
                    mj_best_mean = Some(aud.mean_return);
                }
                if isl.is_denovo && mj_dn_mean.map_or(true, |v| aud.mean_return > v) {
                    mj_dn_mean = Some(aud.mean_return);
                    mj_dn_ep1 = Some(aud.ep1_return);
                    mj_dn_epl = Some(aud.ep_last_return);
                    mj_dn_rew_abl = Some(aud.rew_ablation_gain);
                    mj_dn_opp_rew = Some(aud.opp_rew_gap);
                    mj_dn_mem_abl = Some(aud.memory_ablation_gain);
                    mj_dn_cls_abl = Some(aud.closed_loop_gain);
                }
                if !isl.is_denovo && mj_sd_mean.map_or(true, |v| aud.mean_return > v) {
                    mj_sd_mean = Some(aud.mean_return);
                    mj_sd_ep1 = Some(aud.ep1_return);
                    mj_sd_epl = Some(aud.ep_last_return);
                    mj_sd_rew_abl = Some(aud.rew_ablation_gain);
                    mj_sd_opp_rew = Some(aud.opp_rew_gap);
                }

                if aud.mean_return > best_mujoco_overall {
                    best_mujoco_overall = aud.mean_return;
                    save_genome_files(&out_dir, "best_mujoco_genome", &g, &header);
                }
                if isl.is_denovo && aud.mean_return > best_mujoco_denovo {
                    best_mujoco_denovo = aud.mean_return;
                    save_genome_files(&out_dir, "best_denovo_genome", &g, &header);
                }
                let is_learner = aud.rew_ablation_gain > 100.0 && aud.opp_rew_gap > 100.0;
                if is_learner && aud.mean_return > best_mujoco_learner {
                    best_mujoco_learner = aud.mean_return;
                    save_genome_files(&out_dir, "best_learner_genome", &g, &header);
                }
                if isl.is_denovo && is_learner && aud.mean_return > best_mujoco_denovo_learner {
                    best_mujoco_denovo_learner = aud.mean_return;
                    save_genome_files(&out_dir, "best_denovo_learner_genome", &g, &header);
                }
            }
        }

        if gen == 0 || (gen + 1) % log_every == 0 || do_audit {
            println!(
                "gen={gen:4} | {:.1}M SPS ({gen_dt:.2}s/g, {:.1} g/m) | DN[I{dn_id:02}]: mean={dn_mean:+7.1} ep1={dn_ep1:+6.1}->epN={dn_epl:+6.1} σ={dn_sig:.4} | SD[I{sd_id:02}]: mean={sd_mean:+7.1} ep1={sd_ep1:+6.1}->epN={sd_epl:+6.1} σ={sd_sig:.4} | div={:.1}%",
                env_sps / 1e6,
                60.0 / gen_dt.max(1e-6),
                mean_div_frac * 100.0
            );
        }

        let row = SoftMetricRow {
            gen,
            total_env_steps,
            wall_secs,
            env_sps,
            sec_per_gen: gen_dt,
            denovo_gpu_best_mean: dn_mean,
            denovo_gpu_ep1: dn_ep1,
            denovo_gpu_ep_last: dn_epl,
            seeded_gpu_best_mean: sd_mean,
            seeded_gpu_ep1: sd_ep1,
            seeded_gpu_ep_last: sd_epl,
            mean_div_frac,
            mujoco_best_mean: mj_best_mean,
            mujoco_denovo_mean: mj_dn_mean,
            mujoco_denovo_ep1: mj_dn_ep1,
            mujoco_denovo_ep_last: mj_dn_epl,
            mujoco_denovo_rew_abl: mj_dn_rew_abl,
            mujoco_denovo_opp_rew: mj_dn_opp_rew,
            mujoco_denovo_mem_abl: mj_dn_mem_abl,
            mujoco_denovo_cls_abl: mj_dn_cls_abl,
            mujoco_seeded_mean: mj_sd_mean,
            mujoco_seeded_ep1: mj_sd_ep1,
            mujoco_seeded_ep_last: mj_sd_epl,
            mujoco_seeded_rew_abl: mj_sd_rew_abl,
            mujoco_seeded_opp_rew: mj_sd_opp_rew,
            mujoco_best_learner: best_mujoco_learner,
            mujoco_best_denovo_learner: best_mujoco_denovo_learner,
        };
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&metrics_path) {
            let _ = writeln!(f, "{}", serde_json::to_string(&row).unwrap_or_default());
        }

        if let Some(logger) = tb.as_mut() {
            let st = gen as i64;
            let _ = logger.add_scalar("perf/env_sps", env_sps, st);
            let _ = logger.add_scalar("perf/sec_per_gen", gen_dt, st);
            let _ = logger.add_scalar("gpu/denovo_best_mean", dn_mean, st);
            let _ = logger.add_scalar("gpu/denovo_ep_last", dn_epl, st);
            let _ = logger.add_scalar("gpu/seeded_best_mean", sd_mean, st);
            let _ = logger.add_scalar("gpu/seeded_ep_last", sd_epl, st);
            let _ = logger.add_scalar("gpu/div_frac", mean_div_frac, st);
            if let Some(v) = mj_dn_mean { let _ = logger.add_scalar("mujoco/denovo_mean", v, st); }
            if let Some(v) = mj_dn_epl { let _ = logger.add_scalar("mujoco/denovo_ep_last", v, st); }
            if let Some(v) = mj_dn_rew_abl { let _ = logger.add_scalar("mujoco/denovo_rew_abl", v, st); }
            if let Some(v) = mj_dn_opp_rew { let _ = logger.add_scalar("mujoco/denovo_opp_rew", v, st); }
            if let Some(v) = mj_sd_mean { let _ = logger.add_scalar("mujoco/seeded_mean", v, st); }
            if let Some(v) = mj_sd_epl { let _ = logger.add_scalar("mujoco/seeded_ep_last", v, st); }
            if let Some(v) = mj_sd_rew_abl { let _ = logger.add_scalar("mujoco/seeded_rew_abl", v, st); }
            if let Some(v) = mj_sd_opp_rew { let _ = logger.add_scalar("mujoco/seeded_opp_rew", v, st); }
            if best_mujoco_learner.is_finite() {
                let _ = logger.add_scalar("mujoco/best_learner", best_mujoco_learner, st);
            }
            if best_mujoco_denovo_learner.is_finite() {
                let _ = logger.add_scalar("mujoco/best_denovo_learner", best_mujoco_denovo_learner, st);
            }
        }
    }

    println!(
        "=== DONE: wall={:.1}s | best_overall={best_mujoco_overall:+.1} best_denovo={best_mujoco_denovo:+.1} best_learner={best_mujoco_learner:+.1} best_denovo_learner={best_mujoco_denovo_learner:+.1} ===",
        t_start.elapsed().as_secs_f64()
    );
}
