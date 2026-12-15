//! `HyperTensor-32` (`v21`) Coalesced-M Pure IEEE-754 $B_{32}$-Equivariant Tensor Register Machine
//! on 100% Untouched `HalfCheetah-v4` (`8` episodes x `1,000` steps).
//!
//! - Coalesced wave32 lane-innermost FP16+SR matrix layout (`M[3]` 32x32, blank `M_0 = 0`,
//!   exact `FreezeAllState + ZeroZ == 0.000000`, native RDNA 4 FP16 WMMA `M_MUL`)
//! - All 4 $B_{32}$ representations (`S[4]`, odd `V[4]`, even `U[2]`, `M[3]`), pure IEEE-754
//!   finiteness (no overflow-masking saturation), heritable continuous-time relaxation `keep = exp(-r^2)`
//! - Default `--mode spatial`: 4-island spatial torus (`16x32 = 512` orgs x `32L = 16,384` lives =
//!   `512` waves in 1 single L3-resident GPU launch, `--elite 0`, clean Ohno dup/merge + spatial
//!   recombination, ZERO `0.1^k` HGT bloat)
//! - Canonical `hc_tcpu_v6`-compatible TensorBoard tags (`gpu/best_mean`, `gpu/top10_mean`,
//!   `gpu/median_mean`, `mujoco/champ_mean`, `mujoco/champ_ep_last`, `mujoco/best_learner`, etc.)
//! - ZERO ML/RL architecture hacks (NO RMSNorm/LayerNorm, NO Adam/SGD/backprop, NO Hebbian/Oja/BCM,
//!   NO ALPS, NO seeds, NO domain priors).

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_ht32::{
    audit_ht32_on_real_mujoco, evolve_ht32_archive_gen, evolve_ht32_spatial_gen, HipHt32Evaluator,
    HtArchiveConfig, HtAuditReport, HtFitnessMode, HtGenome, HtSpatialConfig, HT_K,
};
use bitlearn::hc_mujoco::{HcModel, HC_EPISODE_LEN};
use bitlearn::rng::stream_rng;
use bitlearn::tb::TbLogger;
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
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
struct HtMetricRow {
    gen: usize,
    total_env_steps: u64,
    wall_secs: f64,
    env_sps: f64,
    sec_per_gen: f64,
    gpu_sec: f64,
    evo_sec: f64,
    gpu_best_mean: f64,
    gpu_best_post1: f64,
    gpu_best_ep1: f64,
    gpu_best_ep_last: f64,
    gpu_top10_mean: f64,
    gpu_median_mean: f64,
    div_frac: f64,
    spatial_diversity: f64,
    mean_eff_rank: f64,
    max_eff_rank: f64,
    pop_mean_len: f64,
    pop_mean_mat_ops: f64,
    champ_len: usize,
    champ_mat_ops: usize,
    mujoco_mean: Option<f64>,
    mujoco_post1: Option<f64>,
    mujoco_ep_last: Option<f64>,
    mujoco_freeze_all: Option<f64>,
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
    mujoco_best_multirank: f64,
}

fn save_genome(dir: &PathBuf, stem: &str, g: &HtGenome, header: &str) {
    if let Ok(s) = serde_json::to_string_pretty(g) {
        let _ = fs::write(dir.join(format!("{stem}.json")), s);
    }
    let txt = format!("{header}\n\n{}\n", g.disassemble());
    let _ = fs::write(dir.join(format!("{stem}.txt")), txt);
}

fn log_mujoco_tb(
    logger: &mut TbLogger,
    aud: &HtAuditReport,
    best_learner: f64,
    best_multirank: f64,
    step: i64,
) {
    // Exact canonical `hc_tcpu_v6` TensorBoard tags so runs overlay directly:
    let _ = logger.add_scalar("mujoco/champ_mean", aud.mean_return, step);
    let _ = logger.add_scalar("mujoco/champ_ep_last", aud.ep_last_return, step);
    let _ = logger.add_scalar("mujoco/champ_ram_transfer", aud.ram_transfer_gain, step);
    let _ = logger.add_scalar("mujoco/champ_rew_abl", aud.rew_ablation_gain, step);
    let _ = logger.add_scalar("mujoco/champ_opp_rew", aud.opp_rew_gap, step);
    let _ = logger.add_scalar("mujoco/champ_obs_gap", aud.sensory_obs_gap, step);
    let _ = logger.add_scalar("mujoco/rank_m", aud.final_ranks[0], step);
    let _ = logger.add_scalar("mujoco/motor_rank", aud.final_ranks[1], step);
    let _ = logger.add_scalar("mujoco/changed_m", aud.final_ranks[2], step);
    let _ = logger.add_scalar("mujoco/m_drift", aud.final_norms[0], step);
    if best_learner.is_finite() {
        let _ = logger.add_scalar("mujoco/best_learner", best_learner, step);
    }
    // Additive blank-slate diagnostics (never renaming canonical tags):
    let _ = logger.add_scalar("mujoco/champ_post1", aud.post_ep1_return, step);
    let _ = logger.add_scalar("mujoco/champ_freeze_all", aud.freeze_all_return, step);
    let _ = logger.add_scalar("mujoco/champ_freeze_ram", aud.freeze_ram_return, step);
    if best_multirank.is_finite() {
        let _ = logger.add_scalar("mujoco/best_multirank", best_multirank, step);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_ht32_v21".to_string()),
    );
    let arch = flag_str(&args, "--arch").unwrap_or_else(|| "gfx1201".to_string());
    let mode_str = flag_str(&args, "--mode").unwrap_or_else(|| "spatial".to_string());
    let use_archive = mode_str == "archive";
    let fitness_str = flag_str(&args, "--fitness").unwrap_or_else(|| "log-ep".to_string());
    let fitness_mode = match fitness_str.as_str() {
        "log-ep" => HtFitnessMode::LogEp,
        "post1" => HtFitnessMode::PostEp1,
        "mean" => HtFitnessMode::MeanEp,
        other => panic!("unknown --fitness '{other}' (expected log-ep | post1 | mean)"),
    };

    let grid_h: usize = flag(&args, "--grid-h", 16);
    let grid_w: usize = flag(&args, "--grid-w", 32);
    let cells_per_niche: usize = flag(&args, "--cells-per-niche", 32);
    let lives_per_org: usize = flag(&args, "--lives", 32);
    assert!(
        lives_per_org >= 32 && lives_per_org % 32 == 0,
        "--lives must be a positive multiple of 32, got {lives_per_org}"
    );
    let pop_size = if use_archive {
        16 * cells_per_niche
    } else {
        grid_h * grid_w
    };
    let total_lives = pop_size * lives_per_org;
    let gens: usize = flag(&args, "--gens", 1500);
    let episodes: usize = flag(&args, "--episodes", 8);
    let ep_len: usize = flag(&args, "--ep-len", HC_EPISODE_LEN);
    let pgs_iters: usize = flag(&args, "--pgs", 8);
    let eval_every: usize = flag(&args, "--eval-every", 50);
    let eval_lives_n: usize = flag(&args, "--eval-lives", 8);
    let log_every: usize = flag(&args, "--log-every", 10);
    let seed: u64 = flag(&args, "--seed", 1);
    let no_tb = has_flag(&args, "--no-tb");
    let no_audit = has_flag(&args, "--no-audit");

    let spatial_cfg = HtSpatialConfig {
        grid_h,
        grid_w,
        radius: flag(&args, "--radius", 1),
        rank_temp: flag(&args, "--rank-temp", 1.5),
        crossover_p: flag(&args, "--crossover-p", 0.10),
    };
    let archive_cfg = HtArchiveConfig {
        cells_per_niche,
        rank_temp: flag(&args, "--rank-temp", 0.12),
        cross_niche_p: flag(&args, "--cross-niche-p", 0.15),
        hgt_p: flag(&args, "--hgt-p", 0.08),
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
        "=== HyperTensor-32 (`v21`) Coalesced-M Pure IEEE-754 Native-WMMA RDNA 4 (mode={mode_str}, fitness={fitness_str}, blank M0=0, --elite 0) ==="
    );
    if use_archive {
        println!(
            "out_dir={} arch={} niches=16x{}={} orgs x {}L = {} lives | eps={} ep_len={} pgs={} rank_temp={} cross_p={} hgt_p={} eval_lives={} gens={} seed={}",
            out_dir.display(), arch, cells_per_niche, pop_size, lives_per_org, total_lives,
            episodes, ep_len, pgs_iters, archive_cfg.rank_temp, archive_cfg.cross_niche_p,
            archive_cfg.hgt_p, eval_lives_n, gens, seed
        );
    } else {
        println!(
            "out_dir={} arch={} torus={}x{}={} orgs x {}L = {} lives | eps={} ep_len={} pgs={} radius={} rank_temp={} cx={} eval_lives={} gens={} seed={}",
            out_dir.display(), arch, grid_h, grid_w, pop_size, lives_per_org, total_lives,
            episodes, ep_len, pgs_iters, spatial_cfg.radius, spatial_cfg.rank_temp,
            spatial_cfg.crossover_p, eval_lives_n, gens, seed
        );
    }

    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
    let mut gpu = HipHt32Evaluator::new(pop_size, total_lives, episodes, lives_per_org, &arch)
        .expect("init HipHt32Evaluator");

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

    // Pure from-scratch dense-port sparse random founders (zero domain priors or seeds)
    let w_stds = [0.03f32, 0.08, 0.16, 0.30];
    let mut pop: Vec<HtGenome> = (0..pop_size)
        .map(|i| {
            let fseed = 0x7132_0000_0000_0000u64 ^ (seed << 24) ^ (i as u64 + 1);
            let h1 = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48;
            let h2 = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 48;
            let n_ops = 4 + ((h1 as usize) % 5);
            let w_std = w_stds[(h2 as usize) % w_stds.len()];
            HtGenome::random_founder(fseed, n_ops, w_std)
        })
        .collect();

    let t_start = Instant::now();
    let mut total_env_steps: u64 = 0;

    // Fully asynchronous background MuJoCo audit worker (0.00s GPU stall)
    struct AuditReq {
        gen: usize,
        items: Vec<(&'static str, HtGenome)>,
    }
    struct AuditDone {
        gen: usize,
        aud: HtAuditReport,
        best_overall: f64,
        best_learner: f64,
        best_multirank: f64,
    }
    let audit_metrics_path = out_dir.join("audit_metrics.jsonl");
    let _ = fs::write(&audit_metrics_path, "");
    let (audit_tx, audit_rx) = mpsc::channel::<AuditReq>();
    let (done_tx, done_rx) = mpsc::channel::<AuditDone>();
    let audit_handle = {
        let model_bg = Arc::clone(&model);
        let out_dir_bg = out_dir.clone();
        let audit_metrics_bg = audit_metrics_path.clone();
        thread::spawn(move || {
            let mut best_overall = f64::NEG_INFINITY;
            let mut best_learner = f64::NEG_INFINITY;
            let mut best_multirank = f64::NEG_INFINITY;
            while let Ok(req) = audit_rx.recv() {
                let gen = req.gen;
                for (tag, g) in req.items {
                    let aud = audit_ht32_on_real_mujoco(
                        &model_bg,
                        &g,
                        &audit_resets,
                        &audit_life_seeds,
                        ep_len,
                        true,
                    );
                    println!(
                        "  [AUDIT gen={gen:4} {tag} len={:2} mat={:2}] MUJOCO({eval_lives_n}L): mean={:+7.1} post1={:+7.1} ep1={:+7.1} epN={:+7.1} Δlife={:+6.1} | fall={:+7.1} fm={:+7.1} trf={:+7.1} rew={:+7.1} opp={:+7.1} mem={:+7.1} obs={:+7.1} | M(rk={:.2}/32 act={:.2}/6 chg={:.1}/{HT_K} ||M||={:.1})",
                        g.ops.len(), g.mat_op_count(),
                        aud.mean_return, aud.post_ep1_return, aud.ep1_return, aud.ep_last_return, aud.within_life_gain,
                        aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain,
                        aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                        aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_norms[0],
                    );
                    let header = format!(
                        "gen={gen} ({tag}) len={} mat={} mean={:+.2} post1={:+.2} late={:+.2} ep1={:+.2} epN={:+.2} Δlife={:+.2} fall={:+.2} fm={:+.2} ram_trf={:+.2} (fe1={:+.2} zram={:+.2}) rew_abl={:+.2} opp_rew={:+.2} mem_abl={:+.2} obs_gap={:+.2} M(offrk={:.2}/32,act={:.2}/6,chg={:.1}/{HT_K},max_d={:.2}) norms=(||M||={:.2},||U||={:.2},||V||={:.2},||S||={:.2})",
                        g.ops.len(), g.mat_op_count(),
                        aud.mean_return, aud.post_ep1_return, aud.late_return, aud.ep1_return, aud.ep_last_return, aud.within_life_gain,
                        aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain, aud.freeze_ep1_return, aud.zero_ram_return,
                        aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                        aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_ranks[3],
                        aud.final_norms[0], aud.final_norms[1], aud.final_norms[2], aud.final_norms[3]
                    );
                    if aud.mean_return > best_overall {
                        best_overall = aud.mean_return;
                        save_genome(&out_dir_bg, "best_mujoco_genome", &g, &header);
                    }
                    if aud.mean_return - aud.freeze_all_return > 100.0
                        && aud.rew_ablation_gain > 100.0
                        && aud.opp_rew_gap > 100.0
                        && aud.mean_return > best_learner
                    {
                        best_learner = aud.mean_return;
                        save_genome(&out_dir_bg, "best_learner_genome", &g, &header);
                    }
                    if aud.final_ranks[0] >= 1.5
                        && aud.mean_return - aud.freeze_ram_return > 100.0
                        && aud.rew_ablation_gain > 100.0
                        && aud.mean_return > best_multirank
                    {
                        best_multirank = aud.mean_return;
                        save_genome(&out_dir_bg, "best_multirank_genome", &g, &header);
                    }
                    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&audit_metrics_bg) {
                        let _ = writeln!(
                            f,
                            "{{\"gen\":{},\"tag\":\"{}\",\"mujoco_mean\":{},\"mujoco_post1\":{},\"mujoco_late\":{},\"mujoco_ep1\":{},\"mujoco_ep5\":{},\"mujoco_ep_last\":{},\"mujoco_freeze_all\":{},\"mujoco_freeze_ram\":{},\"mujoco_ram_transfer\":{},\"mujoco_rew_abl\":{},\"mujoco_opp_rew\":{},\"mujoco_mem_abl\":{},\"mujoco_obs_gap\":{},\"mujoco_rank_m\":{},\"mujoco_motor_rank\":{},\"mujoco_changed_m\":{},\"mujoco_m_norm\":{},\"mujoco_u_norm\":{},\"best_overall\":{},\"best_learner\":{},\"best_multirank\":{}}}",
                            gen, tag.trim(), aud.mean_return, aud.post_ep1_return, aud.late_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return,
                            aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain, aud.rew_ablation_gain,
                            aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                            aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_norms[0], aud.final_norms[1],
                            best_overall,
                            if best_learner.is_finite() { best_learner } else { 0.0 },
                            if best_multirank.is_finite() { best_multirank } else { 0.0 }
                        );
                    }
                    if tag == "CHAMP " {
                        save_genome(&out_dir_bg, "latest_champ_genome", &g, &header);
                        let _ = done_tx.send(AuditDone {
                            gen,
                            aud,
                            best_overall,
                            best_learner,
                            best_multirank,
                        });
                    }
                }
            }
            (best_overall, best_learner, best_multirank)
        })
    };

    let mut best_mujoco_overall = f64::NEG_INFINITY;
    let mut best_mujoco_learner = f64::NEG_INFINITY;
    let mut best_mujoco_multirank = f64::NEG_INFINITY;

    for gen in 0..gens {
        let t_gen = Instant::now();
        let gbase = 0x7132_9000_0000_0000u64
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
        let (flat_rets, flat_rks) = gpu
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
        let (
            next_pop,
            best_idx,
            best_mean,
            best_post1,
            best_ep1,
            best_ep_last,
            top10_mean,
            median_mean,
            div_frac,
            spatial_div,
            mean_eff_rank,
            max_eff_rank,
            pop_mean_len,
            pop_mean_mat_ops,
            extra_audit_items,
            extra_log,
        ) = if use_archive {
            let (np, st) = evolve_ht32_archive_gen(
                &pop,
                flat_rets,
                flat_rks,
                lives_per_org,
                episodes,
                &archive_cfg,
                seed,
                gen,
            );
            let mut items = Vec::new();
            if let Some(r1i) = st.row_best_idx[1] {
                if r1i != st.best_idx {
                    items.push(("RANK1 ", pop[r1i].clone()));
                }
            }
            if let Some(r3i) = st.row_best_idx[3] {
                if r3i != st.best_idx {
                    items.push(("RANK3 ", pop[r3i].clone()));
                }
            }
            let mean_est = (st.best_ep1 + st.best_post_ep1 * (episodes - 1) as f64) / episodes as f64;
            let extra = format!(
                "occ={:2}/16 rows={:?} rk(avg={:.2},max={:.2})",
                st.occupied_niches, st.row_counts, st.mean_eff_rank, st.max_eff_rank
            );
            (
                np,
                st.best_idx,
                mean_est,
                st.best_post_ep1,
                st.best_ep1,
                st.best_ep_last,
                st.top10_post_ep1,
                st.median_post_ep1,
                st.div_frac,
                0.0,
                st.mean_eff_rank,
                st.max_eff_rank,
                st.pop_mean_len,
                st.pop_mean_mat_ops,
                items,
                extra,
            )
        } else {
            let (np, st) = evolve_ht32_spatial_gen(
                &pop,
                flat_rets,
                flat_rks,
                lives_per_org,
                episodes,
                &spatial_cfg,
                fitness_mode,
                seed,
                gen,
            );
            let mut items = Vec::new();
            if let Some(mri) = st.best_multirank_idx {
                if mri != st.best_idx {
                    items.push(("MRANK ", pop[mri].clone()));
                }
            }
            let extra = format!(
                "sdiv={:.3} rk(avg={:.2},max={:.2})",
                st.spatial_diversity, st.mean_eff_rank, st.max_eff_rank
            );
            (
                np,
                st.best_idx,
                st.best_mean,
                st.best_post1,
                st.best_ep1,
                st.best_ep_last,
                st.top10_mean,
                st.median_mean,
                st.div_frac,
                st.spatial_diversity,
                st.mean_eff_rank,
                st.max_eff_rank,
                st.pop_mean_len,
                st.pop_mean_mat_ops,
                items,
                extra,
            )
        };
        let evo_sec = t_evo.elapsed().as_secs_f64();

        let champ_len = pop[best_idx].ops.len();
        let champ_mat_ops = pop[best_idx].mat_op_count();

        let gen_steps = (total_lives * episodes * ep_len) as u64;
        total_env_steps += gen_steps;
        let gen_dt = t_gen.elapsed().as_secs_f64();
        let wall_secs = t_start.elapsed().as_secs_f64();
        let env_sps = (gen_steps as f64) / gen_dt.max(1e-9);

        let do_audit = !no_audit && (gen == 0 || (gen + 1) % eval_every == 0 || gen + 1 == gens);
        if do_audit {
            if gen > 0 {
                if let Ok(s) = serde_json::to_string(&pop) {
                    let tmp = out_dir.join("population_ckpt.json.tmp");
                    if fs::write(&tmp, s).is_ok() {
                        let _ = fs::rename(&tmp, out_dir.join("population_ckpt.json"));
                    }
                }
            }
            let mut items = vec![("CHAMP ", pop[best_idx].clone())];
            items.extend(extra_audit_items);
            let _ = audit_tx.send(AuditReq { gen, items });
        }

        let mut mj_mean = None;
        let mut mj_post1 = None;
        let mut mj_epl = None;
        let mut mj_fa = None;
        let mut mj_fr = None;
        let mut mj_tg = None;
        let mut mj_ra = None;
        let mut mj_or = None;
        let mut mj_ma = None;
        let mut mj_og = None;
        let mut mj_rkm = None;
        let mut mj_ract = None;
        let mut mj_chg = None;
        let mut mj_mdrift = None;
        while let Ok(done) = done_rx.try_recv() {
            best_mujoco_overall = done.best_overall;
            best_mujoco_learner = done.best_learner;
            best_mujoco_multirank = done.best_multirank;
            let aud = &done.aud;
            mj_mean = Some(aud.mean_return);
            mj_post1 = Some(aud.post_ep1_return);
            mj_epl = Some(aud.ep_last_return);
            mj_fa = Some(aud.freeze_all_return);
            mj_fr = Some(aud.freeze_ram_return);
            mj_tg = Some(aud.ram_transfer_gain);
            mj_ra = Some(aud.rew_ablation_gain);
            mj_or = Some(aud.opp_rew_gap);
            mj_ma = Some(aud.memory_ablation_gain);
            mj_og = Some(aud.sensory_obs_gap);
            mj_rkm = Some(aud.final_ranks[0]);
            mj_ract = Some(aud.final_ranks[1]);
            mj_chg = Some(aud.final_ranks[2]);
            mj_mdrift = Some(aud.final_norms[0]);
            if let Some(logger) = tb.as_mut() {
                log_mujoco_tb(
                    logger,
                    aud,
                    best_mujoco_learner,
                    best_mujoco_multirank,
                    done.gen as i64,
                );
            }
        }

        if gen == 0 || (gen + 1) % log_every == 0 || do_audit {
            println!(
                "gen={gen:4} | {:.1}M SPS ({gen_dt:.2}s/g: gpu={gpu_sec:.2}s evo={evo_sec:.3}s, {:.1} g/m) | best={best_mean:+7.1} (ep1={best_ep1:+6.1}->epN={best_ep_last:+6.1}) top10={top10_mean:+7.1} med={median_mean:+7.1} | {extra_log} | len={pop_mean_len:.1}(mat={pop_mean_mat_ops:.1},ch={champ_len}/{champ_mat_ops}) div={:.1}%",
                env_sps / 1e6,
                60.0 / gen_dt.max(1e-6),
                div_frac * 100.0
            );
        }

        let row = HtMetricRow {
            gen,
            total_env_steps,
            wall_secs,
            env_sps,
            sec_per_gen: gen_dt,
            gpu_sec,
            evo_sec,
            gpu_best_mean: best_mean,
            gpu_best_post1: best_post1,
            gpu_best_ep1: best_ep1,
            gpu_best_ep_last: best_ep_last,
            gpu_top10_mean: top10_mean,
            gpu_median_mean: median_mean,
            div_frac,
            spatial_diversity: spatial_div,
            mean_eff_rank,
            max_eff_rank,
            pop_mean_len,
            pop_mean_mat_ops,
            champ_len,
            champ_mat_ops,
            mujoco_mean: mj_mean,
            mujoco_post1: mj_post1,
            mujoco_ep_last: mj_epl,
            mujoco_freeze_all: mj_fa,
            mujoco_freeze_ram: mj_fr,
            mujoco_ram_transfer: mj_tg,
            mujoco_rew_abl: mj_ra,
            mujoco_opp_rew: mj_or,
            mujoco_mem_abl: mj_ma,
            mujoco_obs_gap: mj_og,
            mujoco_rank_m: mj_rkm,
            mujoco_motor_rank: mj_ract,
            mujoco_changed_m: mj_chg,
            mujoco_m_drift: mj_mdrift,
            mujoco_best_overall: if best_mujoco_overall.is_finite() { best_mujoco_overall } else { 0.0 },
            mujoco_best_learner: if best_mujoco_learner.is_finite() { best_mujoco_learner } else { 0.0 },
            mujoco_best_multirank: if best_mujoco_multirank.is_finite() { best_mujoco_multirank } else { 0.0 },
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
            // Exact canonical `hc_tcpu_v6` TensorBoard tags:
            let _ = logger.add_scalar("perf/env_sps", env_sps, s);
            let _ = logger.add_scalar("perf/sec_per_gen", gen_dt, s);
            let _ = logger.add_scalar("gpu/best_mean", best_mean, s);
            let _ = logger.add_scalar("gpu/top10_mean", top10_mean, s);
            let _ = logger.add_scalar("gpu/median_mean", median_mean, s);
            let _ = logger.add_scalar("gpu/div_frac", div_frac, s);
            let _ = logger.add_scalar("evo/spatial_diversity", spatial_div, s);
            let _ = logger.add_scalar("evo/pop_mean_len", pop_mean_len, s);
            let _ = logger.add_scalar("evo/pop_mean_mat_ops", pop_mean_mat_ops, s);
        }

        pop = next_pop;
    }

    drop(audit_tx);
    if let Ok((bo, bl, bm)) = audit_handle.join() {
        best_mujoco_overall = bo;
        best_mujoco_learner = bl;
        best_mujoco_multirank = bm;
    }
    while let Ok(done) = done_rx.try_recv() {
        if let Some(logger) = tb.as_mut() {
            log_mujoco_tb(
                logger,
                &done.aud,
                done.best_learner,
                done.best_multirank,
                done.gen as i64,
            );
        }
    }

    println!(
        "=== DONE: wall={:.1}s | best_overall={best_mujoco_overall:+.1} best_learner={best_mujoco_learner:+.1} best_multirank={best_mujoco_multirank:+.1} ===",
        t_start.elapsed().as_secs_f64()
    );
}
