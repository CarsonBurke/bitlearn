//! `HyperTensor-24` (`v22`) Coalesced Zero-RMSNorm Pure-IEEE-754 $B_{24}$-Equivariant Evolution
//! on 100% Untouched `HalfCheetah-v4` (`8` episodes x `1,000` steps).
//!
//! - RAW untouched observations (ZERO Welford/RMSNorm preprocessing, ZERO `V_NORM` opcode)
//! - Blank `M_0 = 0` (`FreezeAllState + ZeroZ == 0.000000`), exact $B_{24}$ equivariance, pure IEEE-754 finiteness
//! - 100% coalesced wave32 lane-innermost FP16+SR `M[3]` (24x24), 4-island spatial torus (`16x32 = 512` orgs x `32L`)
//! - 100% canonical `hc_tcpu_v6` TensorBoard tags so every curve overlays directly on `hc_tcpu_v6`.

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_ht24::{
    audit_ht24_on_real_mujoco, evolve_ht24_spatial_gen, H24AuditReport, H24FitnessMode, H24Genome,
    H24SpatialConfig, HipHt24Evaluator, H24_K,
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
struct H24MetricRow {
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

fn save_genome(dir: &PathBuf, stem: &str, g: &H24Genome, header: &str) {
    if let Ok(s) = serde_json::to_string_pretty(g) {
        let _ = fs::write(dir.join(format!("{stem}.json")), s);
    }
    let txt = format!("{header}\n\n{}\n", g.disassemble());
    let _ = fs::write(dir.join(format!("{stem}.txt")), txt);
}

fn log_mujoco_tb(
    logger: &mut TbLogger,
    aud: &H24AuditReport,
    best_learner: f64,
    best_multirank: f64,
    step: i64,
) {
    // Exact canonical `hc_tcpu_v6` TensorBoard tags:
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
    // Additive blank-slate diagnostics:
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
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_ht24_v22".to_string()),
    );
    let arch = flag_str(&args, "--arch").unwrap_or_else(|| "gfx1201".to_string());
    let fitness_str = flag_str(&args, "--fitness").unwrap_or_else(|| "log-ep".to_string());
    let fitness_mode = match fitness_str.as_str() {
        "log-ep" => H24FitnessMode::LogEp,
        "post1" => H24FitnessMode::PostEp1,
        "mean" => H24FitnessMode::MeanEp,
        other => panic!("unknown --fitness '{other}'"),
    };
    let grid_h: usize = flag(&args, "--grid-h", 16);
    let grid_w: usize = flag(&args, "--grid-w", 32);
    let lives_per_org: usize = flag(&args, "--lives", 32);
    assert!(lives_per_org >= 32 && lives_per_org % 32 == 0);
    let pop_size = grid_h * grid_w;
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

    let cfg = H24SpatialConfig {
        grid_h,
        grid_w,
        radius: flag(&args, "--radius", 1),
        rank_temp: flag(&args, "--rank-temp", 1.5),
        crossover_p: flag(&args, "--crossover-p", 0.10),
        imm_p: flag(&args, "--imm-p", 0.02),
    };

    fs::create_dir_all(&out_dir).expect("create out_dir");
    let metrics_path = out_dir.join("metrics.jsonl");
    let _ = fs::write(&metrics_path, "");
    let mut tb = if no_tb { None } else { TbLogger::create(out_dir.join("tb"), 0).ok() };

    println!(
        "=== HyperTensor-24 (`v32`) G=8 VGPR-Resident FP32 M[2] + M_MUL + Rank-Stratified 8-Island Zero-RMSNorm B_24 (fitness={fitness_str}, raw obs, blank M0=0/U0=0, --elite 0) ==="
    );
    println!(
        "out_dir={} arch={} torus={}x{}={} orgs x {}L = {} lives | eps={} ep_len={} pgs={} radius={} rank_temp={} cx={} imm={} eval_lives={} gens={} seed={}",
        out_dir.display(), arch, grid_h, grid_w, pop_size, lives_per_org, total_lives,
        episodes, ep_len, pgs_iters, cfg.radius, cfg.rank_temp, cfg.crossover_p, cfg.imm_p,
        eval_lives_n, gens, seed
    );

    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
    let mut gpu = HipHt24Evaluator::new(pop_size, total_lives, episodes, lives_per_org, &arch)
        .expect("init HipHt24Evaluator");

    let audit_resets: Vec<Vec<ResetNoise>> = (0..eval_lives_n)
        .map(|li| sample_resets(0xA0D4_8000_0000_0000 ^ (seed.wrapping_mul(997)) ^ (li as u64 + 1), episodes))
        .collect();
    let audit_life_seeds: Vec<u64> = (0..eval_lives_n)
        .map(|li| 0xA0D4_6EED_0000_0000 ^ (seed.wrapping_mul(1315423911)) ^ (li as u64 + 1))
        .collect();

    let w_stds = [0.03f32, 0.08, 0.16, 0.30];
    let mut pop: Vec<H24Genome> = (0..pop_size)
        .map(|i| {
            let fseed = 0x2424_0000_0000_0000u64 ^ (seed << 24) ^ (i as u64 + 1);
            let h1 = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48;
            let h2 = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 48;
            let n_ops = 4 + ((h1 as usize) % 5);
            let w_std = w_stds[(h2 as usize) % w_stds.len()];
            H24Genome::random_founder(fseed, n_ops, w_std)
        })
        .collect();

    let t_start = Instant::now();
    let mut total_env_steps: u64 = 0;

    struct AuditReq { gen: usize, items: Vec<(&'static str, H24Genome)> }
    struct AuditDone {
        gen: usize,
        aud: H24AuditReport,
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
                    let aud = audit_ht24_on_real_mujoco(
                        &model_bg, &g, &audit_resets, &audit_life_seeds, ep_len,
                    );
                    println!(
                        "  [AUDIT gen={gen:4} {tag} len={:2} mat={:2}] MUJOCO({eval_lives_n}L): mean={:+7.1} ep1={:+7.1} ep5={:+7.1} epN={:+7.1} Δlife={:+6.1} | fall={:+7.1} fm={:+7.1} trf={:+7.1} rew={:+7.1} opp={:+7.1} mem={:+7.1} obs={:+7.1} | M(rk={:.2}/24 act={:.2}/6 chg={:.1}/{H24_K} ||M||={:.1})",
                        g.ops.len(), g.mat_op_count(),
                        aud.mean_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return, aud.within_life_gain,
                        aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain,
                        aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                        aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_norms[0],
                    );
                    let header = format!(
                        "gen={gen} ({tag}) len={} mat={} mean={:+.2} post1={:+.2} late={:+.2} ep1={:+.2} epN={:+.2} Δlife={:+.2} fall={:+.2} fm={:+.2} ram_trf={:+.2} (fe1={:+.2} zram={:+.2}) rew_abl={:+.2} opp_rew={:+.2} mem_abl={:+.2} obs_gap={:+.2} M(rk={:.2}/24,act={:.2}/6,chg={:.1}/{H24_K},max_d={:.2}) norms=(||M||={:.2},||V||={:.2},||S||={:.2})",
                        g.ops.len(), g.mat_op_count(),
                        aud.mean_return, aud.post_ep1_return, aud.late_return, aud.ep1_return, aud.ep_last_return, aud.within_life_gain,
                        aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain, aud.freeze_ep1_return, aud.zero_ram_return,
                        aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                        aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_ranks[3],
                        aud.final_norms[0], aud.final_norms[1], aud.final_norms[2]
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
                            "{{\"gen\":{},\"tag\":\"{}\",\"mujoco_mean\":{},\"mujoco_post1\":{},\"mujoco_ep1\":{},\"mujoco_ep5\":{},\"mujoco_ep_last\":{},\"mujoco_freeze_all\":{},\"mujoco_freeze_ram\":{},\"mujoco_ram_transfer\":{},\"mujoco_rew_abl\":{},\"mujoco_opp_rew\":{},\"mujoco_mem_abl\":{},\"mujoco_obs_gap\":{},\"mujoco_rank_m\":{},\"mujoco_motor_rank\":{},\"mujoco_changed_m\":{},\"mujoco_m_norm\":{},\"best_overall\":{},\"best_learner\":{},\"best_multirank\":{}}}",
                            gen, tag.trim(), aud.mean_return, aud.post_ep1_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return,
                            aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain, aud.rew_ablation_gain,
                            aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                            aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_norms[0],
                            best_overall,
                            if best_learner.is_finite() { best_learner } else { 0.0 },
                            if best_multirank.is_finite() { best_multirank } else { 0.0 }
                        );
                    }
                    if tag == "CHAMP " {
                        save_genome(&out_dir_bg, "latest_champ_genome", &g, &header);
                        let _ = done_tx.send(AuditDone {
                            gen, aud, best_overall, best_learner, best_multirank,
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
        let gbase = 0x2424_9000_0000_0000u64
            ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (gen as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let resets_per_slot: Vec<Vec<ResetNoise>> = (0..lives_per_org)
            .map(|l| sample_resets(gbase ^ ((l as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB)), episodes))
            .collect();
        let life_seeds_per_slot: Vec<u64> = (0..lives_per_org)
            .map(|l| gbase ^ 0xCAFE_BABE_1234_5678u64 ^ ((l as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93)))
            .collect();

        let t_gpu = Instant::now();
        let (flat_rets, flat_ranks) = gpu
            .eval_population_wave_flat(&pop, &resets_per_slot, &life_seeds_per_slot, ep_len, pgs_iters)
            .expect("GPU eval");
        let gpu_sec = t_gpu.elapsed().as_secs_f64();

        let t_evo = Instant::now();
        let (next_pop, st) = evolve_ht24_spatial_gen(
            &pop, flat_rets, flat_ranks, lives_per_org, episodes, &cfg, fitness_mode, seed, gen,
        );
        let evo_sec = t_evo.elapsed().as_secs_f64();

        let champ_len = pop[st.best_idx].ops.len();
        let champ_mat_ops = pop[st.best_idx].mat_op_count();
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
            let mut items = vec![("CHAMP ", pop[st.best_idx].clone())];
            if st.best_multirank_idx != st.best_idx && st.best_multirank_mean > 0.0 {
                items.push(("RANKHI", pop[st.best_multirank_idx].clone()));
            }
            if st.best_growth_idx != st.best_idx
                && st.best_growth_idx != st.best_multirank_idx
                && st.best_growth_delta > 20.0
            {
                items.push(("GROWER", pop[st.best_growth_idx].clone()));
            }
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
                log_mujoco_tb(logger, aud, best_mujoco_learner, best_mujoco_multirank, done.gen as i64);
            }
        }

        if gen == 0 || (gen + 1) % log_every == 0 || do_audit {
            println!(
                "gen={gen:4} | {:.1}M SPS ({gen_dt:.2}s/g: gpu={gpu_sec:.2}s evo={evo_sec:.3}s, {:.1} g/m) | best={:+7.1} (ep1={:+6.1}->epN={:+6.1}, rk={:.2}) top10={:+7.1} med={:+7.1} | mrk={:+7.1}(rk={:.2}) | sdiv={:.3} | len={:.1}(mat={:.1},ch={champ_len}/{champ_mat_ops}) div={:.1}%",
                env_sps / 1e6, 60.0 / gen_dt.max(1e-6),
                st.best_mean, st.best_ep1, st.best_ep_last, st.best_rank, st.top10_mean, st.median_mean,
                if st.best_multirank_mean.is_finite() { st.best_multirank_mean } else { 0.0 },
                st.best_multirank_rk,
                st.spatial_diversity, st.pop_mean_len, st.pop_mean_mat_ops, st.div_frac * 100.0
            );
        }

        let row = H24MetricRow {
            gen, total_env_steps, wall_secs, env_sps, sec_per_gen: gen_dt, gpu_sec, evo_sec,
            gpu_best_mean: st.best_mean, gpu_best_post1: st.best_post1,
            gpu_best_ep1: st.best_ep1, gpu_best_ep_last: st.best_ep_last,
            gpu_top10_mean: st.top10_mean, gpu_median_mean: st.median_mean,
            div_frac: st.div_frac, spatial_diversity: st.spatial_diversity,
            pop_mean_len: st.pop_mean_len, pop_mean_mat_ops: st.pop_mean_mat_ops,
            champ_len, champ_mat_ops,
            mujoco_mean: mj_mean, mujoco_post1: mj_post1, mujoco_ep_last: mj_epl,
            mujoco_freeze_all: mj_fa, mujoco_freeze_ram: mj_fr,
            mujoco_ram_transfer: mj_tg, mujoco_rew_abl: mj_ra, mujoco_opp_rew: mj_or,
            mujoco_mem_abl: mj_ma, mujoco_obs_gap: mj_og,
            mujoco_rank_m: mj_rkm, mujoco_motor_rank: mj_ract,
            mujoco_changed_m: mj_chg, mujoco_m_drift: mj_mdrift,
            mujoco_best_overall: if best_mujoco_overall.is_finite() { best_mujoco_overall } else { 0.0 },
            mujoco_best_learner: if best_mujoco_learner.is_finite() { best_mujoco_learner } else { 0.0 },
            mujoco_best_multirank: if best_mujoco_multirank.is_finite() { best_mujoco_multirank } else { 0.0 },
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
            let _ = logger.add_scalar("evo/pop_mean_len", st.pop_mean_len, s);
            let _ = logger.add_scalar("evo/pop_mean_mat_ops", st.pop_mean_mat_ops, s);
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
            log_mujoco_tb(logger, &done.aud, done.best_learner, done.best_multirank, done.gen as i64);
        }
    }

    println!(
        "=== DONE: wall={:.1}s | best_overall={best_mujoco_overall:+.1} best_learner={best_mujoco_learner:+.1} best_multirank={best_mujoco_multirank:+.1} ===",
        t_start.elapsed().as_secs_f64()
    );
}
