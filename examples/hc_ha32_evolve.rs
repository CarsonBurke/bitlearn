//! Pure Archive-Structured Evolution of `HyperAlgebra-32` (`v17`):
//! Complete 4-Type $B_{32}$-Equivariant Universal Tensor Register Machine
//! (`S[8]`, odd `V[8]`, even `U[4]`, blank FP16+SR `M[3]` 32x32 with native RDNA 4 FP16 WMMA,
//! 16-byte single-dst 2-term sparse instructions, exact Ohno dup/merge, parameter-free cumulative
//! Welford obs + efference copy `a_{t-1}` + raw `REW`, 8 hidden channels `24..31`)
//! + Pure Linear-Algebra 4x4 Archive (`offdiag r_eff(M) x parsimony`, `LateEp = mean(ep6..8)`,
//! `--elite 0`, 85% within-niche / 15% adjacent-niche, 8% register-remapped attenuated HGT)
//! on 100% Untouched `HalfCheetah-v4` (`8` episodes x `1,000` steps).
//!
//! - ZERO ML/RL architecture hacks (NO RMSNorm/LayerNorm, NO Adam/SGD/backprop, NO Hebbian/Oja/BCM,
//!   NO ALPS, NO seeds, NO domain priors).

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_ha32::{
    audit_ha32_on_real_mujoco, evolve_ha32_archive_gen, HaArchiveConfig, HaAuditReport, HaGenome,
    HipHa32Evaluator, HA_K,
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
struct HaMetricRow {
    gen: usize,
    total_env_steps: u64,
    wall_secs: f64,
    env_sps: f64,
    sec_per_gen: f64,
    gpu_sec: f64,
    evo_sec: f64,
    gpu_best_late: f64,
    gpu_best_ep1: f64,
    gpu_best_ep_last: f64,
    gpu_top10_late: f64,
    gpu_median_late: f64,
    div_frac: f64,
    occupied_niches: usize,
    row_counts: [usize; 4],
    row_best_late: [f64; 4],
    mean_eff_rank: f64,
    max_eff_rank: f64,
    pop_mean_len: f64,
    pop_mean_mat_ops: f64,
    champ_len: usize,
    champ_mat_ops: usize,
    mujoco_late: Option<f64>,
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
    mujoco_m_drift: Option<f64>,
    mujoco_best_overall: f64,
    mujoco_best_learner: f64,
    mujoco_best_multirank: f64,
}

fn save_genome(dir: &PathBuf, stem: &str, g: &HaGenome, header: &str) {
    if let Ok(s) = serde_json::to_string_pretty(g) {
        let _ = fs::write(dir.join(format!("{stem}.json")), s);
    }
    let txt = format!("{header}\n\n{}\n", g.disassemble());
    let _ = fs::write(dir.join(format!("{stem}.txt")), txt);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_ha32_v17".to_string()),
    );
    let arch = flag_str(&args, "--arch").unwrap_or_else(|| "gfx1201".to_string());
    let cells_per_niche: usize = flag(&args, "--cells-per-niche", 32);
    let lives_per_org: usize = flag(&args, "--lives", 32);
    assert!(
        lives_per_org >= 32 && lives_per_org % 32 == 0,
        "--lives must be a positive multiple of 32 (1 W32-L3 wave32 = 32 unseen lives), got {lives_per_org}"
    );
    let pop_size = 16 * cells_per_niche;
    let total_lives = pop_size * lives_per_org;
    let gens: usize = flag(&args, "--gens", 3000);
    let episodes: usize = flag(&args, "--episodes", 8);
    let ep_len: usize = flag(&args, "--ep-len", HC_EPISODE_LEN);
    let pgs_iters: usize = flag(&args, "--pgs", 8);
    let eval_every: usize = flag(&args, "--eval-every", 50);
    let eval_lives_n: usize = flag(&args, "--eval-lives", 4);
    let log_every: usize = flag(&args, "--log-every", 5);
    let seed: u64 = flag(&args, "--seed", 1);
    let no_tb = has_flag(&args, "--no-tb");
    let no_audit = has_flag(&args, "--no-audit");

    let cfg = HaArchiveConfig {
        cells_per_niche,
        rank_temp: flag(&args, "--rank-temp", 2.5),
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
        "=== HyperAlgebra-32 (`v17`) Native-WMMA RDNA 4 + 4x4 Linear-Algebra Archive (offdiag r_eff(M) x parsimony, LateEp=mean(ep6..8), --elite 0) ==="
    );
    println!(
        "out_dir={} arch={} niches=16x{}={} orgs x {}L = {} lives | eps={} ep_len={} pgs={} rank_temp={} cross_p={} hgt_p={} gens={} seed={}",
        out_dir.display(),
        arch,
        cells_per_niche,
        pop_size,
        lives_per_org,
        total_lives,
        episodes,
        ep_len,
        pgs_iters,
        cfg.rank_temp,
        cfg.cross_niche_p,
        cfg.hgt_p,
        gens,
        seed
    );

    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));
    let mut gpu = HipHa32Evaluator::new(pop_size, total_lives, episodes, lives_per_org, &arch)
        .expect("init HipHa32Evaluator");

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

    // Pure from-scratch sparse near-identity random founders (zero domain priors or seeds)
    let w_stds = [0.03f32, 0.08, 0.16, 0.30];
    let mut pop: Vec<HaGenome> = (0..pop_size)
        .map(|i| {
            let fseed = 0x7A32_0000_0000_0000u64 ^ (seed << 24) ^ (i as u64 + 1);
            let h1 = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48;
            let h2 = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 48;
            let n_ops = 3 + ((h1 as usize) % 4); // 3..=6 ops
            let w_std = w_stds[(h2 as usize) % w_stds.len()];
            HaGenome::random_founder(fseed, n_ops, w_std)
        })
        .collect();

    let t_start = Instant::now();
    let mut total_env_steps: u64 = 0;

    // Fully asynchronous background MuJoCo audit worker (0.00s GPU stall)
    struct AuditReq {
        gen: usize,
        items: Vec<(&'static str, HaGenome)>,
    }
    struct AuditDone {
        gen: usize,
        aud: HaAuditReport,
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
                    let aud = audit_ha32_on_real_mujoco(
                        &model_bg,
                        &g,
                        &audit_resets,
                        &audit_life_seeds,
                        ep_len,
                        true,
                    );
                    println!(
                        "  [AUDIT gen={gen:4} {tag} len={:2} mat={:2}] MUJOCO({eval_lives_n}L): late={:+7.1} ep1={:+7.1} ep5={:+7.1} epN={:+7.1} Δlife={:+6.1} | fall={:+7.1} fm={:+7.1} fe1={:+7.1} trf={:+7.1} rew={:+7.1} opp={:+7.1} mem={:+7.1} obs={:+7.1} | M(offrk={:.2}/32 act={:.2}/6 chg={:.1}/{HA_K} ||M||={:.1} ||U||={:.1})",
                        g.ops.len(), g.mat_op_count(),
                        aud.late_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return, aud.within_life_gain,
                        aud.freeze_all_return, aud.freeze_ram_return, aud.freeze_ep1_return, aud.ram_transfer_gain,
                        aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                        aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2],
                        aud.final_norms[0], aud.final_norms[1],
                    );
                    let header = format!(
                        "gen={gen} ({tag}) len={} mat={} late={:+.2} mean={:+.2} ep1={:+.2} epN={:+.2} Δlife={:+.2} fall={:+.2} fm={:+.2} ram_trf={:+.2} (fe1={:+.2} zram={:+.2}) rew_abl={:+.2} opp_rew={:+.2} mem_abl={:+.2} obs_gap={:+.2} M(offrk={:.2}/32,act={:.2}/6,chg={:.1}/{HA_K},max_d={:.2}) norms=(||M||={:.2},||U||={:.2},||V||={:.2},||S||={:.2})",
                        g.ops.len(), g.mat_op_count(),
                        aud.late_return, aud.mean_return, aud.ep1_return, aud.ep_last_return, aud.within_life_gain,
                        aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain, aud.freeze_ep1_return, aud.zero_ram_return,
                        aud.rew_ablation_gain, aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                        aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_ranks[3],
                        aud.final_norms[0], aud.final_norms[1], aud.final_norms[2], aud.final_norms[3]
                    );
                    if aud.late_return > best_overall {
                        best_overall = aud.late_return;
                        save_genome(&out_dir_bg, "best_mujoco_genome", &g, &header);
                    }
                    if aud.late_return - aud.freeze_all_return > 100.0
                        && aud.rew_ablation_gain > 100.0
                        && aud.opp_rew_gap > 100.0
                        && aud.late_return > best_learner
                    {
                        best_learner = aud.late_return;
                        save_genome(&out_dir_bg, "best_learner_genome", &g, &header);
                    }
                    if aud.final_ranks[0] >= 2.0
                        && aud.late_return - aud.freeze_ram_return > 100.0
                        && aud.rew_ablation_gain > 100.0
                        && aud.late_return > best_multirank
                    {
                        best_multirank = aud.late_return;
                        save_genome(&out_dir_bg, "best_multirank_genome", &g, &header);
                    }
                    if tag == "RANK2+" {
                        save_genome(&out_dir_bg, "latest_rank2_genome", &g, &header);
                    }
                    if tag == "CHAMP " {
                        save_genome(&out_dir_bg, "latest_champ_genome", &g, &header);
                        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&audit_metrics_bg) {
                            let _ = writeln!(
                                f,
                                "{{\"gen\":{},\"tag\":\"{}\",\"mujoco_late\":{},\"mujoco_mean\":{},\"mujoco_ep1\":{},\"mujoco_ep5\":{},\"mujoco_ep_last\":{},\"mujoco_freeze_all\":{},\"mujoco_freeze_ram\":{},\"mujoco_ram_transfer\":{},\"mujoco_rew_abl\":{},\"mujoco_opp_rew\":{},\"mujoco_mem_abl\":{},\"mujoco_obs_gap\":{},\"mujoco_rank_m\":{},\"mujoco_motor_rank\":{},\"mujoco_changed_m\":{},\"mujoco_m_norm\":{},\"mujoco_u_norm\":{},\"best_overall\":{},\"best_learner\":{},\"best_multirank\":{}}}",
                                gen, tag.trim(), aud.late_return, aud.mean_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return,
                                aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain, aud.rew_ablation_gain,
                                aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                                aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_norms[0], aud.final_norms[1],
                                best_overall,
                                if best_learner.is_finite() { best_learner } else { 0.0 },
                                if best_multirank.is_finite() { best_multirank } else { 0.0 }
                            );
                        }
                        let _ = done_tx.send(AuditDone {
                            gen,
                            aud,
                            best_overall,
                            best_learner,
                            best_multirank,
                        });
                    } else if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&audit_metrics_bg) {
                        let _ = writeln!(
                            f,
                            "{{\"gen\":{},\"tag\":\"{}\",\"mujoco_late\":{},\"mujoco_mean\":{},\"mujoco_ep1\":{},\"mujoco_ep5\":{},\"mujoco_ep_last\":{},\"mujoco_freeze_all\":{},\"mujoco_freeze_ram\":{},\"mujoco_ram_transfer\":{},\"mujoco_rew_abl\":{},\"mujoco_opp_rew\":{},\"mujoco_mem_abl\":{},\"mujoco_obs_gap\":{},\"mujoco_rank_m\":{},\"mujoco_motor_rank\":{},\"mujoco_changed_m\":{},\"mujoco_m_norm\":{},\"mujoco_u_norm\":{},\"best_overall\":{},\"best_learner\":{},\"best_multirank\":{}}}",
                            gen, tag.trim(), aud.late_return, aud.mean_return, aud.ep1_return, aud.ep5_return, aud.ep_last_return,
                            aud.freeze_all_return, aud.freeze_ram_return, aud.ram_transfer_gain, aud.rew_ablation_gain,
                            aud.opp_rew_gap, aud.memory_ablation_gain, aud.sensory_obs_gap,
                            aud.final_ranks[0], aud.final_ranks[1], aud.final_ranks[2], aud.final_norms[0], aud.final_norms[1],
                            best_overall,
                            if best_learner.is_finite() { best_learner } else { 0.0 },
                            if best_multirank.is_finite() { best_multirank } else { 0.0 }
                        );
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
        let gbase = 0x7A32_9000_0000_0000u64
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
        let (next_pop, st) = evolve_ha32_archive_gen(
            &pop,
            flat_rets,
            flat_rks,
            lives_per_org,
            episodes,
            &cfg,
            seed,
            gen,
        );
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
        if do_audit {
            let mut items = vec![("CHAMP ", pop[st.best_idx].clone())];
            if let Some(r1i) = st.row_best_idx[1] {
                if r1i != st.best_idx {
                    items.push(("RANK1 ", pop[r1i].clone()));
                }
            }
            // Best high-rank organism across Rows 2..3 (r_eff >= 2.5)
            let best_hi = match (st.row_best_idx[2], st.row_best_idx[3]) {
                (Some(a), Some(b)) => {
                    if st.row_best_late[3] >= st.row_best_late[2] {
                        Some(b)
                    } else {
                        Some(a)
                    }
                }
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            if let Some(hi) = best_hi {
                if hi != st.best_idx {
                    items.push(("RANK2+", pop[hi].clone()));
                }
            }
            let _ = audit_tx.send(AuditReq { gen, items });
        }

        let mut mj_late = None;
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
        let mut mj_drift = None;
        while let Ok(done) = done_rx.try_recv() {
            best_mujoco_overall = done.best_overall;
            best_mujoco_learner = done.best_learner;
            best_mujoco_multirank = done.best_multirank;
            let aud = &done.aud;
            mj_late = Some(aud.late_return);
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
            mj_drift = Some(aud.final_norms[0]);
            if let Some(logger) = tb.as_mut() {
                let s = done.gen as i64;
                let _ = logger.add_scalar("mujoco/champ_late", aud.late_return, s);
                let _ = logger.add_scalar("mujoco/champ_ep_last", aud.ep_last_return, s);
                let _ = logger.add_scalar("mujoco/champ_freeze_all", aud.freeze_all_return, s);
                let _ = logger.add_scalar("mujoco/champ_freeze_ram", aud.freeze_ram_return, s);
                let _ = logger.add_scalar("mujoco/champ_ram_transfer", aud.ram_transfer_gain, s);
                let _ = logger.add_scalar("mujoco/champ_rew_abl", aud.rew_ablation_gain, s);
                let _ = logger.add_scalar("mujoco/champ_opp_rew", aud.opp_rew_gap, s);
                let _ = logger.add_scalar("mujoco/champ_obs_gap", aud.sensory_obs_gap, s);
                let _ = logger.add_scalar("mujoco/rank_m", aud.final_ranks[0], s);
                let _ = logger.add_scalar("mujoco/motor_rank", aud.final_ranks[1], s);
                if best_mujoco_learner.is_finite() {
                    let _ = logger.add_scalar("mujoco/best_learner", best_mujoco_learner, s);
                }
                if best_mujoco_multirank.is_finite() {
                    let _ = logger.add_scalar("mujoco/best_multirank", best_mujoco_multirank, s);
                }
            }
        }

        let fmt_row_best = |r: usize| -> String {
            if st.row_counts[r] > 0 && st.row_best_late[r] > -5.0e4 {
                format!("{:+.0}", st.row_best_late[r])
            } else {
                "---".to_string()
            }
        };

        if gen == 0 || (gen + 1) % log_every == 0 || do_audit {
            println!(
                "gen={gen:4} | {:.1}M SPS ({gen_dt:.2}s/g: gpu={gpu_sec:.2}s evo={evo_sec:.3}s, {:.1} g/m) | best={:+7.1} (ep1={:+6.1}->epN={:+6.1}) top10={:+7.1} med={:+7.1} | occ={:2}/16 rows={:?} rbest=[{},{},{},{}] rk(avg={:.2},max={:.2}) | len={:.1}(mat={:.1},ch={champ_len}/{champ_mat_ops}) div={:.1}%",
                env_sps / 1e6,
                60.0 / gen_dt.max(1e-6),
                st.best_late, st.best_ep1, st.best_ep_last,
                st.top10_late, st.median_late,
                st.occupied_niches, st.row_counts,
                fmt_row_best(0), fmt_row_best(1), fmt_row_best(2), fmt_row_best(3),
                st.mean_eff_rank, st.max_eff_rank,
                pop_mean_len, pop_mean_mat_ops,
                st.div_frac * 100.0
            );
        }

        let row = HaMetricRow {
            gen,
            total_env_steps,
            wall_secs,
            env_sps,
            sec_per_gen: gen_dt,
            gpu_sec,
            evo_sec,
            gpu_best_late: st.best_late,
            gpu_best_ep1: st.best_ep1,
            gpu_best_ep_last: st.best_ep_last,
            gpu_top10_late: st.top10_late,
            gpu_median_late: st.median_late,
            div_frac: st.div_frac,
            occupied_niches: st.occupied_niches,
            row_counts: st.row_counts,
            row_best_late: st.row_best_late.map(|v| if v.is_finite() { v } else { -1.0e5 }),
            mean_eff_rank: st.mean_eff_rank,
            max_eff_rank: st.max_eff_rank,
            pop_mean_len,
            pop_mean_mat_ops,
            champ_len,
            champ_mat_ops,
            mujoco_late: mj_late,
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
            mujoco_m_drift: mj_drift,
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
            let _ = logger.add_scalar("perf/env_sps", env_sps, s);
            let _ = logger.add_scalar("perf/sec_per_gen", gen_dt, s);
            let _ = logger.add_scalar("gpu/best_late", st.best_late, s);
            let _ = logger.add_scalar("gpu/top10_late", st.top10_late, s);
            let _ = logger.add_scalar("gpu/median_late", st.median_late, s);
            let _ = logger.add_scalar("gpu/div_frac", st.div_frac, s);
            let _ = logger.add_scalar("archive/occupied_niches", st.occupied_niches as f64, s);
            let _ = logger.add_scalar("archive/mean_eff_rank", st.mean_eff_rank, s);
            let _ = logger.add_scalar("archive/max_eff_rank", st.max_eff_rank, s);
            for r in 0..4 {
                if st.row_counts[r] > 0 && st.row_best_late[r] > -5.0e4 {
                    let _ = logger.add_scalar(&format!("archive/row{r}_best_late"), st.row_best_late[r], s);
                }
                let _ = logger.add_scalar(&format!("archive/row{r}_count"), st.row_counts[r] as f64, s);
            }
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
            let s = done.gen as i64;
            let aud = &done.aud;
            let _ = logger.add_scalar("mujoco/champ_late", aud.late_return, s);
            let _ = logger.add_scalar("mujoco/champ_ep_last", aud.ep_last_return, s);
            let _ = logger.add_scalar("mujoco/rank_m", aud.final_ranks[0], s);
            let _ = logger.add_scalar("mujoco/motor_rank", aud.final_ranks[1], s);
            if done.best_learner.is_finite() {
                let _ = logger.add_scalar("mujoco/best_learner", done.best_learner, s);
            }
            if done.best_multirank.is_finite() {
                let _ = logger.add_scalar("mujoco/best_multirank", done.best_multirank, s);
            }
        }
    }

    println!(
        "=== DONE: wall={:.1}s | best_overall={best_mujoco_overall:+.1} best_learner={best_mujoco_learner:+.1} best_multirank={best_mujoco_multirank:+.1} ===",
        t_start.elapsed().as_secs_f64()
    );
}
