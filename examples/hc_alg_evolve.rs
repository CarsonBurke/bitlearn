//! Pure biological multi-island per-segment evolution of Deterministic Associative
//! Vector-Matrix Computer programs (`src/hc_alg.rs`) on HalfCheetah-v4:
//!   - 100% deterministic execution (zero runtime noise; variation ONLY via birth mutation)
//!   - Dual energy objective: exact MDL genome bits + metabolic active FLOPs/step
//!   - 10-episode sequential persistent-state lifetimes (`W = return + return-to-go`)
//!   - Bare-metal RDNA 4 (`gfx1201`) HIP evaluation + periodic exact real `libmujoco.so` audit
//!     with falsifiable optimizer ablations (`within_life_gain`, `rew_ablation_gain`, `opp_rew_gap`)!

use bitlearn::hc_alg::{
    audit_on_real_mujoco, evolve_alg_bio, AlgGenome, BioAlgConfig, HipAlgEvaluator,
};
use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcModel, HC_EPISODE_LEN};
use bitlearn::rng::stream_rng;
use bitlearn::tb::TbLogger;
use serde::Serialize;
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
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

#[derive(Serialize)]
struct MetricRow {
    gen: usize,
    total_env_steps: u64,
    wall_secs: f64,
    env_sps: f64,
    sec_per_gen: f64,
    gpu_best_mean: f64,
    gpu_best_late: f64,
    gpu_ep1: f64,
    gpu_ep_last: f64,
    gpu_top10: f64,
    gpu_median: f64,
    diverged_frac: f64,
    birth_expressed_frac: f64,
    birth_slip_frac: f64,
    mean_len: f64,
    best_len: usize,
    best_eff_len: usize,
    best_live_mat_ops: usize,
    best_live_mats_rw: usize,
    best_rew_reaches_act: bool,
    mean_mdl_bits: f64,
    best_mdl_bits: f64,
    mean_flops: f64,
    best_flops: u64,
    mujoco_mean: Option<f64>,
    mujoco_ep1: Option<f64>,
    mujoco_ep5: Option<f64>,
    mujoco_ep_last: Option<f64>,
    mujoco_best_ever: f64,
    within_life_gain: Option<f64>,
    rew_ablation_gain: Option<f64>,
    opp_rew_gap: Option<f64>,
    memory_ablation_gain: Option<f64>,
    closed_loop_gain: Option<f64>,
    sim_to_real_ratio: Option<f64>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_alg_v1".to_string()),
    );
    let arch = flag_str(&args, "--arch").unwrap_or_else(|| "gfx1201".to_string());
    let eval_every: usize = flag(&args, "--eval-every", 50);
    let ablation_every: usize = flag(&args, "--ablation-every", 200);
    let eval_lives_n: usize = flag(&args, "--eval-lives", 4);
    let log_every: usize = flag(&args, "--log-every", 5);
    let no_tb = has_flag(&args, "--no-tb");

    let cfg = BioAlgConfig {
        pop_size: flag(&args, "--pop", 8192),
        islands: flag(&args, "--islands", 8),
        denovo_islands: flag(&args, "--denovo-islands", 2),
        generations: flag(&args, "--gens", 5000),
        episodes_per_life: flag(&args, "--episodes-per-life", 10),
        episode_len: flag(&args, "--ep-len", HC_EPISODE_LEN),
        pgs_iters: flag(&args, "--pgs", 12),
        select_frac: flag(&args, "--select-frac", 0.25),
        select_rank_temp: flag(&args, "--select-rank-temp", 0.50),
        explore_frac: flag(&args, "--explore-frac", 0.05),
        crossover_p: flag(&args, "--crossover-p", 0.10),
        migrate_every: flag(&args, "--migrate-every", 20),
        bit_flip_eps: flag(&args, "--bit-flip-eps", 1.8e-4),
        slip_rho: flag(&args, "--slip-rho", 1.5e-3),
        tag_bound: has_flag(&args, "--tag-bound"),
        eval_lives_per_gen: flag(&args, "--eval-lives-train", 4),
        bidirectional_reward: has_flag(&args, "--bidirectional-reward"),
        lambda_genome_bits: flag(&args, "--lambda-bits", 1.5e-4),
        lambda_flops: flag(&args, "--lambda-flops", 0.03),
        seed: flag(&args, "--seed", 1),
    };

    let resume_seed: Option<AlgGenome> = if has_flag(&args, "--seed-backprop") {
        Some(if cfg.tag_bound {
            AlgGenome::backprop_tag_seed()
        } else {
            AlgGenome::backprop_rl_seed()
        })
    } else {
        flag_str(&args, "--resume").map(|p| {
            let s = fs::read_to_string(&p).expect("read resume genome");
            serde_json::from_str(&s).expect("parse resume genome")
        })
    };

    if !no_tb {
        fs::create_dir_all(&out_dir).expect("create out_dir");
        fs::write(
            out_dir.join("config.json"),
            serde_json::to_string_pretty(&cfg).unwrap(),
        )
        .expect("write config.json");
    }

    let model = HcModel::load_default().expect("load half_cheetah.xml");
    let max_lives = cfg.pop_size * cfg.eval_lives_per_gen.max(1);
    let mut gpu = HipAlgEvaluator::new(max_lives, cfg.episodes_per_life, &arch)
        .expect("init RDNA4 HIP evaluator");

    // Fixed held-out real MuJoCo audit suite (eval_lives_n x 10 official 1000-step episodes).
    let audit_eps = cfg.episodes_per_life.max(10);
    let eval_lives: Vec<Vec<ResetNoise>> = (0..eval_lives_n)
        .map(|li| {
            let mut rng = stream_rng(0xDEAD_BEEF_A160_0001, li as u64);
            (0..audit_eps)
                .map(|_| ResetNoise::sample(&mut rng))
                .collect()
        })
        .collect();

    let mut tb = if no_tb {
        None
    } else {
        Some(TbLogger::create(out_dir.join("tb"), 0).expect("create TB logger"))
    };
    let mut metrics_f = if no_tb {
        None
    } else {
        Some(
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(out_dir.join("metrics.jsonl"))
                .expect("open metrics.jsonl"),
        )
    };

    println!(
        "hc_alg_evolve | Typed Basis-Free VM (O=18, H=16, A=6, S=8, M=8, 11 pure ops, random W_0, tag_bound={}) | GPU={arch} + Real MuJoCo audit",
        cfg.tag_bound
    );
    println!(
        "  Multi-Island Torus pop={} ({} islands, {} denovo, mig={}) gens={} lives={}x{}x{} pgs={} | Log12-Polymerase(ε={:.1e}, ρ={:.1e}, T={:.2}) | LinearFLOP-MultEnergy: λ_bits={:.1e} λ_flops={}",
        cfg.pop_size,
        cfg.islands,
        cfg.denovo_islands,
        cfg.migrate_every,
        cfg.generations,
        cfg.eval_lives_per_gen,
        cfg.episodes_per_life,
        cfg.episode_len,
        cfg.pgs_iters,
        cfg.bit_flip_eps,
        cfg.slip_rho,
        cfg.select_rank_temp,
        cfg.lambda_genome_bits,
        cfg.lambda_flops,
    );

    let t_start = Instant::now();
    let mut prev_t = Instant::now();
    let mut prev_steps: u64 = 0;
    let mut best_ever_mj = f64::NEG_INFINITY;
    let mut best_ever_gen = 0usize;
    let mut best_ever_cls = f64::NEG_INFINITY;
    let mut best_ever_denovo = f64::NEG_INFINITY;
    let mut hist: VecDeque<(usize, f64, f64)> = VecDeque::new();

    let final_best = evolve_alg_bio(&mut gpu, &cfg, resume_seed.as_ref(), &mut |st| {
        let now = Instant::now();
        let wall_secs = t_start.elapsed().as_secs_f64();
        let dt = now.duration_since(prev_t).as_secs_f64().max(1e-6);
        let dsteps = st.total_env_steps.saturating_sub(prev_steps);
        let inst_sps = if st.generation == 0 {
            (st.total_env_steps as f64) / wall_secs.max(1e-6)
        } else {
            (dsteps as f64) / dt
        };
        let avg_sps = (st.total_env_steps as f64) / wall_secs.max(1e-6);
        let sec_per_gen = wall_secs / ((st.generation + 1) as f64);
        let gens_per_min = 60.0 / sec_per_gen.max(1e-6);
        prev_t = now;
        prev_steps = st.total_env_steps;

        let do_eval = eval_every > 0
            && (st.generation % eval_every == 0 || st.generation + 1 == cfg.generations);
        let do_abl = do_eval
            && ablation_every > 0
            && (st.generation % ablation_every == 0 || st.generation + 1 == cfg.generations);

        let mut cls_mj: Option<f64> = None;
        let mut denovo_mj: Option<f64> = None;
        let audit = if do_eval {
            let to_exec = |g: &AlgGenome| -> AlgGenome {
                if cfg.tag_bound {
                    g.compile_tag_bound().exec_genome
                } else {
                    g.clone()
                }
            };
            let save_champ = |prefix: &str, g: &AlgGenome| {
                if !no_tb {
                    let _ = fs::write(
                        out_dir.join(format!("{prefix}.json")),
                        serde_json::to_string_pretty(g).unwrap_or_default(),
                    );
                    let rep = if cfg.tag_bound {
                        g.disassemble_tag_report()
                    } else {
                        g.disassemble_report()
                    };
                    let _ = fs::write(out_dir.join(format!("{prefix}.txt")), rep);
                }
            };

            // Audit ALL island champions (plus global best) on held-out real MuJoCo!
            let mut best_isl_a = audit_on_real_mujoco(&model, &to_exec(&st.best_genome), &eval_lives, false);
            let mut best_isl_g = st.best_genome.clone();
            let mut best_isl_hip = st.best_fwd_ret;

            for &(_isl, is_denovo, isl_hip, ref isl_g) in &st.island_bests {
                let exec_g = to_exec(isl_g);
                let a = audit_on_real_mujoco(&model, &exec_g, &eval_lives, false);
                if a.mean_return > best_isl_a.mean_return {
                    best_isl_a = a.clone();
                    best_isl_g = isl_g.clone();
                    best_isl_hip = isl_hip;
                }
                if exec_g.reads_obs() {
                    if cls_mj.map_or(true, |cur| a.mean_return > cur) {
                        cls_mj = Some(a.mean_return);
                    }
                    if a.mean_return > best_ever_cls {
                        best_ever_cls = a.mean_return;
                        save_champ("best_closed_loop_genome", isl_g);
                    }
                }
                if is_denovo {
                    if denovo_mj.map_or(true, |cur| a.mean_return > cur) {
                        denovo_mj = Some(a.mean_return);
                    }
                    if a.mean_return > best_ever_denovo {
                        best_ever_denovo = a.mean_return;
                        save_champ("best_denovo_genome", isl_g);
                    }
                }
            }
            let _ = best_isl_hip;
            let chosen = if do_abl {
                audit_on_real_mujoco(&model, &to_exec(&best_isl_g), &eval_lives, true)
            } else {
                best_isl_a
            };
            if chosen.mean_return > best_ever_mj {
                best_ever_mj = chosen.mean_return;
                best_ever_gen = st.generation;
                save_champ("best_mujoco_genome", &best_isl_g);
            }
            Some(chosen)
        } else {
            None
        };

        let gpu_scale = (HC_EPISODE_LEN as f64) / (cfg.episode_len.max(1) as f64);
        let s2r = audit.as_ref().map(|a| {
            let scaled_gpu = st.best_fwd_ret * gpu_scale;
            if scaled_gpu.abs() > 10.0 {
                a.mean_return / scaled_gpu
            } else {
                1.0
            }
        });

        hist.push_back((st.generation, wall_secs, st.best_mean_ret));
        while hist.len() > 51 {
            hist.pop_front();
        }
        let (delta_50g, gain_per_min) = if let Some(&(_, old_t, old_r)) = hist.front() {
            let dr = st.best_mean_ret - old_r;
            let dt_m = ((wall_secs - old_t) / 60.0).max(1e-4);
            (dr, if hist.len() >= 5 { dr / dt_m } else { 0.0 })
        } else {
            (0.0, 0.0)
        };

        let (best_analysis, best_mats_alloc) = if cfg.tag_bound {
            let c = st.best_genome.compile_tag_bound();
            (c.analysis, c.n_mats_allocated)
        } else {
            (st.best_genome.analyze_liveness(), 0)
        };
        let step = st.total_env_steps as i64;
        if let Some(tb) = tb.as_mut() {
            let _ = tb.add_scalar("charts/generation", st.generation as f64, step);
            let _ = tb.add_scalar("charts/gpu_best_mean", st.best_mean_ret, step);
            let _ = tb.add_scalar("charts/gpu_best_fwd", st.best_fwd_ret, step);
            if cfg.bidirectional_reward {
                let _ = tb.add_scalar("charts/gpu_best_bwd", st.best_bwd_ret, step);
            }
            let _ = tb.add_scalar("charts/gpu_best_late", st.best_late_ret, step);
            if cfg.tag_bound {
                let _ = tb.add_scalar("interp/best_mats_alloc", best_mats_alloc as f64, step);
            }
            let _ = tb.add_scalar("charts/gpu_top10", st.pop_top10_ret, step);
            let _ = tb.add_scalar("charts/gpu_median", st.pop_median_ret, step);
            let _ = tb.add_scalar("charts/diverged_frac", st.diverged_frac, step);
            let _ = tb.add_scalar("birth/expressed_frac", st.birth_expressed_frac, step);
            let _ = tb.add_scalar("birth/slip_frac", st.birth_slip_frac, step);
            let _ = tb.add_scalar("charts/gpu_within_life_gain", st.best_within_life_gain, step);
            let _ = tb.add_scalar("progress/delta_50gen", delta_50g, step);
            let _ = tb.add_scalar("progress/gain_per_min", gain_per_min, step);
            let _ = tb.add_scalar("energy/best_genome_bits", st.best_mdl_bits, step);
            let _ = tb.add_scalar("energy/mean_genome_bits", st.mean_mdl_bits, step);
            let _ = tb.add_scalar("energy/best_flops_per_step", st.best_flops as f64, step);
            let _ = tb.add_scalar("energy/mean_flops_per_step", st.mean_flops, step);
            let _ = tb.add_scalar("genome/best_len", st.best_len as f64, step);
            let _ = tb.add_scalar("genome/mean_len", st.mean_len, step);
            let _ = tb.add_scalar("interp/best_effective_len", best_analysis.effective_len as f64, step);
            let _ = tb.add_scalar("interp/best_live_mat_ops", best_analysis.live_mat_ops as f64, step);
            let _ = tb.add_scalar("interp/best_live_mats_rw", best_analysis.live_mats_rw as f64, step);
            let _ = tb.add_scalar("interp/best_rew_reaches_act", if best_analysis.reward_reaches_act { 1.0 } else { 0.0 }, step);
            let _ = tb.add_scalar("perf/env_sps", inst_sps, step);
            let _ = tb.add_scalar("perf/avg_env_sps", avg_sps, step);
            let _ = tb.add_scalar("perf/unique_frac", (st.unique_orgs as f64) / (cfg.pop_size.max(1) as f64), step);
            let _ = tb.add_scalar("perf/sec_per_gen", sec_per_gen, step);
            let _ = tb.add_scalar("perf/gens_per_min", gens_per_min, step);
            let _ = tb.add_scalar("perf/wall_minutes", wall_secs / 60.0, step);
            if best_ever_mj.is_finite() {
                let _ = tb.add_scalar("charts/best_ever_mujoco", best_ever_mj, step);
            }
            if best_ever_cls.is_finite() {
                let _ = tb.add_scalar("charts/best_closed_loop_mujoco", best_ever_cls, step);
            }
            if best_ever_denovo.is_finite() {
                let _ = tb.add_scalar("charts/best_denovo_mujoco", best_ever_denovo, step);
            }
            if let Some(ref a) = audit {
                let _ = tb.add_scalar("charts/episodic_return", a.mean_return, step);
                let _ = tb.add_scalar("charts/mujoco_ep1", a.ep1_return, step);
                let _ = tb.add_scalar("charts/mujoco_ep5", a.ep5_return, step);
                let _ = tb.add_scalar("charts/mujoco_ep10", a.ep_last_return, step);
                let _ = tb.add_scalar("learning/within_life_gain", a.within_life_gain, step);
                if let Some(r) = s2r {
                    let _ = tb.add_scalar("learning/sim_to_real_ratio", r, step);
                }
                if do_abl {
                    let _ = tb.add_scalar("learning/rew_ablation_gain", a.rew_ablation_gain, step);
                    let _ = tb.add_scalar("learning/opp_rew_gap", a.opp_rew_gap, step);
                    let _ = tb.add_scalar("learning/memory_ablation_gain", a.memory_ablation_gain, step);
                    let _ = tb.add_scalar("learning/closed_loop_gain", a.closed_loop_gain, step);
                }
            }
            let _ = tb.flush();
        }

        if let Some(f) = metrics_f.as_mut() {
            let row = MetricRow {
                gen: st.generation,
                total_env_steps: st.total_env_steps,
                wall_secs,
                env_sps: inst_sps,
                sec_per_gen,
                gpu_best_mean: st.best_mean_ret,
                gpu_best_late: st.best_late_ret,
                gpu_ep1: st.best_ep1_ret,
                gpu_ep_last: st.best_ep_last_ret,
                gpu_top10: st.pop_top10_ret,
                gpu_median: st.pop_median_ret,
                diverged_frac: st.diverged_frac,
                birth_expressed_frac: st.birth_expressed_frac,
                birth_slip_frac: st.birth_slip_frac,
                mean_len: st.mean_len,
                best_len: st.best_len,
                best_eff_len: best_analysis.effective_len,
                best_live_mat_ops: best_analysis.live_mat_ops,
                best_live_mats_rw: best_analysis.live_mats_rw,
                best_rew_reaches_act: best_analysis.reward_reaches_act,
                mean_mdl_bits: st.mean_mdl_bits,
                best_mdl_bits: st.best_mdl_bits,
                mean_flops: st.mean_flops,
                best_flops: st.best_flops,
                mujoco_mean: audit.as_ref().map(|a| a.mean_return),
                mujoco_ep1: audit.as_ref().map(|a| a.ep1_return),
                mujoco_ep5: audit.as_ref().map(|a| a.ep5_return),
                mujoco_ep_last: audit.as_ref().map(|a| a.ep_last_return),
                mujoco_best_ever: best_ever_mj,
                within_life_gain: audit.as_ref().map(|a| a.within_life_gain),
                rew_ablation_gain: if do_abl { audit.as_ref().map(|a| a.rew_ablation_gain) } else { None },
                opp_rew_gap: if do_abl { audit.as_ref().map(|a| a.opp_rew_gap) } else { None },
                memory_ablation_gain: if do_abl { audit.as_ref().map(|a| a.memory_ablation_gain) } else { None },
                closed_loop_gain: if do_abl { audit.as_ref().map(|a| a.closed_loop_gain) } else { None },
                sim_to_real_ratio: s2r,
            };
            if let Ok(line) = serde_json::to_string(&row) {
                let _ = writeln!(f, "{line}");
            }
        }

        if !no_tb && st.generation > 0 && st.generation % 100 == 0 {
            let _ = fs::write(
                out_dir.join("latest_genome.json"),
                serde_json::to_string_pretty(&st.best_genome).unwrap_or_default(),
            );
        }

        if do_eval || st.generation % log_every == 0 {
            if let Some(ref a) = audit {
                let abl_s = if do_abl {
                    format!(
                        " | OPT rew {:+.0} opp {:+.0} mem {:+.0} cls {:+.0}",
                        a.rew_ablation_gain, a.opp_rew_gap, a.memory_ablation_gain, a.closed_loop_gain
                    )
                } else {
                    String::new()
                };
                let bidir_s = if cfg.bidirectional_reward {
                    format!(" [fwd {:+.0} bwd {:+.0}]", st.best_fwd_ret, st.best_bwd_ret)
                } else {
                    String::new()
                };
                let niche_s = format!(
                    " | cls {:+.0} dn {:+.0} | uniq {:2.0}%",
                    cls_mj.unwrap_or(0.0),
                    denovo_mj.unwrap_or(0.0),
                    100.0 * (st.unique_orgs as f64) / (cfg.pop_size.max(1) as f64),
                );
                println!(
                    "gen {:4} ({:6.1}M, {:4.1}m) | HIP {:+6.0}{} (ep1 {:+.0}->{:+.0}, div {:2.0}%) | MUJOCO {:+6.0} (best {:+6.0}, ep1 {:+.0}->{:+.0}, s2r {:.2}) | eff {:2}/{:2} matRW {} | bits {:4.0} flp {:4.1}k | {:.1}M SPS ({:.2}s/g, avg {:.1}M){}{}",
                    st.generation,
                    (st.total_env_steps as f64) / 1e6,
                    wall_secs / 60.0,
                    st.best_mean_ret,
                    bidir_s,
                    st.best_ep1_ret,
                    st.best_ep_last_ret,
                    st.diverged_frac * 100.0,
                    a.mean_return,
                    best_ever_mj,
                    a.ep1_return,
                    a.ep_last_return,
                    s2r.unwrap_or(1.0),
                    best_analysis.effective_len,
                    st.best_len,
                    best_analysis.live_mats_rw,
                    st.best_mdl_bits,
                    (st.best_flops as f64) / 1e3,
                    inst_sps / 1e6,
                    dt,
                    avg_sps / 1e6,
                    niche_s,
                    abl_s,
                );
            } else {
                let bidir_s = if cfg.bidirectional_reward {
                    format!(" [fwd {:+.0} bwd {:+.0}]", st.best_fwd_ret, st.best_bwd_ret)
                } else {
                    String::new()
                };
                println!(
                    "gen {:4} ({:6.1}M, {:4.1}m) | HIP {:+6.0}{} (top10 {:+6.0}, med {:+5.0}, uniq {:2.0}%, exp {:2.0}% slip {:2.0}%, ep1 {:+.0}->{:+.0}) | Δ50g {:+5.0} | eff {:2}/{:2} matRW {} | bits {:4.0} flp {:4.1}k | {:.1}M SPS ({:.2}s/g, avg {:.1}M)",
                    st.generation,
                    (st.total_env_steps as f64) / 1e6,
                    wall_secs / 60.0,
                    st.best_mean_ret,
                    bidir_s,
                    st.pop_top10_ret,
                    st.pop_median_ret,
                    100.0 * (st.unique_orgs as f64) / (cfg.pop_size.max(1) as f64),
                    st.birth_expressed_frac * 100.0,
                    st.birth_slip_frac * 100.0,
                    st.best_ep1_ret,
                    st.best_ep_last_ret,
                    delta_50g,
                    best_analysis.effective_len,
                    st.best_len,
                    best_analysis.live_mats_rw,
                    st.best_mdl_bits,
                    (st.best_flops as f64) / 1e3,
                    inst_sps / 1e6,
                    dt,
                    avg_sps / 1e6,
                );
            }
        }
    })
    .expect("evolve_alg_bio failed");

    if !no_tb {
        let _ = fs::write(
            out_dir.join("final_genome.json"),
            serde_json::to_string_pretty(&final_best).unwrap_or_default(),
        );
    }
    println!(
        "DONE in {:.1}s | best_ever_real_mujoco = {:+.1} (at gen {})",
        t_start.elapsed().as_secs_f64(),
        best_ever_mj,
        best_ever_gen
    );
}
