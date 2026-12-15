//! Evolve bitlearn's pure bilinear self-routing field computer (`src/field/mod.rs`)
//! directly on 100% real MuJoCo `HalfCheetah-v4` via native Rust FFI + Rayon AVX-512
//! with Multi-Island Antithetic Rank-ES and persistent-memory sequential lifetimes.
//!
//! Usage:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release --no-default-features --features mujoco \
//!     --example hc_field_evolve -- --out-dir runs/hc_field_v2 --gens 2000

use bitlearn::field::FieldGenome;
use bitlearn::hc_field::{
    evaluate_held_out, evolve_hc_multi_island_es, FitnessShaping, HcFieldLayout,
    MultiIslandEsConfig, OuterOpt, ResetNoise,
};
use bitlearn::hc_mujoco::{HcEnv, HcModel, HC_EPISODE_LEN};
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

fn parse_sigmas(args: &[String], default: Vec<f32>) -> Vec<f32> {
    if let Some(s) = flag_str(args, "--sigmas") {
        let vals: Vec<f32> = s
            .split(',')
            .filter_map(|p| p.trim().parse::<f32>().ok())
            .collect();
        if !vals.is_empty() {
            return vals;
        }
    }
    default
}

#[derive(Serialize)]
struct MetricRow {
    gen: usize,
    total_env_steps: u64,
    wall_secs: f64,
    env_sps: f64,
    sec_per_gen: f64,
    train_center_return: f64,
    train_best_return: f64,
    train_median_return: f64,
    train_mean_return: f64,
    island_returns: Vec<f64>,
    eval_mean_return: Option<f64>,
    eval_ep1_return: Option<f64>,
    eval_ep2_return: Option<f64>,
    eval_ep3_return: Option<f64>,
    eval_best_ever: f64,
    within_life_gain: Option<f64>,
    memory_ablation_gain: Option<f64>,
    closed_loop_gain: Option<f64>,
    field_routing_gain: Option<f64>,
}

fn dump_parity(model: &std::sync::Arc<HcModel>) {
    let mut env = HcEnv::new(model.clone());
    let obs0 = env.reset_with_noise(&[0.0; 9], &[0.0; 9]);
    println!("obs0={:?}", obs0);
    for t in 0..5 {
        let phase = (t as f64) * 0.35 + 0.1;
        let act = [
            phase.sin(),
            (phase + 0.5).cos(),
            (phase + 1.0).sin(),
            (phase + 1.5).cos(),
            (phase + 2.0).sin(),
            (phase + 2.5).cos(),
        ];
        let (obs, rew) = env.step(&act);
        println!("step{t}: rew={rew:.15} obs={:?}", obs);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = HcModel::load_default().expect("failed to load half_cheetah.xml");

    if has_flag(&args, "--dump-parity") {
        dump_parity(&model);
        return;
    }

    let out_dir = PathBuf::from(
        flag_str(&args, "--out-dir").unwrap_or_else(|| "runs/hc_field_v2".to_string()),
    );
    let eval_every: usize = flag(&args, "--eval-every", 10);
    let ablation_every: usize = flag(&args, "--ablation-every", 50);
    let eval_lives_n: usize = flag(&args, "--eval-lives", 16);
    let eval_eps_n: usize = flag(&args, "--eval-eps", 3);
    let log_every: usize = flag(&args, "--log-every", 5);
    let no_tb = has_flag(&args, "--no-tb");

    let layout = HcFieldLayout {
        n_cells: flag(&args, "--cells", 32),
        n_particles: flag(&args, "--particles", 4),
        ticks_per_step: flag(&args, "--ticks", 2),
        n_rules: flag(&args, "--rules", 4),
        direct_ports: has_flag(&args, "--direct-ports"),
        init_bus_width: flag(&args, "--bus-width", 2),
        home_relative: !has_flag(&args, "--velocity-addr"),
    };

    let outer_opt = match flag_str(&args, "--opt").as_deref() {
        Some("adam") => OuterOpt::Adam,
        _ => OuterOpt::Momentum,
    };
    let shaping = match flag_str(&args, "--shaping").as_deref() {
        Some("rank") => FitnessShaping::Rank,
        _ => FitnessShaping::ArsZscore,
    };

    let cfg = MultiIslandEsConfig {
        islands: flag(&args, "--islands", 4),
        pairs_per_island: flag(&args, "--pairs", 64),
        episodes_per_life: flag(&args, "--episodes-per-life", 2),
        episode_len: flag(&args, "--ep-len", HC_EPISODE_LEN),
        generations: flag(&args, "--gens", 2500),
        sigmas: parse_sigmas(&args, vec![0.012, 0.025, 0.04, 0.06]),
        lr: flag(&args, "--lr", 0.04),
        lr_sigma_ratio: flag(&args, "--lr-sigma-ratio", 1.0),
        snes: !has_flag(&args, "--no-snes"),
        sigma_lr: flag(&args, "--sigma-lr", 0.08),
        momentum: flag(&args, "--momentum", 0.5),
        elite_pair_frac: flag(&args, "--elite-pair-frac", 0.5),
        outer_opt,
        shaping,
        weight_decay: flag(&args, "--weight-decay", 0.0),
        migrate_every: flag(&args, "--migrate-every", 60),
        seed: flag(&args, "--seed", 1),
    };

    let resume_genome: Option<FieldGenome> = flag_str(&args, "--resume").map(|p| {
        let txt = fs::read_to_string(&p).expect("read resume genome");
        serde_json::from_str(&txt).expect("parse resume genome")
    });

    if !no_tb {
        fs::create_dir_all(&out_dir).expect("create out_dir");
        let cfg_dump = serde_json::json!({
            "layout": layout,
            "es_config": cfg,
            "eval_every": eval_every,
            "eval_lives": eval_lives_n,
            "eval_eps": eval_eps_n,
            "threads": rayon::current_num_threads(),
        });
        fs::write(
            out_dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_dump).unwrap(),
        )
        .expect("write config.json");
    }

    // Deterministic held-out evaluation suite (fixed across all generations so the
    // held-out HalfCheetah-v4 curve is 100% noise-free and directly comparable!).
    let eval_lives: Vec<Vec<ResetNoise>> = (0..eval_lives_n)
        .map(|life_i| {
            let mut rng = stream_rng(0xDEAD_BEEF_CAFE_0001, life_i as u64);
            (0..eval_eps_n).map(|_| ResetNoise::sample(&mut rng)).collect()
        })
        .collect();

    let mut tb = if no_tb {
        None
    } else {
        Some(TbLogger::create(out_dir.join("tb"), 0).expect("create TensorBoard logger"))
    };

    let mut metrics_file = if no_tb {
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
        "hc_field_evolve | REAL MuJoCo HalfCheetah-v4 | threads={} | cells={} particles={} rules={} ticks={} home_rel={} direct_ports={}",
        rayon::current_num_threads(),
        layout.n_cells,
        layout.n_particles,
        layout.n_rules,
        layout.ticks_per_step,
        layout.home_relative,
        layout.direct_ports,
    );
    println!(
        "  ES: islands={} pairs/isl={} ({} rollouts/g) ep/life={} ep_len={} sigmas={:?} lr={} lr/sig={} snes={} sig_lr={} mom={} elite_frac={} wd={} opt={:?} shaping={:?} migrate={} seed={}",
        cfg.islands,
        cfg.pairs_per_island,
        cfg.islands * (1 + 2 * cfg.pairs_per_island),
        cfg.episodes_per_life,
        cfg.episode_len,
        cfg.sigmas,
        cfg.lr,
        cfg.lr_sigma_ratio,
        cfg.snes,
        cfg.sigma_lr,
        cfg.momentum,
        cfg.elite_pair_frac,
        cfg.weight_decay,
        cfg.outer_opt,
        cfg.shaping,
        cfg.migrate_every,
        cfg.seed,
    );
    println!(
        "  out_dir={} | held-out eval: {} lives x {} seq eps every {} gens (ablations every {} gens)",
        out_dir.display(),
        eval_lives_n,
        eval_eps_n,
        eval_every,
        ablation_every
    );

    let t_start = Instant::now();
    let mut prev_t = Instant::now();
    let mut prev_steps: u64 = 0;
    let mut best_ever_eval = f64::NEG_INFINITY;
    let mut best_ever_gen = 0usize;
    let mut last_eval_mean = f64::NEG_INFINITY;
    let mut last_closed_loop = 0.0f64;
    let mut last_mem_gain = 0.0f64;
    let mut last_field_gain = 0.0f64;
    let mut hist_center: VecDeque<(usize, f64, f64)> = VecDeque::new(); // (gen, wall_secs, ret)

    let final_best = evolve_hc_multi_island_es(
        &model,
        &layout,
        &cfg,
        resume_genome.as_ref(),
        &mut |rep| {
            let now = Instant::now();
            let wall_secs = t_start.elapsed().as_secs_f64();
            let dt = now.duration_since(prev_t).as_secs_f64().max(1e-6);
            let dsteps = rep.total_env_steps.saturating_sub(prev_steps);
            let inst_sps = if rep.generation == 0 {
                (rep.total_env_steps as f64) / wall_secs.max(1e-6)
            } else {
                (dsteps as f64) / dt
            };
            let avg_sps = (rep.total_env_steps as f64) / wall_secs.max(1e-6);
            let sec_per_gen = wall_secs / ((rep.generation + 1) as f64);
            let gens_per_min = 60.0 / sec_per_gen.max(1e-6);
            prev_t = now;
            prev_steps = rep.total_env_steps;

            let do_eval = eval_every > 0
                && (rep.generation % eval_every == 0 || rep.generation + 1 == cfg.generations);
            let do_ablation = do_eval
                && ablation_every > 0
                && (rep.generation % ablation_every == 0 || rep.generation + 1 == cfg.generations);

            let eval_res = if do_eval {
                // Evaluate ALL island centers on the fixed held-out suite (4 * 0.04s = 0.16s)
                // so the reported EVAL curve is 100% noise-free and always tracks the true leader.
                let mut best_isl_idx = 0usize;
                let mut best_isl_ev = evaluate_held_out(
                    &model,
                    &layout,
                    &rep.island_genomes[0],
                    &eval_lives,
                    false,
                );
                for (k, g) in rep.island_genomes.iter().enumerate().skip(1) {
                    let ev = evaluate_held_out(&model, &layout, g, &eval_lives, false);
                    if ev.mean_return > best_isl_ev.mean_return {
                        best_isl_ev = ev;
                        best_isl_idx = k;
                    }
                }
                let res = if do_ablation {
                    evaluate_held_out(
                        &model,
                        &layout,
                        &rep.island_genomes[best_isl_idx],
                        &eval_lives,
                        true,
                    )
                } else {
                    best_isl_ev
                };
                last_eval_mean = res.mean_return;
                if do_ablation {
                    last_closed_loop = res.closed_loop_gain;
                    last_mem_gain = res.memory_ablation_gain;
                    last_field_gain = res.field_routing_gain;
                }
                if res.mean_return > best_ever_eval {
                    best_ever_eval = res.mean_return;
                    best_ever_gen = rep.generation;
                    if !no_tb {
                        let _ = fs::write(
                            out_dir.join("best_genome.json"),
                            serde_json::to_string(&rep.island_genomes[best_isl_idx])
                                .unwrap_or_default(),
                        );
                    }
                }
                Some(res)
            } else {
                None
            };

            let track_ret = if last_eval_mean.is_finite() {
                last_eval_mean
            } else {
                rep.best_center_ret
            };
            hist_center.push_back((rep.generation, wall_secs, track_ret));
            while hist_center.len() > 51 {
                hist_center.pop_front();
            }
            let (delta_50g, gain_per_min) = if let Some(&(old_g, old_t, old_r)) = hist_center.front() {
                let dr = track_ret - old_r;
                let dt_min = ((wall_secs - old_t) / 60.0).max(1e-4);
                let _ = old_g;
                (dr, if hist_center.len() >= 5 { dr / dt_min } else { 0.0 })
            } else {
                (0.0, 0.0)
            };

            let step = rep.total_env_steps as i64;
            if let Some(tb) = tb.as_mut() {
                let _ = tb.add_scalar("charts/generation", rep.generation as f64, step);
                let _ = tb.add_scalar("charts/train_center_return", rep.best_center_ret, step);
                let _ = tb.add_scalar("charts/train_best_return", rep.pop_best_ret, step);
                let _ = tb.add_scalar("charts/train_median_return", rep.pop_median_ret, step);
                let _ = tb.add_scalar("charts/train_mean_return", rep.pop_mean_ret, step);
                if best_ever_eval.is_finite() {
                    let _ = tb.add_scalar("charts/best_ever_return", best_ever_eval, step);
                }
                let _ = tb.add_scalar("progress/delta_50gen", delta_50g, step);
                let _ = tb.add_scalar("progress/gain_per_min", gain_per_min, step);
                let _ = tb.add_scalar(
                    "progress/best_ever_age_gens",
                    (rep.generation.saturating_sub(best_ever_gen)) as f64,
                    step,
                );
                let _ = tb.add_scalar("islands/best_return", rep.best_center_ret, step);
                let _ = tb.add_scalar("islands/worst_return", rep.worst_center_ret, step);
                let _ = tb.add_scalar(
                    "islands/spread",
                    rep.best_center_ret - rep.worst_center_ret,
                    step,
                );
                let _ = tb.add_scalar("islands/winner_id", rep.best_island as f64, step);
                let _ = tb.add_scalar("perf/env_sps", inst_sps, step);
                let _ = tb.add_scalar("perf/avg_env_sps", avg_sps, step);
                let _ = tb.add_scalar("perf/sec_per_gen", sec_per_gen, step);
                let _ = tb.add_scalar("perf/gens_per_min", gens_per_min, step);
                let _ = tb.add_scalar("perf/wall_minutes", wall_secs / 60.0, step);

                if let Some(ref ev) = eval_res {
                    let _ = tb.add_scalar("charts/episodic_return", ev.mean_return, step);
                    let _ = tb.add_scalar("charts/ep1_return", ev.ep1_return, step);
                    let _ = tb.add_scalar("learning/ep1_return", ev.ep1_return, step);
                    let _ = tb.add_scalar("learning/ep2_return", ev.ep2_return, step);
                    let _ = tb.add_scalar("learning/ep3_return", ev.ep3_return, step);
                    let _ = tb.add_scalar("learning/within_life_gain", ev.within_life_gain, step);
                    if do_ablation {
                        let _ = tb.add_scalar(
                            "learning/memory_ablation_gain",
                            ev.memory_ablation_gain,
                            step,
                        );
                        let _ = tb.add_scalar(
                            "learning/closed_loop_gain",
                            ev.closed_loop_gain,
                            step,
                        );
                        let _ = tb.add_scalar(
                            "learning/field_routing_gain",
                            ev.field_routing_gain,
                            step,
                        );
                    }
                }
                let _ = tb.flush();
            }

            if let Some(f) = metrics_file.as_mut() {
                let row = MetricRow {
                    gen: rep.generation,
                    total_env_steps: rep.total_env_steps,
                    wall_secs,
                    env_sps: inst_sps,
                    sec_per_gen,
                    train_center_return: rep.best_center_ret,
                    train_best_return: rep.pop_best_ret,
                    train_median_return: rep.pop_median_ret,
                    train_mean_return: rep.pop_mean_ret,
                    island_returns: rep.island_returns.clone(),
                    eval_mean_return: eval_res.as_ref().map(|e| e.mean_return),
                    eval_ep1_return: eval_res.as_ref().map(|e| e.ep1_return),
                    eval_ep2_return: eval_res.as_ref().map(|e| e.ep2_return),
                    eval_ep3_return: eval_res.as_ref().map(|e| e.ep3_return),
                    eval_best_ever: best_ever_eval,
                    within_life_gain: eval_res.as_ref().map(|e| e.within_life_gain),
                    memory_ablation_gain: if do_ablation {
                        eval_res.as_ref().map(|e| e.memory_ablation_gain)
                    } else {
                        None
                    },
                    closed_loop_gain: if do_ablation {
                        eval_res.as_ref().map(|e| e.closed_loop_gain)
                    } else {
                        None
                    },
                    field_routing_gain: if do_ablation {
                        eval_res.as_ref().map(|e| e.field_routing_gain)
                    } else {
                        None
                    },
                };
                if let Ok(line) = serde_json::to_string(&row) {
                    let _ = writeln!(f, "{line}");
                }
            }

            if !no_tb && rep.generation > 0 && rep.generation % 50 == 0 {
                let _ = fs::write(
                    out_dir.join("latest_genome.json"),
                    serde_json::to_string(&rep.best_center_genome).unwrap_or_default(),
                );
            }

            if do_eval || rep.generation % log_every == 0 {
                if let Some(ref ev) = eval_res {
                    let abl_str = if do_ablation {
                        format!(
                            " | abl closed {:+.0} field {:+.0} mem {:+.0}",
                            last_closed_loop, last_field_gain, last_mem_gain
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "gen {:4} ({:6.1}M, {:4.1}m) | EVAL {:+7.1} (best {:+7.1}, ep1 {:+.0}->{:+.0}) | Δ50g {:+6.0} ({:+.0}/m) | isl [{:+.0}..{:+.0}] | {:.2}M SPS ({:.2}s/g){}",
                        rep.generation,
                        (rep.total_env_steps as f64) / 1e6,
                        wall_secs / 60.0,
                        ev.mean_return,
                        best_ever_eval,
                        ev.ep1_return,
                        ev.ep3_return,
                        delta_50g,
                        gain_per_min,
                        rep.worst_center_ret,
                        rep.best_center_ret,
                        avg_sps / 1e6,
                        sec_per_gen,
                        abl_str,
                    );
                } else {
                    println!(
                        "gen {:4} ({:6.1}M, {:4.1}m) | train ctr {:+7.1} (pop_best {:+7.1}, med {:+6.1}) | isl [{:+.0}..{:+.0}] | {:.2}M SPS ({:.2}s/g)",
                        rep.generation,
                        (rep.total_env_steps as f64) / 1e6,
                        wall_secs / 60.0,
                        rep.best_center_ret,
                        rep.pop_best_ret,
                        rep.pop_median_ret,
                        rep.worst_center_ret,
                        rep.best_center_ret,
                        avg_sps / 1e6,
                        sec_per_gen,
                    );
                }
            }
        },
    );

    if !no_tb {
        let _ = fs::write(
            out_dir.join("final_genome.json"),
            serde_json::to_string(&final_best).unwrap_or_default(),
        );
    }
    println!(
        "DONE in {:.1}s | best_ever_held_out_eval = {:+.1} (at gen {})",
        t_start.elapsed().as_secs_f64(),
        best_ever_eval,
        best_ever_gen
    );
}
