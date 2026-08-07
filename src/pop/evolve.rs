//! Evolutionary loop: score (efficiency) → rank → V-MPO parent sample → birth.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use rand::Rng;
use rayon::prelude::*;
use serde::Serialize;

use crate::checkpoint::{
    build_val_preview, RunCheckpoints, ValSnapshot, VAL_PREVIEW_CPS,
};
use crate::config::Config;
use crate::data::{CpSlice, CpStream};
use crate::eval::evaluate_pop;
use crate::fitness::{baseline_report, score_genome_full, AgentScore, BaselineReport};
use crate::genome::{crossover, init_population, replicate_with_stats};
use crate::rng::stream_rng;
use crate::tb::TbLogger;

use super::analytics::{aggregate_births, birth_delta, probe_population};
use super::select::{rank_indices, select_parents, RankExpSampler};

#[derive(Debug, Clone, Serialize)]
pub struct GenMetrics {
    pub generation: usize,
    pub best_score: f64,
    pub best_train_bpb: f64,
    pub median_train_bpb: f64,
    pub mean_train_bpb: f64,
    pub median_score: f64,
    pub best_val_bpb: Option<f64>,
    pub best_val_score: Option<f64>,
    pub gap_best_vs_unigram_train: f64,
    pub gap_best_vs_markov1_train: f64,
    pub constant_train_bpb: f64,
    pub unigram_train_bpb: f64,
    pub markov1_train_bpb: f64,
    pub unigram_val_bpb: f64,
    pub markov1_val_bpb: f64,
    pub unigram_p1: f64,
    pub best_ops: usize,
    pub mean_ops: f64,
    pub best_compute: f64,
    pub mean_genome_len: f64,
    pub max_genome_len: usize,
    pub min_genome_len: usize,
    pub birth_mean_mutation_rate: f64,
    pub birth_mean_l1_frac: f64,
    pub birth_frac_identical: f64,
    pub birth_mean_motor_drift: f64,
    pub birth_n: usize,
    pub birth_entropy_before: f64,
    pub birth_entropy_after: f64,
    pub birth_frac_residual: f64,
    pub birth_content_before: f64,
    pub birth_content_after: f64,
    pub birth_length_before: f64,
    pub birth_length_after: f64,
    pub birth_frac_content_residual: f64,
    pub birth_frac_length_residual: f64,
    /// Train window start codepoint offset (rotating).
    pub train_offset_bits: usize,
    /// Softmax τ inside the V-MPO gate (score units) this gen.
    pub select_temperature: f64,
    /// Hard gate size (top-k).
    pub select_pool: usize,
    /// Effective parent count exp(H) under gated softmax weights.
    pub select_effective_n: f64,
    pub prog_mean_eff_len: Option<f64>,
    pub prog_best_motor: Option<f64>,
    pub prog_frac_copy_at_predict: Option<f64>,
    pub eval_ms: u128,
    pub birth_ms: u128,
}

#[derive(Debug, Clone)]
pub struct EvolutionResult {
    pub best_genome: Vec<f32>,
    pub best_train_bpb: f64,
    pub best_train_score: f64,
    pub best_val_bpb: f64,
    pub history: Vec<GenMetrics>,
    pub baselines_train: BaselineReport,
    pub baselines_val: BaselineReport,
    pub metrics_jsonl: Option<std::path::PathBuf>,
    pub tb_logdir: Option<std::path::PathBuf>,
}

fn median_of(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::INFINITY;
    }
    let n = values.len();
    let mid = n / 2;
    if n % 2 == 1 {
        *values
            .select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .1
    } else {
        // Need two central elements; select mid then scan left for max of lower half.
        values.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let hi = values[mid];
        let lo = values[..mid]
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

/// Process-wide birth Rayon pool (avoids ThreadPoolBuilder every gen).
fn birth_thread_pool(n_threads: usize) -> &'static rayon::ThreadPool {
    use std::sync::OnceLock;
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads.max(1))
            .thread_name(|i| format!("bitlearn-birth-{i}"))
            .build()
            .expect("birth rayon pool")
    })
}

fn append_metrics(path: &Path, m: &GenMetrics) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    serde_json::to_writer(&mut f, m)?;
    f.write_all(b"\n")?;
    Ok(())
}

/// `stream`: full corpus codepoint stream.
/// `pool_n_cp`: first this many codepoints are the rotating train pool.
/// `val`: fixed held-out validation slice (usually the tail of `stream`).
pub fn evolve(
    cfg: &Config,
    stream: &CpStream,
    pool_n_cp: usize,
    val: CpSlice<'_>,
) -> anyhow::Result<EvolutionResult> {
    cfg.validate().map_err(|e| anyhow::anyhow!(e))?;

    let pool_n_cp = pool_n_cp.min(stream.n_cp());
    if pool_n_cp < 2 {
        anyhow::bail!("train pool too small: {pool_n_cp} codepoints");
    }
    let max_start = stream.max_window_start(pool_n_cp, cfg.train_bytes);
    let first_window = stream.slice_bytes_in_range(0, pool_n_cp, cfg.train_bytes);
    if first_window.n_cp < 1 {
        anyhow::bail!("could not form a train window of ~{} bytes", cfg.train_bytes);
    }

    let mut rng = stream_rng(cfg.seed, 0);
    let mut genomes = init_population(
        &mut rng,
        cfg.pop,
        cfg.n_init,
        cfg.seed_frac,
        cfg.seed_mut_sites,
    );

    let baselines_val = baseline_report(&val, cfg.eps);
    let mut baselines_train = baseline_report(&first_window, cfg.eps);

    let metrics_path = cfg.metrics_jsonl.clone();
    let tb_dir = cfg.tb_logdir.clone().unwrap_or_else(|| {
        std::path::PathBuf::from(format!("runs/tb/seed{}", cfg.seed))
    });
    let ckpt = match RunCheckpoints::from_tb_logdir(&tb_dir) {
        Ok(c) => {
            eprintln!(
                "checkpoints → {} (best_genome.json, last_gen_best.json, val_*.json)",
                c.run_dir.display()
            );
            Some(c)
        }
        Err(e) => {
            eprintln!("checkpoint dir failed ({e}); continuing without disk checkpoints");
            None
        }
    };
    let mut tb = match TbLogger::create(&tb_dir) {
        Ok(w) => {
            eprintln!("tensorboard logdir → {}", tb_dir.display());
            Some(w)
        }
        Err(e) => {
            eprintln!("tensorboard open failed ({e}); continuing without TB");
            None
        }
    };

    let mut history = Vec::with_capacity(cfg.gens);
    let mut global_best_g = genomes[0].clone();
    let mut global_best_train_bpb = f64::INFINITY;
    let mut global_best_train_score = f64::INFINITY;
    let mut global_best_val = f64::INFINITY;

    let mut last_birth = aggregate_births(&[]);
    let elite_n = cfg.elite.min(cfg.pop);
    let gate_n = cfg.parent_pool_size();

    eprintln!(
        "bitlearn evolve: pop={} n_init={}..{} hard_ops={} mem_c={} device={:?} birth_threads={} pool_cps={} (codepoint patches K_MAX={})",
        cfg.pop,
        cfg.n_min,
        cfg.n_max,
        cfg.hard_ops_budget,
        cfg.mem_coeff,
        cfg.device,
        cfg.birth_threads,
        pool_n_cp,
        crate::config::K_MAX,
    );
    eprintln!(
        "selection: V-MPO-style  gate=top {:.0}% ({} agents)  softmax_temp_frac={}  elite_clones={} (0=off)",
        100.0 * cfg.select_frac,
        gate_n,
        cfg.select_temp,
        elite_n,
    );
    eprintln!(
        "baselines val: const={:.4} unigram={:.4} markov1={:.4} | train window ~{} utf8 bytes (rotating, codepoint-aligned)",
        baselines_val.constant_bpb,
        baselines_val.unigram_bpb,
        baselines_val.markov1_bpb,
        cfg.train_bytes
    );
    if let Some(p) = &metrics_path {
        eprintln!("metrics jsonl → {} (optional)", p.display());
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let _ = std::fs::File::create(p)?;
    }

    if let Some(tb) = tb.as_mut() {
        let _ = tb.add_scalar("baseline/constant_train_bpb", baselines_train.constant_bpb, 0);
        let _ = tb.add_scalar("baseline/unigram_train_bpb", baselines_train.unigram_bpb, 0);
        let _ = tb.add_scalar("baseline/markov1_train_bpb", baselines_train.markov1_bpb, 0);
        let _ = tb.add_scalar("baseline/unigram_val_bpb", baselines_val.unigram_bpb, 0);
        let _ = tb.add_scalar("baseline/markov1_val_bpb", baselines_val.markov1_bpb, 0);
        let _ = tb.add_scalar("baseline/unigram_p1", baselines_train.unigram_p1, 0);
        let _ = tb.flush();
    }

    let mut last_entropy_before = 0.0f64;
    let mut last_entropy_after = 0.0f64;
    let mut last_frac_residual = 0.0f64;
    let mut last_content_before = 0.0f64;
    let mut last_content_after = 0.0f64;
    let mut last_length_before = 0.0f64;
    let mut last_length_after = 0.0f64;
    let mut last_frac_content_res = 0.0f64;
    let mut last_frac_length_res = 0.0f64;
    let mut best_score_plateau = f64::INFINITY;
    let mut gens_without_improve = 0usize;
    let mut stopped_early = false;

    for generation in 0..cfg.gens {
        let off = if max_start == 0 {
            0
        } else {
            rng.gen_range(0..=max_start)
        };
        let train = stream.slice_bytes_in_range(off, pool_n_cp, cfg.train_bytes);
        baselines_train = baseline_report(&train, cfg.eps);

        let t0 = Instant::now();
        let agent_scores: Vec<AgentScore> = evaluate_pop(&genomes, &train, cfg)?;
        let eval_ms = t0.elapsed().as_millis();

        let scores: Vec<f64> = agent_scores.iter().map(|a| a.score).collect();
        let bpbs: Vec<f64> = agent_scores.iter().map(|a| a.bpb).collect();
        let ranked = rank_indices(&scores);
        let best_i = ranked[0];
        let best_score = scores[best_i];
        let best_bpb = bpbs[best_i];
        // V-MPO: hard top gate + score softmax inside. Once per gen for metrics + birth.
        let sampler = RankExpSampler::vmpo(&scores, &ranked, cfg.select_frac, cfg.select_temp);

        let mut sorted_bpb = bpbs.clone();
        let mut sorted_score = scores.clone();
        let median_train_bpb = median_of(&mut sorted_bpb);
        let median_score = median_of(&mut sorted_score);

        let mean_bpb = bpbs.iter().sum::<f64>() / bpbs.len() as f64;
        let mean_ops =
            agent_scores.iter().map(|a| a.ops_executed as f64).sum::<f64>() / agent_scores.len() as f64;
        let mean_len =
            genomes.iter().map(|g| g.len() as f64).sum::<f64>() / genomes.len() as f64;
        let max_len = genomes.iter().map(|g| g.len()).max().unwrap_or(0);
        let min_len = genomes.iter().map(|g| g.len()).min().unwrap_or(0);

        let do_val = cfg.val_every > 0
            && (generation % cfg.val_every == 0 || generation + 1 == cfg.gens);
        let (best_val_bpb, best_val_score, val_ops) = if do_val {
            let v = score_genome_full(
                &genomes[best_i],
                &val,
                cfg.ops_per_bit,
                cfg.eps,
                cfg.hard_ops_budget,
                cfg.mem_coeff,
                cfg.efficiency_kappa,
            );
            (Some(v.bpb), Some(v.score), v.ops_executed)
        } else {
            (None, None, 0usize)
        };

        let do_analytics = cfg.analytics_every > 0
            && (generation % cfg.analytics_every == 0 || generation + 1 == cfg.gens);
        let prog = if do_analytics {
            Some(probe_population(
                &genomes,
                &train,
                cfg.ops_per_bit,
                best_i,
                cfg.analytics_sample.min(cfg.pop),
                &mut rng,
            ))
        } else {
            None
        };

        // Always checkpoint this generation's train champion (cheap overwrite).
        if let Some(c) = ckpt.as_ref() {
            let _ = c.save_gen_best(&genomes[best_i]);
        }

        if best_score < global_best_train_score {
            global_best_train_score = best_score;
            global_best_train_bpb = best_bpb;
            global_best_g = genomes[best_i].clone();
            if let Some(c) = ckpt.as_ref() {
                let _ = c.save_best_genome(&global_best_g);
            }
        }
        if cfg.early_stop_patience > 0 {
            if best_score < best_score_plateau - cfg.early_stop_delta {
                best_score_plateau = best_score;
                gens_without_improve = 0;
            } else {
                gens_without_improve += 1;
            }
        }
        if let Some(v) = best_val_bpb {
            if v < global_best_val {
                global_best_val = v;
            }
            // Handful of val results: full val score + short predict preview on disk.
            if let Some(c) = ckpt.as_ref() {
                let (_pst, text, heat, chars, preview_bpb) = build_val_preview(
                    &genomes[best_i],
                    &val,
                    cfg.ops_per_bit,
                    cfg.eps,
                    cfg.hard_ops_budget,
                    VAL_PREVIEW_CPS,
                );
                let snap = ValSnapshot {
                    generation,
                    genome_len: genomes[best_i].len(),
                    train_bpb: best_bpb,
                    train_score: best_score,
                    val_bpb: v,
                    val_score: best_val_score.unwrap_or(f64::INFINITY),
                    val_ops,
                    unigram_val_bpb: baselines_val.unigram_bpb,
                    gap_vs_unigram: v - baselines_val.unigram_bpb,
                    preview_text: text,
                    preview_heat: heat,
                    preview_chars: chars,
                    preview_bpb,
                };
                if let Err(e) = c.record_val(&snap) {
                    eprintln!("val checkpoint write failed: {e}");
                } else {
                    eprintln!(
                        "val snapshot gen {generation}: val_bpb={v:.4} preview_bpb={preview_bpb:.4} → {}",
                        c.val_latest_path().display()
                    );
                }
            }
        }

        let metrics = GenMetrics {
            generation,
            best_score,
            best_train_bpb: best_bpb,
            median_train_bpb,
            mean_train_bpb: mean_bpb,
            median_score,
            best_val_bpb,
            best_val_score,
            gap_best_vs_unigram_train: best_bpb - baselines_train.unigram_bpb,
            gap_best_vs_markov1_train: best_bpb - baselines_train.markov1_bpb,
            constant_train_bpb: baselines_train.constant_bpb,
            unigram_train_bpb: baselines_train.unigram_bpb,
            markov1_train_bpb: baselines_train.markov1_bpb,
            unigram_val_bpb: baselines_val.unigram_bpb,
            markov1_val_bpb: baselines_val.markov1_bpb,
            unigram_p1: baselines_train.unigram_p1,
            best_ops: agent_scores[best_i].ops_executed,
            mean_ops,
            best_compute: agent_scores[best_i].compute,
            mean_genome_len: mean_len,
            max_genome_len: max_len,
            min_genome_len: min_len,
            birth_mean_mutation_rate: last_birth.mean_mutation_rate,
            birth_mean_l1_frac: last_birth.mean_l1_frac,
            birth_frac_identical: last_birth.frac_identical,
            birth_mean_motor_drift: last_birth.mean_motor_drift,
            birth_n: last_birth.n_births,
            birth_entropy_before: last_entropy_before,
            birth_entropy_after: last_entropy_after,
            birth_frac_residual: last_frac_residual,
            birth_content_before: last_content_before,
            birth_content_after: last_content_after,
            birth_length_before: last_length_before,
            birth_length_after: last_length_after,
            birth_frac_content_residual: last_frac_content_res,
            birth_frac_length_residual: last_frac_length_res,
            train_offset_bits: off,
            select_temperature: sampler.temperature,
            select_pool: sampler.pool,
            select_effective_n: sampler.effective_n,
            prog_mean_eff_len: prog.as_ref().map(|p| p.mean_eff_prog_len),
            prog_best_motor: prog.as_ref().map(|p| p.best_motor),
            prog_frac_copy_at_predict: prog.as_ref().map(|p| p.frac_copy_at_predict),
            eval_ms,
            birth_ms: 0,
        };

        eprintln!(
            "gen {generation:4} score={:.4} bpb={:.4} med={:.4} L={:.0}[{}..{}] gap_uni={:+.4} HΔ={:.3}→{:.3} res={:.0}% off_cp={} eval_ms={} val={}",
            metrics.best_score,
            metrics.best_train_bpb,
            metrics.median_train_bpb,
            metrics.mean_genome_len,
            metrics.min_genome_len,
            metrics.max_genome_len,
            metrics.gap_best_vs_unigram_train,
            metrics.birth_entropy_before,
            metrics.birth_entropy_after,
            100.0 * metrics.birth_frac_residual,
            off,
            eval_ms,
            best_val_bpb
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "-".into()),
        );

        if let Some(path) = &metrics_path {
            append_metrics(path, &metrics)?;
        }
        // TB gen scalars deferred until after birth so we flush once per gen.
        history.push(metrics);

        if cfg.early_stop_patience > 0 && gens_without_improve >= cfg.early_stop_patience {
            eprintln!(
                "early stop at gen {generation}: no best_score improve ≥ {} for {} gens (best_score={:.6} bpb={:.6})",
                cfg.early_stop_delta,
                cfg.early_stop_patience,
                global_best_train_score,
                global_best_train_bpb
            );
            stopped_early = true;
            if let (Some(tb), Some(last)) = (tb.as_mut(), history.last()) {
                log_gen_tb(tb, generation as i64, last);
                let _ = tb.flush();
            }
            break;
        }

        if generation + 1 == cfg.gens {
            // Final gen: no birth — flush TB gen metrics now.
            if let (Some(tb), Some(last)) = (tb.as_mut(), history.last()) {
                log_gen_tb(tb, generation as i64, last);
                let _ = tb.flush();
            }
            break;
        }

        // --- Birth ---
        let t_birth = Instant::now();
        let n_children = cfg.pop - elite_n;
        let mut parent_pairs: Vec<(usize, usize)> = Vec::with_capacity(n_children);
        for _ in 0..n_children {
            parent_pairs.push(select_parents(&mut rng, &ranked, &sampler));
        }

        let seed = cfg.seed;
        let gen_u = generation as u64;
        let crossover_p = cfg.crossover_p;
        let birth_pool = birth_thread_pool(cfg.birth_threads);

        let birth_results = birth_pool.install(|| {
            parent_pairs
                .par_iter()
                .enumerate()
                .map(|(child_id, &(pa, pb))| {
                    let mut crng =
                        stream_rng(seed, 1_000_000 + gen_u * 10_000 + child_id as u64);
                    let parent = &genomes[pa];
                    let (mut child, estats) = replicate_with_stats(&mut crng, parent, cfg);
                    if crossover_p > 0.0 && crng.gen_bool(crossover_p) {
                        child = crossover(&mut crng, &child, &genomes[pb], 1.0);
                        let before = crate::genome::pair_distance(parent, &child);
                        let _ = crate::genome::apply_residual_entropy(
                            &mut crng,
                            &mut child,
                            parent,
                            cfg.birth_entropy_target,
                            cfg.birth_length_entropy_target,
                            cfg.n_min,
                            cfg.n_max,
                            cfg.birth_length_step_words,
                            before,
                        );
                        crate::genome::finalize_zygote(&mut child, cfg.n_min, cfg.n_max);
                    }
                    if child.len() > cfg.n_max {
                        child.truncate(cfg.n_max);
                    }
                    while child.len() < cfg.n_min {
                        child.push(0.5);
                    }
                    let delta = birth_delta(parent, &child);
                    (child, delta, estats)
                })
                .collect::<Vec<_>>()
        });

        let mut next = Vec::with_capacity(cfg.pop);
        for e in 0..elite_n {
            next.push(genomes[ranked[e]].clone());
        }
        let mut birth_samples = Vec::with_capacity(n_children);
        let mut sum_before = 0.0;
        let mut sum_after = 0.0;
        let mut sum_cb = 0.0;
        let mut sum_ca = 0.0;
        let mut sum_lb = 0.0;
        let mut sum_la = 0.0;
        let mut n_res = 0usize;
        let mut n_cres = 0usize;
        let mut n_lres = 0usize;
        for (child, delta, estats) in birth_results {
            birth_samples.push(delta);
            sum_before += estats.change_before_topup;
            sum_after += estats.change_after_topup;
            sum_cb += estats.content_before;
            sum_ca += estats.content_after;
            sum_lb += estats.length_before;
            sum_la += estats.length_after;
            if estats.residual_applied {
                n_res += 1;
            }
            if estats.content_residual_applied {
                n_cres += 1;
            }
            if estats.length_residual_applied {
                n_lres += 1;
            }
            next.push(child);
        }
        let nc = n_children.max(1) as f64;
        last_entropy_before = sum_before / nc;
        last_entropy_after = sum_after / nc;
        last_frac_residual = n_res as f64 / nc;
        last_content_before = sum_cb / nc;
        last_content_after = sum_ca / nc;
        last_length_before = sum_lb / nc;
        last_length_after = sum_la / nc;
        last_frac_content_res = n_cres as f64 / nc;
        last_frac_length_res = n_lres as f64 / nc;

        let birth_ms = t_birth.elapsed().as_millis();
        last_birth = aggregate_births(&birth_samples);
        if let Some(last) = history.last_mut() {
            last.birth_ms = birth_ms;
            last.birth_mean_mutation_rate = last_birth.mean_mutation_rate;
            last.birth_mean_l1_frac = last_birth.mean_l1_frac;
            last.birth_frac_identical = last_birth.frac_identical;
            last.birth_mean_motor_drift = last_birth.mean_motor_drift;
            last.birth_n = last_birth.n_births;
            last.birth_entropy_before = last_entropy_before;
            last.birth_entropy_after = last_entropy_after;
            last.birth_frac_residual = last_frac_residual;
            last.birth_content_before = last_content_before;
            last.birth_content_after = last_content_after;
            last.birth_length_before = last_length_before;
            last.birth_length_after = last_length_after;
            last.birth_frac_content_residual = last_frac_content_res;
            last.birth_frac_length_residual = last_frac_length_res;
        }
        if let Some(path) = &metrics_path {
            if let Some(last) = history.last() {
                append_metrics(path, last)?;
            }
        }
        if let (Some(tb), Some(last)) = (tb.as_mut(), history.last()) {
            // Single TB write+flush per gen (gen metrics + birth wall times).
            log_gen_tb(tb, generation as i64, last);
            let _ = tb.add_scalar("wall/birth_ms", last.birth_ms as f64, generation as i64);
            let _ = tb.add_scalar("birth/mean_mutation_rate", last.birth_mean_mutation_rate, generation as i64);
            let _ = tb.add_scalar("birth/frac_identical", last.birth_frac_identical, generation as i64);
            let _ = tb.add_scalar("birth/entropy_before", last.birth_entropy_before, generation as i64);
            let _ = tb.add_scalar("birth/entropy_after", last.birth_entropy_after, generation as i64);
            let _ = tb.add_scalar("birth/frac_residual", last.birth_frac_residual, generation as i64);
            let _ = tb.add_scalar("birth/content_before", last.birth_content_before, generation as i64);
            let _ = tb.add_scalar("birth/content_after", last.birth_content_after, generation as i64);
            let _ = tb.add_scalar("birth/length_before", last.birth_length_before, generation as i64);
            let _ = tb.add_scalar("birth/length_after", last.birth_length_after, generation as i64);
            let _ = tb.add_scalar("birth/frac_content_residual", last.birth_frac_content_residual, generation as i64);
            let _ = tb.add_scalar("birth/frac_length_residual", last.birth_frac_length_residual, generation as i64);
            let _ = tb.add_scalar("data/train_offset_cp", last.train_offset_bits as f64, generation as i64);
            let _ = tb.flush();
        }

        genomes = next;
    }

    let final_val = score_genome_full(
        &global_best_g,
        &val,
        cfg.ops_per_bit,
        cfg.eps,
        cfg.hard_ops_budget,
        cfg.mem_coeff,
        cfg.efficiency_kappa,
    );
    if final_val.bpb < global_best_val {
        global_best_val = final_val.bpb;
    }

    if stopped_early {
        eprintln!("stopped_early=true gens_run={}", history.len());
    }

    Ok(EvolutionResult {
        best_genome: global_best_g,
        best_train_bpb: global_best_train_bpb,
        best_train_score: global_best_train_score,
        best_val_bpb: global_best_val,
        history,
        baselines_train,
        baselines_val,
        metrics_jsonl: metrics_path,
        tb_logdir: Some(tb_dir),
    })
}

fn log_gen_tb(tb: &mut TbLogger, step: i64, m: &GenMetrics) {
    let pairs: Vec<(&str, f64)> = vec![
        ("fitness/best_score", m.best_score),
        ("fitness/best_train_bpb", m.best_train_bpb),
        ("fitness/median_train_bpb", m.median_train_bpb),
        ("fitness/mean_train_bpb", m.mean_train_bpb),
        ("fitness/median_score", m.median_score),
        ("fitness/gap_best_vs_unigram_train", m.gap_best_vs_unigram_train),
        ("fitness/gap_best_vs_markov1_train", m.gap_best_vs_markov1_train),
        ("compute/best_ops", m.best_ops as f64),
        ("compute/mean_ops", m.mean_ops),
        ("compute/best_compute", m.best_compute),
        ("genome/mean_len", m.mean_genome_len),
        ("genome/max_len", m.max_genome_len as f64),
        ("genome/min_len", m.min_genome_len as f64),
        ("wall/eval_ms", m.eval_ms as f64),
        ("baseline/unigram_train_bpb", m.unigram_train_bpb),
        ("baseline/markov1_train_bpb", m.markov1_train_bpb),
        ("select/temperature", m.select_temperature),
        ("select/pool", m.select_pool as f64),
        ("select/effective_n", m.select_effective_n),
    ];
    for (tag, v) in pairs {
        let _ = tb.add_scalar(tag, v, step);
    }
    if let Some(v) = m.best_val_bpb {
        let _ = tb.add_scalar("fitness/best_val_bpb", v, step);
    }
    if let Some(v) = m.best_val_score {
        let _ = tb.add_scalar("fitness/best_val_score", v, step);
    }
    if let Some(v) = m.prog_mean_eff_len {
        let _ = tb.add_scalar("program/mean_eff_len", v, step);
    }
    // Caller flushes once after birth tags (or immediately if no birth this gen).
}

/// Kept for tests that only need bpb vectors.
pub fn evaluate_pop_bpb_only(genomes: &[Vec<f32>], stream: &CpSlice<'_>, cfg: &Config) -> Vec<f64> {
    evaluate_pop(genomes, stream, cfg)
        .unwrap_or_default()
        .into_iter()
        .map(|a| a.bpb)
        .collect()
}
