//! Evolutionary loop: score (efficiency) → rank → parent sample → birth.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use rand::Rng;
use rayon::prelude::*;
use serde::Serialize;

use crate::checkpoint::{
    build_val_preview, ChemSnapshot, RunCheckpoints, ValSnapshot, VAL_PREVIEW_CPS,
};
use crate::chem::profile_dynamic;
use crate::config::{Config, Selection};
use crate::data::{BitSlice, ByteStream};
use crate::eval::{evaluate_pop, evaluate_pop_cases};
use crate::fitness::{
    baseline_report, baseline_report_windowed, score_genome_windowed_full, AgentScore,
    BaselineReport,
};
use crate::genome::{crossover, init_population};
use crate::rng::stream_rng;
use crate::tb::TbLogger;

use super::analytics::{aggregate_births, birth_delta, probe_population};
use super::lexicase::LexicaseSampler;
use super::select::{rank_indices, realized_effective_n, ParentSampler, RankSampler};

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
    /// Best raw bpb − position-wise bit-marginal oracle (selection quality; <0 beats prior).
    pub gap_best_vs_pos_marg_train: f64,
    pub median_gap_vs_pos_marg_train: f64,
    pub pos_marginal_train_bpb: f64,
    pub pos_marginal_val_bpb: f64,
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
    /// Mean harness background mutation events per birth.
    pub birth_mean_mutation_events: f64,
    pub birth_content_before: f64,
    pub birth_content_after: f64,
    /// Mean cells the genome-level operators changed — the parent's own
    /// chemistry, plus crossover on the births where it fired. This is the
    /// quantity Eigen's error threshold bounds; `content_*` (mean |Δ|)
    /// conflates how many cells moved with how far, and hid a lethal mutation
    /// load for that reason.
    pub birth_cells_before: f64,
    /// Mean cells changed after the harness background.
    pub birth_cells_after: f64,
    /// Mean length change the genome-level operators made, in rungs
    /// (`log2(child/parent)`). Signed, so a drift shows its direction.
    pub birth_length_before: f64,
    /// The same after the harness length channel had its roll.
    pub birth_length_after: f64,
    /// Fraction of births that took a harness length step.
    pub birth_frac_length_step: f64,
    /// Mean fraction of its offered instructions the parent's replication
    /// program actually executed (1.0 = walked the whole phase).
    pub birth_chem_insn_frac: f64,
    /// Fraction of births whose replication phase stopped early because it
    /// could not afford the next word.
    ///
    /// Separates "the chemistry copied faithfully and changed nothing" from
    /// "the chemistry ran out of compute", which `birth_cells_before` alone
    /// reports identically. A rising number means replicators are reaching for
    /// tile ops they cannot pay for.
    pub birth_frac_chem_exhausted: f64,
    /// Train window start, as a **codepoint** index into the rotating pool.
    /// Windows snap to codepoint starts so `BitSlice::as_str` stays valid for the
    /// categorical baselines; the organism still reads only bits.
    pub train_offset_cp: usize,
    /// Rank scheme: reproductive-weight decay length **in ranks**. Lexicase:
    /// number of cases. Constant by construction in both — if this moves, the
    /// config changed, not the population.
    pub select_rank_tau: f64,
    /// Genomes with nonzero reproductive weight (the gate, or all of them under
    /// lexicase).
    pub select_pool: usize,
    /// Design-time effective parent count (rank) / distinct behaviour count
    /// (lexicase). See [`select_effective_n_realized`] for the comparable number.
    pub select_effective_n: f64,
    /// `exp(H)` over the generation's *actual* parent draws. `None` on the
    /// generation a run stops on, which never reaches birth.
    ///
    /// The one selection statistic worth watching. Its collapse to ~2 under the
    /// old score softmax is what this run's selection scheme exists to prevent,
    /// and it is measured the same way whichever scheme is running.
    pub select_effective_n_realized: Option<f64>,
    pub prog_mean_eff_len: Option<f64>,
    /// Mean cells read before ever written — the parameter-count complexity
    /// readout. See [`crate::pop::analytics::ProgramStats::mean_params`].
    pub prog_mean_params: Option<f64>,
    /// Executed ops that changed nothing because their destination dangled.
    pub prog_mean_null_frac: Option<f64>,
    /// Executed ops with at least one dangling operand — the measured price of
    /// position-independent addressing.
    pub prog_mean_dangling_frac: Option<f64>,
    /// Mean emission length in stream bits — the one decision the compute rent
    /// prices directly, and the readout for whether the population found byte
    /// alignment. See [`crate::pop::analytics::ProgramStats::mean_emit_bits`].
    pub prog_mean_emit_bits: Option<f64>,
    /// Mean sensor reach in stream bits.
    pub prog_mean_sensor_bits: Option<f64>,
    /// Gen-best emission length in stream bits.
    pub prog_best_emit_bits: Option<f64>,
    /// Fraction of the sample emitting a whole number of bytes per step.
    pub prog_frac_byte_aligned_emit: Option<f64>,
    pub prog_best_motor: Option<f64>,
    pub prog_frac_copy_at_predict: Option<f64>,
    pub prog_frac_sensor_to_motor_lerp: Option<f64>,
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
            .select_nth_unstable_by(mid, |a, b| {
                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
            })
            .1
    } else {
        // Need two central elements; select mid then scan left for max of lower half.
        values.select_nth_unstable_by(mid, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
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
    stream: &ByteStream,
    pool_n_cp: usize,
    val: BitSlice<'_>,
) -> anyhow::Result<EvolutionResult> {
    cfg.validate().map_err(|e| anyhow::anyhow!(e))?;

    let pool_n_cp = pool_n_cp.min(stream.n_cp());
    if pool_n_cp < 2 {
        anyhow::bail!("train pool too small: {pool_n_cp} codepoints");
    }
    let max_start = stream.max_window_start(pool_n_cp, cfg.train_bytes);
    let first_window = stream.slice_bytes_in_range(0, pool_n_cp, cfg.train_bytes);
    if first_window.is_empty() {
        anyhow::bail!(
            "could not form a train window of ~{} bytes",
            cfg.train_bytes
        );
    }

    let mut rng = stream_rng(cfg.seed, 0);
    let mut genomes = init_population(
        &mut rng,
        cfg.pop,
        cfg.n_init,
        cfg.seed_frac,
        cfg.seed_mut_sites,
    );

    // Same windowing as the organism, or the reference line is on a different
    // protocol from the thing it is a reference for.
    let baselines_val = baseline_report_windowed(&val, cfg.train_bytes, cfg.eps);
    let mut baselines_train = baseline_report(&first_window, cfg.eps);

    let metrics_path = cfg.metrics_jsonl.clone();
    let tb_dir = cfg
        .tb_logdir
        .clone()
        .unwrap_or_else(|| std::path::PathBuf::from(format!("runs/tb/seed{}", cfg.seed)));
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
        "bitlearn evolve: pop={} n_init={}..{} hard_ops={} mem_c={} device={:?} birth_threads={} pool_cps={} (raw bit stream, ports 1..={})",
        cfg.pop,
        cfg.n_min,
        cfg.n_max,
        cfg.hard_ops_budget,
        cfg.mem_coeff,
        cfg.device,
        cfg.birth_threads,
        pool_n_cp,
        crate::config::MOTOR_BITS_MAX,
    );
    match cfg.selection {
        Selection::Rank => eprintln!(
            "selection: rank  gate=top {:.0}% ({} agents)  rank_temp={} (τ_r={:.1} ranks, effective parents ≈ {:.0})  elite_clones={} (0=off)",
            100.0 * cfg.select_frac,
            gate_n,
            cfg.select_rank_temp,
            cfg.select_rank_temp * gate_n as f64,
            (std::f64::consts::E * cfg.select_rank_temp * gate_n as f64).min(gate_n as f64),
            elite_n,
        ),
        Selection::Lexicase => eprintln!(
            "selection: ε-lexicase  cases={} × {:?} ({} bits each)  eps=MAD×{}  no gate  elite_clones={} (0=off)",
            cfg.lexicase_cases,
            cfg.lexicase_case_mode,
            cfg.train_bits() / cfg.lexicase_cases.max(1),
            cfg.lexicase_eps_scale,
            elite_n,
        ),
    }
    eprintln!(
        "selection: rank by bpb + {:.3}·ln(1 + compute/budget); pos_bit_marginal is a reported reference line, not part of the score",
        cfg.efficiency_kappa
    );
    eprintln!(
        "baselines val: const={:.4} unigram={:.4} markov1={:.4} pos_marg={:.4} | train window ~{} utf8 bytes (rotating, codepoint-aligned)",
        baselines_val.constant_bpb,
        baselines_val.unigram_bpb,
        baselines_val.markov1_bpb,
        baselines_val.pos_marginal_bpb,
        cfg.train_bytes
    );
    // The two rungs above the byte-aligned emitter. `pos_marg` is where a
    // constant emitter lands once it is byte-aligned; these treat a byte as an
    // atom. On the raw bit substrate they are **reachable** — at an emission
    // width of one bit the sensor holds the true prefix, so the product over
    // steps telescopes into the exact joint and `cat_unigram` is just a
    // prefix→probability map. The gap is therefore a climb, not a ceiling; it
    // was a ceiling under the retired codepoint head. See
    // `fitness::baseline::categorical_bpb` and PLAN.md → *The ladder*.
    eprintln!(
        "ladder val: cat_unigram={:.4} cat_markov1={:.4} (in-sample; reachable at emit=1b via the chain rule — pos_marg - cat_unigram = {:.4} bpb still on the table. cat_markov1 is an optimistic bound: no escape mass, V^2 bigrams)",
        baselines_val.cat_unigram_bpb,
        baselines_val.cat_markov1_bpb,
        baselines_val.pos_marginal_bpb - baselines_val.cat_unigram_bpb,
    );
    if let Some(p) = &metrics_path {
        eprintln!("metrics jsonl → {} (optional)", p.display());
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let _ = std::fs::File::create(p)?;
    }

    if let Some(tb) = tb.as_mut() {
        let _ = tb.add_scalar(
            "baseline/constant_train_bpb",
            baselines_train.constant_bpb,
            0,
        );
        let _ = tb.add_scalar("baseline/unigram_train_bpb", baselines_train.unigram_bpb, 0);
        let _ = tb.add_scalar("baseline/markov1_train_bpb", baselines_train.markov1_bpb, 0);
        let _ = tb.add_scalar(
            "baseline/pos_marginal_train_bpb",
            baselines_train.pos_marginal_bpb,
            0,
        );
        let _ = tb.add_scalar("baseline/unigram_val_bpb", baselines_val.unigram_bpb, 0);
        let _ = tb.add_scalar("baseline/markov1_val_bpb", baselines_val.markov1_bpb, 0);
        let _ = tb.add_scalar(
            "baseline/pos_marginal_val_bpb",
            baselines_val.pos_marginal_bpb,
            0,
        );
        let _ = tb.add_scalar(
            "baseline/cat_unigram_val_bpb",
            baselines_val.cat_unigram_bpb,
            0,
        );
        let _ = tb.add_scalar(
            "baseline/cat_markov1_val_bpb",
            baselines_val.cat_markov1_bpb,
            0,
        );
        let _ = tb.add_scalar(
            "baseline/cat_unigram_train_bpb",
            baselines_train.cat_unigram_bpb,
            0,
        );
        let _ = tb.add_scalar("baseline/unigram_p1", baselines_train.unigram_p1, 0);
        let _ = tb.flush();
    }

    let mut last_entropy_before = 0.0f64;
    let mut last_entropy_after = 0.0f64;
    let mut last_mean_mut_events = 0.0f64;
    let mut last_content_before = 0.0f64;
    let mut last_content_after = 0.0f64;
    let mut last_cells_before = 0.0f64;
    let mut last_cells_after = 0.0f64;
    let mut last_length_before = 0.0f64;
    let mut last_length_after = 0.0f64;
    let mut last_frac_length_step = 0.0f64;
    let mut last_chem_insn_frac = 0.0f64;
    let mut last_frac_chem_exhausted = 0.0f64;
    let mut best_val_plateau = f64::INFINITY;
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
        // Cases are only produced when something will consume them; the rank
        // scheme pays nothing for lexicase being available.
        let n_cases = match cfg.selection {
            Selection::Rank => 0,
            Selection::Lexicase => cfg.lexicase_cases,
        };
        let eval = evaluate_pop_cases(&genomes, &train, cfg, n_cases, cfg.lexicase_case_mode)?;
        let agent_scores: Vec<AgentScore> = eval.scores;
        let eval_ms = t0.elapsed().as_millis();

        let scores: Vec<f64> = agent_scores.iter().map(|a| a.score).collect();
        let bpbs: Vec<f64> = agent_scores.iter().map(|a| a.bpb).collect();
        let gaps: Vec<f64> = agent_scores.iter().map(|a| a.gap_marg).collect();
        let ranked = rank_indices(&scores);
        let best_i = ranked[0];
        let best_score = scores[best_i];
        let best_bpb = bpbs[best_i];
        let best_gap_marg = gaps[best_i];
        // Once per gen, for metrics and for birth.
        let sampler = match cfg.selection {
            Selection::Rank => ParentSampler::Rank(RankSampler::new(
                &scores,
                &ranked,
                cfg.select_frac,
                cfg.select_rank_temp,
            )),
            Selection::Lexicase => {
                ParentSampler::Lexicase(LexicaseSampler::new(&eval.cases, cfg.lexicase_eps_scale))
            }
        };

        let mut sorted_bpb = bpbs.clone();
        let mut sorted_score = scores.clone();
        let mut sorted_gap = gaps.clone();
        let median_train_bpb = median_of(&mut sorted_bpb);
        let median_score = median_of(&mut sorted_score);
        let median_gap_marg = median_of(&mut sorted_gap);

        let mean_bpb = bpbs.iter().sum::<f64>() / bpbs.len() as f64;
        let mean_ops = agent_scores
            .iter()
            .map(|a| a.ops_executed as f64)
            .sum::<f64>()
            / agent_scores.len() as f64;
        let mean_len = genomes.iter().map(|g| g.len() as f64).sum::<f64>() / genomes.len() as f64;
        let max_len = genomes.iter().map(|g| g.len()).max().unwrap_or(0);
        let min_len = genomes.iter().map(|g| g.len()).min().unwrap_or(0);

        let do_val =
            cfg.val_every > 0 && (generation % cfg.val_every == 0 || generation + 1 == cfg.gens);
        let (best_val_bpb, best_val_score, val_ops) = if do_val {
            // Val is scored as consecutive train-length lives, not one long life:
            // the ops budget is a per-life total, so a 4×-longer life would run at
            // a 4×-smaller per-step share. See `score_genome_windowed_full`.
            let v = score_genome_windowed_full(
                &genomes[best_i],
                &val,
                cfg.train_bytes,
                cfg.ops_per_step,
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
                cfg.ops_per_step,
                cfg.hard_ops_budget,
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

        // Cheap chemistry census on train best (static density + short dynamic probe).
        // O(L/4) static + ≤CHEM_PROBE_BUDGET ops — negligible vs full pop eval.
        let chem = profile_dynamic(&genomes[best_i], &train);
        if let Some(c) = ckpt.as_ref() {
            let snap = ChemSnapshot {
                generation,
                train_bpb: best_bpb,
                train_score: best_score,
                chem: chem.clone(),
            };
            if let Err(e) = c.record_chem(&snap) {
                eprintln!("chem checkpoint write failed: {e}");
            }
        }
        if let Some(tb) = tb.as_mut() {
            log_chem_tb(tb, generation as i64, &chem);
        }

        if best_score < global_best_train_score {
            global_best_train_score = best_score;
            global_best_train_bpb = best_bpb;
            global_best_g = genomes[best_i].clone();
            if let Some(c) = ckpt.as_ref() {
                let _ = c.save_best_genome(&global_best_g);
            }
        }
        // Plateau on **held-out val bpb**, not on this generation's `best_score`.
        //
        // The train window rotates every generation, and its difficulty varies by
        // far more than any improvement worth detecting — sd ~0.81 bpb across
        // 4096-byte windows, against a whole learnable prize of ~0.11 (see
        // `examples/selection_snr.rs`). So a running minimum over `best_score` is
        // a running minimum over *window luck*: records arrive like records in an
        // iid sequence, roughly logarithmically, and the gap between them outgrows
        // any fixed patience regardless of what the population is doing.
        //
        // That is not hypothetical. `runs/full10k_v2` was configured for 10 000
        // generations and quit at 441, reporting best_score 7.33 — while the
        // do-nothing constant emitter scores ~5.87. It stopped 1.4 bpb short of
        // the trivial baseline because the window got harder, not because
        // anything converged.
        //
        // `val` is a fixed slice, so val-to-val comparisons are apples to apples.
        // Patience stays denominated in generations; only the *record* updates on
        // validation generations. With `val_every = 0` there is no held-out
        // number at all, so early stopping is simply off rather than falling back
        // to the statistic that does not work.
        if cfg.early_stop_patience > 0 && cfg.val_every > 0 {
            match best_val_bpb {
                Some(v) if v < best_val_plateau - cfg.early_stop_delta => {
                    best_val_plateau = v;
                    gens_without_improve = 0;
                }
                _ => gens_without_improve += 1,
            }
        }
        if let Some(v) = best_val_bpb {
            if v < global_best_val {
                global_best_val = v;
            }
            // Handful of val results: full val score + short predict preview on disk.
            if let Some(c) = ckpt.as_ref() {
                let preview = build_val_preview(
                    &genomes[best_i],
                    &val,
                    cfg.train_bytes,
                    cfg.ops_per_step,
                    cfg.eps,
                    cfg.hard_ops_budget,
                    VAL_PREVIEW_CPS,
                );
                let preview_bpb = preview.bpb;
                let ctx_sens = preview.context_sensitivity;
                let ctx_dep = preview.context_dependence;
                if let Some(t) = tb.as_mut() {
                    let _ =
                        t.add_scalar("fitness/context_sensitivity", ctx_sens, generation as i64);
                    if let Some(d) = ctx_dep {
                        let _ = t.add_scalar("fitness/context_dependence", d, generation as i64);
                    }
                }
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
                    preview_text: preview.text,
                    preview_heat: preview.heat,
                    preview_chars: preview.chars,
                    preview_bpb,
                    context_sensitivity: ctx_sens,
                    context_dependence: ctx_dep,
                    chem: Some(chem.clone()),
                };
                if let Err(e) = c.record_val(&snap) {
                    eprintln!("val checkpoint write failed: {e}");
                } else {
                    eprintln!(
                        "val snapshot gen {generation}: val_bpb={v:.4} preview_bpb={preview_bpb:.4} ctx_sens={ctx_sens:.3e} ctx_dep={}{} → {}",
                        ctx_dep.map(|d| format!("{d:.3e}")).unwrap_or_else(|| "n/a".into()),
                        match (ctx_sens == 0.0, ctx_dep) {
                            (true, Some(0.0)) => "  ⚠ CONSTANT MOTOR (emits one fixed prediction)",
                            (false, Some(0.0)) =>
                                "  ⚠ CLOCK (motor moves but never reads the sensor)",
                            _ => "",
                        },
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
            gap_best_vs_pos_marg_train: best_gap_marg,
            median_gap_vs_pos_marg_train: median_gap_marg,
            pos_marginal_train_bpb: baselines_train.pos_marginal_bpb,
            pos_marginal_val_bpb: baselines_val.pos_marginal_bpb,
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
            birth_mean_mutation_events: last_mean_mut_events,
            birth_content_before: last_content_before,
            birth_content_after: last_content_after,
            birth_cells_before: last_cells_before,
            birth_cells_after: last_cells_after,
            birth_length_before: last_length_before,
            birth_length_after: last_length_after,
            birth_frac_length_step: last_frac_length_step,
            birth_chem_insn_frac: last_chem_insn_frac,
            birth_frac_chem_exhausted: last_frac_chem_exhausted,
            train_offset_cp: off,
            select_rank_tau: sampler.intensity_readout(),
            select_pool: sampler.pool(),
            select_effective_n: sampler.effective_n(),
            // Patched in after birth, where the draws actually happen.
            select_effective_n_realized: None,
            prog_mean_eff_len: prog.as_ref().map(|p| p.mean_eff_prog_len),
            prog_mean_params: prog.as_ref().map(|p| p.mean_params),
            prog_mean_null_frac: prog.as_ref().map(|p| p.mean_null_frac),
            prog_mean_dangling_frac: prog.as_ref().map(|p| p.mean_dangling_frac),
            prog_mean_emit_bits: prog.as_ref().map(|p| p.mean_emit_bits),
            prog_mean_sensor_bits: prog.as_ref().map(|p| p.mean_sensor_bits),
            prog_best_emit_bits: prog.as_ref().map(|p| p.best_emit_bits),
            prog_frac_byte_aligned_emit: prog.as_ref().map(|p| p.frac_byte_aligned_emit),
            prog_best_motor: prog.as_ref().map(|p| p.best_motor),
            prog_frac_copy_at_predict: prog.as_ref().map(|p| p.frac_copy_at_predict),
            prog_frac_sensor_to_motor_lerp: prog.as_ref().map(|p| p.frac_sensor_to_motor_lerp),
            eval_ms,
            birth_ms: 0,
        };

        eprintln!(
            "gen {generation:4} score={:.4} bpb={:.4} gap_marg={:+.4} med_gap={:+.4} L={:.0}[{}..{}] cells={:.1}→{:.1} mut={:.2} dL={:.0}% chem={:.2}/{:.0}% off_cp={} eval_ms={} val={}",
            metrics.best_score,
            metrics.best_train_bpb,
            metrics.gap_best_vs_pos_marg_train,
            metrics.median_gap_vs_pos_marg_train,
            metrics.mean_genome_len,
            metrics.min_genome_len,
            metrics.max_genome_len,
            metrics.birth_cells_before,
            metrics.birth_cells_after,
            metrics.birth_mean_mutation_events,
            100.0 * metrics.birth_frac_length_step,
            metrics.birth_chem_insn_frac,
            100.0 * metrics.birth_frac_chem_exhausted,
            off,
            eval_ms,
            best_val_bpb
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "-".into()),
        );
        // Always log chem census for gen-best (cheap; presence vs use).
        eprintln!("  chem: {}", chem.summary_line());
        if let Some(p) = prog.as_ref() {
            // `eff_len` is the ratchet: `L` grows by duplication whether or not
            // the copy ever runs, so watching length alone cannot tell growth
            // from bloat. `dang` is the standing cost of position-independent
            // addressing; `null` is the part of it that is pure waste.
            eprintln!(
                "  prog: eff_len={:.1} params={:.1} dang={:.3} null={:.3} nop={:.3} jmp={:.3} cond={:.3}",
                p.mean_eff_prog_len,
                p.mean_params,
                p.mean_dangling_frac,
                p.mean_null_frac,
                p.mean_nop_frac,
                p.mean_jmp_frac,
                p.frac_sensor_to_motor_lerp,
            );
            // Emission length is what the compute rent charges for and what
            // byte alignment lives in, so it belongs on the same line as the
            // structure readouts rather than in TensorBoard alone.
            eprintln!(
                "  port: emit={:.2}b (best {:.0}b, {:.1}% byte-aligned) sensor={:.2}b",
                p.mean_emit_bits,
                p.best_emit_bits,
                100.0 * p.frac_byte_aligned_emit,
                p.mean_sensor_bits,
            );
        }

        // Both the JSONL row and the TB scalars are deferred until after birth,
        // so each generation is written exactly once with its birth-side fields
        // filled in. The two paths that break out of the loop before birth write
        // theirs on the way out.
        history.push(metrics);

        if cfg.early_stop_patience > 0
            && cfg.val_every > 0
            && gens_without_improve >= cfg.early_stop_patience
        {
            eprintln!(
                "early stop at gen {generation}: no held-out val_bpb improve ≥ {} for {} gens \
                 (best val_bpb={:.6}, best train bpb={:.6})",
                cfg.early_stop_delta,
                cfg.early_stop_patience,
                best_val_plateau,
                global_best_train_bpb
            );
            stopped_early = true;
            if let (Some(path), Some(last)) = (&metrics_path, history.last()) {
                append_metrics(path, last)?;
            }
            if let (Some(tb), Some(last)) = (tb.as_mut(), history.last()) {
                log_gen_tb(tb, generation as i64, last);
                let _ = tb.flush();
            }
            break;
        }

        if generation + 1 == cfg.gens {
            // Final gen: no birth — flush gen metrics now.
            if let (Some(path), Some(last)) = (&metrics_path, history.last()) {
                append_metrics(path, last)?;
            }
            if let (Some(tb), Some(last)) = (tb.as_mut(), history.last()) {
                log_gen_tb(tb, generation as i64, last);
                let _ = tb.flush();
            }
            break;
        }

        // --- Birth ---
        let t_birth = Instant::now();
        let n_children = cfg.pop - elite_n;
        let parent_pairs = sampler.sample_pairs(&mut rng, &ranked, n_children);
        let eff_n_realized = realized_effective_n(&parent_pairs, cfg.pop);

        let seed = cfg.seed;
        let gen_u = generation as u64;
        let crossover_p = cfg.crossover_p;
        let birth_pool = birth_thread_pool(cfg.birth_threads);

        let birth_results = birth_pool.install(|| {
            parent_pairs
                .par_iter()
                .enumerate()
                .map(|(child_id, &(pa, pb))| {
                    let mut crng = stream_rng(seed, 1_000_000 + gen_u * 10_000 + child_id as u64);
                    let parent = &genomes[pa];
                    // Crossover splices **between** the organism's chemistry and
                    // the harness background, so every birth gets exactly one
                    // dose of each channel. Running the whole birth and then
                    // topping it up again gave crossover children two content
                    // doses and (before that was patched) two length rolls —
                    // 25% of the population living under different physics from
                    // the rest. Ordering matters too: a dose applied before the
                    // transplant is partly overwritten by it, so the harness
                    // goes last.
                    let (mut child, chem) =
                        crate::genome::replicate_chemistry(&mut crng, parent, cfg);
                    if crossover_p > 0.0 && crng.gen_bool(crossover_p) {
                        child = crossover(&mut crng, &child, &genomes[pb], 1.0);
                    }
                    let before = crate::genome::pair_distance(parent, &child);
                    let mut estats = crate::genome::apply_residual_entropy(
                        &mut crng,
                        &mut child,
                        parent,
                        cfg.mutation_physics(),
                        cfg.n_min,
                        cfg.n_max,
                        before,
                    );
                    estats.chem = chem;
                    // Clamps *before* `finalize_zygote`: it stamps `LEN_IDX`
                    // from `child.len()`, so trimming afterwards would leave the
                    // cell describing a length the tape no longer has. Both are
                    // belt-and-braces — chemistry clamps through
                    // `decode_length`, crossover keeps `parent_a`'s length, and
                    // `length_step` refuses steps outside the band — so neither
                    // is expected to fire.
                    if child.len() > cfg.n_max {
                        child.truncate(cfg.n_max);
                    }
                    while child.len() < cfg.n_min {
                        child.push(0.5);
                    }
                    crate::genome::finalize_zygote(&mut child);
                    let delta = birth_delta(parent, &child, estats.length_edit);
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
        let mut sum_cellb = 0.0;
        let mut sum_cella = 0.0;
        let mut sum_events = 0.0;
        let mut n_lstep = 0usize;
        let mut sum_chem_frac = 0.0;
        let mut n_chem_exhausted = 0usize;
        for (child, delta, estats) in birth_results {
            birth_samples.push(delta);
            sum_before += estats.change_before_topup;
            sum_after += estats.change_after_topup;
            sum_cb += estats.content_before;
            sum_ca += estats.content_after;
            sum_cellb += estats.cells_before as f64;
            sum_cella += estats.cells_after as f64;
            sum_lb += estats.length_before;
            sum_la += estats.length_after;
            sum_events += estats.mutation_events as f64;
            if estats.length_step_applied {
                n_lstep += 1;
            }
            if estats.chem.requested > 0 {
                sum_chem_frac += estats.chem.insns as f64 / estats.chem.requested as f64;
            }
            if estats.chem.exhausted {
                n_chem_exhausted += 1;
            }
            next.push(child);
        }
        let nc = n_children.max(1) as f64;
        last_entropy_before = sum_before / nc;
        last_entropy_after = sum_after / nc;
        last_mean_mut_events = sum_events / nc;
        last_content_before = sum_cb / nc;
        last_content_after = sum_ca / nc;
        last_cells_before = sum_cellb / nc;
        last_cells_after = sum_cella / nc;
        last_length_before = sum_lb / nc;
        last_length_after = sum_la / nc;
        last_frac_length_step = n_lstep as f64 / nc;
        last_chem_insn_frac = sum_chem_frac / nc;
        last_frac_chem_exhausted = n_chem_exhausted as f64 / nc;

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
            last.birth_mean_mutation_events = last_mean_mut_events;
            last.birth_content_before = last_content_before;
            last.birth_content_after = last_content_after;
            last.birth_cells_before = last_cells_before;
            last.birth_cells_after = last_cells_after;
            last.birth_length_before = last_length_before;
            last.birth_length_after = last_length_after;
            last.birth_frac_length_step = last_frac_length_step;
            last.birth_chem_insn_frac = last_chem_insn_frac;
            last.birth_frac_chem_exhausted = last_frac_chem_exhausted;
            last.select_effective_n_realized = Some(eff_n_realized);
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
            let _ = tb.add_scalar(
                "birth/mean_mutation_rate",
                last.birth_mean_mutation_rate,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/frac_identical",
                last.birth_frac_identical,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/entropy_before",
                last.birth_entropy_before,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/entropy_after",
                last.birth_entropy_after,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/mean_mutation_events",
                last.birth_mean_mutation_events,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/content_before",
                last.birth_content_before,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/content_after",
                last.birth_content_after,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/cells_before",
                last.birth_cells_before,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/cells_after",
                last.birth_cells_after,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/length_log2_before",
                last.birth_length_before,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/length_log2_after",
                last.birth_length_after,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/frac_length_step",
                last.birth_frac_length_step,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/chem_insn_frac",
                last.birth_chem_insn_frac,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/frac_chem_exhausted",
                last.birth_frac_chem_exhausted,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "data/train_offset_cp",
                last.train_offset_cp as f64,
                generation as i64,
            );
            let _ = tb.flush();
        }

        genomes = next;
    }

    let final_val = score_genome_windowed_full(
        &global_best_g,
        &val,
        cfg.train_bytes,
        cfg.ops_per_step,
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

fn log_chem_tb(tb: &mut TbLogger, step: i64, chem: &crate::chem::ChemProfile) {
    let _ = tb.add_scalar("chem/static_non_nop_frac", chem.static_non_nop_frac, step);
    let _ = tb.add_scalar(
        "chem/block_mac_cost_frac",
        chem.dynamic_block_mac_cost_frac,
        step,
    );
    let _ = tb.add_scalar(
        "chem/block_mac_optimal_fires",
        chem.block_mac_optimal_fires as f64,
        step,
    );
    let _ = tb.add_scalar(
        "chem/block_mac_suboptimal_fires",
        chem.block_mac_suboptimal_fires as f64,
        step,
    );
    let dyn_total: u64 = chem.dynamic_counts.iter().sum();
    let _ = tb.add_scalar("chem/dynamic_ops", dyn_total as f64, step);
    for (i, &c) in chem.dynamic_counts.iter().enumerate() {
        // Keep the named bins (scalar 0..7 and block_mac at 15) even at zero;
        // drop only the genuinely reserved ones.
        if c == 0 && (8..15).contains(&i) {
            continue;
        }
        let name = chem.opcode_names.get(i).map(|s| s.as_str()).unwrap_or("?");
        let _ = tb.add_scalar(&format!("chem/dyn/{name}"), c as f64, step);
    }
    for (i, &c) in chem
        .static_counts
        .iter()
        .enumerate()
        .filter(|(i, _)| !(8..15).contains(i))
    {
        let name = chem.opcode_names.get(i).map(|s| s.as_str()).unwrap_or("?");
        let _ = tb.add_scalar(&format!("chem/static/{name}"), c as f64, step);
    }
}

fn log_gen_tb(tb: &mut TbLogger, step: i64, m: &GenMetrics) {
    let pairs: Vec<(&str, f64)> = vec![
        ("fitness/best_score", m.best_score),
        ("fitness/best_train_bpb", m.best_train_bpb),
        ("fitness/median_train_bpb", m.median_train_bpb),
        ("fitness/mean_train_bpb", m.mean_train_bpb),
        ("fitness/median_score", m.median_score),
        (
            "fitness/gap_best_vs_unigram_train",
            m.gap_best_vs_unigram_train,
        ),
        (
            "fitness/gap_best_vs_markov1_train",
            m.gap_best_vs_markov1_train,
        ),
        (
            "fitness/gap_best_vs_pos_marg_train",
            m.gap_best_vs_pos_marg_train,
        ),
        (
            "fitness/median_gap_vs_pos_marg_train",
            m.median_gap_vs_pos_marg_train,
        ),
        ("compute/best_ops", m.best_ops as f64),
        ("compute/mean_ops", m.mean_ops),
        ("compute/best_compute", m.best_compute),
        ("genome/mean_len", m.mean_genome_len),
        ("genome/max_len", m.max_genome_len as f64),
        ("genome/min_len", m.min_genome_len as f64),
        ("wall/eval_ms", m.eval_ms as f64),
        ("baseline/unigram_train_bpb", m.unigram_train_bpb),
        ("baseline/markov1_train_bpb", m.markov1_train_bpb),
        ("baseline/pos_marginal_train_bpb", m.pos_marginal_train_bpb),
        ("baseline/pos_marginal_val_bpb", m.pos_marginal_val_bpb),
        ("select/rank_tau", m.select_rank_tau),
        ("select/pool", m.select_pool as f64),
        ("select/effective_n", m.select_effective_n),
    ];
    for (tag, v) in pairs {
        let _ = tb.add_scalar(tag, v, step);
    }
    if let Some(v) = m.select_effective_n_realized {
        let _ = tb.add_scalar("select/effective_n_realized", v, step);
    }
    if let Some(v) = m.best_val_bpb {
        let _ = tb.add_scalar("fitness/best_val_bpb", v, step);
    }
    if let Some(v) = m.best_val_score {
        let _ = tb.add_scalar("fitness/best_val_score", v, step);
    }
    // Every optional program metric, not just the first one: these exist to
    // make a stalled run interpretable, and a metric that never reaches
    // TensorBoard cannot do that.
    for (tag, v) in [
        ("program/mean_eff_len", m.prog_mean_eff_len),
        ("program/mean_params", m.prog_mean_params),
        ("program/mean_null_frac", m.prog_mean_null_frac),
        ("program/mean_dangling_frac", m.prog_mean_dangling_frac),
        ("program/mean_emit_bits", m.prog_mean_emit_bits),
        ("program/mean_sensor_bits", m.prog_mean_sensor_bits),
        ("program/best_emit_bits", m.prog_best_emit_bits),
        (
            "program/frac_byte_aligned_emit",
            m.prog_frac_byte_aligned_emit,
        ),
        ("program/best_motor", m.prog_best_motor),
        ("program/frac_copy_at_predict", m.prog_frac_copy_at_predict),
        (
            "program/frac_sensor_to_motor_lerp",
            m.prog_frac_sensor_to_motor_lerp,
        ),
    ] {
        if let Some(v) = v {
            let _ = tb.add_scalar(tag, v, step);
        }
    }
    // Caller flushes once after birth tags (or immediately if no birth this gen).
}

/// Kept for tests that only need bpb vectors.
pub fn evaluate_pop_bpb_only(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> Vec<f64> {
    evaluate_pop(genomes, stream, cfg)
        .unwrap_or_default()
        .into_iter()
        .map(|a| a.bpb)
        .collect()
}
