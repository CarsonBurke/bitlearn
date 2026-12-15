//! Evolutionary loop: score (efficiency) → rank → parent sample → birth.

use std::time::Instant;

use rand::Rng;
use rayon::prelude::*;

use crate::checkpoint::{
    build_val_preview, config_identity, corpus_identity, load_latest_recovery,
    truncate_jsonl_at_generation, CarriedAggregates, ChemSnapshot, RecoveryManager, RecoveryState,
    RecoveryTerminal, RunCheckpoints, ValSnapshot, RECOVERY_SCHEMA, VAL_PREVIEW_CPS,
};
use crate::chem::profile_dynamic;
use crate::config::{Config, Selection};
use crate::data::{BitSlice, ByteStream};
use crate::eval::{evaluate_pop, evaluate_pop_cross_byte_l1};
use crate::fitness::{
    baseline_report, baseline_report_windowed, score_genome_windowed_full, AgentScore,
    BaselineReport,
};
use crate::genome::init_population_with_chain_shares;
use crate::rng::stream_rng;
use crate::tb::TbLogger;

use super::analytics::{aggregate_births, birth_delta, probe_population};
use super::archive::Archive;
use super::metrics::{append_metrics, log_chem_tb, log_gen_tb, GenMetrics};
use super::select::{rank_indices, realized_effective_n, RankSampler};

#[derive(Debug, Clone)]
pub struct EvolutionResult {
    /// The champion: best **held-out val bpb** among each generation's charged
    /// score winner and raw-bpb winner (falls back to best train score when
    /// `val_every == 0`). Screening both is load-bearing: a low-bpb organism
    /// paying for more computation must not be invisible to the metric the run
    /// reports, especially when QD intentionally preserves such niches.
    pub best_genome: Vec<f32>,
    /// Best single-window train bpb any generation winner posted — a record
    /// over rotating windows, quotable only as such.
    pub best_train_bpb: f64,
    pub best_train_score: f64,
    /// The champion's held-out val bpb. Because the champion is *chosen* by
    /// this same running minimum, the number carries the usual model-selection
    /// bias against the fixed val slice (~2000 candidate selections at
    /// `val_every = 5` over 10k gens); a generalization claim needs a third,
    /// untouched split.
    pub best_val_bpb: f64,
    pub history: Vec<GenMetrics>,
    pub baselines_train: BaselineReport,
    pub baselines_val: BaselineReport,
    pub metrics_jsonl: Option<std::path::PathBuf>,
    pub tb_logdir: Option<std::path::PathBuf>,
    /// Canonical event-driven champion artifact, when persistence is enabled.
    pub best_genome_path: Option<std::path::PathBuf>,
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

/// `stream`: full corpus codepoint stream.
/// Bytes of train pool the reference tapes are fitted on. Big enough that the
/// 255-node tree is well estimated, small enough to cost nothing at startup.
const REFERENCE_FIT_BYTES: usize = 65536;

/// Hand-built reference organisms, scored on the run's own held-out slice under
/// the run's own economy.
///
/// These exist so TensorBoard draws the **targets on the champion's own axes**.
/// The analytic `baseline/*` scalars are harness models — nothing on the tape
/// substrate has to be able to reach them — whereas these are real genomes that
/// were built, run through the same scorer, and (for the chain tape) verified
/// cell-by-cell against their fitted conditionals. A run whose `fitness/best_val_bpb`
/// sits above `reference/chain_rule_val_bpb` is not "converging", it is parked
/// below something a hand build already reached, and that should be visible
/// without going and reading PLAN.md.
///
/// Fitted on the head of the **train** pool and scored on val, which is the same
/// protocol the champion is keyed on. Measured once — they are static tapes, so
/// re-scoring them every val pass would buy nothing — and re-logged at each val
/// step so the line spans the run instead of being a single dot at step 0.
#[derive(Debug, Clone, Copy)]
struct ReferenceLines {
    /// Constructed corpus-blind previous-byte-low5 online learner.
    low5_val: Option<(f64, f64)>,
    /// Corpus-blind online learner used by the strongest default seed species.
    adaptive_val_bpb: f64,
    adaptive_val_score: f64,
    /// The adaptive seed after activating its one-cell lag-8 residual bridge.
    bridge_val_bpb: f64,
    bridge_val_score: f64,
    /// Corpus-free cross-byte positive control, never included in seed mix.
    lag8_val_bpb: f64,
    lag8_val_score: f64,
    /// `genome::reference::chain_rule_unigram`: the order-0 byte categorical.
    chain_val_bpb: f64,
    chain_val_score: f64,
    /// `genome::reference::marginal_emitter`: the do-nothing line, in tape form.
    /// The plateau's whole family scores here.
    marginal_val_bpb: f64,
}

impl ReferenceLines {
    fn measure(cfg: &Config, stream: &ByteStream, pool_n_cp: usize, val: &BitSlice<'_>) -> Self {
        use crate::genome::reference::{chain_rule_unigram, marginal_emitter, ChainFit, Lag1Fit};

        let fit_win = stream.slice_bytes_in_range(0, pool_n_cp, REFERENCE_FIT_BYTES);
        let score = |g: &[f32]| {
            score_genome_windowed_full(
                g,
                val,
                cfg.train_bytes,
                cfg.ops_per_step,
                cfg.eps,
                cfg.hard_ops_budget,
                cfg.mem_coeff,
                cfg.efficiency_kappa,
            )
        };
        let chain = score(&chain_rule_unigram(
            cfg.n_init,
            &ChainFit::from_window(&fit_win),
        ));
        let adaptive = score(&crate::genome::online_chain_scaffold(cfg.n_init, 0.04));
        let low5 = (cfg.n_max >= crate::genome::CROSS_BYTE_CHAIN_MIN_LEN).then(|| {
            score(&crate::genome::cross_byte_chain_scaffold(
                cfg.n_init.max(crate::genome::CROSS_BYTE_CHAIN_MIN_LEN),
                0.12,
            ))
        });
        let mut bridge = crate::genome::online_chain_bridge_scaffold(cfg.n_init, 0.04, 0.008);
        bridge[crate::genome::ONLINE_CHAIN_LAG8_BRIDGE] =
            crate::chem::encode_opcode(crate::chem::Opcode::Lerp);
        let bridge = score(&bridge);
        let lag8 = score(&crate::genome::lag8_chain_reference(cfg.n_init, 0.04));
        let flat = score(&marginal_emitter(
            cfg.n_init,
            &Lag1Fit::from_window(&fit_win),
        ));
        Self {
            low5_val: low5.map(|s| (s.bpb, s.score)),
            adaptive_val_bpb: adaptive.bpb,
            adaptive_val_score: adaptive.score,
            bridge_val_bpb: bridge.bpb,
            bridge_val_score: bridge.score,
            lag8_val_bpb: lag8.bpb,
            lag8_val_score: lag8.score,
            chain_val_bpb: chain.bpb,
            chain_val_score: chain.score,
            marginal_val_bpb: flat.bpb,
        }
    }

    fn log(&self, tb: &mut TbLogger, step: i64) {
        if let Some((bpb, score)) = self.low5_val {
            let _ = tb.add_scalar("reference/cross_byte_low5_val_bpb", bpb, step);
            let _ = tb.add_scalar("reference/cross_byte_low5_val_score", score, step);
        }
        let _ = tb.add_scalar(
            "reference/adaptive_chain_val_bpb",
            self.adaptive_val_bpb,
            step,
        );
        let _ = tb.add_scalar(
            "reference/adaptive_chain_val_score",
            self.adaptive_val_score,
            step,
        );
        let _ = tb.add_scalar(
            "reference/adaptive_chain_lag8_bridge_val_bpb",
            self.bridge_val_bpb,
            step,
        );
        let _ = tb.add_scalar(
            "reference/adaptive_chain_lag8_bridge_val_score",
            self.bridge_val_score,
            step,
        );
        let _ = tb.add_scalar("reference/lag8_chain_val_bpb", self.lag8_val_bpb, step);
        let _ = tb.add_scalar("reference/lag8_chain_val_score", self.lag8_val_score, step);
        let _ = tb.add_scalar("reference/chain_rule_val_bpb", self.chain_val_bpb, step);
        let _ = tb.add_scalar("reference/chain_rule_val_score", self.chain_val_score, step);
        let _ = tb.add_scalar(
            "reference/marginal_emitter_val_bpb",
            self.marginal_val_bpb,
            step,
        );
    }
}

/// `pool_n_cp`: first this many codepoints are the rotating train pool.
/// `val`: fixed held-out validation slice (usually the tail of `stream`).
pub fn evolve(
    cfg: &Config,
    stream: &ByteStream,
    pool_n_cp: usize,
    val: BitSlice<'_>,
) -> anyhow::Result<EvolutionResult> {
    anyhow::ensure!(
        !cfg.thin_io,
        "thin I/O experiments use emergence::runner; legacy evolution diagnostics assume native I/O"
    );
    // `hard_ops_budget = 0` derives from the share and window; everything
    // below — validation included, so a derived budget faces the same bounds
    // as an explicit one — sees only the resolved number.
    let cfg = &{
        let mut c = cfg.clone();
        c.resolve_hard_ops_budget();
        // QD's paired causal descriptor must use one backend throughout. Keep
        // Auto's fallback decision out of the two-life comparison; explicit
        // CUDA already refuses to fall back.
        if c.selection == Selection::Qd && c.device == crate::config::Device::Auto {
            c.device = if crate::eval::cuda_available() {
                crate::config::Device::Cuda
            } else {
                crate::config::Device::Cpu
            };
            eprintln!("qd: resolved --device auto to {:?}", c.device);
        }
        c
    };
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
    let mut genomes = if cfg.resume.is_some() {
        Vec::new()
    } else {
        init_population_with_chain_shares(
            &mut rng,
            cfg.pop,
            cfg.n_init,
            cfg.seed_frac,
            cfg.chain_seed_share,
            cfg.chain_bridge_seed_share,
            cfg.chain_low5_seed_share,
            cfg.seed_mut_sites,
        )
    };

    // Same windowing as the organism, or the reference line is on a different
    // protocol from the thing it is a reference for.
    let baselines_val = baseline_report_windowed(&val, cfg.train_bytes, cfg.eps);
    let mut baselines_train = baseline_report(&first_window, cfg.eps);
    let references = ReferenceLines::measure(cfg, stream, pool_n_cp, &val);

    let metrics_path = cfg.metrics_jsonl.clone();
    let tb_dir = cfg
        .tb_logdir
        .clone()
        .unwrap_or_else(|| std::path::PathBuf::from(format!("runs/seed{}/tb", cfg.seed)));
    let config_id = config_identity(cfg)?;
    let corpus_id = corpus_identity(stream, pool_n_cp, &val);
    let ckpt = if cfg.checkpoint_every_secs == 0 && cfg.resume.is_none() {
        None
    } else {
        match RunCheckpoints::from_tb_logdir(&tb_dir, cfg.resume.as_deref()) {
            Ok(c) => {
                eprintln!(
                    "run artifacts → {} (best_genome.json; recovery A/B every {}s)",
                    c.run_dir.display(),
                    cfg.checkpoint_every_secs
                );
                Some(c)
            }
            Err(e) => {
                eprintln!("checkpoint dir failed ({e}); continuing without disk checkpoints");
                None
            }
        }
    };
    let mut loaded_recovery = if let Some(resume) = cfg.resume.as_deref() {
        let loaded = load_latest_recovery(resume, config_id, corpus_id)
            .map_err(|e| anyhow::anyhow!("resume {}: {e}", resume.display()))?;
        if loaded.state.terminal == RecoveryTerminal::EarlyStop {
            anyhow::bail!("recovery is a completed early-stop run");
        }
        if loaded.state.next_generation >= cfg.gens {
            anyhow::bail!(
                "recovery already completed generation {}; --gens must be larger",
                loaded.state.next_generation.saturating_sub(1)
            );
        }
        if let Some(c) = ckpt.as_ref() {
            c.prepare_resume_histories(loaded.state.next_generation)?;
            c.ensure_best_genome(&loaded.state.global_best_genome)?;
        }
        if let Some(path) = metrics_path.as_deref() {
            truncate_jsonl_at_generation(path, loaded.state.next_generation)?;
        }
        Some(loaded)
    } else {
        None
    };
    let recovery_sequence = loaded_recovery.as_ref().map_or(0, |loaded| loaded.sequence);
    let mut recovery = ckpt.as_ref().map(|c| {
        RecoveryManager::start(
            c.run_dir.clone(),
            cfg.checkpoint_every_secs,
            recovery_sequence,
        )
    });
    let mut start_generation = 0usize;
    let mut resume_archive = Vec::new();
    if let Some(loaded) = loaded_recovery.as_mut() {
        start_generation = loaded.state.next_generation;
        genomes = std::mem::take(&mut loaded.state.population);
        resume_archive = std::mem::take(&mut loaded.state.archive_genomes);
        rng = stream_rng(loaded.state.rng_seed, loaded.state.rng_stream);
        rng.set_word_pos(loaded.state.rng_word_pos);
        eprintln!(
            "resumed exact boundary at generation {} from recovery sequence {}",
            start_generation, loaded.sequence
        );
    }
    let mut tb = match TbLogger::create(&tb_dir, start_generation as i64) {
        Ok(w) => {
            eprintln!("tensorboard logdir → {}", tb_dir.display());
            Some(w)
        }
        Err(e) => {
            eprintln!("tensorboard open failed ({e}); continuing without TB");
            None
        }
    };

    let mut history = loaded_recovery
        .as_mut()
        .map(|loaded| std::mem::take(&mut loaded.state.history))
        .unwrap_or_else(|| Vec::with_capacity(cfg.gens));
    // The champion is keyed on **held-out val bpb** whenever validation runs at
    // all. Keying it on train `best_score` is the early-stop mistake in genome
    // form: the train window rotates, so a running minimum over it is a running
    // minimum over window luck, and the champion freezes on whichever
    // generation drew the easiest window (gen 0 always validates, so the val
    // record is never empty here). Only with `val_every == 0` — no held-out
    // number at all — does the train score key the champion.
    let champion_on_val = cfg.val_every > 0;
    // Until the first finite val reading lands, the train record keeps a
    // provisional champion even under `champion_on_val` — otherwise a val slice
    // that never yields a finite bpb (an empty slice passed by a library
    // caller) would silently return an unranked gen-0 genome.
    let mut have_val_champion = loaded_recovery
        .as_ref()
        .is_some_and(|loaded| loaded.state.have_val_champion);
    let mut global_best_g = loaded_recovery
        .as_mut()
        .map(|loaded| std::mem::take(&mut loaded.state.global_best_genome))
        .unwrap_or_else(|| genomes[0].clone());
    let mut global_best_train_bpb = loaded_recovery
        .as_ref()
        .map_or(f64::INFINITY, |loaded| loaded.state.global_best_train_bpb);
    let mut global_best_train_score = loaded_recovery
        .as_ref()
        .map_or(f64::INFINITY, |loaded| loaded.state.global_best_train_score);
    let mut global_best_val = loaded_recovery
        .as_ref()
        .map_or(f64::INFINITY, |loaded| loaded.state.global_best_val_bpb);

    let mut last_birth = loaded_recovery
        .as_ref()
        .map(|loaded| loaded.state.carried.last_birth.clone())
        .unwrap_or_else(|| aggregate_births(&[]));
    let elite_n = cfg.elite.min(cfg.pop);
    let gate_n = cfg.parent_pool_size();

    let qd = cfg.selection == Selection::Qd;
    // Fixed causal probe for the QD cross-byte descriptor. The same organism
    // and bytes are evaluated normally and with lag-8-and-older sensor history
    // replaced by the absent marker. The newest truth is preserved so online
    // updates remain identical, as are byte phase and the current-byte prefix;
    // only causal use of older cross-byte history can move the descriptor.
    const QD_PROBE_BYTES: usize = 1024;
    let qd_probe = stream.slice_bytes_in_range(0, pool_n_cp, QD_PROBE_BYTES);
    let mut archive = Archive::new();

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
    eprintln!(
        "seeds: {:.0}% handcrafted; {:.0}% of those adaptive chain; {:.1}% of chain seeds low5 architecture; {:.0}% typed lag-8 bridge control",
        100.0 * cfg.seed_frac,
        100.0 * cfg.chain_seed_share,
        100.0 * cfg.chain_low5_seed_share,
        100.0 * cfg.chain_bridge_seed_share,
    );
    eprintln!(
        "selection: rank  exploit=top {:.0}% ({} agents)  rank_temp={} (τ_r={:.1} ranks, exploit effective parents ≈ {:.0})  full-support explore={:.1}% of births  elite_clones={} (0=off)",
        100.0 * cfg.select_frac,
        gate_n,
        cfg.select_rank_temp,
        cfg.select_rank_temp * gate_n as f64,
        (std::f64::consts::E * cfg.select_rank_temp * gate_n as f64).min(gate_n as f64),
        100.0 * cfg.select_explore_frac,
        elite_n,
    );
    eprintln!(
        "selection: rank by bpb + {:.3}·ln(1 + compute/budget) + description_bits/scored_bytes; pos_bit_marginal is a reported reference line, not part of the score",
        cfg.efficiency_kappa
    );
    if qd {
        eprintln!(
            "selection: qd (MAP-Elites) — parents uniform over occupied behaviour cells \
             (emit × causal-lag8 ctx × desc, {} grid; normal/ablated probe {}B at cp 0); \
             systematic rank exploration is ignored; the rank lines above describe diagnostics only",
            crate::pop::archive::GRID_CELLS,
            qd_probe.n_bytes(),
        );
    }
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
    // The reachable targets, as tapes rather than harness models: a run that
    // ends above the chain-rule line lost to a hand build, and a run that ends
    // at the marginal line is in the plateau family.
    if let Some((bpb, score)) = references.low5_val {
        eprintln!(
            "reference cross_byte_low5={bpb:.4} bpb (charged {score:.4}, corpus-blind architecture) → TB `reference/cross_byte_low5_*`"
        );
    }
    eprintln!(
        "reference tapes on val (fitted ones use {REFERENCE_FIT_BYTES} B of train pool): \
         adaptive_chain={:.4} bpb (charged {:.4}, corpus-blind) · \
         one_cell_lag8={:.4} bpb (charged {:.4}) · \
         lag8_chain={:.4} bpb (charged {:.4}, corpus-blind positive control) · \
         chain_rule={:.4} bpb (charged {:.4}) · marginal_emitter={:.4} bpb → TB `reference/*`",
        references.adaptive_val_bpb,
        references.adaptive_val_score,
        references.bridge_val_bpb,
        references.bridge_val_score,
        references.lag8_val_bpb,
        references.lag8_val_score,
        references.chain_val_bpb,
        references.chain_val_score,
        references.marginal_val_bpb,
    );
    if let Some(p) = &metrics_path {
        eprintln!("metrics jsonl → {} (optional)", p.display());
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if cfg.resume.is_none() {
            let _ = std::fs::File::create(p)?;
        }
    }

    if let Some(tb) = tb.as_mut() {
        let _ = tb.add_scalar(
            "baseline/constant_train_bpb",
            baselines_train.constant_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/unigram_train_bpb",
            baselines_train.unigram_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/markov1_train_bpb",
            baselines_train.markov1_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/pos_marginal_train_bpb",
            baselines_train.pos_marginal_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/unigram_val_bpb",
            baselines_val.unigram_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/markov1_val_bpb",
            baselines_val.markov1_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/pos_marginal_val_bpb",
            baselines_val.pos_marginal_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/cat_unigram_val_bpb",
            baselines_val.cat_unigram_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/cat_markov1_val_bpb",
            baselines_val.cat_markov1_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/cat_unigram_train_bpb",
            baselines_train.cat_unigram_bpb,
            start_generation as i64,
        );
        let _ = tb.add_scalar(
            "baseline/unigram_p1",
            baselines_train.unigram_p1,
            start_generation as i64,
        );
        references.log(tb, start_generation as i64);
        let _ = tb.flush();
    }

    let carried = loaded_recovery
        .as_ref()
        .map(|loaded| loaded.state.carried.clone())
        .unwrap_or_default();
    let mut last_entropy_before = carried.entropy_before;
    let mut last_entropy_after = carried.entropy_after;
    let mut last_mean_mut_events = carried.mean_mutation_events;
    let mut last_content_before = carried.content_before;
    let mut last_content_after = carried.content_after;
    let mut last_cells_before = carried.cells_before;
    let mut last_cells_after = carried.cells_after;
    let mut last_length_before = carried.length_before;
    let mut last_length_after = carried.length_after;
    let mut last_frac_length_step = carried.frac_length_step;
    let mut last_chem_insn_frac = carried.chem_insn_frac;
    let mut last_frac_chem_exhausted = carried.frac_chem_exhausted;
    let mut last_expressed_frac = carried.expressed_frac;
    let mut last_expressed_n = carried.expressed_n;
    let mut last_cells_before_top = carried.cells_before_top_decile;
    let mut best_val_plateau = loaded_recovery
        .as_ref()
        .map_or(f64::INFINITY, |loaded| loaded.state.best_val_plateau);
    let mut gens_without_improve = loaded_recovery
        .as_ref()
        .map_or(0, |loaded| loaded.state.gens_without_improve);
    let mut stopped_early = false;
    let mut latest_chem: Option<ChemSnapshot> = None;
    let mut latest_val: Option<ValSnapshot> = None;

    for generation in start_generation..cfg.gens {
        let off = if max_start == 0 {
            0
        } else {
            rng.gen_range(0..=max_start)
        };
        let train = stream.slice_bytes_in_range(off, pool_n_cp, cfg.train_bytes);
        baselines_train = baseline_report(&train, cfg.eps);

        // qd: last generation's elites join the candidate batch, so every
        // cell's incumbent is re-scored on the *same* window its challengers
        // see. An archive that kept stale scores would fill with window luck —
        // the window's difficulty swings by more than most real improvements —
        // so record-vs-challenger comparisons must be same-window. `genomes`
        // is reset to the pop-sized child cohort at the bottom of the loop, so
        // the batch grows by at most one archive (≤ `GRID_CELLS`).
        if qd {
            if resume_archive.is_empty() {
                genomes.extend(archive.genomes().cloned());
            } else {
                genomes.append(&mut resume_archive);
            }
        }

        let t0 = Instant::now();
        let agent_scores: Vec<AgentScore> = evaluate_pop(&genomes, &train, cfg)?;

        // QD context descriptor: prediction change under causal removal of
        // lag-8-and-older sensor history on the same fixed bytes. The newest
        // truth remains available at byte boundaries so the intervention does
        // not perturb a history-independent online update.
        let qd_ctx: Option<Vec<f64>> = if qd {
            Some(evaluate_pop_cross_byte_l1(&genomes, &qd_probe, cfg)?)
        } else {
            None
        };
        let eval_ms = t0.elapsed().as_millis();
        if let Some(ctx) = &qd_ctx {
            archive.rebuild(&agent_scores, ctx, &genomes);
        }

        let scores: Vec<f64> = agent_scores.iter().map(|a| a.score).collect();
        let bpbs: Vec<f64> = agent_scores.iter().map(|a| a.bpb).collect();
        let gaps: Vec<f64> = agent_scores.iter().map(|a| a.gap_marg).collect();
        let ranked = rank_indices(&scores);
        let best_i = ranked[0];
        let raw_best_i = (0..bpbs.len())
            .min_by(|&a, &b| {
                bpbs[a]
                    .partial_cmp(&bpbs[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            })
            .unwrap_or(best_i);
        let best_score = scores[best_i];
        let best_bpb = bpbs[best_i];
        let best_gap_marg = gaps[best_i];
        // Once per gen, for metrics and for birth.
        let sampler = RankSampler::new(&scores, &ranked, cfg.select_frac, cfg.select_rank_temp);

        // Population aggregates cover the pop-sized child cohort only. Under
        // qd the batch also carries the archive elites — survivors by
        // construction — and folding them in biases every mean and median
        // optimistic, making rank-vs-qd comparisons on these scalars
        // apples-to-oranges. (Ranking and best_i stay over the full batch: an
        // elite may legitimately be this generation's best.)
        let pop_n = cfg.pop.min(agent_scores.len());
        let mut sorted_bpb = bpbs[..pop_n].to_vec();
        let mut sorted_score = scores[..pop_n].to_vec();
        let mut sorted_gap = gaps[..pop_n].to_vec();
        let median_train_bpb = median_of(&mut sorted_bpb);
        let median_score = median_of(&mut sorted_score);
        let median_gap_marg = median_of(&mut sorted_gap);

        let mean_bpb = bpbs[..pop_n].iter().sum::<f64>() / pop_n as f64;
        let mean_ops = agent_scores[..pop_n]
            .iter()
            .map(|a| a.ops_executed as f64)
            .sum::<f64>()
            / pop_n as f64;
        let mean_len = genomes[..pop_n].iter().map(|g| g.len() as f64).sum::<f64>() / pop_n as f64;
        let max_len = genomes[..pop_n].iter().map(|g| g.len()).max().unwrap_or(0);
        let min_len = genomes[..pop_n].iter().map(|g| g.len()).min().unwrap_or(0);

        let do_val =
            cfg.val_every > 0 && (generation % cfg.val_every == 0 || generation + 1 == cfg.gens);
        let (best_val_bpb, best_val_score, val_ops, val_i) = if do_val {
            // Val is scored as consecutive train-length lives, not one long life:
            // the ops budget is a per-life total, so a 4×-longer life would run at
            // a 4×-smaller per-step share. See `score_genome_windowed_full`.
            let mut winner: Option<(usize, AgentScore)> = None;
            for i in [best_i, raw_best_i] {
                if winner.as_ref().is_some_and(|(seen, _)| *seen == i) {
                    continue;
                }
                let v = score_genome_windowed_full(
                    &genomes[i],
                    &val,
                    cfg.train_bytes,
                    cfg.ops_per_step,
                    cfg.eps,
                    cfg.hard_ops_budget,
                    cfg.mem_coeff,
                    cfg.efficiency_kappa,
                );
                if winner
                    .as_ref()
                    .is_none_or(|(_, incumbent)| v.bpb < incumbent.bpb)
                {
                    winner = Some((i, v));
                }
            }
            let (i, v) = winner.expect("validation finalist set is nonempty");
            (Some(v.bpb), Some(v.score), v.ops_executed, Some(i))
        } else {
            (None, None, 0usize, None)
        };

        let do_analytics = cfg.analytics_every > 0
            && (generation % cfg.analytics_every == 0 || generation + 1 == cfg.gens);
        let prog = if do_analytics {
            // Analytics draws from its own namespaced stream: sampling for a
            // *diagnostic* must not advance the search stream, or turning
            // analytics on/off (or changing its cadence) changes the run.
            let mut arng = stream_rng(cfg.seed, (1u64 << 62) | generation as u64);
            Some(probe_population(
                &genomes,
                &train,
                cfg.ops_per_step,
                cfg.hard_ops_budget,
                best_i,
                cfg.analytics_sample.min(cfg.pop),
                &mut arng,
            ))
        } else {
            None
        };

        let mut champion_changed = false;

        // Cheap chemistry census on train best (static density + short dynamic
        // probe at the run's real per-step share — the census must witness
        // what eval affords). O(L/4) static + a 32-byte probe.
        let share =
            crate::chem::ops_per_step(cfg.ops_per_step, cfg.hard_ops_budget, train.n_bits());
        let chem = profile_dynamic(&genomes[best_i], &train, share);
        if let Some(c) = ckpt.as_ref() {
            let snap = ChemSnapshot {
                generation,
                train_bpb: best_bpb,
                train_score: best_score,
                chem: chem.clone(),
            };
            if let Err(e) = c.record_chem(&snap) {
                eprintln!("chem history write failed: {e}");
            }
            latest_chem = Some(snap);
        }
        if let Some(tb) = tb.as_mut() {
            log_chem_tb(tb, generation as i64, &chem);
        }

        if best_score < global_best_train_score {
            global_best_train_score = best_score;
            global_best_train_bpb = best_bpb;
            if !champion_on_val || !have_val_champion {
                global_best_g = genomes[best_i].clone();
                champion_changed = true;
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
            let val_i = val_i.expect("a validation score has a finalist");
            if v.is_finite() && v < global_best_val {
                global_best_val = v;
                if champion_on_val {
                    have_val_champion = true;
                    global_best_g = genomes[val_i].clone();
                    champion_changed = true;
                }
            }
            if let Some(t) = tb.as_mut() {
                // Static values, re-emitted so every target reads as a line
                // even when checkpoint creation was unavailable.
                references.log(t, generation as i64);
            }
            // Handful of val results: full val score + short predict preview on disk.
            if let Some(c) = ckpt.as_ref() {
                let preview = build_val_preview(
                    &genomes[val_i],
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
                    genome_len: genomes[val_i].len(),
                    train_bpb: bpbs[val_i],
                    train_score: scores[val_i],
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
                    chem: Some(if val_i == best_i {
                        chem.clone()
                    } else {
                        profile_dynamic(&genomes[val_i], &train, share)
                    }),
                };
                if let Err(e) = c.record_val(&snap) {
                    eprintln!("val history write failed: {e}");
                } else {
                    eprintln!(
                        "val snapshot gen {generation}: val_bpb={v:.4} preview_bpb={preview_bpb:.4} ctx_sens={ctx_sens:.3e} ctx_dep={}{}",
                        ctx_dep.map(|d| format!("{d:.3e}")).unwrap_or_else(|| "n/a".into()),
                        match (ctx_sens == 0.0, ctx_dep) {
                            (true, Some(0.0)) => "  ⚠ CONSTANT MOTOR (emits one fixed prediction)",
                            (false, Some(0.0)) =>
                                "  ⚠ CLOCK (motor moves but never reads the sensor)",
                            _ => "",
                        },
                    );
                }
                latest_val = Some(snap);
            }
        }
        if champion_changed {
            if let Some(c) = ckpt.as_ref() {
                if let Err(e) = c.ensure_best_genome(&global_best_g) {
                    eprintln!("best genome write failed: {e}");
                }
            }
        }

        let n_rank_births = cfg.pop.saturating_sub(elite_n);
        let design_explore_frac = if qd || n_rank_births == 0 {
            0.0
        } else {
            (n_rank_births as f64 * cfg.select_explore_frac).round() / n_rank_births as f64
        };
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
            best_description_bpb: agent_scores[best_i].description_bpb,
            mean_description_bpb: agent_scores[..pop_n]
                .iter()
                .map(|a| a.description_bpb)
                .sum::<f64>()
                / pop_n as f64,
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
            birth_expressed_frac: last_expressed_frac,
            birth_expressed_n: last_expressed_n,
            birth_cells_before_top_decile: last_cells_before_top,
            train_offset_cp: off,
            select_rank_tau: sampler.rank_tau,
            select_pool: sampler.pool,
            select_effective_n: sampler.effective_n_with_exploration(
                &scores,
                &ranked,
                design_explore_frac,
            ),
            select_exploit_effective_n: sampler.effective_n,
            // Patched in after birth, where the draws actually happen.
            select_effective_n_realized: None,
            select_explore_birth_frac: None,
            select_explore_unique_pa: None,
            select_below_gate_birth_frac: None,
            qd_cells: qd.then(|| archive.len()),
            qd_ctx_cells: qd.then(|| archive.ctx_nonzero_cells()),
            qd_ctx_nonzero_frac: qd_ctx
                .as_ref()
                .map(|c| c.iter().filter(|&&d| d > 0.0).count() as f64 / c.len().max(1) as f64),
            qd_ctx_best_score: archive.best_ctx_score(),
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
            "gen {generation:4} score={:.4} bpb={:.4} gap_marg={:+.4} med_gap={:+.4} L={:.0}[{}..{}] cells={:.1}→{:.1} mut={:.2} expr={:.0}% dL={:.0}% chem={:.2}/{:.0}% off_cp={} eval_ms={} val={}",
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
            100.0 * metrics.birth_expressed_frac,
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
        if let (Some(cells), Some(ctx_cells)) = (metrics.qd_cells, metrics.qd_ctx_cells) {
            if cells > 0 {
                eprintln!(
                    "  qd: cells={cells} ctx_cells={ctx_cells} ctx_frac={:.4} best={:.4} ctx_best={}",
                    metrics.qd_ctx_nonzero_frac.unwrap_or(0.0),
                    archive.best_score(),
                    metrics
                        .qd_ctx_best_score
                        .map(|v| format!("{v:.4}"))
                        .unwrap_or_else(|| "-".into()),
                );
            }
        }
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

        // Complete birth even on terminal generations: the durable boundary is
        // the child cohort that would be evaluated next, never a half-updated
        // evaluated population.
        history.push(metrics);
        let terminal = if cfg.early_stop_patience > 0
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
            RecoveryTerminal::EarlyStop
        } else if generation + 1 == cfg.gens {
            RecoveryTerminal::Completed
        } else {
            RecoveryTerminal::Running
        };
        if terminal != RecoveryTerminal::Running && !have_val_champion {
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
            global_best_val = global_best_val.min(final_val.bpb);
        }

        // --- Birth ---
        let t_birth = Instant::now();
        let n_children = cfg.pop - elite_n;
        let (parent_pairs, exploration) = if qd {
            // Uniform over occupied cells. The archive was rebuilt from this
            // very batch, so every elite's candidate index points into
            // `genomes`. Empty only if every candidate scored non-finite, in
            // which case the rank sampler is the same lottery either way.
            let pairs = archive.sample_pairs(&mut rng, n_children);
            let pairs = if pairs.is_empty() {
                sampler.sample_pairs(&mut rng, &ranked, n_children)
            } else {
                pairs
            };
            (pairs, Default::default())
        } else {
            // Draw the complete baseline generation from the main RNG first.
            // The reserve has its own namespace, so toggling it cannot change
            // future rotating train windows or any non-reserved baseline pair.
            let mut pairs = sampler.sample_pairs(&mut rng, &ranked, n_children);
            let mut reserve_rng = stream_rng(cfg.seed, (1u64 << 61) | generation as u64);
            let stats = sampler.apply_exploration_reserve(
                &mut reserve_rng,
                &scores,
                &ranked,
                &mut pairs,
                cfg.select_explore_frac,
            );
            (pairs, stats)
        };
        let eff_n_realized = realized_effective_n(&parent_pairs, genomes.len());

        let seed = cfg.seed;
        let gen_u = generation as u64;
        let crossover_p = cfg.crossover_p;
        let birth_pool = birth_thread_pool(cfg.birth_threads);

        let birth_results = birth_pool.install(|| {
            parent_pairs
                .par_iter()
                .enumerate()
                .map(|(child_id, &(pa, pb))| {
                    // Namespaced stream id: top bit marks the birth namespace,
                    // generation and child each get 31/32 disjoint bits. The
                    // old arithmetic stride (`1e6 + gen·1e4 + child`) collided
                    // streams outright at `pop > 10000` — gen g's child 10000
                    // was gen g+1's child 0.
                    let mut crng = stream_rng(seed, (1u64 << 63) | (gen_u << 32) | child_id as u64);
                    let parent = &genomes[pa];
                    // The whole sequence — chemistry → crossover → residual
                    // entropy → clamps → finalize — lives in `genome::birth`,
                    // shared with the heritability tests so they measure this
                    // exact path. The partner is only wired when crossover can
                    // fire, keeping the RNG stream identical to a run with no
                    // partner plumbing at all.
                    let partner = (crossover_p > 0.0).then(|| genomes[pb].as_slice());
                    let (child, estats) = crate::genome::birth(&mut crng, parent, partner, cfg);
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
        // Genome index → rank, for the top-decile split below. Sized to the
        // candidate batch, which under qd is larger than `pop`.
        let mut rank_of = vec![usize::MAX; genomes.len()];
        for (r, &gi) in ranked.iter().enumerate() {
            rank_of[gi] = r;
        }
        let top_decile = (sampler.pool / 10).max(1);
        let mut sum_cellb_top = 0.0;
        let mut n_top = 0usize;
        for (child_id, (child, delta, estats)) in birth_results.into_iter().enumerate() {
            if rank_of[parent_pairs[child_id].0] < top_decile {
                sum_cellb_top += estats.cells_before as f64;
                n_top += 1;
            }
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
        last_cells_before_top = if n_top > 0 {
            sum_cellb_top / n_top as f64
        } else {
            0.0
        };

        let birth_ms = t_birth.elapsed().as_millis();

        // Expressed mutation rate: score a sample of this generation's births
        // against their parents on a short prefix of the current train window,
        // at the run's real per-step share. A birth is *expressed* if the
        // child's probe NLL differs from the parent's at all — the eval is
        // deterministic, so an untouched phenotype reproduces the parent's
        // number bit for bit, however many dead-tape cells moved. Parent draws
        // repeat under rank weights, so each unique parent is scored once.
        // The parent draws are i.i.d., so the first `EXPRESSED_SAMPLE` births
        // are an unbiased sample.
        //
        // Gated on the analytics cadence like every other heavyweight
        // diagnostic: at full size this is ~500 probe lives on the CPU, three
        // orders of magnitude more work than the chem census, and it would
        // otherwise be the only unconditional cost in the loop. The `last_*`
        // values carry between samples exactly like the other birth metrics.
        const EXPRESSED_SAMPLE: usize = 256;
        const EXPRESSED_PROBE_BYTES: usize = 64;
        let sample_n = if do_analytics {
            EXPRESSED_SAMPLE.min(n_children)
        } else {
            0
        };
        if sample_n > 0 {
            last_expressed_n = sample_n;
            let probe = train.sub(0, EXPRESSED_PROBE_BYTES);
            let share =
                crate::chem::ops_per_step(cfg.ops_per_step, cfg.hard_ops_budget, train.n_bits());
            let probe_budget = share.saturating_mul(probe.n_bits());
            let probe_nll = |g: &[f32]| {
                crate::chem::eval_genome(g, &probe, share, cfg.eps, probe_budget).nll_bits
            };
            let mut parent_ids: Vec<usize> =
                parent_pairs[..sample_n].iter().map(|&(pa, _)| pa).collect();
            parent_ids.sort_unstable();
            parent_ids.dedup();
            let parent_nll: std::collections::HashMap<usize, f64> = birth_pool.install(|| {
                parent_ids
                    .par_iter()
                    .map(|&pa| (pa, probe_nll(&genomes[pa])))
                    .collect()
            });
            let expressed = birth_pool.install(|| {
                (0..sample_n)
                    .into_par_iter()
                    .filter(|&k| probe_nll(&next[elite_n + k]) != parent_nll[&parent_pairs[k].0])
                    .count()
            });
            last_expressed_frac = expressed as f64 / sample_n as f64;
        }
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
            last.birth_expressed_frac = last_expressed_frac;
            last.birth_expressed_n = last_expressed_n;
            last.birth_cells_before_top_decile = last_cells_before_top;
            last.select_effective_n_realized = Some(eff_n_realized);
            last.select_explore_birth_frac =
                Some(exploration.births as f64 / parent_pairs.len().max(1) as f64);
            last.select_explore_unique_pa = Some(exploration.unique_parents);
            last.select_below_gate_birth_frac =
                Some(exploration.below_gate_births as f64 / parent_pairs.len().max(1) as f64);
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
                "birth/expressed_frac",
                last.birth_expressed_frac,
                generation as i64,
            );
            let _ = tb.add_scalar(
                "birth/cells_before_top_decile",
                last.birth_cells_before_top_decile,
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
        if let Some(manager) = recovery.as_mut() {
            let rng_word_pos = rng.get_word_pos();
            let force = terminal != RecoveryTerminal::Running;
            if manager.should_commit(generation + 1, rng_word_pos, terminal, force) {
                // Constructing this state clones the full population. Keep it
                // strictly behind the monotonic deadline/terminal gate.
                let state = RecoveryState {
                    schema: RECOVERY_SCHEMA,
                    config_identity: config_id,
                    corpus_identity: corpus_id,
                    next_generation: generation + 1,
                    population: genomes.clone(),
                    archive_genomes: if qd {
                        archive.genomes().cloned().collect()
                    } else {
                        Vec::new()
                    },
                    rng_seed: cfg.seed,
                    rng_stream: 0,
                    rng_word_pos,
                    global_best_genome: global_best_g.clone(),
                    global_best_train_bpb,
                    global_best_train_score,
                    global_best_val_bpb: global_best_val,
                    have_val_champion,
                    best_val_plateau,
                    gens_without_improve,
                    history: history.clone(),
                    carried: CarriedAggregates {
                        last_birth: last_birth.clone(),
                        entropy_before: last_entropy_before,
                        entropy_after: last_entropy_after,
                        mean_mutation_events: last_mean_mut_events,
                        content_before: last_content_before,
                        content_after: last_content_after,
                        cells_before: last_cells_before,
                        cells_after: last_cells_after,
                        length_before: last_length_before,
                        length_after: last_length_after,
                        frac_length_step: last_frac_length_step,
                        chem_insn_frac: last_chem_insn_frac,
                        frac_chem_exhausted: last_frac_chem_exhausted,
                        expressed_frac: last_expressed_frac,
                        expressed_n: last_expressed_n,
                        cells_before_top_decile: last_cells_before_top,
                    },
                    terminal,
                };
                if manager.commit(&state, force)? {
                    if let Some(c) = ckpt.as_ref() {
                        c.publish_latest(latest_chem.as_ref(), latest_val.as_ref())?;
                    }
                    eprintln!("recovery committed after generation {generation}");
                }
            }
        }
        if terminal != RecoveryTerminal::Running {
            break;
        }
    }

    // A val-keyed champion already carries its own val reading (the final eval
    // would re-score the same genome on the same slice and change nothing);
    // only the train-keyed fallback still needs one.
    if !have_val_champion {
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
        best_genome_path: ckpt.as_ref().map(RunCheckpoints::best_genome_path),
    })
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
