//! Implementations of the CLI subcommands.

use anyhow::{Context, Result};

use bitlearn::chem::eval_genome_trace;
use bitlearn::config::{Config, Device, Selection, MOTOR_BITS_MAX};
use bitlearn::data::{load_corpus, ByteStream};
use bitlearn::fitness::baseline_report;
use bitlearn::fitness::score_genome_bpb;
use bitlearn::genome::seeds;
use bitlearn::pop::evolve;

use super::Command;

pub(super) fn run(command: Command) -> Result<()> {
    match command {
        Command::Substrate(args) => bitlearn::substrate::runner::run(args)?,
        Command::SubstrateResume {
            run_dir,
            additional_generations,
        } => bitlearn::substrate::runner::resume(&run_dir, additional_generations)?,
        Command::SubstrateEval { checkpoint, data } => {
            bitlearn::substrate::runner::evaluate(&checkpoint, &data)?
        }
        Command::SubstrateDiagnose(args) => bitlearn::substrate::diagnostics::run(args)?,
        Command::SubstrateTensorboard(args) => bitlearn::substrate::tensorboard::export(args)?,
        Command::Collective(args) => bitlearn::emergence::collective::run(args)?,
        Command::CollectiveResume {
            run_dir,
            additional_rounds,
        } => bitlearn::emergence::collective::resume(&run_dir, additional_rounds)?,
        Command::CollectiveEval { checkpoint, data } => {
            bitlearn::emergence::collective::evaluate(&checkpoint, &data)?
        }
        Command::Emerge(args) => bitlearn::emergence::runner::run(args)?,
        Command::EmergeResume { run_dir } => bitlearn::emergence::runner::resume(&run_dir)?,
        Command::EmergeStage {
            from_run,
            run_dir,
            environment,
            generations,
        } => bitlearn::emergence::runner::stage(&from_run, &run_dir, environment, generations)?,
        Command::EmergeEval {
            checkpoint,
            test_data,
            fresh_test,
        } => bitlearn::emergence::runner::evaluate_test(&checkpoint, &test_data, fresh_test)?,
        Command::Evolve {
            data,
            n_init,
            n_min,
            n_max,
            pop,
            gens,
            ops_per_step,
            hard_ops_budget,
            mem_coeff,
            efficiency_kappa,
            replication_ops,
            birth_mutation_cells,
            birth_heavy_tail_p,
            birth_mutation_jump_p,
            birth_mutation_min_step,
            birth_length_p,
            seed_frac,
            chain_seed_share,
            chain_bridge_seed_share,
            chain_low5_seed_share,
            seed_mut_sites,
            select_frac,
            select_rank_temp,
            select_explore_frac,
            elite,
            selection,
            train_bytes,
            val_bytes,
            seed,
            val_every,
            analytics_every,
            crossover_p,
            metrics_jsonl,
            tb_logdir,
            checkpoint_every_secs,
            resume,
            save_genome,
            device,
            cpu_threads,
            birth_threads,
            early_stop_patience,
            early_stop_delta,
        } => {
            if cpu_threads > 0 {
                let _ = rayon::ThreadPoolBuilder::new()
                    .num_threads(cpu_threads)
                    .build_global();
            }
            let device = Device::parse(&device).map_err(|e| anyhow::anyhow!(e))?;
            let selection = Selection::parse(&selection).map_err(|e| anyhow::anyhow!(e))?;
            let cfg = Config {
                n_init,
                thin_io: false,
                n_min,
                n_max,
                pop,
                gens,
                ops_per_step,
                hard_ops_budget,
                mem_coeff,
                efficiency_kappa,
                replication_ops,
                birth_mutation_cells,
                birth_heavy_tail_p,
                birth_mutation_jump_p,
                birth_mutation_min_step,
                birth_length_p,
                seed_frac,
                chain_seed_share,
                chain_bridge_seed_share,
                chain_low5_seed_share,
                seed_mut_sites,
                select_frac,
                select_rank_temp,
                select_explore_frac,
                elite,
                selection,
                train_bytes,
                val_bytes,
                seed,
                data: data.clone(),
                val_every,
                analytics_every,
                crossover_p,
                metrics_jsonl,
                tb_logdir,
                checkpoint_every_secs,
                resume,
                device,
                birth_threads,
                early_stop_patience,
                early_stop_delta,
                ..Config::default()
            };
            cfg.validate().map_err(|e| anyhow::anyhow!(e))?;

            let corpus = load_corpus(&cfg.data)
                .with_context(|| format!("load corpus from {}", cfg.data.display()))?;
            eprintln!(
                "loaded {} utf8 bytes → {} codepoints ({} stream bits, ports 1..={}) from {}",
                corpus.n_bytes(),
                corpus.n_cp(),
                corpus.n_bits(),
                MOTOR_BITS_MAX,
                corpus.source.display()
            );

            let (pool_n_cp, pool, val) = corpus
                .train_pool_and_val(cfg.train_bytes, cfg.val_bytes)
                .map_err(|e| anyhow::anyhow!(e))?;
            eprintln!(
                "train pool {} bytes (rotating windows ~{} utf8 bytes), val {} bytes",
                pool.n_bytes(),
                cfg.train_bytes,
                val.n_bytes()
            );

            let result = evolve(&cfg, &corpus.stream, pool_n_cp, val)?;

            eprintln!(
                "done. train_score_record_bpb={:.6} train_score_record={:.6} best_val_bpb={:.6} unigram_val={:.6} champion_L={}",
                result.best_train_bpb,
                result.best_train_score,
                result.best_val_bpb,
                result.baselines_val.unigram_bpb,
                result.best_genome.len(),
            );
            if let Some(p) = &result.tb_logdir {
                eprintln!(
                    "tensorboard: tensorboard --logdir {} --reload_interval 5",
                    p.display()
                );
            }
            if let Some(path) = save_genome {
                let canonical = result.best_genome_path.as_ref();
                if canonical.is_none_or(|canonical| canonical != &path) {
                    bitlearn::checkpoint::atomic_json(&path, &result.best_genome)?;
                    eprintln!("saved genome → {}", path.display());
                }
            }
            println!(
                "final train_score_record_bpb={:.8} train_score_record={:.8} best_val_bpb={:.8} unigram_val_bpb={:.8} champion_genome_len={}",
                result.best_train_bpb,
                result.best_train_score,
                result.best_val_bpb,
                result.baselines_val.unigram_bpb,
                result.best_genome.len(),
            );
        }
        Command::Baseline {
            data,
            train_bytes,
            val_bytes,
            eps,
        } => {
            let corpus = load_corpus(&data)
                .with_context(|| format!("load corpus from {}", data.display()))?;
            let (_, train_pool, val) = corpus
                .train_pool_and_val(train_bytes, val_bytes)
                .map_err(|e| anyhow::anyhow!(e))?;
            let train = train_pool.sub(0, train_bytes);
            let tr = baseline_report(&train, eps);
            let va = baseline_report(&val, eps);
            println!("train constant_bpb={:.6}", tr.constant_bpb);
            println!(
                "train unigram_bpb={:.6} p1={:.4}",
                tr.unigram_bpb, tr.unigram_p1
            );
            println!("train markov1_bpb={:.6}", tr.markov1_bpb);
            println!("train pos_marginal_bpb={:.6}", tr.pos_marginal_bpb);
            println!("train cat_unigram_bpb={:.6}", tr.cat_unigram_bpb);
            println!("train cat_markov1_bpb={:.6}", tr.cat_markov1_bpb);
            println!("val   constant_bpb={:.6}", va.constant_bpb);
            println!(
                "val   unigram_bpb={:.6} p1={:.4}",
                va.unigram_bpb, va.unigram_p1
            );
            println!("val   markov1_bpb={:.6}", va.markov1_bpb);
            println!("val   pos_marginal_bpb={:.6}", va.pos_marginal_bpb);
            println!("val   cat_unigram_bpb={:.6}", va.cat_unigram_bpb);
            println!("val   cat_markov1_bpb={:.6}", va.cat_markov1_bpb);
        }
        Command::Eval {
            genome,
            data,
            bytes,
            window_bytes,
            ops_per_step,
            hard_ops_budget,
            eps,
            skip_bytes,
        } => {
            let g = load_genome(&genome)?;
            let corpus = load_corpus(&data)
                .with_context(|| format!("load corpus from {}", data.display()))?;
            let start_cp = cp_at_or_past(&corpus, skip_bytes);
            let slice = corpus
                .stream
                .slice_bytes_in_range(start_cp, corpus.stream.n_cp(), bytes);
            if slice.is_empty() {
                anyhow::bail!("empty eval slice (skip_bytes={skip_bytes}, bytes={bytes})");
            }
            let (bpb, lives) = if window_bytes == 0 {
                (
                    score_genome_bpb(&g, &slice, ops_per_step, eps, hard_ops_budget),
                    1,
                )
            } else {
                let s = bitlearn::fitness::score_genome_windowed_full(
                    &g,
                    &slice,
                    window_bytes,
                    ops_per_step,
                    eps,
                    hard_ops_budget,
                    0.0,
                    0.0,
                );
                (s.bpb, slice.byte_windows(window_bytes).count())
            };
            println!(
                "bpb={:.8} n={} lives={} window_bytes={} ops_per_step={} hard_budget={} utf8_bytes={} stream_bits={}",
                bpb,
                g.len(),
                lives,
                window_bytes,
                ops_per_step,
                hard_ops_budget,
                slice.n_bytes(),
                slice.n_bits()
            );
        }
        Command::Predict {
            genome,
            text,
            data,
            skip_bytes,
            bytes,
            n,
            ops_per_step,
            hard_ops_budget,
            eps,
            max_print,
        } => {
            let g = if let Some(path) = genome {
                load_genome(&path)?
            } else {
                eprintln!("no --genome; using the lag-1 byte COPY seed (n={n})");
                seeds::seed_predictor_identity_replicator(n.max(512))
            };
            // Own the passage: the trace is rendered against its bytes, so the
            // corpus borrow must not outlive the slice being shown.
            let owned = if let Some(t) = text {
                ByteStream::from_str(&t)
            } else if let Some(data) = data {
                let corpus = load_corpus(&data)
                    .with_context(|| format!("load corpus from {}", data.display()))?;
                let start_cp = cp_at_or_past(&corpus, skip_bytes);
                let sl = corpus
                    .stream
                    .slice_bytes_in_range(start_cp, corpus.stream.n_cp(), bytes);
                ByteStream::from_utf8_bytes(sl.bytes)
            } else {
                ByteStream::from_str(
                    "The quick brown fox jumps over the lazy dog. \
                     Pack my box with five dozen liquor jugs.",
                )
            };
            let sl = owned.slice(0, owned.n_cp());
            let (stats, trace) = eval_genome_trace(&g, &sl, ops_per_step, eps, hard_ops_budget);
            let base = baseline_report(&sl, eps);
            println!(
                "genome_len={}  utf8_bytes={}  stream_bits={}  bpb={:.4}  nll_bits={:.1}  ops={}  steps={}",
                g.len(),
                sl.n_bytes(),
                sl.n_bits(),
                stats.bpb(),
                stats.nll_bits,
                stats.ops_executed,
                stats.n_steps,
            );
            println!(
                "baselines on passage: const={:.4}  byte_marginal={:.4}  cat_unigram={:.4}",
                base.constant_bpb, base.pos_marginal_bpb, base.cat_unigram_bpb
            );

            // Fold the per-bit trace back into bytes: the emission length is the
            // organism's own decision and need not divide 8, so records are
            // grouped by stream position rather than by step.
            let n_bytes = sl.n_bytes();
            let mut nll = vec![0.0f64; n_bytes];
            let mut pred = vec![0u8; n_bytes];
            let mut seen = vec![0u8; n_bytes];
            for rec in &trace {
                let (i, b) = (rec.pos / 8, rec.pos % 8);
                if i >= n_bytes {
                    continue;
                }
                nll[i] += rec.nll_bits;
                pred[i] |= u8::from(rec.p >= 0.5) << (7 - b);
                seen[i] += 1;
            }
            let shown = n_bytes.min(max_print);
            let as_char = |b: u8| {
                if b.is_ascii() {
                    char::from(b)
                } else {
                    '\u{FFFD}'
                }
            };

            println!();
            println!(
                "{:>6}  {:6}  {:6}  {:>7}  {:>5}  heat",
                "byte", "true", "pred", "nll", "ok"
            );
            for i in 0..shown {
                let (t, p) = (sl.bytes[i], pred[i]);
                let ok = if t == p && seen[i] == 8 { "✓" } else { "·" };
                // Against 8 bits per byte, the blank tape's price.
                let bar_n = ((nll[i] / 8.0) * 12.0).round().clamp(0.0, 12.0) as usize;
                let bar: String = std::iter::repeat('█').take(bar_n).collect();
                println!(
                    "{:6}  {:6}  {:6}  {:7.3}  {:>5}  {}",
                    i,
                    escape_byte(t),
                    escape_byte(p),
                    nll[i],
                    ok,
                    bar
                );
            }
            if n_bytes > shown {
                println!("… ({} more bytes not printed)", n_bytes - shown);
            }

            // Render the passage with ASCII heat: surprise mapped to [0,9].
            // Per byte, so a multibyte character shows one digit per byte and
            // the two strings stay aligned.
            println!();
            println!("passage (digit = surprisal decile 0=easy .. 9=hard; byte below):");
            let mut heat = String::new();
            let mut plain = String::new();
            for i in 0..shown {
                let d = ((nll[i] / 8.0) * 9.0).round().clamp(0.0, 9.0) as u8;
                heat.push(char::from(b'0' + d));
                let ch = as_char(sl.bytes[i]);
                if ch == '\n' {
                    plain.push('↵');
                } else if ch.is_control() {
                    plain.push('·');
                } else {
                    plain.push(ch);
                }
            }
            println!("{heat}");
            println!("{plain}");
        }
    }
    Ok(())
}

/// First codepoint index whose byte offset is at or past `skip_bytes`.
fn cp_at_or_past(corpus: &bitlearn::data::Corpus, skip_bytes: usize) -> usize {
    match corpus.stream.cp_starts.binary_search(&skip_bytes) {
        Ok(i) => i,
        Err(i) => i.min(corpus.stream.n_cp()),
    }
}

/// One stream byte, rendered. Non-ASCII prints as hex: a byte is not a
/// character, and pretending otherwise would render half of a multibyte
/// sequence as mojibake in a column that is supposed to be exact.
fn escape_byte(b: u8) -> String {
    match b {
        b' ' => "␠".into(),
        b'\n' => "\\n".into(),
        b'\t' => "\\t".into(),
        c if c.is_ascii_graphic() => char::from(c).to_string(),
        c => format!("{c:02X}"),
    }
}

fn load_genome(path: &std::path::Path) -> Result<Vec<f32>> {
    let data = std::fs::read(path)?;
    if let Ok(v) = serde_json::from_slice::<Vec<f32>>(&data) {
        return Ok(v);
    }
    if data.len() % 4 != 0 {
        anyhow::bail!("genome file is neither JSON nor f32-LE");
    }
    let mut g = Vec::with_capacity(data.len() / 4);
    for chunk in data.chunks_exact(4) {
        g.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(g)
}
