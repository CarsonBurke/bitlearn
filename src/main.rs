//! bitlearn CLI: evolve open-ended soft-bit programs under compute budget.
//! Codepoint-aligned I/O patches; fitness = val bpb on UTF-8 bytes.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use bitlearn::chem::eval_genome_trace;
use bitlearn::config::{Config, Device, MOTOR_BITS_MAX};
use bitlearn::data::{load_corpus, ByteStream};
use bitlearn::fitness::baseline_report;
use bitlearn::fitness::score_genome_bpb;
use bitlearn::genome::seeds;
use bitlearn::pop::evolve;

#[derive(Parser, Debug)]
#[command(
    name = "bitlearn",
    about = "Evolve soft-bit programs that compress a raw UTF-8 bit stream (bpb)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run evolutionary search (birth via seeded/evolved replicators).
    Evolve {
        #[arg(long, default_value = "../parameter-golf/data/tokenizer_corpus")]
        data: PathBuf,
        /// Initial seed genome length. Must be >= ADDR_ABS_WINDOW (1024):
        /// below it, part of the absolute address range is permanently dangling.
        #[arg(long, default_value_t = 1024)]
        n_init: usize,
        #[arg(long, default_value_t = 1024)]
        n_min: usize,
        #[arg(long, default_value_t = 16_384)]
        n_max: usize,
        #[arg(long, default_value_t = 10_000)]
        pop: usize,
        #[arg(long, default_value_t = 100)]
        gens: usize,
        /// 0 = auto (default): `hard_ops_budget / train_bits` per step, so a
        /// one-bit emitter exactly exhausts the budget and a wider one is
        /// granted proportionally less — see `chem::ops_per_step`.
        /// >0 = fixed ops per step (legacy/debug only).
        #[arg(long, alias = "ops-per-bit", default_value_t = 0)]
        ops_per_step: usize,
        /// Hard total ISA ops per prediction life. Changes program *semantics*,
        /// not just speed — see `Config::hard_ops_budget`. `--mem-coeff` is
        /// calibrated against this value.
        #[arg(long, default_value_t = 4_194_304)]
        hard_ops_budget: usize,
        /// Memory rent per cell per predicted soft-bit. Acts only through
        /// `mem_coeff·L·n_pred / hard_ops_budget`, so re-derive it if you change
        /// the budget — see `Config::default`.
        #[arg(long, default_value_t = bitlearn::config::Config::DEFAULT_MEM_COEFF)]
        mem_coeff: f64,
        /// bpb charged per e-fold of compute: score = bpb + κ·ln(1 + compute/budget).
        #[arg(long, default_value_t = bitlearn::fitness::score::DEFAULT_KAPPA)]
        efficiency_kappa: f64,
        #[arg(long, default_value_t = 128)]
        replication_ops: usize,
        /// Harness mutation floor: expected CELLS changed per birth (absolute,
        /// not a fraction of L — a fraction is a per-cell rate that crushes long
        /// genomes past Eigen's error threshold). Default 2.
        #[arg(long, default_value_t = 2.0)]
        birth_mutation_cells: f64,
        /// Share of harness mutations that fully re-randomize a cell instead of
        /// taking a log-uniform step. Default 25%.
        #[arg(long, default_value_t = 0.25)]
        birth_mutation_jump_p: f64,
        /// Smallest harness mutation step (magnitude is log-uniform over
        /// [min_step, 1]); sets how many decades the step spans.
        #[arg(long, default_value_t = 1e-4)]
        birth_mutation_min_step: f64,
        /// Probability of one length step -- duplicate the bulk or halve it --
        /// when the chemistry left L alone. Addresses are position-independent,
        /// so growth is neutral on arrival; the rate is set by its rent.
        #[arg(long, default_value_t = 0.02)]
        birth_length_p: f64,
        #[arg(long, default_value_t = 0.5)]
        seed_frac: f64,
        #[arg(long, default_value_t = 6)]
        seed_mut_sites: usize,
        /// Parent selection: `rank` (gated exponential rank weights) or
        /// `lexicase` (ε-lexicase over per-chunk case errors).
        #[arg(long, default_value = "rank")]
        selection: String,
        /// Hard gate: only top this fraction may parent (default 0.25 = top
        /// quarter). Rank scheme only; lexicase has no gate.
        #[arg(long, default_value_t = 0.25)]
        select_frac: f64,
        /// Reproductive-weight decay length in RANKS, as a fraction of the gate:
        /// w_r ∝ exp(−r / (select_rank_temp · pool)). Effective parent count is
        /// ≈ e · select_rank_temp · pool, independent of the score scale; ties
        /// raise it toward the gate size, never below.
        /// 0 = argmax; ≥1 = uniform on the gate. Default 0.1.
        #[arg(long, default_value_t = 0.1)]
        select_rank_temp: f64,
        /// How lexicase cuts the train window into cases: `lane` (bit p goes to
        /// case p % n, so 8 cases = the 8 bit-lanes of a byte) or `contiguous`
        /// (equal chunks of text). See `examples/lexicase_cases.rs`.
        #[arg(long, default_value = "lane")]
        lexicase_case_mode: String,
        /// Number of lexicase cases the train window is split into.
        #[arg(long, default_value_t = 16)]
        lexicase_cases: usize,
        /// Multiplier on lexicase's automatic per-case ε (population MAD).
        /// 1.0 = λ-ε-lexicase default; 0.0 = strict lexicase.
        #[arg(long, default_value_t = 1.0)]
        lexicase_eps_scale: f64,
        /// Exact clones of best (skip replication). Default 0 — V-MPO selection
        /// already prefers winners; free elites are a thick extra law.
        #[arg(long, default_value_t = 0)]
        elite: usize,
        #[arg(long, default_value_t = 4096)]
        train_bytes: usize,
        #[arg(long, default_value_t = 16384)]
        val_bytes: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 5)]
        val_every: usize,
        /// Analytics cadence (0 = never on hot path). Default: same as val_every.
        #[arg(long, default_value_t = 5)]
        analytics_every: usize,
        #[arg(long, default_value_t = true)]
        parallel: bool,
        #[arg(long, default_value_t = 0.25)]
        crossover_p: f64,
        /// Optional JSONL (not recommended; TensorBoard is native).
        #[arg(long)]
        metrics_jsonl: Option<PathBuf>,
        /// TensorBoard logdir (default runs/tb/seed{N}).
        #[arg(long)]
        tb_logdir: Option<PathBuf>,
        #[arg(long)]
        save_genome: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 0)]
        cpu_threads: usize,
        #[arg(long, default_value_t = 16)]
        birth_threads: usize,
        /// Stop after this many gens without best_score improve (0 = never).
        #[arg(long, default_value_t = 200)]
        early_stop_patience: usize,
        #[arg(long, default_value_t = 1e-4)]
        early_stop_delta: f64,
    },
    Baseline {
        #[arg(long, default_value = "../parameter-golf/data/tokenizer_corpus")]
        data: PathBuf,
        #[arg(long, default_value_t = 4096)]
        train_bytes: usize,
        #[arg(long, default_value_t = 16384)]
        val_bytes: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f64,
    },
    Eval {
        #[arg(long)]
        genome: PathBuf,
        #[arg(long, default_value = "../parameter-golf/data/tokenizer_corpus")]
        data: PathBuf,
        #[arg(long, default_value_t = 16384)]
        bytes: usize,
        /// Score as consecutive lives of this many UTF-8 bytes, matching the
        /// train window an evolve run selected under. `0` scores the whole slice
        /// as one life, which for `--bytes` above the training window means a
        /// smaller per-step op share and a bpb that no run will reproduce.
        #[arg(long, default_value_t = 4096)]
        window_bytes: usize,
        #[arg(long, alias = "ops-per-bit", default_value_t = 0)]
        ops_per_step: usize,
        /// Match the run being inspected; the default is the documented run's.
        #[arg(long, default_value_t = 4_194_304)]
        hard_ops_budget: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f64,
        #[arg(long, default_value_t = 0)]
        skip_bytes: usize,
    },
    /// Teacher-forced prediction trace on a passage (per-codepoint NLL).
    Predict {
        /// Genome JSON (f32 vector). If omitted, uses lag-1 COPY seed at --n.
        #[arg(long)]
        genome: Option<PathBuf>,
        /// Passage text (UTF-8). If omitted, uses a built-in sample.
        #[arg(long)]
        text: Option<String>,
        /// Or load this many UTF-8 bytes from the corpus (after --skip-bytes).
        #[arg(long)]
        data: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        skip_bytes: usize,
        #[arg(long, default_value_t = 256)]
        bytes: usize,
        /// Length of the fallback lag-1 COPY seed when `--genome` is omitted.
        #[arg(long, default_value_t = 1024)]
        n: usize,
        #[arg(long, alias = "ops-per-bit", default_value_t = 0)]
        ops_per_step: usize,
        #[arg(long, default_value_t = 4_194_304)]
        hard_ops_budget: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f64,
        /// Max codepoints to print (full bpb still over whole passage).
        #[arg(long, default_value_t = 120)]
        max_print: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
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
            birth_mutation_jump_p,
            birth_mutation_min_step,
            birth_length_p,
            seed_frac,
            seed_mut_sites,
            selection,
            select_frac,
            select_rank_temp,
            lexicase_case_mode,
            lexicase_cases,
            lexicase_eps_scale,
            elite,
            train_bytes,
            val_bytes,
            seed,
            val_every,
            analytics_every,
            parallel,
            crossover_p,
            metrics_jsonl,
            tb_logdir,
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
            let selection =
                bitlearn::config::Selection::parse(&selection).map_err(|e| anyhow::anyhow!(e))?;
            let lexicase_case_mode = bitlearn::fitness::CasePartition::parse(&lexicase_case_mode)
                .map_err(|e| anyhow::anyhow!(e))?;
            let cfg = Config {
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
                birth_mutation_jump_p,
                birth_mutation_min_step,
                birth_length_p,
                seed_frac,
                seed_mut_sites,
                selection,
                select_frac,
                select_rank_temp,
                lexicase_case_mode,
                lexicase_cases,
                lexicase_eps_scale,
                elite,
                train_bytes,
                val_bytes,
                seed,
                data: data.clone(),
                val_every,
                analytics_every,
                parallel,
                crossover_p,
                metrics_jsonl,
                tb_logdir,
                device,
                birth_threads: birth_threads.max(16),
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

            let (pool, val) = corpus
                .train_pool_and_val(cfg.train_bytes, cfg.val_bytes)
                .map_err(|e| anyhow::anyhow!(e))?;
            eprintln!(
                "train pool {} bytes (rotating windows ~{} utf8 bytes), val {} bytes",
                pool.n_bytes(),
                cfg.train_bytes,
                val.n_bytes()
            );

            // `evolve` addresses the rotating pool by codepoint index. This is
            // the same split `train_pool_and_val` just took, so the pool it
            // draws from is exactly the slice reported above.
            let (pool_n_cp, _) = corpus.stream.split_val_bytes(cfg.val_bytes);
            let result = evolve(&cfg, &corpus.stream, pool_n_cp, val)?;

            eprintln!(
                "done. best_train_bpb={:.6} best_score={:.6} best_val_bpb={:.6} unigram_val={:.6} L={}",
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
                let f = std::fs::File::create(&path)?;
                serde_json::to_writer_pretty(f, &result.best_genome)?;
                eprintln!("saved genome → {}", path.display());
            }
            println!(
                "final best_train_bpb={:.8} best_score={:.8} best_val_bpb={:.8} unigram_val_bpb={:.8} genome_len={}",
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
            let (train, val) = corpus
                .train_val(train_bytes, val_bytes)
                .map_err(|e| anyhow::anyhow!(e))?;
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
