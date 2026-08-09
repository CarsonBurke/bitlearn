//! bitlearn CLI: evolve open-ended soft-bit programs under compute budget.
//! Codepoint-aligned I/O patches; fitness = val bpb on UTF-8 bytes.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use bitlearn::chem::eval_genome_trace;
use bitlearn::config::{Config, Device, K_MAX};
use bitlearn::data::{load_corpus, CpStream};
use bitlearn::fitness::baseline_report;
use bitlearn::fitness::score_genome_bpb;
use bitlearn::genome::seeds;
use bitlearn::pop::evolve;

#[derive(Parser, Debug)]
#[command(
    name = "bitlearn",
    about = "Evolve soft-bit programs with codepoint-aligned patches (bpb)"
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
        /// 0 = auto-split hard budget across remaining prediction steps (default).
        /// >0 = fixed ops per step (legacy/debug only).
        #[arg(long, default_value_t = 0)]
        ops_per_bit: usize,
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
        /// V-MPO hard gate: only top this fraction may parent (default 0.25 = top quarter).
        #[arg(long, default_value_t = 0.25)]
        select_frac: f64,
        /// Softmax temperature inside the gate as a fraction of gated score range.
        /// Small = peaky; large = near-uniform on the gate. Default 0.1.
        #[arg(long, default_value_t = 0.1)]
        select_temp: f64,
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
        #[arg(long, default_value_t = 0)]
        ops_per_bit: usize,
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
        #[arg(long, default_value_t = 0)]
        ops_per_bit: usize,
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
            ops_per_bit,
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
            select_frac,
            select_temp,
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
            let cfg = Config {
                n_init,
                n_min,
                n_max,
                pop,
                gens,
                ops_per_bit,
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
                select_frac,
                select_temp,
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
                "loaded {} utf8 bytes → {} codepoints ({} soft-bits, K_MAX={}) from {}",
                corpus.n_bytes(),
                corpus.n_cp(),
                corpus.n_bits(),
                K_MAX,
                corpus.source.display()
            );

            let (pool, val) = corpus
                .train_pool_and_val(cfg.train_bytes, cfg.val_bytes)
                .map_err(|e| anyhow::anyhow!(e))?;
            eprintln!(
                "train pool {} cps (rotating windows ~{} utf8 bytes), val {} cps / {} bytes",
                pool.n_cp,
                cfg.train_bytes,
                val.n_cp,
                val.n_bytes()
            );

            let result = evolve(&cfg, &corpus.stream, pool.n_cp, val)?;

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
            ops_per_bit,
            hard_ops_budget,
            eps,
            skip_bytes,
        } => {
            let g = load_genome(&genome)?;
            let corpus = load_corpus(&data)
                .with_context(|| format!("load corpus from {}", data.display()))?;
            // skip_bytes: find first codepoint whose prefix_bytes >= skip_bytes
            let mut start_cp = 0usize;
            for i in 0..=corpus.stream.n_cp() {
                if corpus.stream.prefix_bytes[i] >= skip_bytes {
                    start_cp = i;
                    break;
                }
            }
            let slice = corpus.stream.slice_bytes_from(start_cp, bytes);
            if slice.n_cp == 0 {
                anyhow::bail!("empty eval slice (skip_bytes={skip_bytes}, bytes={bytes})");
            }
            let (bpb, lives) = if window_bytes == 0 {
                (
                    score_genome_bpb(&g, &slice, ops_per_bit, eps, hard_ops_budget),
                    1,
                )
            } else {
                let s = bitlearn::fitness::score_genome_windowed_full(
                    &g,
                    &slice,
                    window_bytes,
                    ops_per_bit,
                    eps,
                    hard_ops_budget,
                    0.0,
                    0.0,
                );
                (s.bpb, slice.byte_windows(window_bytes).count())
            };
            println!(
                "bpb={:.8} n={} lives={} window_bytes={} ops_per_step={} hard_budget={} cps={} utf8_bytes={}",
                bpb,
                g.len(),
                lives,
                window_bytes,
                ops_per_bit,
                hard_ops_budget,
                slice.n_cp,
                slice.n_bytes()
            );
        }
        Command::Predict {
            genome,
            text,
            data,
            skip_bytes,
            bytes,
            n,
            ops_per_bit,
            hard_ops_budget,
            eps,
            max_print,
        } => {
            let g = if let Some(path) = genome {
                load_genome(&path)?
            } else {
                eprintln!("no --genome; using lag-1 codepoint COPY seed (n={n})");
                seeds::seed_predictor_identity_replicator(n.max(512))
            };
            let stream = if let Some(t) = text {
                CpStream::from_str(&t)
            } else if let Some(data) = data {
                let corpus = load_corpus(&data)
                    .with_context(|| format!("load corpus from {}", data.display()))?;
                let mut start_cp = 0usize;
                for i in 0..=corpus.stream.n_cp() {
                    if corpus.stream.prefix_bytes[i] >= skip_bytes {
                        start_cp = i;
                        break;
                    }
                }
                let sl = corpus.stream.slice_bytes_from(start_cp, bytes);
                // Own a stream for the slice contents.
                let mut cps = Vec::with_capacity(sl.n_cp);
                let mut bls = Vec::with_capacity(sl.n_cp);
                for i in 0..sl.n_cp {
                    let bits = sl.cp_bits(i);
                    let mut cp = 0u32;
                    for b in 0..bitlearn::config::CP_BITS {
                        if bits[b] != 0 {
                            cp |= 1u32 << (bitlearn::config::CP_BITS - 1 - b);
                        }
                    }
                    cps.push(cp);
                    bls.push(sl.byte_lens[i]);
                }
                CpStream::from_cps(cps, bls)
            } else {
                CpStream::from_str(
                    "The quick brown fox jumps over the lazy dog. \
                     Pack my box with five dozen liquor jugs.",
                )
            };
            let sl = stream.slice(0, stream.n_cp());
            let (stats, trace) = eval_genome_trace(&g, &sl, ops_per_bit, eps, hard_ops_budget);
            let base = baseline_report(&sl, eps);
            println!(
                "genome_len={}  cps={}  utf8_bytes={}  bpb={:.4}  nll_bits={:.1}  ops={}  steps={}",
                g.len(),
                sl.n_cp,
                stats.n_bytes,
                stats.bpb(),
                stats.nll_bits,
                stats.ops_executed,
                stats.n_steps,
            );
            println!(
                "baselines on passage: const={:.4}  unigram={:.4}  markov1={:.4}",
                base.constant_bpb, base.unigram_bpb, base.markov1_bpb
            );
            println!();
            println!(
                "{:>4}  {:6}  {:6}  {:>7}  {:>5}  heat",
                "i", "true", "pred", "nll", "ok"
            );
            let show = trace.len().min(max_print);
            for rec in trace.iter().take(show) {
                let tch = char_from_cp(rec.true_cp);
                let pch = char_from_cp(rec.pred_cp);
                let ok = if rec.true_cp == rec.pred_cp {
                    "✓"
                } else {
                    "·"
                };
                // Heat: 0 bits green-ish short bar, high nll long bar (max ~21).
                let bar_n = ((rec.nll_bits / 21.0) * 12.0).round().clamp(0.0, 12.0) as usize;
                let bar: String = std::iter::repeat('█').take(bar_n).collect();
                println!(
                    "{:4}  {:6}  {:6}  {:7.3}  {:>5}  {}",
                    rec.pos,
                    escape_cp(tch),
                    escape_cp(pch),
                    rec.nll_bits,
                    ok,
                    bar
                );
            }
            if trace.len() > show {
                println!("… ({} more codepoints not printed)", trace.len() - show);
            }
            // Render passage with ASCII heat: surprise mapped to intensity in [0,9].
            println!();
            println!("passage (digit = surprisal decile 0=easy .. 9=hard; char below):");
            let mut heat = String::new();
            let mut plain = String::new();
            for rec in trace.iter().take(show) {
                let d = ((rec.nll_bits / 21.0) * 9.0).round().clamp(0.0, 9.0) as u8;
                heat.push(char::from(b'0' + d));
                let ch = char_from_cp(rec.true_cp);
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

fn char_from_cp(cp: u32) -> char {
    char::from_u32(cp).unwrap_or('\u{FFFD}')
}

fn escape_cp(ch: char) -> String {
    match ch {
        ' ' => "␠".into(),
        '\n' => "\\n".into(),
        '\t' => "\\t".into(),
        c if c.is_control() => format!("U+{:04X}", c as u32),
        c => c.to_string(),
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
