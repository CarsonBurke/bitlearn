//! Command-line interface and argument definitions.

mod commands;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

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
    /// Evolve Boolean gate programs with causal prediction feedback and writable bit memory (CUDA only).
    Substrate(bitlearn::substrate::runner::RunArgs),
    /// Resume the latest complete substrate generation.
    SubstrateResume {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long)]
        additional_generations: Option<u64>,
    },
    /// Evaluate a frozen substrate champion on an explicit, distinct raw-byte source.
    SubstrateEval {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        data: PathBuf,
    },
    /// Verify digital-program semantics and export CUDA traces and paired causal diagnostics.
    SubstrateDiagnose(bitlearn::substrate::diagnostics::DiagnoseArgs),
    /// Backfill a committed substrate journal into a dedicated TensorBoard run.
    SubstrateTensorboard(bitlearn::substrate::tensorboard::ExportArgs),
    /// Run prediction-driven collective ecology with free births and a population quota (CUDA only).
    Collective(bitlearn::emergence::collective::RunArgs),
    /// Resume the complete ecology, optionally extending its round target.
    CollectiveResume {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long)]
        additional_rounds: Option<u64>,
    },
    /// Evaluate a frozen collective checkpoint on explicitly supplied held-out data.
    CollectiveEval {
        /// State checkpoint: latest.json or initial.json.
        #[arg(long)]
        checkpoint: PathBuf,
        /// Nonempty raw UTF-8 source distinct from training in both path and content.
        #[arg(long)]
        data: PathBuf,
    },
    /// Run an unseeded, CUDA-only controlled emergence experiment.
    Emerge(bitlearn::emergence::runner::RunArgs),
    /// Resume the latest complete emergence population checkpoint.
    EmergeResume {
        #[arg(long)]
        run_dir: PathBuf,
    },
    /// Continue an evolved population in a new environment, without seeding or resetting genomes.
    EmergeStage {
        #[arg(long)]
        from_run: PathBuf,
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long, value_enum)]
        environment: bitlearn::emergence::environment::Environment,
        /// Additional generations, preserving the original RNG generation namespace.
        #[arg(long)]
        generations: usize,
    },
    /// Evaluate a frozen emergence champion on a separately supplied test file.
    EmergeEval {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        test_data: PathBuf,
        /// Attest that this source was not used to design or select the model.
        #[arg(long)]
        fresh_test: bool,
    },
    /// Evolve a population of soft-bit programs.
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
        /// Fixed ops per prediction step. Default 128: affords an optimally
        /// aligned BLOCK_MAC (64) every step, never a badly misaligned one
        /// (up to 2160). 0 = auto (`hard_ops_budget / train_bits`), which made
        /// the physics depend on --train-bytes — prefer the fixed default and
        /// scale --hard-ops-budget with the window instead.
        #[arg(long, alias = "ops-per-bit", default_value_t = 128)]
        ops_per_step: usize,
        /// Hard total ISA ops per prediction life. Changes program *semantics*,
        /// not just speed — see `Config::hard_ops_budget`. `--mem-coeff` is
        /// calibrated against this ratio to train bits. 0 = derive as
        /// ops_per_step × 8 × train_bytes, which keeps rent invariant when the
        /// window grows. Default = that derivation for the default 65,536-bit
        /// life.
        #[arg(long, default_value_t = 8_388_608)]
        hard_ops_budget: usize,
        /// Memory rent per cell per predicted soft-bit. Acts only through
        /// `mem_coeff·L·n_pred / hard_ops_budget`, so re-derive it if you change
        /// the budget — see `Config::default`.
        #[arg(long, default_value_t = bitlearn::config::Config::DEFAULT_MEM_COEFF)]
        mem_coeff: f64,
        /// bpb charged per e-fold of compute: score = bpb + κ·ln(1 + compute/budget).
        #[arg(long, default_value_t = bitlearn::fitness::score::DEFAULT_KAPPA)]
        efficiency_kappa: f64,
        /// Instructions offered to the parent's replication chemistry at birth.
        /// 0 (default) disables the chemistry: the harness mutation dose is
        /// then the entire birth load. See Config::replication_ops.
        #[arg(long, default_value_t = 0)]
        replication_ops: usize,
        /// Harness mutation floor: expected CELLS changed per birth (absolute,
        /// not a fraction of L — a fraction is a per-cell rate that crushes long
        /// genomes past Eigen's error threshold). Default 2.
        #[arg(long, default_value_t = 2.0)]
        birth_mutation_cells: f64,
        /// Probability a birth draws its dose from the heavy-tailed power law
        /// (min(floor(u^-2), 64), fast-GA beta = 1.5) instead of the base dose:
        /// rare coordinated multi-cell writes for jump-shaped barriers. 0 = off.
        #[arg(long, default_value_t = 0.1)]
        birth_heavy_tail_p: f64,
        /// Share of harness mutations that fully re-randomize a cell instead of
        /// taking a log-uniform step. Default 25%.
        #[arg(long, default_value_t = 0.25)]
        birth_mutation_jump_p: f64,
        /// Smallest harness mutation step (magnitude is log-uniform over
        /// [min_step, 1]); sets how many decades the step spans.
        #[arg(long, default_value_t = 1e-4)]
        birth_mutation_min_step: f64,
        /// Probability of one tandem segment duplication or inverse deletion
        /// when the chemistry left L alone.
        #[arg(long, default_value_t = 0.02)]
        birth_length_p: f64,
        #[arg(long, default_value_t = 0.5)]
        seed_frac: f64,
        /// Share of handcrafted seeds using the corpus-blind adaptive
        /// within-byte chain scaffold. The table is learned online each life.
        #[arg(long, default_value_t = 0.5)]
        chain_seed_share: f64,
        /// Share of chain seeds using the prewired typed lag-8 bridge control.
        /// 0 (default) leaves the executable garden fully untyped.
        #[arg(long, default_value_t = 0.0)]
        chain_bridge_seed_share: f64,
        /// Share of chain seeds using the constructed previous-byte-low5
        /// learner. Corpus-blind, but architecture-supplied.
        #[arg(long, default_value_t = 0.05)]
        chain_low5_seed_share: f64,
        #[arg(long, default_value_t = 6)]
        seed_mut_sites: usize,
        /// Exploit gate: top fraction supplying the ordinary exponential parent
        /// distribution (default 0.25 = top quarter).
        #[arg(long, default_value_t = 0.25)]
        select_frac: f64,
        /// Reproductive-weight decay length in RANKS, as a fraction of the gate:
        /// w_r ∝ exp(−r / (select_rank_temp · pool)). Effective parent count is
        /// ≈ e · select_rank_temp · pool, independent of the score scale; ties
        /// raise it toward the gate size, never below.
        /// 0 = argmax; ≥1 = uniform on the gate. Default 0.1.
        #[arg(long, default_value_t = 0.1)]
        select_rank_temp: f64,
        /// Birth share sampled systematically over the full finite ranking.
        /// This preserves broad lineages through transient noisy-window rank
        /// reversals without extra evaluations. Children still mutate; no
        /// elites are introduced. Default 5%.
        #[arg(long, default_value_t = 0.05)]
        select_explore_frac: f64,
        /// Exact clones of best (skip replication). Default 0 — V-MPO selection
        /// already prefers winners; free elites are a thick extra law.
        #[arg(long, default_value_t = 0)]
        elite: usize,
        /// Parent selection: rank (default) or qd (MAP-Elites behaviour
        /// archive — uniform over occupied cells of emission width × context
        /// dependence × description bits; the answer to objective deception).
        #[arg(long, default_value = "rank")]
        selection: String,
        /// Scored window per life. 8192 is the smallest window at which the
        /// description-length charge is resolved in the learner's favour
        /// (`fitness::description_rent`); scale --hard-ops-budget with it.
        #[arg(long, default_value_t = 8192)]
        train_bytes: usize,
        /// Fixed held-out region. The default covers nearly all of the
        /// tokenizer corpus's named validation text (~4.01 MB).
        #[arg(long, default_value_t = 4_000_000)]
        val_bytes: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 5)]
        val_every: usize,
        /// Analytics cadence (0 = never on hot path). Default: same as val_every.
        #[arg(long, default_value_t = 5)]
        analytics_every: usize,
        /// Two-parent crossover probability. 0 (default) = off: the current
        /// operator transplants an expected L/3 of an unrelated program and is
        /// measured overwhelmingly destructive. See Config::crossover_p.
        #[arg(long, default_value_t = 0.0)]
        crossover_p: f64,
        /// Optional JSONL (not recommended; TensorBoard is native).
        #[arg(long)]
        metrics_jsonl: Option<PathBuf>,
        /// TensorBoard logdir (default runs/seed{N}/tb; checkpoints go to its parent).
        #[arg(long)]
        tb_logdir: Option<PathBuf>,
        /// Full exact-recovery cadence in monotonic seconds. Production values
        /// are 300–600; 0 disables run persistence for tests.
        #[arg(long, default_value_t = 600)]
        checkpoint_every_secs: u64,
        /// Resume the newest valid A/B recovery slot in this run directory.
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        save_genome: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 0)]
        cpu_threads: usize,
        #[arg(long, default_value_t = 16)]
        birth_threads: usize,
        /// Stop after this many gens without held-out val bpb improving (0 =
        /// never; also off when --val-every 0).
        #[arg(long, default_value_t = 200)]
        early_stop_patience: usize,
        /// Minimum deterministic held-out val-bpb improvement that resets
        /// patience.
        #[arg(long, default_value_t = 0.002)]
        early_stop_delta: f64,
    },
    /// Report corpus-only reference predictors.
    Baseline {
        #[arg(long, default_value = "../parameter-golf/data/tokenizer_corpus")]
        data: PathBuf,
        #[arg(long, default_value_t = 8192)]
        train_bytes: usize,
        #[arg(long, default_value_t = 4_000_000)]
        val_bytes: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f64,
    },
    /// Score a saved genome on a corpus slice.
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
        #[arg(long, default_value_t = 8192)]
        window_bytes: usize,
        /// Match the run being inspected; 128 is the shipping share.
        #[arg(long, alias = "ops-per-bit", default_value_t = 128)]
        ops_per_step: usize,
        /// Match the run being inspected; the default is the shipping evolve
        /// default (128 × 65536).
        #[arg(long, default_value_t = 8_388_608)]
        hard_ops_budget: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f64,
        #[arg(long, default_value_t = 0)]
        skip_bytes: usize,
    },
    /// Render a teacher-forced prediction trace grouped by UTF-8 byte.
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
        /// 128 is the shipping share; 0 = auto from the budget and passage.
        #[arg(long, alias = "ops-per-bit", default_value_t = 128)]
        ops_per_step: usize,
        #[arg(long, default_value_t = 8_388_608)]
        hard_ops_budget: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f64,
        /// Max codepoints to print (full bpb still over whole passage).
        #[arg(long, default_value_t = 120)]
        max_print: usize,
    },
}

pub(crate) fn run() -> Result<()> {
    commands::run(Cli::parse().cmd)
}
