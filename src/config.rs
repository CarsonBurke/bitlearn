//! Runtime configuration shared by CLI and library callers.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Default clamp for motor probabilities (keeps BNLL finite).
pub const DEFAULT_EPS: f64 = 1e-6;

/// Soft-bits per instruction word (opcode, dest, src_a, src_b).
pub const INSN_STRIDE: usize = 4;

/// Number of soft-decoded opcode bins in the fixed ISA.
///
/// Bins 0..7 keep the original scalar ops; 8..14 are reserved (decode as NOP);
/// **bin 15 is `BLOCK_MAC`**.
///
/// Bin 15 is load-bearing. `decode_opcode` bins on `floor(c·16)`, so the blank
/// cell value `0.5` lands in bin 8. While `BLOCK_MAC` sat there, unstructured
/// bulk executed the ISA's most expensive instruction (64+ budget units) by
/// default — `runs/full_cp5` champions spent ~100% of a 4.19M-unit life budget
/// on it. With bin 8 = NOP, blank tape idles cheaply instead.
///
/// Seeds re-encode via [`crate::chem::encode_opcode`], so planted programs
/// follow the bin layout automatically.
pub const NUM_OPCODES: usize = 16;

/// Fixed tile edge for `BLOCK_MAC` (k×k tiles, k = 16).
pub const K_TILE: usize = 16;

/// η: scalar-equivalent FMAs per budget unit on an **optimal** tile.
///
/// Calibrated for bf16/TC-class throughput (~64 scalar FMA-equivalents per
/// budget unit at k=16). Optimal cost = ceil(k³/η) = 64. Suboptimal geometry
/// raises cost via waste — see `chem/gemm.rs`. Storage/eval remain f32 until
/// a real TC path lands; the budget still prices as if optimal tiles were
/// bf16/TC-efficient so evolution prefers geometry that would hit those units.
pub const GEMM_EFFICIENCY: f64 = 64.0;

/// Best-case BLOCK_MAC budget (aligned, contiguous, no C∩A/B).
pub const BLOCK_MAC_COST_OPTIMAL: usize = 64;

/// @deprecated alias — use geometry-aware `block_mac_cost`; this is the optimal floor.
pub const BLOCK_MAC_COST: usize = BLOCK_MAC_COST_OPTIMAL;

// ── Port layout (raw bit stream) ─────────────────────────────────────
//
// C[0]              IP
// C[1]              LEN   (soft length proposal at birth)
// C[2]              K_IN  (soft → sensor reach, 1..=SENSOR_BITS_MAX stream bits)
// C[3]              K_OUT (soft → emission length, 1..=MOTOR_BITS_MAX stream bits)
// C[SENSOR_BASE ..) sensor patch: one cell per stream bit of context
// C[MOTOR_BASE  ..) motor  patch: one cell per emitted bit probability
// C[BULK_START  ..) free bulk
//
// Nothing in this layout marks a symbol boundary. The stream is UTF-8 bytes
// MSB-first and that is all the organism is told; where a character starts,
// how far back to look, and how many bits to commit to at once are the
// program's to discover.

pub const IP_IDX: usize = 0;
pub const LEN_IDX: usize = 1;
pub const K_IN_IDX: usize = 2;
pub const K_OUT_IDX: usize = 3;

pub const SENSOR_BASE: usize = 4;
/// 168 bits = 21 bytes of context, the widest reach a program can ask for.
///
/// Inherited from the old codepoint head (8 codepoints × 21 lanes) and kept
/// deliberately: it fixes `BULK_START` at 340, so tape layouts, checkpoints and
/// every measured `runs/` baseline stay directly comparable across the
/// substrate change. As a *bit* reach it is also the right order — it spans two
/// bytes of chain-rule context and eighteen more of history.
pub const SENSOR_CELLS: usize = 168;
pub const MOTOR_BASE: usize = SENSOR_BASE + SENSOR_CELLS; // 172
pub const MOTOR_CELLS: usize = 168;
/// First free bulk cell after fixed ports + I/O patches.
pub const BULK_START: usize = MOTOR_BASE + MOTOR_CELLS; // 340

/// Alias: first sensor cell (thermal bath / single-bit inject).
pub const SENSOR_IDX: usize = SENSOR_BASE;
/// Alias: first motor cell (analytics / seed default).
pub const MOTOR_IDX: usize = MOTOR_BASE;

/// Absolute hardware ceiling for open-ended genome length (GPU pad width).
pub const ABSOLUTE_N_MAX: usize = 16_384;

/// Widest sensor context, in bits: the whole sensor patch.
pub const SENSOR_BITS_MAX: usize = SENSOR_CELLS;
/// Longest emission, in bits: the whole motor patch.
pub const MOTOR_BITS_MAX: usize = MOTOR_CELLS;

/// Decode soft cell → width in `1..=max`.
///
/// **Linear, deliberately.** A power-of-two ladder would hit 8 far more often
/// and make byte alignment cheap to stumble into — which is exactly the
/// structure the program is supposed to discover rather than be handed. Linear
/// is the least committal mapping, and it still leaves a large first rung: a
/// blank cell decodes near the middle of the range, which is not a multiple of
/// 8, so a blank tape emits across byte phases and scores near the raw-bit
/// marginal (~7.88 bpb). Landing on any 8-aligned width is worth ~1.8 bpb and
/// costs one cell mutation.
#[inline]
pub fn decode_width(cell: f32, max: usize) -> usize {
    debug_assert!(max >= 1);
    let c = cell.clamp(0.0, 1.0);
    let bin = ((c * max as f32).floor() as usize).min(max.saturating_sub(1));
    bin + 1
}

/// Encode width `1..=max` → soft cell (bin center). Inverse of [`decode_width`].
#[inline]
pub fn encode_width(w: usize, max: usize) -> f32 {
    let w = w.clamp(1, max.max(1));
    ((w - 1) as f32 + 0.5) / max.max(1) as f32
}

// Per-thread lexicase accumulator bound in the CUDA kernel (`MAX_CASES` in
// `kernels/eval_agents.cu`). `build.rs` owns the number and emits it for both
// languages, so the Rust bound and the device array cannot drift apart.
include!(concat!(env!("OUT_DIR"), "/limits.rs"));

/// Evaluation device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    Cpu,
    Cuda,
    #[default]
    Auto,
}

impl Device {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::Cuda),
            "auto" => Ok(Self::Auto),
            other => Err(format!("unknown device {other:?}; use cpu|cuda|auto")),
        }
    }
}

/// Which parent-selection scheme runs. Both are order-based; see
/// [`crate::pop::select`] for why the old score softmax is gone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Selection {
    /// Hard top-`select_frac` gate, exponential weights in rank units.
    #[default]
    Rank,
    /// ε-lexicase over per-chunk case errors; no gate, no aggregate.
    Lexicase,
}

impl Selection {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "rank" => Ok(Self::Rank),
            "lexicase" | "lex" => Ok(Self::Lexicase),
            other => Err(format!("unknown selection {other:?}; use rank|lexicase")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// Preferred initial seed genome length (open-ended; not a fixed forever-N).
    pub n_init: usize,
    /// Minimum genome length (open-ended lower bound).
    pub n_min: usize,
    /// Maximum genome length (open-ended hard cap; ≤ ABSOLUTE_N_MAX).
    pub n_max: usize,
    /// Population size.
    pub pop: usize,
    /// Generations to run.
    pub gens: usize,
    /// If > 0: fixed ops to attempt per prediction *step* (one emission).
    /// If 0 (default): **auto** — `hard_ops_budget / train_bits`, the allowance
    /// at which a one-bit emitter exactly exhausts the budget over the window.
    /// See [`crate::chem::ops_per_step`] for why the allowance is per step and
    /// not a split of a per-life pot: it is the only thing in the objective that
    /// prices emission length.
    ///
    /// Was `ops_per_bit`, which stopped being true when a step became the
    /// program's own choice of 1..=168 stream bits. Deserialised checkpoints
    /// written under the old name still load.
    #[serde(alias = "ops_per_bit")]
    pub ops_per_step: usize,
    /// Hard total ISA ops per prediction life.
    ///
    /// **Not a throughput knob — it is part of the semantics.** The IP persists
    /// across steps, so under the auto allowance a looping body of `B`
    /// instructions runs `hard_ops_budget / (n_bits · B)` times per step, and
    /// anything that is
    /// not idempotent under repetition means something different at a different
    /// budget: `examples/adaptive_organism.rs` scores 6.14 bpb at `4194304` and
    /// 14.87 at `128e6`, same genome, same data. It is also one of the three
    /// numbers rent is a ratio of (see [`Config::mem_coeff`]).
    pub hard_ops_budget: usize,
    /// Memory rent: compute += mem_coeff * L * n_pred_bits.
    ///
    /// **Only ever enters the score as `mem_coeff·L·n_pred / hard_ops_budget`**,
    /// so this is not one knob but the ratio of three. `n_pred` is
    /// [`Config::train_bits`] = `8 · train_bytes`, so length pressure is
    /// coupled just as tightly to `--train-bytes` as to `--hard-ops-budget`:
    /// halving the budget *or* doubling the window doubles it, silently, with
    /// `--mem-coeff` unchanged on the command line. Cutting the budget 30× is
    /// how it got 30× too steep. [`Config::DEFAULT_MEM_COEFF`] is derived at
    /// `hard_ops_budget = 4194304` and `train_bytes = 4096`, which is now also
    /// the default — it used to be `128e6`, so the shipped default rent was 30×
    /// off from the shipped default budget. Re-derive on any of the three.
    pub mem_coeff: f64,
    /// κ: bits-per-byte charged per e-fold of compute above `hard_ops_budget`.
    /// Score is `bpb + κ·ln(1 + compute/budget)`. See [`crate::fitness::score`].
    pub efficiency_kappa: f64,
    /// Ops in the replication phase (thermal noise on sensor).
    pub replication_ops: usize,
    /// Harness last-resort mutation dose: expected **cells** changed per birth,
    /// as a floor on what the parent's own replication chemistry managed.
    ///
    /// An absolute count, deliberately not a fraction of `L`. A fraction is a
    /// per-cell rate, so mutations per genome scale with length and the
    /// maintainable-complexity ceiling `F ≲ ln(s)/p` *shrinks* as genomes grow —
    /// the "crushes long genomes" failure `PLAN.md` forbids. Default `2.0` sits
    /// just under Eigen's error threshold (`μ_genome ≈ 1`), where biology sits:
    /// enough that no lineage can freeze, little enough that a working program
    /// survives to be built on. The predecessor (`0.05` *of* `L` ≈ 26 cells at
    /// `L=512`) left the `full_cp6` champion with **0 of 256** children that
    /// reproduced its bpb. See [`crate::genome::replicate`].
    pub birth_mutation_cells: f64,
    /// Share of harness mutation events that fully re-randomize their cell
    /// (opcode / structural jumps) rather than take a log-uniform step. Full
    /// randomization is the destructive mode: it discards the cell's value, so a
    /// substrate built to be continuous stops being hill-climbable if it is the
    /// only mode. Default `0.25`.
    pub birth_mutation_jump_p: f64,
    /// Smallest harness mutation step, in cell units; the magnitude is drawn
    /// log-uniform over `[min_step, 1]`, so this sets how many decades it spans.
    /// The default `1e-4` gives four, one of which is finer than the `1/L`
    /// address resolution at `L = 512` — a single fixed scale cannot serve both
    /// address operands and motor probabilities. See [`crate::genome::replicate`].
    pub birth_mutation_min_step: f64,
    /// Probability of one length step — bulk duplication or halving — when the
    /// chemistry left `L` alone. Default `0.02`.
    ///
    /// This used to be "kept very low because a length change is the most
    /// destructive operator in the system", which was true of the old
    /// `floor(cell·n)` addressing: a single appended cell rescaled every
    /// address at once and took the `full_cp6` champion from 6.16 bpb to 40.9
    /// with no content mutation at all. Under position-independent addressing
    /// growth is *exactly* neutral on arrival (see
    /// [`crate::chem::isa::decode_addr`] and the `appending_cells_*` tests), so
    /// the rate is now set by what a duplication costs rather than by what it
    /// destroys: rent makes a doubling from `n_min` ≈0.005 score (and roughly
    /// twice that for each doubling after it — see
    /// [`crate::genome::replicate`]), and at `pop = 16384` this rate still tries
    /// ~160 duplications per generation.
    pub birth_length_p: f64,
    /// Fraction of gen-0 population that receives seed organisms.
    pub seed_frac: f64,
    /// Mutation-site count planted in mutating-replicator seeds.
    pub seed_mut_sites: usize,
    /// Which parent-selection scheme to run. Default [`Selection::Rank`].
    pub selection: Selection,
    /// **Hard gate** (rank scheme only): only the top `select_frac` of the
    /// ranked population may parent (default `0.25` = top quarter). Bottom ranks
    /// get zero reproductive weight.
    pub select_frac: f64,
    /// Reproductive-weight decay length **in ranks**, as a fraction of the gate:
    /// `w_r ∝ exp(−r / (select_rank_temp · pool))`.
    ///
    /// Scores enter only through their ordering, so the induced effective parent
    /// count `≈ e · select_rank_temp · pool` is set here rather than being a
    /// function of how converged the population is. Ties are the one exception
    /// and they raise it toward `pool`, never below. The predecessor scaled τ by
    /// the gated *score range* and collapsed `effective_n` from 507 to 2.9 within
    /// 25 generations; see [`crate::pop::select`].
    ///
    /// `0` ⇒ argmax; `≥ 1` ⇒ effectively uniform on the gate. Default `0.1`.
    pub select_rank_temp: f64,
    /// How the train window is cut into lexicase cases. Default
    /// [`CasePartition::Lane`].
    pub lexicase_case_mode: crate::fitness::CasePartition,
    /// Cases the train window is cut into for lexicase selection.
    /// Ignored by the rank scheme; producing them costs one accumulator per
    /// case in the eval loop. Default `16`.
    pub lexicase_cases: usize,
    /// Multiplier on lexicase's automatic per-case ε (the population's median
    /// absolute deviation on that case). `1.0` is the published λ-ε-lexicase
    /// default; `0.0` is strict lexicase, which on continuous errors selects on
    /// noise. Default `1.0`.
    pub lexicase_eps_scale: f64,
    /// Optional exact clones of the best (no replication). Default **0**:
    /// selection already prefers winners; free elites are a thick extra law.
    pub elite: usize,
    /// Train slice length in UTF-8 bytes (window ≈ this many bytes of codepoints).
    pub train_bytes: usize,
    /// Val slice length in UTF-8 bytes.
    ///
    /// [`Config::validate`] requires `val_bytes >= 2 * train_bytes`: val is
    /// scored as a sequence of train-length lives, and telling a real predictor
    /// from one that memorised a single window needs at least two of them.
    pub val_bytes: usize,
    /// Motor probability clamp.
    pub eps: f64,
    /// RNG seed.
    pub seed: u64,
    /// Data root (jsonl dir or file).
    pub data: PathBuf,
    /// Optional two-parent soft crossover probability after replication.
    pub crossover_p: f64,
    /// Validate elites every this many gens (0 = only final).
    pub val_every: usize,
    /// Parallel evaluation (rayon). Off forces deterministic single-thread order.
    pub parallel: bool,
    /// JSONL metrics path (optional; off by default — prefer TensorBoard).
    pub metrics_jsonl: Option<PathBuf>,
    /// TensorBoard logdir (default `runs/tb/seed{N}`). Native tfevents, no postprocess.
    pub tb_logdir: Option<PathBuf>,
    /// How many individuals to probe for program-activity stats when analytics run.
    pub analytics_sample: usize,
    /// Run program analytics every this many gens (0 = never on hot path).
    /// Default matches val_every so GPU gens stay clean.
    pub analytics_every: usize,
    /// Evaluation device: cpu | cuda | auto.
    pub device: Device,
    /// Rayon threads for birth/replication (default 16).
    pub birth_threads: usize,
    /// Stop if **held-out val bpb** has not improved by `early_stop_delta` for
    /// this many gens (0 = off). Also off when `val_every == 0`, since there is
    /// then no held-out number to plateau on.
    ///
    /// Deliberately not the train `best_score`: the train window rotates, and
    /// its difficulty varies by far more than any real improvement, so a running
    /// minimum over it tracks window luck. Patience stays denominated in
    /// generations; only the record updates on validation generations, so
    /// `val_every = 5` with the default patience is 40 held-out readings.
    /// Regression test: `tests/evolve_smoke.rs`,
    /// `early_stop_keys_on_held_out_val_not_the_rotating_window`.
    pub early_stop_patience: usize,
    /// Minimum improvement in held-out val bpb to reset patience.
    pub early_stop_delta: f64,
}

impl Config {
    /// Rent per cell per predicted soft-bit.
    ///
    /// Was `0.25`, which made a *working* online learner unselectable: the
    /// 137-instruction predictor in `examples/adaptive_organism.rs` beats a
    /// do-nothing tape by 0.009–0.032 bpb on held-out windows and lost the
    /// ranking by 0.091 at `--hard-ops-budget 4194304`, because 442 extra cells
    /// cost 0.10 bpb of rent. The crossover is near 0.007; this leaves ~3×
    /// margin and still charges ~0.07 bpb to grow from `n_min` to `n_max`, so
    /// bloat is priced without pricing structure out of existence.
    ///
    /// Rent acts only through `mem_coeff·L·n_pred / hard_ops_budget`, so this
    /// number is only meaningful next to a budget. Re-derive with
    /// `cargo run --release --example adaptive_organism` if you change either.
    ///
    /// Raised from `0.002` by exactly `21/8` when I/O moved from the 21-lane
    /// codepoint head to the raw bit stream. `n_pred` is the count of scored
    /// soft-bits, which was `21·bytes` and is now `8·bytes`; leaving the
    /// coefficient alone would have silently made every genome 2.625× cheaper
    /// to grow. The *derived* quantity — rent in bpb per cell at the default
    /// budget and window — is unchanged, which is the thing the derivation
    /// above actually fixed.
    pub const DEFAULT_MEM_COEFF: f64 = 0.00525;
}

impl Default for Config {
    fn default() -> Self {
        Self {
            // Ports + patches need BULK_START; leave room for seed islands.
            // 1024 because `chem::isa::ADDR_ABS_WINDOW` is 1024: below that an
            // absolute reference could point past the end of the tape.
            n_init: 1024,
            n_min: 1024,
            n_max: 16_384,
            pop: 10_000,
            gens: 100,
            // 0 = auto: hard_ops_budget / train_bits units per step.
            ops_per_step: 0,
            // The budget `DEFAULT_MEM_COEFF` and every documented run are
            // calibrated at. It used to be 128e6, which made the default config
            // internally inconsistent — rent 30× too steep for its own budget —
            // and gave a different meaning to every looping program (see the
            // field docs and `Opcode::Halt`).
            hard_ops_budget: 4_194_304,
            mem_coeff: Self::DEFAULT_MEM_COEFF,
            efficiency_kappa: crate::fitness::score::DEFAULT_KAPPA,
            replication_ops: 128,
            birth_mutation_cells: 2.0,
            birth_mutation_jump_p: 0.25,
            birth_mutation_min_step: 1e-4,
            birth_length_p: 0.02,
            seed_frac: 0.5,
            seed_mut_sites: 6,
            selection: Selection::Rank,
            select_frac: 0.25,
            select_rank_temp: 0.1,
            lexicase_case_mode: crate::fitness::CasePartition::default(),
            lexicase_cases: 16,
            lexicase_eps_scale: 1.0,
            elite: 0,
            train_bytes: 4096,
            val_bytes: 16_384,
            eps: DEFAULT_EPS,
            seed: 1,
            data: PathBuf::from("../parameter-golf/data/tokenizer_corpus"),
            crossover_p: 0.25,
            val_every: 5,
            parallel: true,
            metrics_jsonl: None,
            tb_logdir: None,
            analytics_sample: 32,
            analytics_every: 5,
            device: Device::Auto,
            birth_threads: 16,
            early_stop_patience: 200,
            early_stop_delta: 1e-4,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        // Ports + patches + room for predictor + replicate islands, and at
        // least the absolute addressing window: an absolute operand names a
        // fixed cell in `0..ADDR_ABS_WINDOW`, so on a shorter tape part of that
        // window would dangle for reasons that have nothing to do with the
        // program.
        let min_need = (BULK_START + INSN_STRIDE * 24).max(crate::chem::isa::ADDR_ABS_WINDOW);
        if self.n_min < min_need {
            return Err(format!(
                "n_min={} too small; need >= {}",
                self.n_min, min_need
            ));
        }
        if self.n_init < self.n_min || self.n_init > self.n_max {
            return Err("n_init must be in [n_min, n_max]".into());
        }
        if self.n_max > ABSOLUTE_N_MAX {
            return Err(format!("n_max exceeds ABSOLUTE_N_MAX={ABSOLUTE_N_MAX}"));
        }
        if self.n_min > self.n_max {
            return Err("n_min > n_max".into());
        }
        if self.pop == 0 {
            return Err("pop must be > 0".into());
        }
        // The mutating-replicator island writes to targets placed just past its
        // own code. Every one of those must be *nameable* from the instruction
        // that writes it, which means the island plus its first target has to
        // fit inside `ADDR_ABS_WINDOW` — past that the sites are silently
        // dropped (see `genome::seeds::plant_mutating_replicator`), and a seed
        // that quietly has fewer mutators than asked for is a worse failure
        // than a rejected config.
        let re = crate::genome::seeds::replicate_entry(self.n_init);
        let max_sites =
            crate::chem::isa::ADDR_ABS_WINDOW.saturating_sub(re + 2 * INSN_STRIDE) / INSN_STRIDE;
        if self.seed_mut_sites > max_sites {
            return Err(format!(
                "seed_mut_sites={} exceeds what the seed layout can name; need <= {max_sites}",
                self.seed_mut_sites
            ));
        }
        if !(0.0 < self.select_frac && self.select_frac <= 1.0) || !self.select_frac.is_finite() {
            return Err("select_frac must be in (0, 1] (hard gate fraction)".into());
        }
        if self.select_rank_temp < 0.0 || !self.select_rank_temp.is_finite() {
            return Err(
                "select_rank_temp must be finite and >= 0 (decay length / gate size)".into(),
            );
        }
        // A lexicase run with zero cases has nothing to filter on and would
        // silently degrade to uniform parent sampling.
        if self.selection == Selection::Lexicase && self.lexicase_cases == 0 {
            return Err("lexicase_cases must be > 0 under --selection lexicase".into());
        }
        // The CUDA kernel accumulates cases in a fixed per-thread array
        // (`MAX_CASES` in kernels/eval_agents.cu). Exceeding it would corrupt a
        // thread's local frame on device while the CPU path quietly agreed with
        // itself, so it is a config error, not a backend difference.
        if self.lexicase_cases > MAX_LEXICASE_CASES {
            return Err(format!(
                "lexicase_cases must be <= {MAX_LEXICASE_CASES} (CUDA per-thread accumulator)"
            ));
        }
        if self.lexicase_eps_scale < 0.0 || !self.lexicase_eps_scale.is_finite() {
            return Err("lexicase_eps_scale must be finite and >= 0".into());
        }
        if self.elite > self.pop {
            return Err("elite cannot exceed pop".into());
        }
        // Reaches `rng.gen_bool` unclamped in the birth loop, which panics
        // outside [0,1] — inside a rayon worker, mid-run, after the population
        // has already been evaluated once.
        if !(0.0..=1.0).contains(&self.crossover_p) || !self.crossover_p.is_finite() {
            return Err("crossover_p must be in [0, 1]".into());
        }
        // `compute_rent` clamps κ at 0, so a negative value would silently mean
        // "no rent" rather than erroring, and a NaN would propagate into `score`
        // and give that agent an arbitrary rank under `rank_indices`.
        if self.efficiency_kappa < 0.0 || !self.efficiency_kappa.is_finite() {
            return Err(
                "efficiency_kappa must be finite and >= 0 (bpb per e-fold of compute)".into(),
            );
        }
        // ops_per_step == 0 means auto allocation; allowed.
        if self.hard_ops_budget == 0 {
            return Err("hard_ops_budget must be > 0".into());
        }
        if self.train_bytes == 0 {
            return Err("train_bytes must be > 0".into());
        }
        // Val is scored as train-length lives. A val slice shorter than one
        // window would be scored as a single short life at a larger per-step op
        // share than training — the confound windowing exists to remove — and
        // would leave no second window for the CLOCK detector.
        if self.val_bytes < 2 * self.train_bytes {
            return Err("val_bytes must be >= 2 * train_bytes (val is scored as train-length lives, and the context-dependence check needs two)".into());
        }
        if !(0.0 < self.eps && self.eps < 0.5) {
            return Err("eps must be in (0, 0.5)".into());
        }
        if self.mem_coeff < 0.0 {
            return Err("mem_coeff must be >= 0".into());
        }
        if self.birth_threads == 0 {
            return Err("birth_threads must be >= 1".into());
        }
        // Upper bound: past a few cells per birth the population is over Eigen's
        // error threshold and nothing can be maintained, so a large value is
        // always a mistake rather than an aggressive setting.
        if !(0.0..=64.0).contains(&self.birth_mutation_cells) {
            return Err("birth_mutation_cells must be in [0, 64] (cells per birth)".into());
        }
        if !(0.0..=1.0).contains(&self.birth_mutation_jump_p) {
            return Err("birth_mutation_jump_p must be in [0, 1]".into());
        }
        // Outside (0,1) `mutate_cell` degrades to 100% full re-randomization,
        // which is silently the most destructive setting rather than the mildest.
        if !(self.birth_mutation_min_step > 0.0 && self.birth_mutation_min_step < 1.0) {
            return Err("birth_mutation_min_step must be in (0, 1)".into());
        }
        if !(0.0..=1.0).contains(&self.birth_length_p) {
            return Err("birth_length_p must be in [0, 1]".into());
        }
        Ok(())
    }

    /// Harness last-resort mutation physics. See [`crate::genome::replicate`].
    pub fn mutation_physics(&self) -> crate::genome::MutationPhysics {
        crate::genome::MutationPhysics {
            cells: self.birth_mutation_cells,
            jump_p: self.birth_mutation_jump_p,
            min_step: self.birth_mutation_min_step,
            length_p: self.birth_length_p,
        }
    }

    /// Back-compat alias used in older call sites: preferred init length.
    pub fn n(&self) -> usize {
        self.n_init
    }

    /// Hard gate size: `⌈select_frac · pop⌉`.
    pub fn parent_pool_size(&self) -> usize {
        let k = ((self.pop as f64) * self.select_frac).ceil() as usize;
        k.clamp(1, self.pop.max(1))
    }

    /// Train window size in stream bits — exactly `8 · train_bytes`, since the
    /// thing predicted and the bpb denominator are now the same object.
    pub fn train_bits(&self) -> usize {
        self.train_bytes.saturating_mul(8)
    }

    pub fn val_bits(&self) -> usize {
        self.val_bytes.saturating_mul(8)
    }
}
