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

/// Parent-selection scheme. See [`crate::pop::select`] (rank) and
/// [`crate::pop::archive`] (qd) for why each exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Selection {
    /// Order-based rank selection: exponential exploitation inside the top
    /// `select_frac`, plus a small systematic full-support reserve. The default
    /// and the design lock's baseline.
    #[default]
    Rank,
    /// MAP-Elites quality-diversity: parents drawn uniformly over the occupied
    /// cells of a behaviour archive (emission width × context dependence ×
    /// description bits), best charged score per cell. Exists because the
    /// clock plateau is deception — the objective ranks every intermediate on
    /// the road to conditioning *below* the clock, so any objective-ranked
    /// scheme starves the road. Opt-in; the champion and early stop stay keyed
    /// on held-out val bpb either way.
    Qd,
}

impl Selection {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "rank" => Ok(Self::Rank),
            "qd" | "map-elites" | "mapelites" => Ok(Self::Qd),
            other => Err(format!("unknown selection {other:?}; use rank|qd")),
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
    /// One previous-bit input and one probability per target bit. Width cells
    /// are ordinary tape memory, not harness controls, in this mode.
    #[serde(default)]
    pub thin_io: bool,
    /// Fixed ops to attempt per prediction *step* (one emission). **Default
    /// 128** — a physics constant, not a derived quantity: it affords an
    /// optimally aligned `BlockMac` (64, fires every step) but not a badly
    /// misaligned one (up to 2160, reads as a stall), and it equals the auto
    /// share at the default window and budget (`8388608 / 65536`), so the two
    /// modes agree at the shipping config.
    ///
    /// `0` = auto: `hard_ops_budget / train_bits`. Auto made the per-step
    /// physics a function of `--train-bytes` — the share at 65536 bytes was 8
    /// units, which cannot fire any tile op — so the fixed default is
    /// preferred; scale [`Config::hard_ops_budget`] with the window instead.
    /// See [`crate::chem::ops_per_step`] for why the allowance is per step and
    /// not a split of a per-life pot: it is the only thing in the objective that
    /// prices emission length.
    ///
    /// Was `ops_per_bit`, which stopped being true when a step became the
    /// program's own choice of 1..=168 stream bits. Deserialised checkpoints
    /// written under the old name still load.
    #[serde(alias = "ops_per_bit")]
    pub ops_per_step: usize,
    /// Hard total ISA ops per prediction life. `0` = derive as
    /// `ops_per_step × train_bits` ([`Config::resolve_hard_ops_budget`]) — the
    /// scaling that keeps compute rent *invariant* when the window grows,
    /// since rent only ever enters as `compute / hard_ops_budget` and granted
    /// compute scales with the window's step count.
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
    /// `hard_ops_budget = 4194304` and `train_bytes = 4096`; the shipping
    /// defaults are `8388608` and `8192`, the same ratio, so the rent is
    /// unchanged — that invariance is why the description-length window move
    /// could scale both together. The budget used to be `128e6`, so the
    /// shipped default rent was 30× off from the shipped default budget.
    /// Re-derive on any change that moves the *ratio* of the three.
    pub mem_coeff: f64,
    /// κ: bits-per-byte charged per e-fold of compute above `hard_ops_budget`.
    /// Score is `bpb + κ·ln(1 + compute/budget)`. See [`crate::fitness::score`].
    pub efficiency_kappa: f64,
    /// Instructions offered to the parent's replication-chemistry walk at
    /// birth (one per injected noise bit). **Default 0 = off**: the chemistry
    /// is opt-in, so the harness dose below is the *entire* birth mutation
    /// load and its expressed consequence is measurable
    /// (`birth/expressed_frac`).
    ///
    /// It defaulted to 128, and that made the mutation load unspecifiable: on
    /// an unstructured tape the walk executed ~128 random words per birth and
    /// was 95–99% of all cell changes, so `birth_mutation_cells` — the knob
    /// the Eigen error-threshold reasoning is hung on — governed 1–5% of the
    /// actual dose. Chemistry is a research direction on top of a working
    /// loop, not a default physics.
    pub replication_ops: usize,
    /// Harness mutation dose: expected **cells** changed per birth. With the
    /// replication chemistry opt-in (off by default), this is the whole birth
    /// mutation load.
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
    /// Probability that a birth draws its content dose from a heavy-tailed
    /// power law (`min(⌊u⁻²⌋, 64)`, tail exponent β = 1.5 — the fast-GA
    /// operator) instead of `birth_mutation_cells`. Default `0.1`.
    ///
    /// This is the variation half of the answer to the measured clock plateau:
    /// the step out of the byte-position marginal needs several *coordinated*
    /// cell changes whose intermediates do not pay (`examples/first_step.rs`
    /// found no single-cell rescue at all), which is a jump function, and
    /// heavy-tailed mutation is the canonical operator for jump functions. A
    /// `1 − heavy_p` share of births still carries the base dose, so the
    /// error-threshold ceiling the base dose was sized against survives; the
    /// mean dose rises from 2.0 to ≈ 3.3. `0` = off, restoring the constant
    /// dose exactly. See [`crate::genome::replicate`].
    #[serde(default = "Config::default_birth_heavy_tail_p")]
    pub birth_heavy_tail_p: f64,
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
    /// Share of the handcrafted seed allocation occupied by the adaptive
    /// within-byte chain scaffold. The scaffold supplies control flow and
    /// address arithmetic and an untyped executable garden: its probability
    /// table starts at 1/2 and is learned online during every prediction life,
    /// so initialization never reads corpus statistics or specifies cross-byte
    /// wiring. The remainder keeps the legacy predictor species. Default 0.5.
    #[serde(default = "Config::default_chain_seed_share")]
    pub chain_seed_share: f64,
    /// Share of adaptive-chain seeds whose neutral code garden is prewired as
    /// the typed lag-8 bridge control. Default 0: cross-byte wiring is not
    /// supplied to discovery runs. Set to 1 for the activation control.
    #[serde(default)]
    pub chain_bridge_seed_share: f64,
    /// Share of adaptive-chain seeds replaced by the constructed low5
    /// previous-byte learner. It learns its blank table online and supplies no
    /// corpus statistics, but does supply the cross-byte architecture. Fresh
    /// default 0.05; old serialized configs replay with 0.
    #[serde(default)]
    pub chain_low5_seed_share: f64,
    /// Mutation-site count planted in mutating-replicator seeds.
    pub seed_mut_sites: usize,
    /// **Exploit gate**: the top `select_frac` of the ranked population supplies
    /// the ordinary exponential parent distribution (default `0.25` = top
    /// quarter). [`Config::select_explore_frac`] reserves a small birth share
    /// for systematic full-support lineage survival.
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
    /// Birth share reserved for systematic sampling across the full finite
    /// ranking. This adds no evaluations: it spends a small share of the fixed
    /// offspring budget on survival through transient noisy-window reversals.
    /// Every descendant still goes through ordinary mutation; these are not
    /// elites. Fresh default 0.05. Old serialized configs replay with 0.
    #[serde(default)]
    pub select_explore_frac: f64,
    /// Optional exact clones of the best (no replication). Default **0**:
    /// selection already prefers winners; free elites are a thick extra law.
    pub elite: usize,
    /// Parent-selection scheme: `rank` (default) or `qd` (MAP-Elites archive).
    /// See [`Selection`]. Under `qd`, `select_frac`/`select_rank_temp` still
    /// shape the reported rank diagnostics but no longer choose parents.
    #[serde(default)]
    pub selection: Selection,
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
    /// Optional two-parent crossover probability after replication. **Default
    /// 0 = off.** As implemented it is a two-point transplant at independent
    /// uniform offsets — expected segment `L/3`, ~341 cells of an *unrelated*
    /// program — and measured on the reference organism at `p = 1` it is
    /// overwhelmingly destructive, not recombination. Keep the knob for
    /// reproducing that measurement; do not ship it on.
    pub crossover_p: f64,
    /// Validate elites every this many gens (0 = only final).
    pub val_every: usize,
    /// Parallel CPU evaluation (rayon). Not a CLI flag — eval is deterministic
    /// either way; tests and the GPU-parity harness turn it off to keep their
    /// CPU reference runs out of nested rayon pools.
    pub parallel: bool,
    /// JSONL metrics path (optional; off by default — prefer TensorBoard).
    pub metrics_jsonl: Option<PathBuf>,
    /// TensorBoard logdir (default `runs/seed{N}/tb`, so each seed's
    /// checkpoints — written to the logdir's parent — get their own directory).
    /// Native tfevents, no postprocess.
    pub tb_logdir: Option<PathBuf>,
    /// Exact recovery cadence in monotonic seconds. `0` disables run
    /// persistence for tests/library callers; production values are 5–10 min.
    #[serde(default = "Config::default_checkpoint_every_secs")]
    pub checkpoint_every_secs: u64,
    /// Existing run directory to resume. This invocation-only location is not
    /// part of the serialized evolutionary configuration identity.
    #[serde(skip)]
    pub resume: Option<PathBuf>,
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
    ///
    /// Default **0.002**, and the size is a consequence of how wide val is.
    ///
    /// The retired 0.05 was sized against *sampling* noise: when `val_bytes`
    /// was 16384, a val reading was a two-window estimate carrying the
    /// window-difficulty sd (~0.077 bpb, `examples/selection_snr.rs`), so a
    /// 1e-4 threshold let sub-noise wiggle reset patience forever and the stop
    /// never fired. `val_bytes` is now 4,000,000 — the *same* 488 windows every
    /// pass — so a val reading is a deterministic function of the genome and
    /// that sampling noise is simply gone. Keeping 0.05 would instead stop a
    /// run that is genuinely improving: from a seeded 4.2959 organism the
    /// available steps are hill-climbing steps, an order of magnitude under the
    /// old threshold, so patience would expire while val was still falling.
    /// This is now a plateau detector, which is what it was always meant to be.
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

    /// serde default for [`Config::birth_heavy_tail_p`]: **0, not the shipping
    /// 0.1.** A config JSON written before the field existed describes a run
    /// whose births all carried the constant dose; loading it with the tail on
    /// would silently change the physics it records. Fresh configs get 0.1
    /// from [`Default`] and the CLI.
    fn default_birth_heavy_tail_p() -> f64 {
        0.0
    }

    /// Old serialized configs predate the adaptive chain scaffold and must
    /// replay their original generation-zero population exactly.
    fn default_chain_seed_share() -> f64 {
        0.0
    }
}

impl Config {
    fn default_checkpoint_every_secs() -> u64 {
        600
    }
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
            thin_io: false,
            // Fixed physics constant; equals the auto share at this window
            // and budget (8388608 / 65536). See the field docs.
            ops_per_step: 128,
            // `ops_per_step × train_bits` — the ratio `DEFAULT_MEM_COEFF` and
            // compute rent are calibrated against, at the 8192-byte window the
            // description-length charge requires (see `fitness::score`).
            // Doubling window and budget together left the rent invariant. It
            // used to be 128e6, which made the default config internally
            // inconsistent — rent 30× too steep for its own budget — and gave
            // a different meaning to every looping program (see the field docs
            // and `Opcode::Halt`).
            hard_ops_budget: 8_388_608,
            mem_coeff: Self::DEFAULT_MEM_COEFF,
            efficiency_kappa: crate::fitness::score::DEFAULT_KAPPA,
            replication_ops: 0,
            birth_mutation_cells: 2.0,
            birth_heavy_tail_p: 0.1,
            birth_mutation_jump_p: 0.25,
            birth_mutation_min_step: 1e-4,
            birth_length_p: 0.02,
            seed_frac: 0.5,
            chain_seed_share: 0.5,
            chain_bridge_seed_share: 0.0,
            chain_low5_seed_share: 0.05,
            seed_mut_sites: 6,
            select_frac: 0.25,
            select_rank_temp: 0.1,
            select_explore_frac: 0.05,
            elite: 0,
            selection: Selection::default(),
            // The window at which charging description length is *resolved* in
            // the learner's favour: +0.058 ± 0.012 bpb at 8192 vs −0.011 ±
            // 0.010 (noise) at the old 4096. See `fitness::description_rent`.
            train_bytes: 8192,
            // Nearly the whole official 4,008,800-byte validation text. The
            // named split remains outside the rotating train pool regardless;
            // this size removes the old two-window champion lottery.
            val_bytes: 4_000_000,
            eps: DEFAULT_EPS,
            seed: 1,
            data: PathBuf::from("../parameter-golf/data/tokenizer_corpus"),
            crossover_p: 0.0,
            val_every: 5,
            parallel: true,
            metrics_jsonl: None,
            tb_logdir: None,
            checkpoint_every_secs: 600,
            resume: None,
            analytics_sample: 32,
            analytics_every: 5,
            device: Device::Auto,
            birth_threads: 16,
            early_stop_patience: 200,
            early_stop_delta: 0.002,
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
        // Mutator-site words must fit on the tape after the replicate entry,
        // with one word reserved for the terminal jump — a seed that quietly
        // plants fewer mutators than asked for is a worse failure than a
        // rejected config. Targets do not bound this: they cycle over the
        // predictor island, which is inside the absolute window and nameable
        // from anywhere (see `genome::seeds::plant_mutating_replicator`).
        let re = crate::genome::seeds::replicate_entry(self.n_init);
        let max_sites = self.n_init.saturating_sub(re).saturating_sub(INSN_STRIDE) / INSN_STRIDE;
        if self.seed_mut_sites > max_sites {
            return Err(format!(
                "seed_mut_sites={} exceeds what fits between replicate entry and the tape end; \
                 need <= {max_sites} at n_init={}",
                self.seed_mut_sites, self.n_init
            ));
        }
        if !(0.0..=1.0).contains(&self.seed_frac) || !self.seed_frac.is_finite() {
            return Err("seed_frac must be finite and in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.chain_seed_share) || !self.chain_seed_share.is_finite() {
            return Err("chain_seed_share must be finite and in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.chain_bridge_seed_share)
            || !self.chain_bridge_seed_share.is_finite()
        {
            return Err("chain_bridge_seed_share must be finite and in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.chain_low5_seed_share)
            || !self.chain_low5_seed_share.is_finite()
        {
            return Err("chain_low5_seed_share must be finite and in [0, 1]".into());
        }
        if self.chain_bridge_seed_share + self.chain_low5_seed_share > 1.0 {
            return Err("chain_bridge_seed_share + chain_low5_seed_share must be <= 1".into());
        }
        if self.seed_frac > 0.0
            && self.chain_seed_share > 0.0
            && self.chain_low5_seed_share > 0.0
            && self.n_max < crate::genome::CROSS_BYTE_CHAIN_MIN_LEN
        {
            return Err(format!(
                "chain_low5_seed_share > 0 requires n_max >= {} (got {})",
                crate::genome::CROSS_BYTE_CHAIN_MIN_LEN,
                self.n_max
            ));
        }
        if !(0.0 < self.select_frac && self.select_frac <= 1.0) || !self.select_frac.is_finite() {
            return Err("select_frac must be in (0, 1] (exploit gate fraction)".into());
        }
        if self.select_rank_temp < 0.0 || !self.select_rank_temp.is_finite() {
            return Err(
                "select_rank_temp must be finite and >= 0 (decay length / gate size)".into(),
            );
        }
        if !(0.0..=1.0).contains(&self.select_explore_frac) || !self.select_explore_frac.is_finite()
        {
            return Err("select_explore_frac must be finite and in [0, 1]".into());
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
        // ops_per_step == 0 means auto allocation; hard_ops_budget == 0 means
        // derive from the share and window (`resolve_hard_ops_budget`). Both
        // at once is circular.
        if self.hard_ops_budget == 0 && self.ops_per_step == 0 {
            return Err(
                "hard_ops_budget and ops_per_step cannot both be 0 (auto): each derives from the other".into(),
            );
        }
        if self.train_bytes == 0 {
            return Err("train_bytes must be > 0".into());
        }
        // The CUDA kernel takes the budget as `i32`; past 2^31 the two
        // backends would run genuinely different machines.
        if self.hard_ops_budget > i32::MAX as usize {
            return Err(format!(
                "hard_ops_budget {} exceeds the CUDA kernel's i32 range ({})",
                self.hard_ops_budget,
                i32::MAX
            ));
        }
        // A per-step share below the *optimal* tile-op price cannot fire a
        // BlockMac, ever: every tile word — live or dangling, both priced at
        // 64 minimum — stalls for the whole run. That silently deletes the op
        // from the expressible ISA while ops accounting still reads near-full
        // (a stall charges 1 unit and walks on). It is exactly how the
        // `train_bytes = 65536` description-length row got starved: the auto
        // share there was 8 units/step. Under the locked physics the share is
        // a constant (128); reject the degenerate region instead of evolving
        // inside it unawares. To scale the window, scale the budget with it
        // (`hard_ops_budget = 0` derives it) rather than diluting the share.
        let share = if self.ops_per_step > 0 {
            self.ops_per_step
        } else {
            self.hard_ops_budget / self.train_bits()
        };
        let mac_min = crate::chem::block_mac_cost_optimal();
        if share < mac_min {
            return Err(format!(
                "per-step ops share {share} cannot fire even an optimally aligned tile op \
                 (BLOCK_MAC costs {mac_min}): every tile word would stall for the whole run. \
                 Raise ops_per_step / hard_ops_budget, or shrink train_bytes"
            ));
        }
        // The dual degeneracy: a budget below `share * train_bits` runs out
        // partway through a one-bit emitter's life (its `n_steps` is
        // `train_bits`) while an eight-bit emitter never feels it, silently
        // tilting the emission-width trade the cost model exists to price. At
        // the defaults the two sides are exactly equal, so equality must pass.
        if self.hard_ops_budget > 0
            && share.saturating_mul(self.train_bits()) > self.hard_ops_budget
        {
            return Err(format!(
                "hard_ops_budget {} is below ops_per_step * train_bits = {}: a one-bit emitter \
                 exhausts the budget partway through every life while wider emitters never do. \
                 Scale the budget with the window (`hard_ops_budget = 0` derives it)",
                self.hard_ops_budget,
                share.saturating_mul(self.train_bits()),
            ));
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
        if self.checkpoint_every_secs != 0 && !(300..=600).contains(&self.checkpoint_every_secs) {
            return Err("checkpoint_every_secs must be 0 or in [300, 600]".into());
        }
        // Upper bound: past a few cells per birth the population is over Eigen's
        // error threshold and nothing can be maintained, so a large value is
        // always a mistake rather than an aggressive setting.
        if !(0.0..=64.0).contains(&self.birth_mutation_cells) {
            return Err("birth_mutation_cells must be in [0, 64] (cells per birth)".into());
        }
        // Reaches `rng.gen_bool` in the birth loop, which panics outside [0,1].
        if !(0.0..=1.0).contains(&self.birth_heavy_tail_p) {
            return Err("birth_heavy_tail_p must be in [0, 1]".into());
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
            thin_io: self.thin_io,
            cells: self.birth_mutation_cells,
            heavy_p: self.birth_heavy_tail_p,
            jump_p: self.birth_mutation_jump_p,
            min_step: self.birth_mutation_min_step,
            length_p: self.birth_length_p,
        }
    }

    /// Back-compat alias used in older call sites: preferred init length.
    pub fn n(&self) -> usize {
        self.n_init
    }

    /// Exponential exploit gate size: `⌈select_frac · pop⌉`.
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

    /// Resolve a `hard_ops_budget` of `0` to `ops_per_step × train_bits` — the
    /// budget at which a one-bit emitter running its full share every step
    /// exactly exhausts the life.
    ///
    /// This is the scaling that keeps rent invariant when the window changes:
    /// rent only ever enters the score as `compute / hard_ops_budget`
    /// ([`crate::fitness::score`]) and granted compute scales with the
    /// window's step count, so deriving the budget from the window cancels the
    /// window out. Growing `--train-bytes` with an unchanged explicit budget
    /// silently steepens rent instead (see [`Config::mem_coeff`]).
    ///
    /// Called at the top of [`crate::pop::evolve`]; harmless to call twice.
    pub fn resolve_hard_ops_budget(&mut self) {
        if self.hard_ops_budget == 0 {
            self.hard_ops_budget = self.ops_per_step.saturating_mul(self.train_bits());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defaults sit exactly on the boundary (`128 · 65536 = 8388608`), so
    /// equality must pass; doubling the window without the budget must not.
    #[test]
    fn validate_rejects_a_budget_below_one_full_bit_life() {
        let cfg = Config::default();
        assert_eq!(cfg.ops_per_step * cfg.train_bits(), cfg.hard_ops_budget);
        cfg.validate().expect("defaults must validate");

        let doubled_window = Config {
            train_bytes: 2 * cfg.train_bytes,
            val_bytes: 4 * cfg.val_bytes,
            ..cfg.clone()
        };
        let err = doubled_window
            .validate()
            .expect_err("a budget half a one-bit life short must be rejected");
        assert!(err.contains("hard_ops_budget"), "wrong error: {err}");

        // The prescribed fix — derive the budget from the window — validates.
        let mut rescaled = doubled_window;
        rescaled.hard_ops_budget = 0;
        rescaled.resolve_hard_ops_budget();
        rescaled.validate().expect("derived budget must validate");
    }

    #[test]
    fn low5_seed_share_requires_room_and_a_disjoint_chain_allocation() {
        let too_short = Config {
            n_max: crate::genome::CROSS_BYTE_CHAIN_MIN_LEN - 1,
            ..Config::default()
        };
        assert!(too_short.validate().unwrap_err().contains("n_max"));

        Config {
            n_max: 2048,
            chain_seed_share: 0.0,
            ..Config::default()
        }
        .validate()
        .expect("disabled chain allocation must not require low5 tape room");

        let overlapping = Config {
            chain_bridge_seed_share: 0.96,
            chain_low5_seed_share: 0.05,
            ..Config::default()
        };
        assert!(overlapping.validate().unwrap_err().contains("must be <= 1"));

        let mut old = serde_json::to_value(Config::default()).unwrap();
        old.as_object_mut().unwrap().remove("chain_low5_seed_share");
        old.as_object_mut().unwrap().remove("select_explore_frac");
        old.as_object_mut().unwrap().remove("checkpoint_every_secs");
        let replay: Config = serde_json::from_value(old).unwrap();
        assert_eq!(replay.chain_low5_seed_share, 0.0);
        assert_eq!(replay.select_explore_frac, 0.0);
        assert_eq!(replay.checkpoint_every_secs, 600);
    }

    #[test]
    fn exploration_share_must_be_a_probability() {
        for invalid in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            let cfg = Config {
                select_explore_frac: invalid,
                ..Config::default()
            };
            assert!(
                cfg.validate().unwrap_err().contains("select_explore_frac"),
                "accepted invalid exploration share {invalid}"
            );
        }
    }

    #[test]
    fn recovery_cadence_is_disabled_or_five_to_ten_minutes() {
        for seconds in [0, 300, 600] {
            let cfg = Config {
                checkpoint_every_secs: seconds,
                ..Config::default()
            };
            cfg.validate().unwrap();
        }
        for seconds in [1, 299, 601] {
            let cfg = Config {
                checkpoint_every_secs: seconds,
                ..Config::default()
            };
            assert!(cfg
                .validate()
                .unwrap_err()
                .contains("checkpoint_every_secs"));
        }
    }
}
