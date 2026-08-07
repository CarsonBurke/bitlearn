//! Runtime configuration shared by CLI and library callers.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Default clamp for motor probabilities (keeps BNLL finite).
pub const DEFAULT_EPS: f64 = 1e-6;

/// Soft-bits per instruction word (opcode, dest, src_a, src_b).
pub const INSN_STRIDE: usize = 4;

/// Number of opcodes in the fixed ISA.
pub const NUM_OPCODES: usize = 8;

/// Bits to represent a Unicode scalar value (0 ..= 0x10FFFF).
pub const CP_BITS: usize = 21;

/// Max learned patch size in codepoints for K_IN / K_OUT.
pub const K_MAX: usize = 8;

// ── Port layout (codepoint-aligned patches) ──────────────────────────
//
// C[0]              IP
// C[1]              LEN   (soft length proposal at birth)
// C[2]              K_IN  (soft → 1..=K_MAX context codepoints)
// C[3]              K_OUT (soft → 1..=K_MAX predicted codepoints)
// C[SENSOR_BASE ..) sensor patch: K_MAX * CP_BITS soft bits
// C[MOTOR_BASE  ..) motor  patch: K_MAX * CP_BITS soft bits
// C[BULK_START  ..) free bulk

pub const IP_IDX: usize = 0;
pub const LEN_IDX: usize = 1;
pub const K_IN_IDX: usize = 2;
pub const K_OUT_IDX: usize = 3;

pub const SENSOR_BASE: usize = 4;
pub const SENSOR_CELLS: usize = K_MAX * CP_BITS; // 168
pub const MOTOR_BASE: usize = SENSOR_BASE + SENSOR_CELLS; // 172
pub const MOTOR_CELLS: usize = K_MAX * CP_BITS; // 168
/// First free bulk cell after fixed ports + I/O patches.
pub const BULK_START: usize = MOTOR_BASE + MOTOR_CELLS; // 340

/// Alias: first sensor cell (thermal bath / single-bit inject).
pub const SENSOR_IDX: usize = SENSOR_BASE;
/// Alias: first motor cell (analytics / seed default).
pub const MOTOR_IDX: usize = MOTOR_BASE;

/// Absolute hardware ceiling for open-ended genome length (GPU pad width).
pub const ABSOLUTE_N_MAX: usize = 16_384;

/// Decode soft cell → patch size in `1..=K_MAX`.
#[inline]
pub fn decode_k(cell: f32) -> usize {
    let c = cell.clamp(0.0, 1.0);
    let bin = ((c * K_MAX as f32).floor() as usize).min(K_MAX.saturating_sub(1));
    bin + 1
}

/// Encode patch size `1..=K_MAX` → soft cell (bin center).
#[inline]
pub fn encode_k(k: usize) -> f32 {
    let k = k.clamp(1, K_MAX);
    ((k - 1) as f32 + 0.5) / K_MAX as f32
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
    /// If > 0: fixed ops to attempt per prediction *step* (one codepoint patch).
    /// If 0 (default): **auto** — evenly split remaining hard budget across
    /// remaining prediction steps. No artificial per-step throttle.
    pub ops_per_bit: usize,
    /// Hard total ISA ops per prediction life (very high; large-net scale).
    pub hard_ops_budget: usize,
    /// Memory rent: compute += mem_coeff * L * n_pred_bits.
    pub mem_coeff: f64,
    /// κ in log efficiency score.
    pub efficiency_kappa: f64,
    /// Ops in the replication phase (thermal noise on sensor).
    pub replication_ops: usize,
    /// Target **content** change fraction (mean |Δ| on overlap). Residual if short.
    /// Default 0.05 = 5%.
    pub birth_entropy_target: f64,
    /// Target **length** change fraction |ΔL|/(n_max−n_min). Residual if short.
    /// Default 0.02 ≈ small local length moves, not full-range jumps.
    pub birth_length_entropy_target: f64,
    /// Max ±instruction words for a single harness length step.
    pub birth_length_step_words: usize,
    /// Fraction of gen-0 population that receives seed organisms.
    pub seed_frac: f64,
    /// Mutation-site count planted in mutating-replicator seeds.
    pub seed_mut_sites: usize,
    /// Max harness fallback edits per birth (O(1); 0 disables).
    pub fallback_edits: usize,
    /// Probability of applying fallback edits even when child ≠ parent.
    pub fallback_edit_p: f64,
    /// V-MPO-style **hard gate**: only the top `select_frac` of the ranked
    /// population may parent (default `0.5` = top half). Bottom ranks get
    /// zero reproductive weight.
    pub select_frac: f64,
    /// Softmax temperature **inside** the gate, as a fraction of the gated
    /// score range: `τ = select_temp · (s_max − s_min)`.
    /// Small → peaky on the best gated agents; large → near-uniform on the gate.
    /// Default `0.5`.
    pub select_temp: f64,
    /// Optional exact clones of the best (no replication). Default **0**:
    /// with V-MPO gated softmax, freezing elites is redundant — the best
    /// already dominate parent sampling. Keep only for ablations.
    pub elite: usize,
    /// Train slice length in UTF-8 bytes (window ≈ this many bytes of codepoints).
    pub train_bytes: usize,
    /// Val slice length in UTF-8 bytes.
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
    /// Stop if best_score has not improved by `early_stop_delta` for this many gens (0 = off).
    pub early_stop_patience: usize,
    /// Minimum improvement in best_score to reset patience.
    pub early_stop_delta: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            // Ports + patches need BULK_START; leave room for seed islands.
            n_init: 512,
            n_min: 512,
            n_max: 16_384,
            pop: 10_000,
            gens: 100,
            // 0 = auto-split hard_ops_budget across remaining prediction steps.
            ops_per_bit: 0,
            // ~ large-net scale: many millions of ISA ops per life.
            hard_ops_budget: 128_000_000,
            // Small rent per cell per predicted soft-bit.
            mem_coeff: 0.25,
            efficiency_kappa: 1.0,
            replication_ops: 128,
            birth_entropy_target: 0.05,
            birth_length_entropy_target: 0.02,
            birth_length_step_words: 4,
            seed_frac: 0.5,
            seed_mut_sites: 6,
            fallback_edits: 2,
            fallback_edit_p: 0.15,
            select_frac: 0.5,
            select_temp: 0.5,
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
        // Ports + patches + room for predictor + replicate islands.
        let min_need = BULK_START + INSN_STRIDE * 24;
        if self.n_min < min_need {
            return Err(format!("n_min={} too small; need >= {}", self.n_min, min_need));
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
        if !(0.0 < self.select_frac && self.select_frac <= 1.0) || !self.select_frac.is_finite() {
            return Err("select_frac must be in (0, 1] (V-MPO hard gate fraction)".into());
        }
        if self.select_temp < 0.0 || !self.select_temp.is_finite() {
            return Err("select_temp must be finite and >= 0 (softmax τ / score range)".into());
        }
        if self.elite > self.pop {
            return Err("elite cannot exceed pop".into());
        }
        // ops_per_bit == 0 means auto allocation; allowed.
        if self.hard_ops_budget == 0 {
            return Err("hard_ops_budget must be > 0".into());
        }
        if self.train_bytes == 0 {
            return Err("train_bytes must be > 0".into());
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
        if !(0.0..=1.0).contains(&self.birth_entropy_target) {
            return Err("birth_entropy_target must be in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.birth_length_entropy_target) {
            return Err("birth_length_entropy_target must be in [0, 1]".into());
        }
        if self.birth_length_step_words == 0 {
            return Err("birth_length_step_words must be >= 1".into());
        }
        Ok(())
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

    /// Approximate train window size in soft-bits (codepoints × CP_BITS).
    pub fn train_bits(&self) -> usize {
        self.train_bytes.saturating_mul(CP_BITS)
    }

    pub fn val_bits(&self) -> usize {
        self.val_bytes.saturating_mul(CP_BITS)
    }
}
