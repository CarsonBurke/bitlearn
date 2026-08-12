//! Cheap run checkpoints: best genomes + a short ring of validation snapshots.
//!
//! Layout under `run_dir` (usually parent of `tb/`):
//! ```text
//! best_genome.json       # global champion (held-out val bpb; train score when val is off)
//! last_gen_best.json     # best of the most recent generation (overwritten)
//! chem_latest.json       # chemistry census for last gen's train best
//! chem_history.jsonl     # append-only chemistry per gen, this run only
//! val_history.jsonl      # one JSON object per validation episode, this run only
//! val_latest.json        # last validation snapshot (easy to open)
//! ```
//!
//! The history files are truncated in [`RunCheckpoints::create`]: appending is
//! what makes a single run cheap to record, but a *second* run pointed at the
//! same directory would silently concatenate two runs' generations into one
//! file, with the generation counter resetting mid-stream.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::chem::{
    context_dependence, context_sensitivity, eval_genome_trace, ChemProfile, EvalStats,
};
use crate::data::BitSlice;

/// How many validation snapshots to keep in the ring (also full history in jsonl).
pub const VAL_HISTORY_KEEP: usize = 8;

/// Fixed short preview length (codepoints) for val snapshots — cheap.
pub const VAL_PREVIEW_CPS: usize = 96;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValPreviewChar {
    pub ch: String,
    pub nll: f64,
    /// 0 = easy .. 9 = hard (for heat strings).
    pub heat: u8,
    pub match_map: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValSnapshot {
    pub generation: usize,
    pub genome_len: usize,
    pub train_bpb: f64,
    pub train_score: f64,
    pub val_bpb: f64,
    pub val_score: f64,
    /// Ops executed **per life**, averaged over the val windows — not the total
    /// across the episode. Directly comparable to a train score's `best_ops`.
    pub val_ops: usize,
    pub unigram_val_bpb: f64,
    pub gap_vs_unigram: f64,
    /// Passage preview: true characters in order.
    pub preview_text: String,
    /// Same length heat digits (surprisal decile).
    pub preview_heat: String,
    pub preview_chars: Vec<ValPreviewChar>,
    /// bpb of the **first val window life in full**, not of the rendered prefix.
    /// Close to `val_bpb` (which pools all windows) by construction; a large gap
    /// means the windows differ, not that the preview is a different protocol.
    pub preview_bpb: f64,
    /// Mean per-slot variance of the emitted motor probabilities across the
    /// preview. `0.0` means the champion emits one fixed prediction forever —
    /// the `runs/full_cp5` collapse mode, not slow learning.
    #[serde(default)]
    pub context_sensitivity: f64,
    /// Mean |Δp| between two disjoint val windows. `Some(0.0)` means the output
    /// is a function of time alone: the organism never reads its sensor. This is
    /// the metric that separates a real predictor from a clock. `None` when the
    /// val stream is too short to supply a second disjoint window.
    ///
    /// `Option` rather than a NaN sentinel: `serde_json` writes NaN as `null`,
    /// which `#[serde(default)]` does *not* rescue — deserializing `null` into
    /// `f64` fails, making the whole history file unreadable.
    #[serde(default)]
    pub context_dependence: Option<f64>,
    #[serde(default)]
    pub chem: Option<ChemProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChemSnapshot {
    pub generation: usize,
    pub train_bpb: f64,
    pub train_score: f64,
    pub chem: ChemProfile,
}

pub struct RunCheckpoints {
    pub run_dir: PathBuf,
}

impl RunCheckpoints {
    pub fn create(run_dir: impl Into<PathBuf>) -> std::io::Result<Self> {
        let run_dir = run_dir.into();
        fs::create_dir_all(&run_dir)?;
        let ckpt = Self { run_dir };
        // Fresh run, fresh histories: the per-gen writers append, so without
        // this a rerun into the same dir concatenates two runs' histories.
        for path in [ckpt.chem_history_path(), ckpt.val_history_path()] {
            match fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        Ok(ckpt)
    }

    pub fn from_tb_logdir(tb: &Path) -> std::io::Result<Self> {
        let run_dir = tb
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("runs/default"));
        Self::create(run_dir)
    }

    pub fn best_genome_path(&self) -> PathBuf {
        self.run_dir.join("best_genome.json")
    }

    pub fn last_gen_best_path(&self) -> PathBuf {
        self.run_dir.join("last_gen_best.json")
    }

    pub fn val_history_path(&self) -> PathBuf {
        self.run_dir.join("val_history.jsonl")
    }

    pub fn val_latest_path(&self) -> PathBuf {
        self.run_dir.join("val_latest.json")
    }

    /// Overwrite global champion genome (JSON f32 vector).
    pub fn save_best_genome(&self, genome: &[f32]) -> std::io::Result<()> {
        save_genome_json(&self.best_genome_path(), genome)
    }

    /// Overwrite this generation's best genome.
    pub fn save_gen_best(&self, genome: &[f32]) -> std::io::Result<()> {
        save_genome_json(&self.last_gen_best_path(), genome)
    }

    /// Append val snapshot to jsonl + write val_latest.json.
    pub fn record_val(&self, snap: &ValSnapshot) -> std::io::Result<()> {
        if let Some(parent) = self.val_history_path().parent() {
            fs::create_dir_all(parent)?;
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.val_history_path())?;
        serde_json::to_writer(&mut f, snap).map_err(json_io)?;
        f.write_all(b"\n")?;
        let latest = File::create(self.val_latest_path())?;
        serde_json::to_writer_pretty(latest, snap).map_err(json_io)?;
        Ok(())
    }

    pub fn chem_latest_path(&self) -> PathBuf {
        self.run_dir.join("chem_latest.json")
    }

    pub fn chem_history_path(&self) -> PathBuf {
        self.run_dir.join("chem_history.jsonl")
    }

    /// Overwrite chem_latest + append chem_history (tiny JSON).
    pub fn record_chem(&self, snap: &ChemSnapshot) -> std::io::Result<()> {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.chem_history_path())?;
        serde_json::to_writer(&mut f, snap).map_err(json_io)?;
        f.write_all(b"\n")?;
        let latest = File::create(self.chem_latest_path())?;
        serde_json::to_writer_pretty(latest, snap).map_err(json_io)?;
        Ok(())
    }
}

fn save_genome_json(path: &Path, genome: &[f32]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    // Compact LE f32 blob + tiny JSON sidecar path: prefer raw `.f32` for speed,
    // keep `.json` for `predict` / human tools when extension is json.
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        let f = File::create(path)?;
        serde_json::to_writer(f, genome).map_err(json_io)?;
        // Also write sibling binary for fast reloads.
        let bin = path.with_extension("f32");
        write_genome_f32(&bin, genome)?;
        return Ok(());
    }
    write_genome_f32(path, genome)
}

fn write_genome_f32(path: &Path, genome: &[f32]) -> std::io::Result<()> {
    let mut f = File::create(path)?;
    let mut buf = Vec::with_capacity(genome.len() * 4);
    for &x in genome {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    f.write_all(&buf)
}

fn json_io(e: serde_json::Error) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Other, e)
}

/// Validation preview: one **full-length** val life, rendered truncated.
///
/// The life must span a whole `window_bytes` window even though only the first
/// `max_chars` characters are shown. `hard_ops_budget` is a per-life total split
/// across the life's steps, so a 96-character preview life would run at a
/// several-hundred-fold larger ops-per-step share than the organism was ever
/// selected under — which is why `preview_bpb` used to bear no relation to
/// `val_bpb`. Render a slice of the real life instead of living a slice.
#[derive(Debug, Clone)]
pub struct ValPreview {
    /// Stats for the whole window life, not just the rendered prefix.
    pub stats: EvalStats,
    /// True characters in order.
    pub text: String,
    /// Same-length heat digits (surprisal decile, against 8 bits per byte).
    pub heat: String,
    pub chars: Vec<ValPreviewChar>,
    pub bpb: f64,
    /// See [`context_sensitivity`]: 0.0 ⇒ the motor never moves at all.
    pub context_sensitivity: f64,
    /// See [`context_dependence`]: `Some(0.0)` ⇒ output is a function of time,
    /// not input. `None` when the val stream has no second disjoint window.
    pub context_dependence: Option<f64>,
}

pub fn build_val_preview(
    genome: &[f32],
    val: &BitSlice<'_>,
    window_bytes: usize,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
    max_chars: usize,
) -> ValPreview {
    let mut windows = val.byte_windows(window_bytes);
    let Some(first) = windows.next().filter(|w| !w.is_empty()) else {
        return ValPreview {
            stats: EvalStats::default(),
            text: String::new(),
            heat: String::new(),
            chars: Vec::new(),
            bpb: f64::INFINITY,
            context_sensitivity: 0.0,
            context_dependence: None,
        };
    };
    let (stats, trace) = eval_genome_trace(genome, &first, ops_per_step, eps, hard_ops_budget);
    let preview_bpb = stats.bpb();

    // Fold the per-bit trace back into bytes. The organism's emission length is
    // its own decision and need not divide 8, so records are grouped by their
    // stream position rather than by step.
    let n_bytes = first.n_bytes();
    let mut nll_by_byte = vec![0.0f64; n_bytes];
    let mut matched = vec![true; n_bytes];
    for rec in &trace {
        let i = rec.pos / 8;
        if i >= n_bytes {
            continue;
        }
        nll_by_byte[i] += rec.nll_bits;
        // MAP decode of this bit against the truth. A byte "matches" only if
        // every one of its eight bits did.
        matched[i] &= u8::from(rec.p >= 0.5) == rec.true_bit;
    }

    // Windows cut on byte counts, so one may start mid-character; the lossy
    // decode renders that as U+FFFD instead of dropping the prefix.
    let text_src = String::from_utf8_lossy(first.bytes).into_owned();
    let mut text = String::new();
    let mut heat = String::new();
    let mut chars = Vec::with_capacity(max_chars);
    for (off, ch) in text_src.char_indices().take(max_chars) {
        let len = ch.len_utf8();
        // A replacement char stands in for bytes that are not a character at
        // all, so its span in the source may differ from `len_utf8`; clamping
        // keeps the accounting inside the window either way.
        let end = (off + len).min(n_bytes);
        let nll: f64 = nll_by_byte[off.min(n_bytes)..end].iter().sum();
        let hit = matched[off.min(n_bytes)..end].iter().all(|&m| m);
        let disp = match ch {
            '\n' => "↵".to_string(),
            '\t' => "\\t".to_string(),
            c if c.is_control() => format!("U+{:04X}", c as u32),
            c => c.to_string(),
        };
        // Scaled against 8 bits per byte — the blank tape's price, and the top
        // of the range anything not actively wrong can reach.
        let per_byte = if end > off {
            nll / (end - off) as f64
        } else {
            0.0
        };
        let h = ((per_byte / 8.0) * 9.0).round().clamp(0.0, 9.0) as u8;
        heat.push(char::from(b'0' + h));
        if ch == '\n' {
            text.push('↵');
        } else if ch.is_control() {
            text.push('·');
        } else {
            text.push(ch);
        }
        chars.push(ValPreviewChar {
            ch: disp,
            nll,
            heat: h,
            match_map: hit,
        });
    }
    // Second, disjoint window of the same val stream: if the champion emits the
    // identical sequence on both, its output does not depend on its input.
    let dependence = windows.next().filter(|w| !w.is_empty()).map(|other| {
        context_dependence(genome, &first, &other, ops_per_step, eps, hard_ops_budget)
    });

    ValPreview {
        context_sensitivity: context_sensitivity(&trace),
        context_dependence: dependence,
        stats,
        text,
        heat,
        chars,
        bpb: preview_bpb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(dep: Option<f64>) -> ValSnapshot {
        ValSnapshot {
            generation: 3,
            genome_len: 512,
            train_bpb: 5.8,
            train_score: 6.1,
            val_bpb: 5.79,
            val_score: 6.0,
            val_ops: 12,
            unigram_val_bpb: 13.8,
            gap_vs_unigram: -8.0,
            preview_text: "abc".into(),
            preview_heat: "234".into(),
            preview_chars: Vec::new(),
            preview_bpb: 5.5,
            context_sensitivity: 0.0,
            context_dependence: dep,
            chem: None,
        }
    }

    /// `val_history.jsonl` must survive a round-trip. A NaN sentinel here would
    /// serialize to `null`, which `#[serde(default)]` does not rescue for a bare
    /// `f64` — one short val stream would make the whole history unreadable.
    #[test]
    fn val_snapshot_round_trips_with_and_without_dependence() {
        for dep in [None, Some(0.0), Some(0.125)] {
            let s = serde_json::to_string(&snap(dep)).expect("serialize");
            let back: ValSnapshot = serde_json::from_str(&s).expect("deserialize");
            assert_eq!(back.context_dependence, dep, "json was: {s}");
        }
    }

    /// Old snapshots written before these fields existed must still load.
    #[test]
    fn val_snapshot_tolerates_missing_new_fields() {
        let mut v = serde_json::to_value(snap(Some(0.5))).unwrap();
        let obj = v.as_object_mut().unwrap();
        obj.remove("context_dependence");
        obj.remove("context_sensitivity");
        let back: ValSnapshot = serde_json::from_value(v).expect("deserialize legacy");
        assert_eq!(back.context_dependence, None);
        assert_eq!(back.context_sensitivity, 0.0);
    }
}
