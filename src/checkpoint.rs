//! Cheap run checkpoints: best genomes + a short ring of validation snapshots.
//!
//! Layout under `run_dir` (usually parent of `tb/`):
//! ```text
//! best_genome.json       # global best (train score); always current champion
//! last_gen_best.json     # best of the most recent generation (overwritten)
//! val_history.jsonl      # one JSON object per validation episode
//! val_latest.json        # last validation snapshot (easy to open)
//! ```

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::chem::{eval_genome_trace, EvalStats};
use crate::data::CpSlice;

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
    pub val_ops: usize,
    pub unigram_val_bpb: f64,
    pub gap_vs_unigram: f64,
    /// Passage preview: true characters in order.
    pub preview_text: String,
    /// Same length heat digits (surprisal decile).
    pub preview_heat: String,
    pub preview_chars: Vec<ValPreviewChar>,
    pub preview_bpb: f64,
}

pub struct RunCheckpoints {
    pub run_dir: PathBuf,
}

impl RunCheckpoints {
    pub fn create(run_dir: impl Into<PathBuf>) -> std::io::Result<Self> {
        let run_dir = run_dir.into();
        fs::create_dir_all(&run_dir)?;
        Ok(Self { run_dir })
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

/// Build a cheap validation preview from a short prefix of the val stream.
pub fn build_val_preview(
    genome: &[f32],
    val: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
    max_cps: usize,
) -> (EvalStats, String, String, Vec<ValPreviewChar>, f64) {
    let n = val.n_cp.min(max_cps);
    if n == 0 {
        return (
            EvalStats::default(),
            String::new(),
            String::new(),
            Vec::new(),
            f64::INFINITY,
        );
    }
    let preview = CpSlice {
        bits: &val.bits[..n * crate::config::CP_BITS],
        byte_lens: &val.byte_lens[..n],
        n_cp: n,
    };
    let (stats, trace) = eval_genome_trace(genome, &preview, ops_per_step, eps, hard_ops_budget);
    let preview_bpb = stats.bpb();
    let mut text = String::new();
    let mut heat = String::new();
    let mut chars = Vec::with_capacity(trace.len());
    for rec in &trace {
        let ch = char::from_u32(rec.true_cp).unwrap_or('\u{FFFD}');
        let disp = match ch {
            '\n' => "↵".to_string(),
            '\t' => "\\t".to_string(),
            c if c.is_control() => format!("U+{:04X}", c as u32),
            c => c.to_string(),
        };
        let h = ((rec.nll_bits / 21.0) * 9.0).round().clamp(0.0, 9.0) as u8;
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
            nll: rec.nll_bits,
            heat: h,
            match_map: rec.true_cp == rec.pred_cp,
        });
    }
    (stats, text, heat, chars, preview_bpb)
}
