//! TensorBoard is a derived view of the substrate's authoritative JSONL journal.
use crate::tb::TbLogger;
use anyhow::{ensure, Context, Result};
use clap::Args;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Args, Debug)]
pub struct ExportArgs {
    #[arg(long)]
    pub run_dir: PathBuf,
    /// Dedicated TensorBoard directory, including a directory under main's runs/.
    #[arg(long)]
    pub log_dir: PathBuf,
}

const SCALARS: [(&str, &str); 12] = [
    ("train_best_bpb", "fitness/best_bpb"),
    ("train_mean_bpb", "fitness/mean_bpb"),
    ("train_median_bpb", "fitness/median_bpb"),
    ("population", "population/size"),
    ("mean_site_variance", "state/mean_site_variance"),
    (
        "evidence_windows_per_candidate",
        "evidence/windows_per_candidate",
    ),
    ("scored_bytes_per_candidate", "evidence/bytes_per_candidate"),
    ("evaluated_bytes", "compute/evaluated_bytes"),
    ("mutation_dose", "birth/mutation_events"),
    ("copied_sites", "birth/copied_sites"),
    ("elapsed_seconds", "time/elapsed_seconds"),
    ("round_seconds", "time/round_seconds"),
];

/// Fully validated scalar data, so replay cannot discover malformed rows after
/// emitting the restart event that purges an existing projection.
pub(super) struct MetricRow {
    step: i64,
    scalars: [f64; SCALARS.len()],
    work: f64,
    work_tag: &'static str,
    throughput_tag: &'static str,
    selected: f64,
    selection_tag: &'static str,
    throughput: Option<f64>,
}

fn scalar(row: &Value, key: &str) -> Result<f64> {
    let value = row[key]
        .as_f64()
        .with_context(|| format!("metric lacks {key}"))?;
    ensure!(value.is_finite(), "metric {key} must be finite");
    Ok(value)
}

impl MetricRow {
    fn parse(row: &Value, schema: u32) -> Result<Option<Self>> {
        ensure!(
            row["schema"].as_u64() == Some(schema as u64)
                && row["kind"].as_str() == Some("substrate_metrics"),
            "not a substrate metric row"
        );
        let event = row["event"].as_str().context("metric lacks event")?;
        ensure!(
            matches!(event, "initial" | "round" | "stop"),
            "invalid substrate metric event"
        );
        let step = i64::try_from(
            row["generation"]
                .as_u64()
                .context("metric lacks generation")?,
        )?;
        let mut scalars = [0.0; SCALARS.len()];
        for (value, (key, _)) in scalars.iter_mut().zip(SCALARS) {
            *value = scalar(row, key)?;
        }
        let (work_key, work_tag, throughput_tag) = match schema {
            1 => (
                "block_updates",
                "compute/block_updates",
                "compute/block_updates_per_second",
            ),
            2 | 3 => (
                "site_steps",
                "compute/site_steps",
                "compute/site_steps_per_second",
            ),
            _ => anyhow::bail!("unsupported substrate metric schema"),
        };
        let work = scalar(row, work_key)?;
        let selected = scalar(row, "best_bpb")?;
        let selection_tag = match row["best_selection_source"].as_str() {
            Some("development") => "development/best_bpb",
            Some("training_windows") => "export/current_training_bpb",
            _ => anyhow::bail!("invalid metric best_selection_source"),
        };
        let elapsed = scalar(row, "elapsed_seconds")?;
        let throughput = if elapsed > 0.0 {
            let value = work / elapsed;
            ensure!(
                value.is_finite(),
                "metric {work_key} throughput must be finite"
            );
            Some(value)
        } else {
            None
        };
        // Stop repeats the final generation and has no independent evaluation.
        Ok((event != "stop").then_some(Self {
            step,
            scalars,
            work,
            work_tag,
            throughput_tag,
            selected,
            selection_tag,
            throughput,
        }))
    }

    fn write(&self, tb: &mut TbLogger) -> Result<()> {
        for (value, (_, tag)) in self.scalars.iter().zip(SCALARS) {
            tb.add_scalar(tag, *value, self.step)?;
        }
        tb.add_scalar(self.work_tag, self.work, self.step)?;
        tb.add_scalar(self.selection_tag, self.selected, self.step)?;
        tb.add_scalar("baseline/uniform_bpb", 8.0, self.step)?;
        if let Some(throughput) = self.throughput {
            tb.add_scalar(self.throughput_tag, throughput, self.step)?;
        }
        Ok(())
    }
}

pub fn write_row(tb: &mut TbLogger, row: &Value) -> Result<()> {
    if let Some(row) = MetricRow::parse(row, super::runner::SCHEMA)? {
        row.write(tb)?;
    }
    tb.flush()?;
    Ok(())
}

/// Read only committed bytes, preserving the hasher for resumed journal appends.
/// No output or journal mutation is allowed until every row has been validated.
pub(super) fn read_committed(
    journal: &mut File,
    committed: u64,
    expected: &str,
    schema: u32,
) -> Result<(Sha256, Vec<MetricRow>)> {
    ensure!(
        journal.metadata()?.len() >= committed,
        "metrics shorter than committed checkpoint"
    );
    let mut bytes = Vec::new();
    journal.take(committed).read_to_end(&mut bytes)?;
    let hash = Sha256::new().chain_update(&bytes);
    ensure!(
        bytes.len() as u64 == committed && format!("{:x}", hash.clone().finalize()) == expected,
        "committed metrics integrity mismatch"
    );
    ensure!(
        bytes.last() == Some(&b'\n'),
        "committed metrics lack final newline"
    );
    let text = std::str::from_utf8(&bytes)?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let value: Value = serde_json::from_str(line)
            .with_context(|| format!("invalid committed metric row {}", index + 1))?;
        if let Some(row) = MetricRow::parse(&value, schema)
            .with_context(|| format!("invalid committed metric row {}", index + 1))?
        {
            rows.push(row);
        }
    }
    Ok((hash, rows))
}

pub(super) fn replay(log_dir: &Path, rows: &[MetricRow]) -> Result<TbLogger> {
    let mut tb = TbLogger::create(log_dir, 0)?;
    for row in rows {
        row.write(&mut tb)?;
    }
    tb.flush()?;
    Ok(tb)
}

/// Export only the journal prefix committed by latest (or the first initial
/// checkpoint). This projection deliberately does not require the current model
/// implementation: plotting an older run is not replaying it under new physics.
pub fn export(args: ExportArgs) -> Result<()> {
    let latest = args.run_dir.join("latest.json");
    let checkpoint = if latest.try_exists()? {
        latest
    } else {
        args.run_dir.join("initial.json")
    };
    let footer: Value = serde_json::from_reader(File::open(checkpoint)?)?;
    ensure!(
        matches!(footer["schema"].as_u64(), Some(1 | 2 | 3))
            && footer["kind"].as_str() == Some("substrate_checkpoint"),
        "unsupported substrate checkpoint"
    );
    let committed = footer["metrics_bytes"]
        .as_u64()
        .context("checkpoint lacks committed journal length")?;
    let expected = footer["metrics_sha256"]
        .as_str()
        .context("checkpoint lacks journal digest")?;
    let mut journal = File::open(args.run_dir.join("metrics.jsonl"))?;
    let schema = footer["schema"].as_u64().unwrap() as u32;
    let (_, rows) = read_committed(&mut journal, committed, expected, schema)?;
    replay(&args.log_dir, &rows)?;
    println!(
        "{}",
        serde_json::json!({"kind":"substrate_tensorboard_export","source_run":args.run_dir,"log_dir":args.log_dir,"committed_journal_bytes":committed,"generation":footer["generation"],"scored_rows":rows.len(),"wall_time":"backfill time; use generation or time/elapsed_seconds for the original trajectory"})
    );
    Ok(())
}
