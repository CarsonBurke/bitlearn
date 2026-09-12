//! The journal must be validated before a restart can purge existing charts.
use bitlearn::substrate::tensorboard::{export, ExportArgs};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "bitlearn-substrate-tb-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn commit(&self, rows: &[Value], tail: &[u8]) {
        let mut bytes = Vec::new();
        for row in rows {
            serde_json::to_writer(&mut bytes, row).unwrap();
            bytes.push(b'\n');
        }
        let footer = json!({
            "schema": 1,
            "kind": "substrate_checkpoint",
            "generation": rows.last().unwrap()["generation"],
            "metrics_bytes": bytes.len(),
            "metrics_sha256": format!("{:x}", Sha256::digest(&bytes)),
        });
        fs::write(
            self.0.join("latest.json"),
            serde_json::to_vec(&footer).unwrap(),
        )
        .unwrap();
        bytes.extend_from_slice(tail);
        fs::write(self.0.join("metrics.jsonl"), bytes).unwrap();
    }

    fn export(&self, destination: &str) -> anyhow::Result<()> {
        export(ExportArgs {
            run_dir: self.0.clone(),
            log_dir: self.0.join(destination),
        })
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut files: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

fn row(event: &str, generation: u64) -> Value {
    json!({
        "schema": 1,
        "kind": "substrate_metrics",
        "event": event,
        "generation": generation,
        "train_best_bpb": 7.0,
        "train_mean_bpb": 7.5,
        "train_median_bpb": 7.4,
        "population": 4,
        "mean_site_variance": 0.1,
        "evidence_windows_per_candidate": 3,
        "scored_bytes_per_candidate": 15,
        "evaluated_bytes": 60,
        "block_updates": 1920,
        "mutation_dose": 0,
        "copied_sites": 0,
        "elapsed_seconds": 2.0,
        "round_seconds": 1.0,
        "best_bpb": 7.0,
        "best_selection_source": "training_windows",
    })
}

#[test]
fn malformed_committed_rows_cannot_purge_existing_charts_or_create_output() {
    let f = Fixture::new();
    let initial = row("initial", 0);
    f.commit(&[initial.clone()], b"");
    f.export("charts").unwrap();
    let before = files(&f.0.join("charts"));

    // These fail late in scalar extraction, in step conversion, in an otherwise
    // skipped stop row, and in a derived scalar rather than JSON parsing.
    let mut missing_selected = row("round", 1);
    missing_selected.as_object_mut().unwrap().remove("best_bpb");
    let invalid_step = row("round", u64::MAX);
    let mut invalid_stop = row("stop", 0);
    invalid_stop["round_seconds"] = Value::Null;
    let mut overflow_throughput = row("round", 1);
    overflow_throughput["elapsed_seconds"] = json!(1e-100);
    for invalid in [
        missing_selected,
        invalid_step,
        invalid_stop,
        overflow_throughput,
    ] {
        f.commit(&[initial.clone(), invalid], b"");
        assert!(f.export("charts").is_err());
        assert_eq!(before, files(&f.0.join("charts")));
        assert!(f.export("absent").is_err());
        assert!(!f.0.join("absent").exists());
    }
}

#[test]
fn export_ignores_uncommitted_bytes_but_rejects_a_corrupt_committed_prefix() {
    let f = Fixture::new();
    f.commit(&[row("initial", 0), row("stop", 0)], b"{interrupted append");
    let journal = fs::read(f.0.join("metrics.jsonl")).unwrap();
    f.export("charts").unwrap();
    assert_eq!(journal, fs::read(f.0.join("metrics.jsonl")).unwrap());
    let before = files(&f.0.join("charts"));
    let mut corrupt = journal;
    corrupt[0] = b'!';
    fs::write(f.0.join("metrics.jsonl"), corrupt).unwrap();
    assert!(f.export("charts").is_err());
    assert_eq!(before, files(&f.0.join("charts")));
}

#[test]
fn backfill_cannot_strand_an_active_live_writer() {
    let f = Fixture::new();
    f.commit(&[row("initial", 0)], b"");
    let mut live = bitlearn::tb::TbLogger::create(f.0.join("charts"), 0).unwrap();
    live.add_scalar("fitness/best_bpb", 7.0, 0).unwrap();
    live.flush().unwrap();
    let before = files(&f.0.join("charts"));
    assert!(f.export("charts").is_err());
    assert_eq!(before, files(&f.0.join("charts")));
    live.add_scalar("fitness/best_bpb", 6.0, 1).unwrap();
    live.flush().unwrap();
    drop(live);
    f.export("charts").unwrap();
}
