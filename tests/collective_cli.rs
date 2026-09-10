//! CUDA CLI persistence fixtures; not evolutionary evidence.
#![cfg(feature = "cuda")]

use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "bitlearn-collective-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("train.txt"), b"Training experience has useful variation. This fixture is not a learning experiment. Independent windows are disjoint.").unwrap();
        fs::write(
            dir.join("dev.txt"),
            b"Development evaluates a complete population, including this short tail.",
        )
        .unwrap();
        fs::write(
            dir.join("test.txt"),
            b"A third source used only to check explicit final-test authorization.",
        )
        .unwrap();
        Self(dir)
    }
    fn command(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_bitlearn"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn run(&self, name: &str, generations: &str, batch: &str) {
        success(self.command(&[
            "collective",
            "--train",
            "train.txt",
            "--development",
            "dev.txt",
            "--run-dir",
            name,
            "--residents",
            "4",
            "--candidates",
            "24",
            "--candidate-batch",
            batch,
            "--shortlist",
            "3",
            "--window-bytes",
            "8",
            "--graph-initial-nodes",
            "3",
            "--mutation-events",
            "2",
            "--length-p",
            "0.2",
            "--generations",
            generations,
            "--development-every",
            "1",
            "--time-limit-seconds",
            "0",
        ]));
    }
    fn json(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn success(output: Output) -> Output {
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn resume_repairs_uncommitted_journals_and_preserves_batch_independent_decisions() {
    let f = Fixture::new();
    f.run("continuous", "3", "3");
    f.run("resumed", "1", "7");
    for name in ["metrics.jsonl", "ancestry.jsonl"] {
        let mut file = OpenOptions::new()
            .append(true)
            .open(f.0.join("resumed").join(name))
            .unwrap();
        file.write_all(b"{\"uncommitted_partial_record\":").unwrap();
    }
    success(f.command(&[
        "collective-resume",
        "--run-dir",
        "resumed",
        "--additional-generations",
        "2",
    ]));
    let continuous = f.json("continuous/latest.json");
    let resumed = f.json("resumed/latest.json");
    assert_eq!(
        continuous["population"], resumed["population"],
        "resume and candidate chunking must not change selected computation"
    );
    assert_eq!(
        continuous["lineage"], resumed["lineage"],
        "parentage must remain frozen-generation and reproducible"
    );
    assert_eq!(
        fs::read(f.0.join("continuous/ancestry.jsonl")).unwrap(),
        fs::read(f.0.join("resumed/ancestry.jsonl")).unwrap()
    );
    let rows: Vec<Value> = fs::read_to_string(f.0.join("resumed/metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut previous_elapsed = 0.0;
    for row in &rows {
        let elapsed = row["counters"]["elapsed_seconds"].as_f64().unwrap();
        assert!(
            elapsed > 0.0 && elapsed >= previous_elapsed,
            "committed metrics must accrue current invocation time without losing prior work"
        );
        previous_elapsed = elapsed;
    }
    assert!(resumed["counters"]["elapsed_seconds"].as_f64().unwrap() >= previous_elapsed);
    for row in rows
        .iter()
        .filter(|row| row.get("proposal_window_byte_offset").is_some())
    {
        let proposal = row["proposal_window_byte_offset"].as_u64().unwrap();
        let confirmation = row["confirmation_window_byte_offset"].as_u64().unwrap();
        assert!(
            proposal.abs_diff(confirmation) >= 8,
            "proposal and confirmation cannot overlap"
        );
        assert!(
            row["confirmation_collective_after_bpb"].as_f64().unwrap()
                <= row["confirmation_collective_before_bpb"].as_f64().unwrap() + 1e-12
        );
    }
    let journal = fs::read(f.0.join("resumed/metrics.jsonl")).unwrap();
    // Simulate a crash after latest.json committed but before champion export.
    fs::remove_file(f.0.join("resumed/champion.json")).unwrap();
    success(f.command(&["collective-resume", "--run-dir", "resumed"]));
    assert_eq!(
        journal,
        fs::read(f.0.join("resumed/metrics.jsonl")).unwrap()
    );
    success(f.command(&[
        "collective-eval",
        "--checkpoint",
        "resumed/champion.json",
        "--data",
        "dev.txt",
    ]));
    assert!(!f
        .command(&[
            "collective-eval",
            "--checkpoint",
            "resumed/champion.json",
            "--data",
            "test.txt"
        ])
        .status
        .success());
    assert!(!f
        .command(&[
            "collective-eval",
            "--checkpoint",
            "resumed/champion.json",
            "--data",
            "train.txt",
            "--fresh-test"
        ])
        .status
        .success());
    success(f.command(&[
        "collective-eval",
        "--checkpoint",
        "resumed/champion.json",
        "--data",
        "test.txt",
        "--fresh-test",
    ]));
    fs::write(
        f.0.join("train.txt"),
        b"Changed training data must not silently continue a saved evolutionary process.",
    )
    .unwrap();
    assert!(!f
        .command(&[
            "collective-resume",
            "--run-dir",
            "resumed",
            "--additional-generations",
            "1"
        ])
        .status
        .success());
    assert_eq!(
        journal,
        fs::read(f.0.join("resumed/metrics.jsonl")).unwrap()
    );
}
