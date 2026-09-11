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
        fs::write(dir.join("train.txt"), "Training experience includes Aé€𐍈 and useful variation. This fixture is not a learning experiment. Independent windows are disjoint.").unwrap();
        fs::write(
            dir.join("dev.txt"),
            "Development evaluates Aé€𐍈 and a complete population, including this short tail.",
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
        let confirmations: Vec<u64> = row["confirmation_window_byte_offsets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|offset| offset.as_u64().unwrap())
            .collect();
        assert_eq!(confirmations.len(), 4);
        let mut windows = vec![proposal];
        windows.extend(confirmations);
        windows.sort_unstable();
        assert!(
            windows.windows(2).all(|pair| pair[1] - pair[0] >= 8),
            "all confirmation lives and the proposal must be disjoint"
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
    // A population labeled with the old scalar four-byte protocol must not
    // acquire a new score or resume under categorical forecast semantics.
    let champion = f.json("resumed/champion.json");
    let mut old_champion = champion.clone();
    old_champion["schema"] = serde_json::json!(3);
    fs::write(
        f.0.join("old-scalar.json"),
        serde_json::to_vec(&old_champion).unwrap(),
    )
    .unwrap();
    assert!(!f
        .command(&[
            "collective-eval",
            "--checkpoint",
            "old-scalar.json",
            "--data",
            "dev.txt",
        ])
        .status
        .success());
    let latest_path = f.0.join("resumed/latest.json");
    let latest = fs::read(&latest_path).unwrap();
    let mut old_latest: Value = serde_json::from_slice(&latest).unwrap();
    old_latest["schema"] = serde_json::json!(3);
    let old_bytes = serde_json::to_vec(&old_latest).unwrap();
    fs::write(&latest_path, &old_bytes).unwrap();
    assert!(!f
        .command(&[
            "collective-resume",
            "--run-dir",
            "resumed",
            "--additional-generations",
            "1",
        ])
        .status
        .success());
    assert_eq!(fs::read(&latest_path).unwrap(), old_bytes);
    assert_eq!(
        fs::read(f.0.join("resumed/metrics.jsonl")).unwrap(),
        journal
    );
    assert_eq!(f.json("resumed/champion.json"), champion);
    fs::write(&latest_path, latest).unwrap();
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

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn neutral_construction_has_a_real_path_without_accepting_negative_credit() {
    let f = Fixture::new();
    let mut args = vec![
        "collective",
        "--train",
        "train.txt",
        "--development",
        "dev.txt",
        "--run-dir",
        "neutral",
        "--residents",
        "1",
        "--candidates",
        "24",
        "--candidate-batch",
        "7",
        "--shortlist",
        "3",
        "--window-bytes",
        "8",
        "--graph-initial-nodes",
        "1",
        "--mutation-events",
        "0",
        "--length-p",
        "1",
        "--generations",
        "12",
        "--development-every",
        "1",
        "--time-limit-seconds",
        "0",
        "--rebalancing",
        "false",
    ];
    success(f.command(&args));
    let state = f.json("neutral/latest.json");
    assert!(
        state["counters"]["neutral_births"].as_u64().unwrap() > 0,
        "latent duplications need a reproductive path, not just an unused flag"
    );
    let events: Vec<Value> = fs::read_to_string(f.0.join("neutral/ancestry.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for event in events
        .iter()
        .filter(|event| !event["accepted_proposal"].is_null())
    {
        let selected = event["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .find(|candidate| candidate["proposal_index"] == event["accepted_proposal"])
            .unwrap();
        let gain = selected["confirmation_gain_bpb"].as_f64().unwrap();
        if event["birth_kind"] == "neutral" {
            assert_eq!(gain, 0.0);
            assert_eq!(selected["proposal_equal_current_victim"], true);
            assert_eq!(selected["confirmation_equal_current_victim"], true);
        } else {
            assert!(gain > 0.0);
        }
    }

    let run_dir = args.iter().position(|&arg| arg == "--run-dir").unwrap() + 1;
    args[run_dir] = "positive-only";
    args.extend(["--neutral-replacement", "false"]);
    success(f.command(&args));
    let positive_only = f.json("positive-only/latest.json");
    assert_eq!(
        positive_only["counters"]["accepted_births"], 0,
        "disabling neutral replacement must reject these purely neutral proposals"
    );
}
