//! CUDA correctness/persistence fixtures, not evidence of learning.
#![cfg(feature = "cuda")]

use bitlearn::substrate::{
    runner::{read_snapshot, Snapshot},
    score_reference, ScoreRequest,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

fn queued_cuda() {
    assert!(
        std::env::var_os("BITLEARN_REQUIRE_CUDA").is_some(),
        "run CUDA correctness fixtures through mlq with BITLEARN_REQUIRE_CUDA=1"
    );
    assert!(
        bitlearn::eval::cuda_available(),
        "CUDA required for this verification job"
    );
}

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "bitlearn-substrate-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        // Raw binary deliberately includes invalid UTF-8 and a short final window.
        fs::write(
            dir.join("train.bin"),
            [
                0, 255, 128, 1, 8, 3, 192, 9, 2, 1, 0, 4, 8, 16, 32, 64, 128, 255, 7, 9, 3, 2, 1,
            ],
        )
        .unwrap();
        fs::write(
            dir.join("dev.bin"),
            [255, 255, 0, 0, 128, 127, 192, 17, 31, 4, 5],
        )
        .unwrap();
        fs::write(dir.join("test.bin"), [0, 0, 255, 128, 0, 0, 0]).unwrap();
        Self(dir)
    }

    fn command(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_bitlearn"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }

    fn run(&self, dir: &str, generations: &str, development: bool) {
        self.run_layout(dir, generations, development, "16", "12");
    }

    fn run_layout(
        &self,
        dir: &str,
        generations: &str,
        development: bool,
        gates: &str,
        state_bits: &str,
    ) {
        let mut args = vec![
            "substrate",
            "--train",
            "train.bin",
            "--run-dir",
            dir,
            "--gates",
            gates,
            "--state-bits",
            state_bits,
            "--prediction-bits",
            "6",
            "--population",
            "4",
            "--window-bytes",
            "5",
            "--trials",
            "3",
            "--generations",
            generations,
            "--mutation-events",
            "3",
            "--seed",
            "71",
            "--time-limit-seconds",
            "0",
        ];
        if development {
            args.extend(["--development", "dev.bin"]);
        }
        success(self.command(&args));
    }

    fn snapshot(&self, dir: &str) -> Snapshot {
        read_snapshot(&self.0.join(dir).join("latest.json")).unwrap()
    }

    fn committed_files(&self, dir: &str) -> Vec<Vec<u8>> {
        [
            "initial.json",
            "latest.json",
            "best.json",
            "metrics.jsonl",
            "sources/train.bin",
        ]
        .iter()
        .map(|name| fs::read(self.0.join(dir).join(name)).unwrap())
        .collect()
    }

    fn rows(&self, dir: &str) -> Vec<Value> {
        fs::read_to_string(self.0.join(dir).join("metrics.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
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
fn failed(output: Output, context: &str) {
    assert!(
        !output.status.success(),
        "{context}: unexpected success; stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
fn population(snapshot: &Snapshot) -> Value {
    serde_json::to_value(&snapshot.population).unwrap()
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn resume_preserves_equal_evidence_births_rng_and_isolated_sources() {
    queued_cuda();
    let f = Fixture::new();
    f.run("continuous", "3", true);
    f.run("split", "1", true);
    // Replay must use the committed sources, not mutable caller-owned paths.
    fs::write(f.0.join("train.bin"), b"changed after the checkpoint").unwrap();
    fs::remove_file(f.0.join("dev.bin")).unwrap();
    success(f.command(&[
        "substrate-resume",
        "--run-dir",
        "split",
        "--additional-generations",
        "2",
    ]));
    let full = f.snapshot("continuous");
    let split = f.snapshot("split");
    assert_eq!(population(&full), population(&split));
    assert_eq!(
        serde_json::to_value(&full.best).unwrap(),
        serde_json::to_value(&split.best).unwrap()
    );
    assert_eq!(full.train_cursor, split.train_cursor);
    assert_eq!(full.evaluated_bytes, split.evaluated_bytes);
    assert_eq!(full.gate_evaluations, split.gate_evaluations);
    assert_eq!(
        full.gate_evaluations,
        full.evaluated_bytes * 8 * full.layout.gates as u64
    );
    assert_eq!(full.mutation_dose, split.mutation_dose);
    assert_eq!(split.generation, 3);
    assert_eq!(split.mutation_dose, 3 * 4 * 3);
    for individual in &split.population {
        bitlearn::substrate::validate_genome(&split.layout, &individual.genome).unwrap();
    }
    for p in &split.population {
        assert_eq!(p.trials, 3);
        assert_eq!(p.scored_bytes, 13);
        assert!((12..16).contains(&p.id));
        assert!((8..12).contains(&p.parent.unwrap()));
    }
    let rows = f.rows("continuous");
    let evidence: Vec<_> = rows
        .iter()
        .filter(|row| row["event"] != "stop")
        .map(|row| row["scored_bytes_per_candidate"].as_u64().unwrap())
        .collect();
    assert_eq!(evidence, [15, 13, 15, 13]);
    assert_eq!(split.best.selection_source, "development");
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn larger_program_births_and_checkpoint_replay_preserve_scoring() {
    queued_cuda();
    let f = Fixture::new();
    f.run_layout("continuous", "2", false, "257", "129");
    f.run_layout("split", "1", false, "257", "129");
    success(f.command(&[
        "substrate-resume",
        "--run-dir",
        "split",
        "--additional-generations",
        "1",
    ]));
    let full = f.snapshot("continuous");
    let split = f.snapshot("split");
    assert_eq!(population(&full), population(&split));
    assert_eq!(full.mutation_dose, split.mutation_dose);
    let bytes = fs::read(f.0.join("train.bin")).unwrap();
    for individual in &split.population {
        bitlearn::substrate::validate_genome(&split.layout, &individual.genome).unwrap();
        // Reconstruct generation two's three fresh windows. CPU rescoring
        // catches truncated program or memory addressing in device/checkpoint paths.
        let mut cursor = 5;
        let mut loss = 0.0;
        let mut scored = 0;
        for _ in 0..3 {
            let end = (cursor + 5).min(bytes.len());
            let window = &bytes[cursor..end];
            let request = ScoreRequest {
                neutral_prefix_bits: 0,
                score_start_bit: 0,
                score_end_bit: window.len() * 8,
                capture_terminal: false,
            };
            loss += score_reference(&split.layout, &individual.genome, window, window, &request)
                .unwrap()
                .0;
            scored += window.len();
            cursor = if end == bytes.len() { 0 } else { end };
        }
        assert!((individual.train_bpb - loss / scored as f64).abs() < 1e-10);
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn development_selects_exports_without_changing_reproduction() {
    queued_cuda();
    let f = Fixture::new();
    f.run("training", "2", false);
    f.run("development", "2", true);
    let train = f.snapshot("training");
    let dev = f.snapshot("development");
    assert_eq!(population(&train), population(&dev));
    assert_eq!(train.best.selection_source, "training_windows");
    let current_winner = train
        .population
        .iter()
        .min_by(|a, b| a.train_bpb.total_cmp(&b.train_bpb))
        .unwrap();
    assert_eq!(train.best.bpb, current_winner.train_bpb);
    assert_eq!(train.best.individual.genome, current_winner.genome);
    assert_eq!(train.best.generation, train.generation);
    assert_eq!(dev.best.selection_source, "development");
    assert_eq!(dev.best.scored_bytes, 11);
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn recovery_discards_uncommitted_rounds_and_repairs_best_export() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "2", false);
    let expected = f.snapshot("run");
    // Simulate the first latest rename not having committed: initial is durable.
    fs::remove_file(f.0.join("run/latest.json")).unwrap();
    fs::write(f.0.join("run/best.json"), b"interrupted export").unwrap();
    OpenOptions::new()
        .append(true)
        .open(f.0.join("run/metrics.jsonl"))
        .unwrap()
        .write_all(b"{partial uncommitted metric")
        .unwrap();
    success(f.command(&["substrate-resume", "--run-dir", "run"]));
    let recovered = f.snapshot("run");
    assert_eq!(population(&expected), population(&recovered));
    assert_eq!(
        serde_json::to_value(&expected.best).unwrap(),
        serde_json::to_value(&recovered.best).unwrap()
    );
    assert_eq!(recovered.gate_evaluations, expected.gate_evaluations);
    assert_eq!(
        fs::read(f.0.join("run/latest.json")).unwrap(),
        fs::read(f.0.join("run/best.json")).unwrap()
    );
    let rounds: Vec<_> = f
        .rows("run")
        .iter()
        .filter(|r| r["event"] == "round")
        .map(|r| r["generation"].as_u64().unwrap())
        .collect();
    assert_eq!(rounds, [1, 2]);
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn incompatible_checkpoints_corrupt_sources_and_metrics_fail_without_committing() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "0", false);
    let snapshot = fs::read(f.0.join("run/latest.json")).unwrap();
    let metrics = fs::read(f.0.join("run/metrics.jsonl")).unwrap();
    let source = fs::read(f.0.join("run/sources/train.bin")).unwrap();
    let mut changed: Value = serde_json::from_slice(&snapshot).unwrap();
    changed["population"][0]["genome"]["initial_state"][0] = serde_json::json!(
        changed["population"][0]["genome"]["initial_state"][0]
            .as_u64()
            .unwrap()
            ^ 1
    );
    fs::write(
        f.0.join("run/latest.json"),
        serde_json::to_vec(&changed).unwrap(),
    )
    .unwrap();
    let before = f.committed_files("run");
    failed(
        f.command(&["substrate-resume", "--run-dir", "run"]),
        "integrity digest mismatch",
    );
    assert_eq!(before, f.committed_files("run"));
    for schema in [1, 2, 3] {
        changed["schema"] = serde_json::json!(schema);
        fs::write(
            f.0.join("run/latest.json"),
            serde_json::to_vec(&changed).unwrap(),
        )
        .unwrap();
        failed(
            f.command(&["substrate-resume", "--run-dir", "run"]),
            "unsupported substrate checkpoint",
        );
    }
    let mut invalid: Snapshot = serde_json::from_slice(&snapshot).unwrap();
    invalid.population[0].genome.gates[0].sources[0] = invalid.layout.wire_count() as u32;
    let mut payload = serde_json::to_value(&invalid).unwrap();
    payload.as_object_mut().unwrap().remove("state_sha256");
    invalid.state_sha256 = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&payload).unwrap())
    );
    fs::write(
        f.0.join("run/latest.json"),
        serde_json::to_vec(&invalid).unwrap(),
    )
    .unwrap();
    let before = f.committed_files("run");
    failed(
        f.command(&["substrate-resume", "--run-dir", "run"]),
        "invalid forward gate source",
    );
    assert_eq!(before, f.committed_files("run"));
    fs::write(f.0.join("run/latest.json"), &snapshot).unwrap();
    fs::write(
        f.0.join("run/sources/train.bin"),
        b"changed isolated source",
    )
    .unwrap();
    let before = f.committed_files("run");
    failed(
        f.command(&["substrate-resume", "--run-dir", "run"]),
        "isolated source integrity mismatch",
    );
    assert_eq!(before, f.committed_files("run"));
    fs::write(f.0.join("run/sources/train.bin"), source).unwrap();
    let mut broken_metrics = metrics.clone();
    broken_metrics[0] = b'!';
    fs::write(f.0.join("run/metrics.jsonl"), broken_metrics).unwrap();
    let before = f.committed_files("run");
    failed(
        f.command(&["substrate-resume", "--run-dir", "run"]),
        "committed metrics integrity mismatch",
    );
    assert_eq!(before, f.committed_files("run"));

    // A checkpoint can commit syntactically valid JSON with unusable scalar
    // fields. Recovery must reject it before truncating the journal or emitting
    // a TensorBoard restart that would discard the existing charts.
    let mut rows: Vec<Value> = std::str::from_utf8(&metrics)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    rows.last_mut()
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("best_bpb");
    let mut journal = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut journal, &row).unwrap();
        journal.push(b'\n');
    }
    let mut changed: Snapshot = serde_json::from_slice(&snapshot).unwrap();
    changed.metrics_bytes = journal.len() as u64;
    changed.metrics_sha256 = format!("{:x}", Sha256::digest(&journal));
    let mut payload = serde_json::to_value(&changed).unwrap();
    payload.as_object_mut().unwrap().remove("state_sha256");
    changed.state_sha256 = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&payload).unwrap())
    );
    fs::write(
        f.0.join("run/latest.json"),
        serde_json::to_vec(&changed).unwrap(),
    )
    .unwrap();
    read_snapshot(&f.0.join("run/latest.json")).unwrap();
    journal.extend_from_slice(b"{uncommitted append");
    fs::write(f.0.join("run/metrics.jsonl"), journal).unwrap();
    let charts = || {
        let mut files: Vec<_> = fs::read_dir(f.0.join("run/tb"))
            .unwrap()
            .map(|entry| {
                let path = entry.unwrap().path();
                let bytes = fs::read(&path).unwrap();
                (path, bytes)
            })
            .collect();
        files.sort_by(|a, b| a.0.cmp(&b.0));
        files
    };
    let existing_charts = charts();
    let before = f.committed_files("run");
    failed(
        f.command(&["substrate-resume", "--run-dir", "run"]),
        "metric lacks best_bpb",
    );
    assert_eq!(existing_charts, charts());
    assert_eq!(before, f.committed_files("run"));
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn frozen_evaluation_is_read_only_byte_weighted_and_rejects_source_leakage() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "1", true);
    let snapshot = f.snapshot("run");
    let before = f.committed_files("run");
    failed(
        f.command(&[
            "substrate-eval",
            "--checkpoint",
            "run/best.json",
            "--data",
            "train.bin",
        ]),
        "must differ",
    );
    failed(
        f.command(&[
            "substrate-eval",
            "--checkpoint",
            "run/best.json",
            "--data",
            "dev.bin",
        ]),
        "must differ",
    );
    let output = success(f.command(&[
        "substrate-eval",
        "--checkpoint",
        "run/best.json",
        "--data",
        "test.bin",
    ]));
    let evaluation: Value = serde_json::from_slice(&output.stdout).unwrap();
    let bytes = fs::read(f.0.join("test.bin")).unwrap();
    let loss: f64 = bytes
        .chunks(snapshot.args.window_bytes)
        .map(|chunk| {
            score_reference(
                &snapshot.layout,
                &snapshot.best.individual.genome,
                chunk,
                chunk,
                &ScoreRequest {
                    neutral_prefix_bits: 0,
                    score_start_bit: 0,
                    score_end_bit: chunk.len() * 8,
                    capture_terminal: false,
                },
            )
            .unwrap()
            .0
        })
        .sum();
    assert_eq!(evaluation["scored_bytes"], 7);
    assert!((evaluation["bpb"].as_f64().unwrap() - loss / 7.0).abs() < 1e-5);
    assert!((evaluation["loss_bits"].as_f64().unwrap() - loss).abs() < 1e-4);
    assert_eq!(before, f.committed_files("run"));
    fs::copy(f.0.join("run/best.json"), f.0.join("frozen.json")).unwrap();
    fs::remove_dir_all(f.0.join("run")).unwrap();
    success(f.command(&[
        "substrate-eval",
        "--checkpoint",
        "frozen.json",
        "--data",
        "test.bin",
    ]));
}

#[test]
fn invalid_substrate_arguments_do_not_create_run_directories() {
    let f = Fixture::new();
    for option in [
        ["--trials", "0"],
        ["--gates", "0"],
        ["--state-bits", "0"],
        ["--prediction-bits", "0"],
        ["--prediction-bits", "32"],
        ["--mutation-events", "0"],
        ["--dimensions", "2"],
        ["--side", "2"],
        ["--steps-per-bit", "1"],
        ["--mutation-sites", "1"],
        ["--spatial-copy-probability", "0"],
    ] {
        failed(
            f.command(&[
                "substrate",
                "--train",
                "train.bin",
                "--run-dir",
                "invalid",
                option[0],
                option[1],
            ]),
            "invalid configuration",
        );
        assert!(!f.0.join("invalid").exists());
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn paired_diagnostics_report_causal_memory_and_prediction_transitions() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "0", false);
    let mut snapshot = f.snapshot("run");
    // A diagnostic fixture, never an evolutionary founder: route the revealed
    // outcome directly into next memory and prediction to expose causal timing.
    let outcome_wire = snapshot.layout.state_bits as u32 + 3;
    snapshot.best.individual.genome.initial_state.fill(0);
    snapshot
        .best
        .individual
        .genome
        .next_state
        .fill(outcome_wire);
    snapshot.best.individual.genome.outputs.fill(outcome_wire);
    let mut payload = serde_json::to_value(&snapshot).unwrap();
    payload.as_object_mut().unwrap().remove("state_sha256");
    snapshot.state_sha256 = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&payload).unwrap())
    );
    fs::write(
        f.0.join("causal.json"),
        serde_json::to_vec(&snapshot).unwrap(),
    )
    .unwrap();
    let before = f.committed_files("run");
    success(f.command(&[
        "substrate-diagnose",
        "--checkpoint",
        "causal.json",
        "--trace-bits",
        "4",
        "--report",
        "paired.json",
    ]));
    let trace: Value = serde_json::from_slice(&fs::read(f.0.join("paired.json")).unwrap()).unwrap();
    assert_eq!(trace["schema"], 5);
    let frames = trace["frames"].as_array().unwrap();
    let condition = |frame: usize, name: &str| {
        frames[frame]["conditions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|condition| condition["name"] == name)
            .unwrap()
    };
    let informative = condition(0, "informative");
    let opposite = condition(0, "opposite_prefix");
    assert_eq!(informative["before"], opposite["before"]);
    assert_eq!(informative["probability"], opposite["probability"]);
    assert_ne!(informative["revealed_input"], opposite["revealed_input"]);
    assert_ne!(informative["after"]["bits"], opposite["after"]["bits"]);
    assert_ne!(
        informative["after"]["prediction"],
        opposite["after"]["prediction"]
    );
    for frame in frames {
        for condition in frame["conditions"].as_array().unwrap() {
            let mut expected: bitlearn::substrate::State =
                serde_json::from_value(condition["before"].clone()).unwrap();
            bitlearn::substrate::transition_reference(
                &snapshot.layout,
                &snapshot.best.individual.genome,
                &mut expected,
                condition["revealed_input"].as_u64().unwrap_or(0) != 0,
                condition["valid"].as_bool().unwrap(),
            )
            .unwrap();
            assert_eq!(serde_json::to_value(expected).unwrap(), condition["after"]);
        }
    }
    assert_eq!(before, f.committed_files("run"));
}
