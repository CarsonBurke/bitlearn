//! Deterministic CUDA persistence/physics fixtures, not learning evidence.
#![cfg(feature = "cuda")]

use bitlearn::emergence::{
    collective::{read_snapshot, Snapshot},
    collective_cuda::Engine,
    collective_life::EcologicalGenome,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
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
            "bitlearn-collective-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("train.txt"),
            "Training experience includes Aé€𐍈 and independent predictive lives. This is not learning evidence.\n".repeat(4)).unwrap();
        Self(dir)
    }

    fn held_out(&self) {
        // Full lives and a strongly contrasting short tail make equal-life
        // averaging observably wrong in the analytic scoring fixture below.
        let mut development = vec![b'A'; 192];
        development.extend_from_slice(b"ZZZ");
        fs::write(self.0.join("dev.txt"), development).unwrap();
        fs::write(
            self.0.join("test.txt"),
            b"A separate explicitly supplied held-out diagnostic source.",
        )
        .unwrap();
    }

    fn command(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_bitlearn"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }

    fn run(&self, name: &str, rounds: &str) {
        self.run_with(name, rounds, "4", "16", "3");
    }

    fn run_with(&self, name: &str, rounds: &str, initial: &str, capacity: &str, trials: &str) {
        success(self.command(&[
            "collective",
            "--train",
            "train.txt",
            "--run-dir",
            name,
            "--initial-population",
            initial,
            "--max-population",
            capacity,
            "--window-bytes",
            "16",
            "--trial-contexts",
            trials,
            "--graph-initial-nodes",
            "3",
            "--life-initial-nodes",
            "3",
            "--work-per-bit",
            "4",
            "--gpu-memory-bytes",
            "600000",
            "--rounds",
            rounds,
            "--time-limit-seconds",
            "0",
        ]));
        assert!(!self.0.join(name).join("champion.json").exists());
    }

    fn resume(&self, name: &str, rounds: &str) {
        success(self.command(&[
            "collective-resume",
            "--run-dir",
            name,
            "--additional-rounds",
            rounds,
        ]));
        assert!(!self.0.join(name).join("champion.json").exists());
    }

    fn json(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()
    }

    fn rows(&self, name: &str) -> Vec<Value> {
        fs::read_to_string(self.0.join(name))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn bytes(&self, run: &str) -> Vec<Vec<u8>> {
        [
            "initial.json",
            "latest.json",
            "manifest.json",
            "metrics.jsonl",
            "events.jsonl",
        ]
        .iter()
        .map(|file| fs::read(self.0.join(run).join(file)).unwrap())
        .collect()
    }

    fn save(&self, name: &str, value: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(value).unwrap()).unwrap();
    }

    fn eval(&self, checkpoint: &str, data: &str) -> Output {
        self.command(&[
            "collective-eval",
            "--checkpoint",
            checkpoint,
            "--data",
            data,
        ])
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
fn failed(output: Output) {
    assert!(
        !output.status.success(),
        "unexpected success: {}",
        String::from_utf8_lossy(&output.stdout)
    );
}
fn decoded(output: Output) -> Value {
    serde_json::from_slice(&success(output).stdout).unwrap()
}
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-9,
        "{actual:.17} != {expected:.17}"
    );
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn continuous_and_resumed_rounds_preserve_ecology_genetics_controllers_and_events() {
    queued_cuda();
    let f = Fixture::new();
    // Nine disjoint tiles plus an ignored tail; run across two cycle boundaries.
    fs::write(
        f.0.join("train.txt"),
        format!("{}tail", "Aé€𐍈Bé€".repeat(9)),
    )
    .unwrap();
    for name in ["continuous", "resumed"] {
        f.run_with(name, "1", "2", "2", "8");
    }
    let start = f.json("continuous/latest.json");
    assert_eq!(start["ecology"]["birth_credit"], 2);
    // No development file was present during either new run. Unrelated files
    // may appear, change, or disappear without entering resume authentication.
    fs::write(f.0.join("dev.txt"), b"unrelated offline diagnostic source").unwrap();
    f.resume("continuous", "20");
    fs::write(f.0.join("dev.txt"), b"changed offline source").unwrap();
    f.resume("resumed", "2");
    let paused = f.json("resumed/latest.json");
    assert_eq!(paused["ecology"]["birth_credit"], 6);
    assert_eq!(paused["ecology"]["organisms"][0]["evaluated_contexts"], 3);
    fs::remove_file(f.0.join("dev.txt")).unwrap();
    f.resume("resumed", "18");
    let continuous = f.json("continuous/latest.json");
    let resumed = f.json("resumed/latest.json");
    assert_eq!(continuous["ecology"]["round"], 21);
    assert_eq!(
        continuous["ecology"], resumed["ecology"],
        "stable IDs, genomes, predictive selection state and controllers must replay exactly"
    );
    assert!(
        continuous["ecology"]["next_id"].as_u64().unwrap()
            > start["ecology"]["next_id"].as_u64().unwrap(),
        "the fixture must actually exercise reproduction"
    );
    for snapshot in [&continuous, &resumed] {
        assert!(snapshot.get("champion").is_none());
        assert!(snapshot.get("development").is_none());
        assert!(snapshot.get("development_bpb").is_none());
    }
    assert_eq!(
        fs::read(f.0.join("continuous/events.jsonl")).unwrap(),
        fs::read(f.0.join("resumed/events.jsonl")).unwrap()
    );
    let normalize = |mut row: Value| {
        row.as_object_mut().unwrap().remove("timing");
        // The authenticated digest includes run-directory/configuration metadata;
        // elapsed wall time and invocation stop records cannot be replayed exactly.
        row.as_object_mut().unwrap().remove("state_sha256");
        row["counters"]
            .as_object_mut()
            .unwrap()
            .remove("elapsed_seconds");
        row
    };
    let rounds = |run: &str| {
        f.rows(&format!("{run}/metrics.jsonl"))
            .into_iter()
            .filter(|row| row["kind"] == "round")
            .map(&normalize)
            .collect::<Vec<_>>()
    };
    assert_eq!(rounds("continuous"), rounds("resumed"));
    let sampled: Vec<_> = rounds("continuous")
        .iter()
        .map(|row| row["training_window_offset"].as_u64().unwrap())
        .collect();
    assert!(sampled
        .iter()
        .all(|offset| offset % 16 == 0 && *offset < 9 * 16));
    for contexts in sampled.windows(8) {
        assert_eq!(contexts.iter().collect::<BTreeSet<_>>().len(), 8);
    }
    assert_eq!(&sampled[..9], &sampled[9..18]);
    assert_eq!(&sampled[..3], &sampled[18..]);
    assert_eq!(continuous["ecology"]["birth_credit"], 42 % 9);
    let organisms = continuous["ecology"]["organisms"].as_array().unwrap();
    for organism in organisms {
        let contexts = organism["evaluated_contexts"].as_u64().unwrap();
        assert_eq!(
            organism["rank_history"].as_array().unwrap().len(),
            contexts.min(8) as usize
        );
        if let Some(original) = start["ecology"]["organisms"]
            .as_array()
            .unwrap()
            .iter()
            .find(|original| original["id"] == organism["id"])
        {
            let actual_genome: EcologicalGenome =
                serde_json::from_value(organism["genome"].clone()).unwrap();
            let original_genome: EcologicalGenome =
                serde_json::from_value(original["genome"].clone()).unwrap();
            assert_eq!(
                actual_genome, original_genome,
                "reproduction cannot mutate parents"
            );
            assert_ne!(
                organism["controller_state"], original["controller_state"],
                "recurrent lifecycle state must advance, not reset at resume"
            );
        }
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn recovery_truncates_uncommitted_suffixes_without_exporting_a_champion() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "2");
    let before = f.json("run/latest.json");
    let metrics = fs::read(f.0.join("run/metrics.jsonl")).unwrap();
    let events = fs::read(f.0.join("run/events.jsonl")).unwrap();
    for file in ["metrics.jsonl", "events.jsonl"] {
        OpenOptions::new()
            .append(true)
            .open(f.0.join("run").join(file))
            .unwrap()
            .write_all(b"{\"kind\":\"uncommitted\"}\n{\"partial\":")
            .unwrap();
    }
    success(f.command(&["collective-resume", "--run-dir", "run"]));
    assert!(!f.0.join("run/champion.json").exists());
    let after = f.json("run/latest.json");
    assert_eq!(before["ecology"], after["ecology"]);
    assert_eq!(fs::read(f.0.join("run/events.jsonl")).unwrap(), events);
    let repaired = fs::read(f.0.join("run/metrics.jsonl")).unwrap();
    assert_eq!(repaired, metrics);
    assert_eq!(before["counters"], after["counters"]);
    assert_eq!(
        after["metrics_len"].as_u64().unwrap(),
        repaired.len() as u64
    );
    assert_eq!(after["events_len"].as_u64().unwrap(), events.len() as u64);
    f.held_out();
    success(f.eval("run/latest.json", "dev.txt"));

    // A missing committed byte must fail closed, not bless a damaged journal.
    OpenOptions::new()
        .write(true)
        .open(f.0.join("run/events.jsonl"))
        .unwrap()
        .set_len(events.len() as u64 - 1)
        .unwrap();
    let latest = fs::read(f.0.join("run/latest.json")).unwrap();
    failed(f.command(&[
        "collective-resume",
        "--run-dir",
        "run",
        "--additional-rounds",
        "1",
    ]));
    assert_eq!(fs::read(f.0.join("run/latest.json")).unwrap(), latest);
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn incompatible_snapshots_and_changed_sources_fail_without_committing() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "1");
    f.held_out();
    let original = f.json("run/latest.json");
    for field in [
        "schema",
        "provenance",
        "state",
        "history",
        "credit",
        "contexts",
    ] {
        let mut modified = original.clone();
        match field {
            "schema" => modified["schema"] = json!(8),
            "provenance" => {
                // Reauthenticate to isolate implementation mismatch from digest rejection.
                let mut snapshot: Snapshot = serde_json::from_value(modified.clone()).unwrap();
                snapshot.provenance.source_sha256 = "0".repeat(64);
                snapshot.refresh_hash().unwrap();
                modified["provenance"] = serde_json::to_value(&snapshot.provenance).unwrap();
                modified["state_sha256"] = json!(snapshot.state_sha256);
            }
            "history" => {
                modified["ecology"]["organisms"][0]["rank_history"][0] = json!(0.123456789)
            }
            "credit" => modified["ecology"]["birth_credit"] = json!(1),
            "contexts" => modified["ecology"]["organisms"][0]["evaluated_contexts"] = json!(2),
            _ => modified["ecology"]["organisms"][0]["last_advantage"] = json!(123.0),
        }
        f.save("run/latest.json", &modified);
        let before = f.bytes("run");
        failed(f.command(&[
            "collective-resume",
            "--run-dir",
            "run",
            "--additional-rounds",
            "1",
        ]));
        failed(f.eval("run/latest.json", "dev.txt"));
        assert_eq!(before, f.bytes("run"));
    }
    f.save("run/latest.json", &original);
    let bytes = fs::read(f.0.join("train.txt")).unwrap();
    let mut changed = bytes.clone();
    changed[0] = if changed[0] == b'X' { b'Y' } else { b'X' };
    fs::write(f.0.join("train.txt"), changed).unwrap();
    let before = f.bytes("run");
    failed(f.command(&[
        "collective-resume",
        "--run-dir",
        "run",
        "--additional-rounds",
        "1",
    ]));
    assert_eq!(before, f.bytes("run"));
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn evaluation_requires_explicit_held_out_data_and_leaves_all_run_state_immutable() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "1");
    f.held_out();
    let before = f.bytes("run");
    failed(f.command(&["collective-eval", "--checkpoint", "run/latest.json"]));
    fs::write(f.0.join("empty.txt"), []).unwrap();
    fs::copy(f.0.join("train.txt"), f.0.join("alias.txt")).unwrap();
    for checkpoint in ["run/latest.json", "run/initial.json"] {
        for data in ["train.txt", "alias.txt", "empty.txt"] {
            failed(f.eval(checkpoint, data));
        }
        let snapshot = f.json(checkpoint);
        for data in ["dev.txt", "test.txt"] {
            let result = decoded(f.eval(checkpoint, data));
            let bytes = fs::read(f.0.join(data)).unwrap();
            assert_eq!(result["scored_bytes"], bytes.len());
            assert_eq!(result["round"], snapshot["ecology"]["round"]);
            assert_eq!(result["state_sha256"], snapshot["state_sha256"]);
            assert_eq!(
                result["source"]["path"],
                json!(f.0.join(data).canonicalize().unwrap())
            );
            assert_eq!(result["source"]["bytes"], bytes.len());
            assert_eq!(
                result["source"]["sha256"],
                format!("{:x}", Sha256::digest(&bytes))
            );
            assert!(result["collective_bpb"].as_f64().unwrap().is_finite());
        }
    }
    // Reject the recorded training path independently of its current contents.
    fs::write(
        f.0.join("train.txt"),
        b"different bytes at the training path",
    )
    .unwrap();
    failed(f.eval("run/latest.json", "train.txt"));
    fs::remove_file(f.0.join("train.txt")).unwrap();
    success(f.eval("run/latest.json", "test.txt"));
    assert_eq!(
        before,
        f.bytes("run"),
        "evaluation must not update any durable run state"
    );
    assert!(!f.0.join("run/champion.json").exists());
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn held_out_evaluation_uses_byte_weighting_including_short_life_and_chunk_tail() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "1");
    f.held_out();
    let mut snapshot = read_snapshot(&f.0.join("run/latest.json")).unwrap();
    for organism in &mut snapshot.ecology.organisms {
        for (index, logit) in organism.genome.predictor.logits.iter_mut().enumerate() {
            logit.weight = 0.0;
            logit.bias = if index == b'A' as usize { 3.0 } else { 0.0 };
        }
    }
    // Every living predictor must participate, including this conflicting one.
    let conflicting = &mut snapshot.ecology.organisms[0];
    for (index, logit) in conflicting.genome.predictor.logits.iter_mut().enumerate() {
        logit.bias = if index == b'Z' as usize { 10.0 } else { 0.0 };
    }
    snapshot.refresh_hash().unwrap();
    f.save("weighted.json", &serde_json::to_value(&snapshot).unwrap());
    let bytes = fs::read(f.0.join("dev.txt")).unwrap();
    let bodies: Vec<_> = snapshot
        .ecology
        .organisms
        .iter()
        .map(|o| &o.genome.predictor)
        .collect();
    let chunk_bytes = snapshot.args.evaluation_chunk_bytes(bodies.len()).unwrap();
    assert!(
        bytes.len() > chunk_bytes && bytes.len() % chunk_bytes != 0,
        "fixture must cross a real budget chunk and contain its short tail"
    );
    let mut engine = Engine::new().unwrap();
    let mut bits = 0.0;
    let mut equal_life_sum = 0.0;
    let mut lives = 0;
    for life in bytes.chunks(snapshot.args.window_bytes) {
        let predictions = engine
            .predict_borrowed(&bodies, false, life, snapshot.args.window_bytes)
            .unwrap();
        let mixture = engine.mixture(predictions).unwrap();
        let loss = engine.loss(&mixture).unwrap();
        bits += loss * life.len() as f64;
        equal_life_sum += loss;
        lives += 1;
    }
    let expected = bits / bytes.len() as f64;
    assert!(
        (expected - equal_life_sum / lives as f64).abs() > 0.01,
        "fixture must distinguish byte weighting from equal-life averaging"
    );
    let before = fs::read(f.0.join("weighted.json")).unwrap();
    let result = decoded(f.eval("weighted.json", "dev.txt"));
    close(result["collective_bpb"].as_f64().unwrap(), expected);
    assert_eq!(result["scored_bytes"], bytes.len());
    assert_eq!(fs::read(f.0.join("weighted.json")).unwrap(), before);
    drop(bodies);
    snapshot.ecology.organisms.clear();
    snapshot.refresh_hash().unwrap();
    f.save("empty.json", &serde_json::to_value(&snapshot).unwrap());
    let before = fs::read(f.0.join("empty.json")).unwrap();
    let empty = decoded(f.eval("empty.json", "dev.txt"));
    close(empty["collective_bpb"].as_f64().unwrap(), 8.0);
    assert_eq!(fs::read(f.0.join("empty.json")).unwrap(), before);
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn recurrent_work_charges_continuation_prediction_ticks() {
    queued_cuda();
    let f = Fixture::new();
    // Seven complete characters, sixteen bytes: nine neutral continuation ticks.
    fs::write(f.0.join("train.txt"), "Aé€𐍈Bé€".repeat(3)).unwrap();
    f.run("run", "1");
    let state = f.json("run/latest.json");
    let nodes = 4 * 3;
    assert_eq!(
        state["counters"]["predictor_node_updates"],
        nodes * (16 * 8 + 9)
    );
    assert_eq!(state["counters"]["forecast_distributions"], 4 * 16);
    assert!(
        state["counters"]["predictor_node_updates"]
            .as_u64()
            .unwrap()
            <= 4 * 16 * 8 * 4,
        "neutral prediction work must remain within the configured per-bit budget"
    );
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn nested_run_directories_are_created_without_reusing_existing_runs() {
    queued_cuda();
    let f = Fixture::new();
    f.run("new-parent/run", "1");
    f.resume("new-parent/run", "1");
    assert_eq!(f.json("new-parent/run/latest.json")["ecology"]["round"], 2);
    let before = f.bytes("new-parent/run");
    failed(f.command(&[
        "collective",
        "--train",
        "train.txt",
        "--window-bytes",
        "16",
        "--run-dir",
        "new-parent/run",
    ]));
    assert_eq!(f.bytes("new-parent/run"), before);
}

#[test]
fn insufficient_disjoint_training_contexts_fail_before_creating_run() {
    let f = Fixture::new();
    // A nearly complete eighth tile is not an eighth independent context.
    fs::write(f.0.join("train.txt"), vec![b'A'; 8 * 16 - 1]).unwrap();
    failed(f.command(&[
        "collective",
        "--train",
        "train.txt",
        "--run-dir",
        "missing-parent/run",
        "--window-bytes",
        "16",
        "--trial-contexts",
        "8",
    ]));
    assert!(!f.0.join("missing-parent").exists());
    failed(f.command(&[
        "collective",
        "--train",
        "train.txt",
        "--run-dir",
        "zero-trials",
        "--window-bytes",
        "16",
        "--trial-contexts",
        "0",
    ]));
    assert!(!f.0.join("zero-trials").exists());
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn quota_smaller_than_trial_horizon_preserves_protection_and_eventually_turns_over() {
    queued_cuda();
    let f = Fixture::new();
    f.run_with("run", "24", "2", "2", "8");
    let mut credit = 0;
    let mut births = 0;
    let mut deferred = 0;
    for row in f
        .rows("run/metrics.jsonl")
        .into_iter()
        .filter(|row| row["kind"] == "round")
    {
        let turnover = &row["turnover"];
        let round = row["round"].as_u64().unwrap();
        let opportunities = (credit + 2) / 9;
        credit = (credit + 2) % 9;
        let actual = turnover["births"].as_u64().unwrap();
        let skipped = turnover["deferred_births"].as_u64().unwrap();
        assert_eq!(turnover["evaluated"], 2);
        assert_eq!(turnover["population_before"], 2);
        assert_eq!(turnover["population_after"], 2);
        assert_eq!(turnover["birth_opportunities"], opportunities);
        assert_eq!(row["ecology"]["birth_credit"], credit);
        assert_eq!(actual + skipped, opportunities);
        assert_eq!(turnover["competitive_deaths"], actual);
        if round < 8 {
            assert_eq!(actual, 0, "founders must survive their probation");
        }
        births += actual;
        deferred += skipped;
    }
    assert!(
        births > 0,
        "small quotas must not prevent eventual replacement"
    );
    assert!(
        deferred > 0,
        "early opportunities must be forfeited rather than banked"
    );
    let snapshot = f.json("run/latest.json");
    assert_eq!(snapshot["ecology"]["next_id"], 2 + births);
    assert_eq!(snapshot["counters"]["births"], births);
    assert_eq!(snapshot["counters"]["deferred_births"], deferred);
    assert_eq!(snapshot["counters"]["training_lives"], 48);
    for row in f.rows("run/events.jsonl") {
        if row["event"]["reason"] == "competitive_death" {
            let event = &row["event"];
            assert!(event["evaluated_contexts"].as_u64().unwrap() >= 8);
            assert!((0.0..=1.0).contains(&event["selection_rank"].as_f64().unwrap()));
        }
    }
}
