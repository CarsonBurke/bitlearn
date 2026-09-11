//! Deterministic CUDA persistence/physics fixtures, not learning evidence.
#![cfg(feature = "cuda")]

use bitlearn::emergence::{
    collective::{read_snapshot, Snapshot},
    collective_cuda::Engine,
    collective_life::EcologicalGenome,
};
use serde_json::{json, Value};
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
            "bitlearn-collective-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("train.txt"),
            "Training experience includes Aé€𐍈 and independent predictive lives. This is not learning evidence.\n".repeat(4)).unwrap();
        // Full lives and a strongly contrasting short tail make equal-life
        // averaging observably wrong in the analytic scoring fixture below.
        let mut development = vec![b'A'; 192];
        development.extend_from_slice(b"ZZZ");
        fs::write(dir.join("dev.txt"), development).unwrap();
        fs::write(
            dir.join("test.txt"),
            b"Only an explicitly authorized new source is a final test.",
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

    fn run(&self, name: &str, rounds: &str) {
        success(self.command(&[
            "collective",
            "--train",
            "train.txt",
            "--development",
            "dev.txt",
            "--run-dir",
            name,
            "--initial-population",
            "4",
            "--max-population",
            "16",
            "--window-bytes",
            "16",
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
            "--development-every",
            "1",
            "--time-limit-seconds",
            "0",
        ]));
    }

    fn resume(&self, name: &str, rounds: &str) {
        success(self.command(&[
            "collective-resume",
            "--run-dir",
            name,
            "--additional-rounds",
            rounds,
        ]));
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
            "champion.json",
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

    // Authored lifecycle controls exercise free birth and deterministic turnover,
    // not an evolved result or a learning claim.
    fn birth_fixture(&self, run: &str) {
        let name = format!("{run}/latest.json");
        let mut recovery = self.json(&name);
        let mut snapshot = read_snapshot(&self.0.join(&name)).unwrap();
        for organism in &mut snapshot.ecology.organisms {
            let heads = &mut organism.genome.life.heads;
            for head in heads.iter_mut() {
                head.weight = 0.0;
            }
            for (head, bias) in heads
                .iter_mut()
                .zip([0.0, -3.4, -3.9, -100.0, -100.0, -100.0, -100.0])
            {
                head.bias = bias;
            }
        }
        snapshot.refresh_hash().unwrap();
        for (key, value) in serde_json::to_value(snapshot).unwrap().as_object().unwrap() {
            recovery[key] = value.clone();
        }
        self.save(&name, &recovery);
    }

    fn eval(&self, checkpoint: &str, data: &str, fresh: bool) -> Output {
        let mut args = vec![
            "collective-eval",
            "--checkpoint",
            checkpoint,
            "--data",
            data,
        ];
        if fresh {
            args.push("--fresh-test");
        }
        self.command(&args)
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
    for name in ["continuous", "resumed"] {
        f.run(name, "1");
        f.birth_fixture(name);
    }
    let start = f.json("continuous/latest.json");
    f.resume("continuous", "6");
    f.resume("resumed", "2");
    f.resume("resumed", "4");
    let continuous = f.json("continuous/latest.json");
    let resumed = f.json("resumed/latest.json");
    assert_eq!(continuous["ecology"]["round"], 7);
    assert_eq!(
        continuous["ecology"], resumed["ecology"],
        "stable IDs, genomes, predictive selection state and controllers must replay exactly"
    );
    assert!(
        continuous["ecology"]["next_id"].as_u64().unwrap()
            > start["ecology"]["next_id"].as_u64().unwrap(),
        "the fixture must actually exercise reproduction"
    );
    assert_eq!(
        continuous["champion"]["ecology"],
        resumed["champion"]["ecology"]
    );
    assert_eq!(
        continuous["champion"]["development_bpb"],
        resumed["champion"]["development_bpb"]
    );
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
    let organisms = continuous["ecology"]["organisms"].as_array().unwrap();
    for organism in organisms {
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
fn recovery_truncates_uncommitted_suffixes_and_repairs_champion_export() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "2");
    let before = f.json("run/latest.json");
    let champion = before["champion"].clone();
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
    fs::remove_file(f.0.join("run/champion.json")).unwrap();
    success(f.command(&["collective-resume", "--run-dir", "run"]));
    assert_eq!(f.json("run/champion.json"), champion);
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
    success(f.eval("run/champion.json", "dev.txt", false));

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
    let original = f.json("run/latest.json");
    for field in ["schema", "provenance", "state"] {
        let mut modified = original.clone();
        match field {
            "schema" => modified["schema"] = json!(5),
            "provenance" => {
                // Reauthenticate to isolate implementation mismatch from digest rejection.
                let mut snapshot: Snapshot = serde_json::from_value(modified.clone()).unwrap();
                snapshot.provenance.source_sha256 = "0".repeat(64);
                snapshot.refresh_hash().unwrap();
                modified["provenance"] = serde_json::to_value(&snapshot.provenance).unwrap();
                modified["state_sha256"] = json!(snapshot.state_sha256);
            }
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
        failed(f.eval("run/latest.json", "dev.txt", false));
        assert_eq!(before, f.bytes("run"));
    }
    f.save("run/latest.json", &original);
    for source in ["train.txt", "dev.txt"] {
        let bytes = fs::read(f.0.join(source)).unwrap();
        let mut changed = bytes.clone();
        changed[0] = if changed[0] == b'X' { b'Y' } else { b'X' };
        fs::write(f.0.join(source), changed).unwrap();
        let before = f.bytes("run");
        failed(f.command(&[
            "collective-resume",
            "--run-dir",
            "run",
            "--additional-rounds",
            "1",
        ]));
        if source == "dev.txt" {
            failed(f.eval("run/champion.json", "dev.txt", false));
        }
        assert_eq!(before, f.bytes("run"));
        fs::write(f.0.join(source), bytes).unwrap();
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn evaluation_is_read_only_and_final_test_requires_a_distinct_explicit_source() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "1");
    let before = f.bytes("run");
    let snapshot = f.json("run/champion.json");
    let result = decoded(f.eval("run/champion.json", "dev.txt", false));
    close(
        result["collective_bpb"].as_f64().unwrap(),
        snapshot["development_bpb"].as_f64().unwrap(),
    );
    assert_eq!(result["state_sha256"], snapshot["state_sha256"]);
    failed(f.eval("run/champion.json", "test.txt", false));
    for data in ["train.txt", "dev.txt"] {
        failed(f.eval("run/champion.json", data, true));
        fs::copy(f.0.join(data), f.0.join("alias.txt")).unwrap();
        failed(f.eval("run/champion.json", "alias.txt", true));
    }
    let fresh = decoded(f.eval("run/champion.json", "test.txt", true));
    assert_eq!(
        fresh["scored_bytes"],
        fs::metadata(f.0.join("test.txt")).unwrap().len()
    );
    assert_eq!(fresh["round"], snapshot["ecology"]["round"]);
    assert_eq!(
        before,
        f.bytes("run"),
        "evaluation must not update any durable run state"
    );
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn full_development_uses_byte_weighting_including_short_life_and_chunk_tail() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "1");
    let mut snapshot = read_snapshot(&f.0.join("run/champion.json")).unwrap();
    for organism in &mut snapshot.ecology.organisms {
        for (index, logit) in organism.genome.predictor.logits.iter_mut().enumerate() {
            logit.weight = 0.0;
            logit.bias = if index % 256 == b'A' as usize {
                3.0
            } else {
                0.0
            };
        }
    }
    // Every living predictor must participate, including this conflicting one.
    let conflicting = &mut snapshot.ecology.organisms[0];
    for (index, logit) in conflicting.genome.predictor.logits.iter_mut().enumerate() {
        logit.bias = if index % 256 == b'Z' as usize {
            10.0
        } else {
            0.0
        };
    }
    snapshot.development_bpb = None;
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
    let result = decoded(f.eval("weighted.json", "dev.txt", false));
    close(result["collective_bpb"].as_f64().unwrap(), expected);
    assert_eq!(result["scored_bytes"], bytes.len());
    assert_eq!(fs::read(f.0.join("weighted.json")).unwrap(), before);
    drop(bodies);
    snapshot.ecology.organisms.clear();
    snapshot.refresh_hash().unwrap();
    f.save("empty.json", &serde_json::to_value(&snapshot).unwrap());
    let before = fs::read(f.0.join("empty.json")).unwrap();
    let empty = decoded(f.eval("empty.json", "dev.txt", false));
    close(empty["collective_bpb"].as_f64().unwrap(), 8.0);
    assert_eq!(fs::read(f.0.join("empty.json")).unwrap(), before);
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
        "--development",
        "dev.txt",
        "--window-bytes",
        "16",
        "--run-dir",
        "new-parent/run",
    ]));
    assert_eq!(f.bytes("new-parent/run"), before);
}

#[test]
#[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
fn independent_extinction_has_no_rescue_and_retains_the_champion() {
    queued_cuda();
    let f = Fixture::new();
    f.run("run", "1");
    let champion = f.json("run/champion.json");
    let mut recovery = f.json("run/latest.json");
    let mut snapshot = read_snapshot(&f.0.join("run/latest.json")).unwrap();
    let population = snapshot.ecology.organisms.len() as u64;
    let prior_deaths = recovery["counters"]["independent_deaths"].as_u64().unwrap();
    for organism in &mut snapshot.ecology.organisms {
        for head in &mut organism.genome.life.heads {
            head.weight = 0.0;
        }
        // Certain independent death, with birth phase at the end of the round.
        organism.genome.life.heads[3].bias = 1000.0;
        organism.genome.life.heads[6].bias = 1000.0;
    }
    snapshot.refresh_hash().unwrap();
    for (key, value) in serde_json::to_value(snapshot).unwrap().as_object().unwrap() {
        recovery[key] = value.clone();
    }
    f.save("run/latest.json", &recovery);
    f.resume("run", "9");
    let latest = f.json("run/latest.json");
    assert_eq!(latest["stop_reason"], "extinction");
    assert_eq!(latest["ecology"]["round"], 2);
    assert_eq!(latest["ecology"]["organisms"], json!([]));
    assert_eq!(
        latest["counters"]["independent_deaths"],
        prior_deaths + population
    );
    assert_eq!(
        champion,
        f.json("run/champion.json"),
        "extinction must retain the pre-extinction champion, not replace it with an empty guild"
    );
    let events = fs::read(f.0.join("run/events.jsonl")).unwrap();
    f.resume("run", "5");
    assert_eq!(f.json("run/latest.json")["ecology"], latest["ecology"]);
    assert_eq!(f.json("run/champion.json"), champion);
    assert_eq!(fs::read(f.0.join("run/events.jsonl")).unwrap(), events);
    let empty = decoded(f.eval("run/latest.json", "dev.txt", false));
    close(empty["collective_bpb"].as_f64().unwrap(), 8.0);
    success(f.eval("run/champion.json", "dev.txt", false));
}
