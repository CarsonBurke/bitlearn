//! CLI contract fixtures, not training experiments or evidence of learnability.
//! Tiny populations expose synchronous parentage, persistence and split handling.

mod cli {
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;
    #[cfg(feature = "cuda")]
    use std::process::Output;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(feature = "cuda")]
    use bitlearn::emergence::select::{parents, Ecology};
    #[cfg(feature = "cuda")]
    use bitlearn::rng::stream_rng;
    use serde_json::Value;

    static NEXT: AtomicUsize = AtomicUsize::new(0);
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "bitlearn-emergence-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            fs::write(
                path.join("train.txt"),
                b"an unrelated training source for the causal contract",
            )
            .unwrap();
            fs::write(
                path.join("dev.txt"),
                b"development chooses the germline, never the parents",
            )
            .unwrap();
            fs::write(
                path.join("test.txt"),
                b"a separate fixture, not a scientifically untouched test",
            )
            .unwrap();
            Self(path)
        }
        fn command(&self) -> Command {
            let mut command = Command::new(env!("CARGO_BIN_EXE_bitlearn"));
            command.current_dir(&self.0);
            command
        }
        fn json(&self, path: &str) -> Value {
            serde_json::from_slice(&fs::read(self.0.join(path)).unwrap()).unwrap()
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    #[cfg(feature = "cuda")]
    fn success(output: Output) -> Output {
        assert!(
            output.status.success(),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        output
    }
    #[cfg(feature = "cuda")]
    fn device() -> bool {
        if bitlearn::eval::cuda_available() {
            return true;
        }
        assert!(
            std::env::var_os("BITLEARN_REQUIRE_CUDA").is_none(),
            "CUDA required for this verification job"
        );
        eprintln!("skipping CUDA CLI fixture: no CUDA device");
        false
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn graph_cli_checkpoints_and_final_test_are_separate() {
        if !device() {
            return;
        }
        let f = Fixture::new();
        success(
            f.command()
                .args([
                    "emerge",
                    "--train",
                    "train.txt",
                    "--development",
                    "dev.txt",
                    "--run-dir",
                    "run",
                    "--substrate",
                    "graph",
                    "--ecology",
                    "local",
                    "--pop",
                    "9",
                    "--generations",
                    "5",
                    "--window-bytes",
                    "8",
                    "--graph-initial-nodes",
                    "2",
                    "--mutation-events",
                    "0",
                    "--length-p",
                    "0",
                    "--development-every",
                    "3",
                    "--diagnostics-every",
                    "1",
                    "--diagnostic-pairs",
                    "3",
                    "--patience",
                    "1",
                    "--improvement-delta",
                    "1000",
                ])
                .output()
                .unwrap(),
        );
        let latest = f.json("run/latest.json");
        assert_eq!(latest["next_generation"], 5);
        assert_eq!(latest["population"]["genomes"].as_array().unwrap().len(), 9);
        assert!(
            latest.get("test").is_none(),
            "training checkpoint must not inspect or select on test data"
        );
        let log_before = fs::read(f.0.join("run/metrics.jsonl")).unwrap();
        let rows: Vec<Value> = String::from_utf8(log_before.clone())
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(rows.len(), 4, "patience must wait for a development assessment at generation 3, not stop at generation 1");
        assert_eq!(rows[3]["stop"], "development_patience");
        assert_eq!(rows[0]["birth_pairs"].as_array().unwrap().len(), 3);
        for pair in rows[0]["birth_pairs"].as_array().unwrap() {
            assert_eq!(pair["delta_bpb"].as_f64().unwrap(), 0.0, "zero-dose unchanged child must be evaluated against its own parent on the same window");
        }
        // Completed resume must not add another generation or another reading.
        success(
            f.command()
                .args(["emerge-resume", "--run-dir", "run"])
                .output()
                .unwrap(),
        );
        assert_eq!(fs::read(f.0.join("run/metrics.jsonl")).unwrap(), log_before);
        let denied = f
            .command()
            .args([
                "emerge-eval",
                "--checkpoint",
                "run/champion.json",
                "--test-data",
                "test.txt",
            ])
            .output()
            .unwrap();
        assert!(!denied.status.success());
        let leaked = f
            .command()
            .args([
                "emerge-eval",
                "--checkpoint",
                "run/champion.json",
                "--test-data",
                "dev.txt",
                "--fresh-test",
            ])
            .output()
            .unwrap();
        assert!(!leaked.status.success());
        let output = success(
            f.command()
                .args([
                    "emerge-eval",
                    "--checkpoint",
                    "run/champion.json",
                    "--test-data",
                    "test.txt",
                    "--fresh-test",
                ])
                .output()
                .unwrap(),
        );
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            result["scored_bytes"],
            fs::metadata(f.0.join("test.txt")).unwrap().len()
        );
        assert!(result["test_bpb"].as_f64().unwrap().is_finite());
        assert_eq!(
            fs::read(f.0.join("run/metrics.jsonl")).unwrap(),
            log_before,
            "final test cannot update selection state"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn curriculum_selects_on_reset_environments_and_reports_real_text_separately() {
        if !device() {
            return;
        }
        let f = Fixture::new();
        let failed = f
            .command()
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "emerge",
                "--train",
                "train.txt",
                "--development",
                "dev.txt",
                "--run-dir",
                "run",
                "--environment",
                "hidden-bias",
                "--environment-lives",
                "2",
                "--pop",
                "9",
                "--generations",
                "2",
                "--window-bytes",
                "8",
                "--mutation-events",
                "0",
                "--length-p",
                "0",
                "--development-every",
                "1",
                "--diagnostics-every",
                "0",
                "--diagnostic-pairs",
                "3",
            ])
            .output()
            .unwrap();
        assert!(!failed.status.success());
        let initial = f.json("run/latest.json");
        success(
            f.command()
                .args(["emerge-resume", "--run-dir", "run"])
                .output()
                .unwrap(),
        );
        let genomes: Vec<Vec<f32>> =
            serde_json::from_value(initial["population"]["genomes"].clone()).unwrap();
        let generated = bitlearn::emergence::environment::generate(
            bitlearn::emergence::environment::Environment::HiddenBias,
            1,
            1u64 << 59,
            8,
            2,
        )
        .unwrap();
        let cfg = bitlearn::Config {
            thin_io: true,
            device: bitlearn::config::Device::Cuda,
            ops_per_step: 128,
            ..bitlearn::Config::default()
        };
        let losses =
            bitlearn::eval::evaluate_pop_windowed_cuda(&genomes, &generated.bytes, 8, &cfg, false)
                .unwrap();
        let expected = parents(&mut stream_rng(1, 1u64 << 60), &losses, Ecology::Global).unwrap();
        let actual: Value =
            serde_json::from_slice(&fs::read(f.0.join("run/ancestry.jsonl")).unwrap()).unwrap();
        assert_eq!(actual["parents"], serde_json::json!(expected));
        let champion = f.json("run/environment-champion.json");
        let genome: Vec<f32> =
            serde_json::from_value(champion["organism"]["genome"].clone()).unwrap();
        let validation = bitlearn::emergence::environment::generate(
            bitlearn::emergence::environment::Environment::HiddenBias,
            1,
            1u64 << 58,
            8,
            8,
        )
        .unwrap();
        let environment_loss = bitlearn::eval::evaluate_pop_windowed_cuda(
            std::slice::from_ref(&genome),
            &validation.bytes,
            8,
            &cfg,
            false,
        )
        .unwrap()[0];
        let text_loss = bitlearn::eval::evaluate_pop_windowed_cuda(
            std::slice::from_ref(&genome),
            &fs::read(f.0.join("dev.txt")).unwrap(),
            8,
            &cfg,
            false,
        )
        .unwrap()[0];
        assert_eq!(
            champion["environment_bpb"].as_f64().unwrap(),
            environment_loss
        );
        assert_eq!(champion["development_bpb"].as_f64().unwrap(), text_loss);
        let source_state = f.json("run/latest.json");
        let source_checkpoint = fs::read(f.0.join("run/latest.json")).unwrap();
        let interrupted_stage = f
            .command()
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "emerge-stage",
                "--from-run",
                "run",
                "--run-dir",
                "markov",
                "--environment",
                "hidden-markov",
                "--generations",
                "1",
            ])
            .output()
            .unwrap();
        assert!(!interrupted_stage.status.success());
        let transferred = f.json("markov/latest.json");
        assert_eq!(transferred["population"], source_state["population"]);
        assert_eq!(transferred["founders"], source_state["founders"]);
        assert_eq!(
            transferred["next_generation"],
            source_state["next_generation"]
        );
        assert_eq!(
            fs::read(f.0.join("run/latest.json")).unwrap(),
            source_checkpoint
        );
        success(
            f.command()
                .args(["emerge-resume", "--run-dir", "markov"])
                .output()
                .unwrap(),
        );
        assert_eq!(f.json("markov/latest.json")["next_generation"], 3);
        assert!(
            f.json("markov/environment-champion.json")["environment_bpb"]
                .as_f64()
                .unwrap()
                .is_finite()
        );
        let mut obsolete = f.json("run/latest.json");
        obsolete["schema"] = serde_json::json!(2);
        fs::write(
            f.0.join("run/latest.json"),
            serde_json::to_vec(&obsolete).unwrap(),
        )
        .unwrap();
        assert!(!f
            .command()
            .args(["emerge-resume", "--run-dir", "run"])
            .output()
            .unwrap()
            .status
            .success());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn resume_replays_synchronous_tournaments_and_rejects_changed_sources() {
        if !device() {
            return;
        }
        let f = Fixture::new();
        // Generate a genuine initial checkpoint without ever evaluating: invalid
        // CUDA visibility in the subprocess fails at the real evaluator boundary.
        let failed = f
            .command()
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "emerge",
                "--train",
                "train.txt",
                "--development",
                "dev.txt",
                "--run-dir",
                "run",
                "--substrate",
                "vm",
                "--protocol",
                "thin",
                "--pop",
                "9",
                "--generations",
                "2",
                "--window-bytes",
                "8",
                "--mutation-events",
                "0",
                "--length-p",
                "0",
                "--development-every",
                "1",
                "--diagnostics-every",
                "0",
                "--diagnostic-pairs",
                "3",
            ])
            .output()
            .unwrap();
        assert!(!failed.status.success());
        let initial = f.json("run/latest.json");
        assert_eq!(initial["next_generation"], 0);
        // A crash can leave log bytes newer than the durable population.
        fs::write(f.0.join("run/metrics.jsonl"), b"uncommitted garbage\n").unwrap();
        fs::write(f.0.join("run/ancestry.jsonl"), b"uncommitted garbage\n").unwrap();
        success(
            f.command()
                .args(["emerge-resume", "--run-dir", "run"])
                .output()
                .unwrap(),
        );
        let final_state = f.json("run/latest.json");
        let ancestry: Value =
            serde_json::from_slice(&fs::read(f.0.join("run/ancestry.jsonl")).unwrap()).unwrap();
        let genomes: Vec<Vec<f32>> =
            serde_json::from_value(initial["population"]["genomes"].clone()).unwrap();
        let mut rng = stream_rng(1, 1u64 << 61);
        use rand::Rng;
        let train = fs::read(f.0.join("train.txt")).unwrap();
        let start = rng.gen_range(0..=train.len() - 8);
        let cfg = bitlearn::Config {
            thin_io: true,
            device: bitlearn::config::Device::Cuda,
            hard_ops_budget: 128 * 64,
            ..bitlearn::Config::default()
        };
        let score = bitlearn::eval::evaluate_pop(
            &genomes,
            &bitlearn::data::BitSlice {
                bytes: &train[start..start + 8],
            },
            &cfg,
        )
        .unwrap();
        let scores: Vec<_> = score.iter().map(|s| s.bpb).collect();
        let expected = parents(&mut stream_rng(1, 1u64 << 60), &scores, Ecology::Global).unwrap();
        assert_eq!(ancestry["parents"], serde_json::json!(expected));
        assert_eq!(final_state["founders"], ancestry["parents"]);
        let champion = f.json("run/champion.json");
        let genome: Vec<f32> =
            serde_json::from_value(champion["organism"]["genome"].clone()).unwrap();
        let replay = |bytes: &[u8]| {
            bytes
                .chunks(8)
                .map(|window| {
                    bitlearn::chem::eval_genome_trace_with_history_mode(
                        &genome,
                        &bitlearn::data::BitSlice { bytes: window },
                        cfg.ops_per_step,
                        cfg.eps,
                        cfg.ops_per_step * window.len() * 8,
                        false,
                        cfg.thin_io,
                    )
                    .0
                    .nll_bits
                })
                .sum::<f64>()
                / bytes.len() as f64
        };
        let development = fs::read(f.0.join("dev.txt")).unwrap();
        assert!(
            (replay(&development) - champion["development_bpb"].as_f64().unwrap()).abs() < 1e-8
        );
        let output = success(
            f.command()
                .args([
                    "emerge-eval",
                    "--checkpoint",
                    "run/champion.json",
                    "--test-data",
                    "test.txt",
                    "--fresh-test",
                ])
                .output()
                .unwrap(),
        );
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        let test = fs::read(f.0.join("test.txt")).unwrap();
        assert_eq!(result["scored_bytes"], test.len());
        assert!((result["test_bpb"].as_f64().unwrap() - replay(&test)).abs() < 1e-8);
        fs::write(
            f.0.join("train.txt"),
            b"a changed training source that should not be accepted",
        )
        .unwrap();
        assert!(!f
            .command()
            .args(["emerge-resume", "--run-dir", "run"])
            .output()
            .unwrap()
            .status
            .success());
    }

    #[test]
    fn invalid_experiment_and_reused_split_fail_before_creating_run() {
        let f = Fixture::new();
        for (train, development, protocol) in [
            ("train.txt", "dev.txt", "native"),
            ("train.txt", "train.txt", "thin"),
            ("train.jsonl", "dev.txt", "thin"),
        ] {
            fs::write(
                f.0.join("train.jsonl"),
                b"{\"text\":\"this is a container, not raw text\"}\n",
            )
            .unwrap();
            let output = f
                .command()
                .args([
                    "emerge",
                    "--train",
                    train,
                    "--development",
                    development,
                    "--run-dir",
                    "rejected",
                    "--substrate",
                    "graph",
                    "--protocol",
                    protocol,
                    "--pop",
                    "9",
                    "--window-bytes",
                    "8",
                    "--diagnostic-pairs",
                    "3",
                ])
                .output()
                .unwrap();
            assert!(
                !output.status.success(),
                "accepted an invalid experimental contract"
            );
            assert!(
                !f.0.join("rejected").exists(),
                "invalid data/config must not start a run"
            );
        }
    }

    #[test]
    fn concurrent_resume_cannot_truncate_an_active_runs_logs() {
        let f = Fixture::new();
        fs::create_dir(f.0.join("run")).unwrap();
        let lock = fs::File::create(f.0.join("run/run.lock")).unwrap();
        lock.try_lock().unwrap();
        let output = f
            .command()
            .args(["emerge-resume", "--run-dir", "run"])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("another process already owns"));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn no_cuda_build_saves_initial_state_but_never_falls_back_to_cpu() {
        let f = Fixture::new();
        let output = f
            .command()
            .args([
                "emerge",
                "--train",
                "train.txt",
                "--development",
                "dev.txt",
                "--run-dir",
                "run",
                "--substrate",
                "graph",
                "--pop",
                "9",
                "--generations",
                "2",
                "--window-bytes",
                "8",
                "--diagnostic-pairs",
                "3",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("requires the cuda feature"));
        assert_eq!(f.json("run/latest.json")["next_generation"], 0);
        assert_eq!(
            fs::metadata(f.0.join("run/metrics.jsonl")).unwrap().len(),
            0
        );
        assert!(!f.0.join("run/champion.json").exists());
    }
}
