//! Frozen schema-9 quota ecology CUDA workload; queue through mlq, never a training run.
//! cargo run --release --example collective_bench -- --run-dir RUN --corpus TRAIN
//!     --development HELD_OUT --reps 5 --output ecology-bench.json
#[cfg(not(feature = "cuda"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("collective_bench requires CUDA; no CPU inference fallback exists")
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    benchmark::run()
}

#[cfg(feature = "cuda")]
mod benchmark {
    use anyhow::{ensure, Context, Result};
    use bitlearn::emergence::{
        collective::{read_snapshot, Snapshot, SCHEMA},
        collective_cuda::Engine,
        collective_genome::{feedback_unit, BYTE_VALUES},
        runner::SourceIdentity,
    };
    use clap::Parser;
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::{
        fs,
        path::{Path, PathBuf},
        time::Instant,
    };

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        run_dir: PathBuf,
        /// Original training source, authenticated against every snapshot.
        #[arg(long)]
        corpus: PathBuf,
        /// Explicit held-out source for this offline diagnostic, never training selection.
        #[arg(long)]
        development: PathBuf,
        #[arg(long, default_value_t = 5)]
        reps: usize,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        /// The same full training window is used for every checkpoint and repeat.
        #[arg(long, default_value_t = 0)]
        offset: usize,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Require matched workload and bit-exact results, excluding timings.
        #[arg(long)]
        compare: Option<PathBuf>,
    }

    fn hash(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn authenticate(bytes: &[u8], identity: &SourceIdentity) -> Result<()> {
        ensure!(
            bytes.len() == identity.bytes && hash(bytes) == identity.sha256,
            "source does not match checkpoint: {}",
            identity.path.display()
        );
        std::str::from_utf8(bytes).context("corpus must be UTF-8")?;
        Ok(())
    }

    // Account outside timed GPU stages; window boundaries are life boundaries.
    fn schedule(bytes: &[u8], window: usize) -> Value {
        let mut units = 0usize;
        let mut pending_bytes = 0usize;
        let mut neutral_ticks = 0usize;
        let mut final_complete_bytes = 0usize;
        for life in bytes.chunks(window) {
            let mut position = 0;
            while position < life.len() {
                let (width, complete) = feedback_unit(&life[position..]);
                units += 1;
                neutral_ticks += width - 1;
                pending_bytes += if complete { 0 } else { width };
                position += width;
                if complete && position == life.len() {
                    final_complete_bytes += width;
                }
            }
        }
        let feedback_ticks = 8 * (bytes.len() - pending_bytes);
        json!({
            "prediction_bytes":bytes.len(), "units":units, "pending_bytes":pending_bytes,
            "neutral_prediction_ticks":neutral_ticks,
            "full_capture_feedback_ticks":feedback_ticks,
            "full_capture_ticks":feedback_ticks+neutral_ticks,
            "omittable_final_feedback_ticks":8*final_complete_bytes,
        })
    }

    // Each stage ends with a synchronous public CUDA download. Hashing and
    // diagnostic terminal downloads are outside the timed production stages.
    // prepare/selection operate on a disposable clone; finish/mutation are NOT run.
    fn workload(
        engine: &mut Engine,
        snapshot: &Snapshot,
        window: &[u8],
        development: &[u8],
    ) -> Result<([f64; 3], Value)> {
        let cfg = snapshot.args.ecology_config();
        let mut ecology = snapshot.ecology.clone();
        let plan = ecology.prepare(&cfg)?;
        let bodies: Vec<_> = plan
            .active_rows
            .iter()
            .map(|&row| &ecology.organisms[row].genome.predictor)
            .collect();
        let start = Instant::now();
        let (train_bpb, advantages, terminal) = if bodies.is_empty() {
            (8.0, Vec::new(), None)
        } else {
            let (predictions, terminal) =
                engine.predict_terminal(&bodies, snapshot.args.evolved_authority(), window)?;
            let mixture = engine.mixture(predictions)?;
            let bpb = engine.loss(&mixture)?;
            let advantages = engine.predictive_advantages(&mixture)?;
            // Fingerprints are collected separately below so their reduction is
            // not charged to predictive work.
            (bpb, advantages, Some((terminal, mixture)))
        };
        let prediction_seconds = start.elapsed().as_secs_f64();
        drop(bodies);
        let fingerprints = if let Some((_, mixture)) = &terminal {
            engine.fingerprints(mixture.predictions())?
        } else {
            Vec::new()
        };
        let terminal = terminal.map(|(terminal, _mixture)| terminal);
        let _selection = ecology.record_advantages(&cfg, &plan, &advantages)?;
        let sensors = ecology.sensors(&cfg);
        let mut body_rows = vec![None; ecology.organisms.len()];
        for (body_row, &organism) in plan.active_rows.iter().enumerate() {
            body_rows[organism] = Some(body_row);
        }
        let lifes: Vec<_> = ecology.organisms.iter().map(|o| &o.genome.life).collect();
        let states: Vec<_> = ecology
            .organisms
            .iter()
            .map(|o| o.controller_state.as_slice())
            .collect();
        let start = Instant::now();
        let outputs = if lifes.is_empty() {
            Vec::new()
        } else {
            engine.life_actions(&lifes, &states, &sensors, terminal.as_ref(), &body_rows)?
        };
        let controller_seconds = start.elapsed().as_secs_f64();
        ensure!(
            outputs.len() == ecology.organisms.len(),
            "not every survivor received a controller tick"
        );
        for (output, life) in outputs.iter().zip(&lifes) {
            output.actions.validate()?;
            ensure!(
                output.state.len() == life.nodes.len()
                    && output.state.iter().all(|v| v.is_finite()),
                "invalid recurrent controller state"
            );
        }
        let terminal_states = match &terminal {
            Some(terminal) => engine.download_terminal(terminal)?,
            None => Vec::new(),
        };
        drop(terminal);

        // Ordinary evaluation: the frozen living guild, without controller ticks,
        // complete development including its short final life and chunk.
        let guild: Vec<_> = snapshot
            .ecology
            .organisms
            .iter()
            .map(|o| &o.genome.predictor)
            .collect();
        let chunk_bytes = snapshot.args.evaluation_chunk_bytes(guild.len())?;
        let start = Instant::now();
        let mut bits = 0.0;
        let mut chunks = Vec::new();
        for chunk in development.chunks(chunk_bytes) {
            let bpb = if guild.is_empty() {
                8.0
            } else {
                let predictions = engine.predict_borrowed(
                    &guild,
                    snapshot.args.evolved_authority(),
                    chunk,
                    snapshot.args.window_bytes,
                )?;
                let mixture = engine.mixture(predictions)?;
                engine.loss(&mixture)?
            };
            ensure!(bpb.is_finite() && bpb >= 0.0, "invalid development score");
            bits += bpb * chunk.len() as f64;
            chunks.push(json!({"bytes":chunk.len(), "bpb":bpb}));
        }
        let development_bpb = bits / development.len() as f64;
        let development_seconds = start.elapsed().as_secs_f64();
        for (row, chunk) in chunks.iter_mut().zip(development.chunks(chunk_bytes)) {
            row["schedule"] = schedule(chunk, snapshot.args.window_bytes);
        }
        Ok((
            [prediction_seconds, controller_seconds, development_seconds],
            json!({
                "active_bodies":plan.active_rows.len(), "controllers":outputs.len(),
                "train_bpb":train_bpb, "predictive_advantages":advantages,
                "train_schedule":schedule(window, window.len()),
                "predictive_fingerprints":fingerprints,
                "terminal_sha256":hash(&serde_json::to_vec(&terminal_states)?),
                "controller_sha256":hash(&serde_json::to_vec(&outputs)?),
                "development_bpb":development_bpb, "development_chunks":chunks,
                "development_chunk_bytes":chunk_bytes, "development_bytes":development.len(),
                "development_population":guild.len(),
                "final_life_bytes":(development.len()-1)%snapshot.args.window_bytes+1,
            }),
        ))
    }

    pub fn run() -> Result<()> {
        let args = Args::parse();
        ensure!(args.reps > 0, "reps must be positive");
        let iterations = args
            .reps
            .checked_add(args.warmup)
            .context("repetition overflow")?;
        let corpus = fs::read(&args.corpus)?;
        let development = fs::read(&args.development)?;
        ensure!(!development.is_empty(), "empty development corpus");
        std::str::from_utf8(&development).context("development corpus must be UTF-8")?;
        let development_identity = SourceIdentity {
            path: args.development.canonicalize()?,
            bytes: development.len(),
            sha256: hash(&development),
        };
        let mut engine =
            Engine::new().context("benchmark requires working CUDA; queue through mlq")?;
        let mut reports = Vec::new();
        let mut matched_window = None;
        for name in ["initial", "latest"] {
            let checkpoint = args.run_dir.join(format!("{name}.json"));
            let checkpoint_bytes = fs::read(&checkpoint)?;
            let snapshot = read_snapshot(&checkpoint)?;
            authenticate(&corpus, &snapshot.train)?;
            ensure!(
                development_identity.path != snapshot.train.path
                    && development_identity.sha256 != snapshot.train.sha256,
                "training and development identities overlap"
            );
            let end = args
                .offset
                .checked_add(snapshot.args.window_bytes)
                .context("window overflow")?;
            let window = corpus
                .get(args.offset..end)
                .context("training window exceeds corpus")?;
            let window_hash = hash(window);
            if let Some(expected) = &matched_window {
                ensure!(expected == &window_hash, "checkpoint windows differ");
            } else {
                matched_window = Some(window_hash.clone());
            }
            let mut reference = None;
            let mut samples = Vec::with_capacity(args.reps);
            for iteration in 0..iterations {
                let (seconds, result) = workload(&mut engine, &snapshot, window, &development)?;
                if let Some(expected) = &reference {
                    ensure!(expected == &result, "identical replay changed GPU results");
                } else {
                    reference = Some(result);
                }
                if iteration >= args.warmup {
                    samples.push(seconds);
                }
            }
            ensure!(
                fs::read(&checkpoint)? == checkpoint_bytes,
                "benchmark checkpoint changed"
            );
            reports.push(json!({
                "checkpoint":name,
                "workload":{"snapshot_sha256":hash(&checkpoint_bytes), "state_sha256":snapshot.state_sha256,
                    "round":snapshot.ecology.round, "train":snapshot.train, "development":development_identity,
                    "trial_contexts":snapshot.args.trial_contexts,
                    "birth_credit":snapshot.ecology.birth_credit,
                    "window_offset":args.offset,"window_bytes":window.len(),"window_sha256":window_hash},
                "correctness":reference,
                "timing":{"stages":["terminal_prediction_mixture_loss_advantages", "all_controllers", "full_development"],
                    "samples_seconds":samples,
                    "mean_seconds":(0..3).map(|stage| samples.iter().map(|sample|sample[stage]).sum::<f64>()/args.reps as f64).collect::<Vec<_>>()}
            }));
        }
        let report = json!({"schema":SCHEMA,"benchmark":"frozen_quota_ecology_cuda",
            "protocol":"shared_causal_next_byte_delayed_complete_character_feedback",
            "byte_values":BYTE_VALUES,"readouts":1,
            "timing_contract":"read inherited state for the first byte; exactly one synchronous neutral-half tick before each continuation prediction; after all predictions for a complete character, consume its bytes MSB-first, eight ticks per byte; no extra tick between units; malformed bytes reveal singly; valid truncated final prefixes are never revealed, including terminal capture",
            "schedule_accounting":"per predictive life per member; full capture includes final complete-unit feedback; nonterminal evaluation may omit that feedback only; pending prefixes still receive continuation ticks",
            "synchronization":"wall time through synchronous public GPU downloads; no asynchronous launch timings",
            "scope":"real authenticated corpus and saved genomes; no finish, mutation, births, training or learning claim",
            "reps":args.reps,"warmup":args.warmup,"checkpoints":reports});
        if let Some(path) = &args.compare {
            let previous: Value = serde_json::from_slice(&fs::read(path)?)?;
            ensure!(
                previous["schema"] == report["schema"]
                    && previous["benchmark"] == report["benchmark"],
                "incompatible benchmark report"
            );
            for (index, current) in reports.iter().enumerate() {
                let prior = &previous["checkpoints"][index];
                ensure!(
                    prior["checkpoint"] == current["checkpoint"]
                        && prior["workload"] == current["workload"]
                        && prior["correctness"] == current["correctness"],
                    "unmatched workload or GPU result"
                );
            }
        }
        let bytes = serde_json::to_vec_pretty(&report)?;
        if let Some(path) = &args.output {
            ensure!(!Path::new(path).exists(), "output already exists");
            fs::write(path, &bytes)?;
        }
        println!("{}", std::str::from_utf8(&bytes)?);
        Ok(())
    }
}
