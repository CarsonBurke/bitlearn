//! Free births and prediction-driven turnover under a population quota.
//! Held-out evaluation is a separate read-only experiment on a frozen guild.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::collective_ecology::{Ecology, EcologyConfig};
use super::collective_genome::BYTE_VALUES;
use super::collective_life::{EcologicalGenome, MAX_LIFE_NODES};
use super::runner::SourceIdentity;

pub const SCHEMA: u32 = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorityMode {
    Uniform,
    Evolved,
}

#[derive(Args, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunArgs {
    /// Raw UTF-8 training file; predictive selection uses this split only.
    #[arg(long)]
    pub train: PathBuf,
    /// Must not already exist. Checkpoints include all ecological state.
    #[arg(long)]
    pub run_dir: PathBuf,
    #[arg(long, default_value_t = 64)]
    pub initial_population: usize,
    /// Population quota; a birth at capacity displaces a sampled incumbent.
    #[arg(long, default_value_t = 1024)]
    pub max_population: usize,
    #[arg(long, default_value_t = 8192)]
    pub window_bytes: usize,
    /// Distinct evaluated contexts before replacement; also the recent-rank horizon.
    #[arg(long, default_value_t = 8)]
    pub trial_contexts: usize,
    #[arg(long, default_value_t = 32)]
    pub graph_initial_nodes: usize,
    #[arg(long, default_value_t = 8)]
    pub life_initial_nodes: usize,
    #[arg(long, value_enum, default_value_t = AuthorityMode::Uniform)]
    pub authority: AuthorityMode,
    /// Recurrent node-update budget per stream bit, including neutral prediction ticks.
    #[arg(long, default_value_t = 128)]
    pub work_per_bit: usize,
    /// Logical per-organism storage ceiling, including lifecycle machinery.
    #[arg(long, default_value_t = 65_536)]
    pub memory_bytes: usize,
    /// Device working-set budget; CUDA context storage is separate.
    #[arg(long, default_value_t = 17_179_869_184usize)]
    pub gpu_memory_bytes: usize,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    #[arg(long, default_value_t = 10_000)]
    pub rounds: u64,
    /// Per-invocation native wall limit; zero disables it.
    #[arg(long, default_value_t = 570.0)]
    pub time_limit_seconds: f64,
    #[arg(long, default_value_t = 30.0)]
    pub checkpoint_seconds: f64,
}

impl RunArgs {
    pub fn max_body_nodes(&self) -> usize {
        // Eight feedback ticks plus at most one neutral prediction tick per byte.
        (self.work_per_bit.saturating_mul(8) / 9).min(EcologicalGenome::max_body_nodes_for_memory(
            self.memory_bytes,
        ))
    }

    pub fn evolved_authority(&self) -> bool {
        self.authority == AuthorityMode::Evolved
    }

    pub fn ecology_config(&self) -> EcologyConfig {
        EcologyConfig {
            max_population: self.max_population,
            max_body_nodes: self.max_body_nodes(),
            memory_bytes: self.memory_bytes,
            window_bytes: self.window_bytes,
            trial_contexts: self.trial_contexts,
        }
    }

    // Bound parameter/state staging for both inference engines. Actual buffers
    // grow on demand; this planner does not allocate the configured maximum.
    fn staging_bytes(&self) -> u128 {
        self.max_population as u128
            * (12 * BYTE_VALUES as u128
                + 40 * self.max_body_nodes() as u128
                + 40 * MAX_LIFE_NODES as u128
                + 512)
    }

    fn byte_working_set(&self, population: usize) -> u128 {
        // Trace + authority, stable leave-one-out residuals and mixture sums.
        // One f64 per row-byte conservatively covers tiled reduction scratch.
        population as u128 * (1028 + 8 + 16) + 24
    }

    pub fn evaluation_chunk_bytes(&self, population: usize) -> Result<usize> {
        ensure!(self.window_bytes > 0, "window_bytes must be positive");
        ensure!(
            population <= self.max_population,
            "population exceeds quota"
        );
        let usable = (self.gpu_memory_bytes as u128 * 15 / 16)
            .checked_sub(self.staging_bytes())
            .context("GPU budget cannot hold parameter staging")?;
        let per_life = self.byte_working_set(population) * self.window_bytes as u128;
        let lives = (usable / per_life)
            .min(i32::MAX as u128 / self.window_bytes as u128)
            .min(i32::MAX as u128 / (7 * population.max(1) as u128));
        ensure!(
            lives > 0,
            "GPU budget cannot hold one complete scoring life"
        );
        usize::try_from(lives * self.window_bytes as u128).context("evaluation chunk size overflow")
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.train.as_os_str().is_empty() && !self.run_dir.as_os_str().is_empty(),
            "source and run paths must be nonempty"
        );
        ensure!(
            self.window_bytes > 0 && self.window_bytes <= i32::MAX as usize,
            "window_bytes must fit a positive CUDA index"
        );
        ensure!(
            self.initial_population > 0 && self.initial_population <= self.max_population,
            "initial_population must be positive and within max_population"
        );
        ensure!(
            self.max_population <= 65_535,
            "max_population exceeds CUDA grid range"
        );
        ensure!(
            self.work_per_bit > 0 && self.work_per_bit <= i32::MAX as usize / 6,
            "work_per_bit exceeds predictor indexing range"
        );
        ensure!(
            self.graph_initial_nodes > 0 && self.graph_initial_nodes <= self.max_body_nodes(),
            "initial predictor exceeds work or memory ceiling"
        );
        ensure!(
            (1..=MAX_LIFE_NODES).contains(&self.life_initial_nodes),
            "life_initial_nodes must be in 1..={MAX_LIFE_NODES}"
        );
        ensure!(
            self.rounds > 0 && self.rounds <= u32::MAX as u64,
            "rounds must be in 1..=u32::MAX for independent RNG domains"
        );
        ensure!(
            self.time_limit_seconds.is_finite() && self.time_limit_seconds >= 0.0,
            "time_limit_seconds must be finite and nonnegative"
        );
        ensure!(
            self.checkpoint_seconds.is_finite() && self.checkpoint_seconds > 0.0,
            "checkpoint_seconds must be finite and positive"
        );
        self.ecology_config().validate()?;
        self.evaluation_chunk_bytes(self.max_population)?;
        let training = self.staging_bytes()
            + self.byte_working_set(self.max_population) * self.window_bytes as u128
            + 4 * self.max_population as u128 * self.max_body_nodes() as u128;
        ensure!(
            training <= self.gpu_memory_bytes as u128 * 15 / 16,
            "GPU budget cannot hold the population quota and terminal states"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    pub package_version: String,
    pub source_sha256: String,
    pub backend: String,
    pub epsilon_bits: u64,
}

pub fn provenance() -> Provenance {
    let mut hash = Sha256::new();
    for source in [
        include_bytes!("collective.rs").as_slice(),
        include_bytes!("collective_ecology.rs").as_slice(),
        include_bytes!("collective_life.rs").as_slice(),
        include_bytes!("collective_cuda.rs").as_slice(),
        include_bytes!("collective_genome.rs").as_slice(),
        include_bytes!("graph.rs").as_slice(),
        include_bytes!("../rng.rs").as_slice(),
        include_bytes!("../../kernels/collective.cu").as_slice(),
        include_bytes!("../../kernels/graph_common.cuh").as_slice(),
        include_bytes!("../../build.rs").as_slice(),
        include_bytes!("../../Cargo.toml").as_slice(),
        include_bytes!("../../Cargo.lock").as_slice(),
    ] {
        hash.update((source.len() as u64).to_le_bytes());
        hash.update(source);
    }
    #[cfg(feature = "cuda")]
    hash.update(include_bytes!(concat!(env!("OUT_DIR"), "/collective.ptx")));
    #[cfg(not(feature = "cuda"))]
    hash.update(b"CUDA unavailable");
    Provenance {
        package_version: env!("CARGO_PKG_VERSION").into(),
        source_sha256: format!("{:x}", hash.finalize()),
        backend: "cuda shared next-byte; character-delayed feedback; training-only quota ecology"
            .into(),
        epsilon_bits: crate::config::DEFAULT_EPS.to_bits(),
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub schema: u32,
    pub args: RunArgs,
    pub train: SourceIdentity,
    pub ecology: Ecology,
    pub provenance: Provenance,
    /// Digest of configuration, training identity, complete ecology and provenance.
    pub state_sha256: String,
}

impl Snapshot {
    fn digest(&self) -> Result<String> {
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&(
                self.schema,
                &self.args,
                &self.train,
                &self.ecology,
                &self.provenance,
            ))?)
        ))
    }

    pub fn refresh_hash(&mut self) -> Result<()> {
        self.ecology.validate(&self.args.ecology_config())?;
        self.state_sha256 = self.digest()?;
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema == SCHEMA,
            "unsupported collective schema {}; expected {SCHEMA}; old runs require their frozen executable",
            self.schema
        );
        self.args.validate()?;
        ensure!(
            self.provenance == provenance(),
            "collective implementation/backend changed; refusing incompatible replay"
        );
        ensure!(
            self.state_sha256 == self.digest()?,
            "collective snapshot state digest mismatch"
        );
        self.ecology.validate(&self.args.ecology_config())?;
        ensure!(
            self.ecology.round <= self.args.rounds,
            "ecological round exceeds configured target"
        );
        ensure!(
            self.args.train == self.train.path,
            "configured training path disagrees with recorded identity"
        );
        ensure!(
            self.train.bytes / self.args.window_bytes >= self.args.trial_contexts,
            "recorded training source needs at least trial_contexts complete nonoverlapping windows"
        );
        Ok(())
    }
}

pub fn read_snapshot(path: &Path) -> Result<Snapshot> {
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(value.get("schema").and_then(serde_json::Value::as_u64) == Some(SCHEMA as u64),
        "unsupported collective schema; expected {SCHEMA}; old runs require their frozen executable");
    let snapshot: Snapshot = serde_json::from_value(value)?;
    snapshot.validate()?;
    Ok(snapshot)
}

pub fn run(args: RunArgs) -> Result<()> {
    args.validate()?;
    #[cfg(feature = "cuda")]
    {
        runtime::run(args)
    }
    #[cfg(not(feature = "cuda"))]
    {
        anyhow::bail!("collective ecology requires CUDA; no CPU inference fallback exists")
    }
}

pub fn resume(run_dir: &Path, additional_rounds: Option<u64>) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        runtime::resume(run_dir, additional_rounds)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (run_dir, additional_rounds);
        anyhow::bail!("collective ecology requires CUDA")
    }
}

pub fn evaluate(checkpoint: &Path, data: &Path) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        runtime::evaluate(checkpoint, data)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (checkpoint, data);
        anyhow::bail!("collective ecology requires CUDA")
    }
}

#[cfg(feature = "cuda")]
mod runtime {
    use std::fs::{self, File, OpenOptions};
    use std::io::{BufRead, BufReader, Write};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use rand::seq::SliceRandom;
    use serde_json::{json, Value};

    use super::super::collective_cuda::Engine;
    use super::super::collective_ecology::RoundOutcome;
    use super::super::collective_genome::feedback_unit;
    use super::super::collective_life::{LifeOutput, CONTROL_COUNT};
    use super::super::runner::{atomic_json, identity, load_source, lock_run};
    use super::*;
    use crate::rng::stream_rng;
    use crate::tb::TbLogger;

    const FOUNDER: u64 = 0x4543_0101;
    const AUTHORITY: u64 = 0x4543_0102;
    const WINDOW: u64 = 0x4543_0103;

    #[derive(Clone, Default, Serialize, Deserialize)]
    struct Counters {
        training_lives: u64,
        training_bytes: u64,
        predictor_node_updates: u64,
        forecast_distributions: u64,
        lifecycle_ticks: u64,
        births: u64,
        competitive_deaths: u64,
        birth_opportunities: u64,
        deferred_births: u64,
        interrupted_rounds: u64,
        founders: u64,
        elapsed_seconds: f64,
    }

    impl Counters {
        fn validate(&self, ecology: &Ecology, args: &RunArgs) -> Result<()> {
            ensure!(
                self.elapsed_seconds.is_finite() && self.elapsed_seconds >= 0.0,
                "invalid accumulated elapsed time"
            );
            let born = self
                .founders
                .checked_add(self.births)
                .context("birth counter overflow")?;
            ensure!(
                born.checked_sub(self.competitive_deaths) == Some(ecology.organisms.len() as u64)
                    && born == ecology.next_id,
                "cumulative population accounting failed"
            );
            let interval = args.trial_contexts as u64 + 1;
            ensure!(
                self.birth_opportunities == self.training_lives / interval
                    && ecology.birth_credit == self.training_lives % interval
                    && self.births.checked_add(self.deferred_births)
                        == Some(self.birth_opportunities),
                "cumulative evaluation-paced birth accounting failed"
            );
            Ok(())
        }

        fn add_round(
            &mut self,
            outcome: &RoundOutcome,
            window: &[u8],
            nodes: u64,
            controllers: usize,
        ) {
            let bytes = window.len();
            let mut remaining = window;
            let mut ticks = 0u64;
            while !remaining.is_empty() {
                let (width, complete) = feedback_unit(remaining);
                ticks += (width - 1) as u64;
                if complete {
                    ticks += 8 * width as u64;
                }
                remaining = &remaining[width..];
            }
            self.training_lives += outcome.active as u64;
            self.training_bytes += outcome.active as u64 * bytes as u64;
            self.predictor_node_updates += nodes * ticks;
            self.forecast_distributions += outcome.active as u64 * bytes as u64;
            self.lifecycle_ticks += controllers as u64;
            self.births += outcome.births as u64;
            self.competitive_deaths += outcome.competitive_deaths as u64;
            self.birth_opportunities += outcome.birth_opportunities as u64;
            self.deferred_births += outcome.deferred_births as u64;
        }
    }

    #[derive(Serialize, Deserialize)]
    struct Recovery {
        #[serde(flatten)]
        snapshot: Snapshot,
        counters: Counters,
        metrics_len: u64,
        events_len: u64,
        stop_reason: Option<String>,
    }

    fn line(file: &mut File, value: &impl Serialize) -> Result<()> {
        serde_json::to_writer(&mut *file, value)?;
        file.write_all(b"\n")?;
        Ok(())
    }

    fn journal(path: &Path, committed: u64, resuming: bool) -> Result<File> {
        if resuming {
            ensure!(
                path.is_file(),
                "missing committed journal {}",
                path.display()
            );
        }
        let file = OpenOptions::new()
            .create(!resuming)
            .read(true)
            .append(true)
            .open(path)?;
        ensure!(
            file.metadata()?.len() >= committed,
            "journal shorter than committed offset: {}",
            path.display()
        );
        file.set_len(committed)?;
        Ok(file)
    }

    fn checkpoint(state: &mut Recovery, metrics: &File, events: &File) -> Result<()> {
        state.snapshot.refresh_hash()?;
        state
            .counters
            .validate(&state.snapshot.ecology, &state.snapshot.args)?;
        metrics.sync_all()?;
        events.sync_all()?;
        state.metrics_len = metrics.metadata()?.len();
        state.events_len = events.metadata()?.len();
        atomic_json(&state.snapshot.args.run_dir.join("latest.json"), state)?;
        Ok(())
    }

    fn training_source(args: &RunArgs) -> Result<(Vec<u8>, SourceIdentity)> {
        let train = load_source(&args.train)?;
        ensure!(
            train.len() / args.window_bytes >= args.trial_contexts,
            "training needs at least {} complete nonoverlapping windows of {} bytes; found {} (the final incomplete tile is ignored)",
            args.trial_contexts, args.window_bytes, train.len() / args.window_bytes
        );
        let source = identity(&args.train, &train)?;
        Ok((train, source))
    }

    /// One shuffled cycle, reconstructed from authenticated configuration and source.
    /// Repeating the same permutation keeps every K consecutive contexts distinct,
    /// including across cycle boundaries; the committed round is the only cursor.
    struct TrainingWindows {
        order: Vec<usize>,
    }

    impl TrainingWindows {
        fn new(args: &RunArgs, source: &SourceIdentity) -> Self {
            let source_digest = Sha256::digest(source.sha256.as_bytes());
            let source_seed = u64::from_le_bytes(source_digest[..8].try_into().unwrap());
            let mut rng = stream_rng(args.seed ^ WINDOW, source_seed);
            let mut order: Vec<_> = (0..source.bytes / args.window_bytes).collect();
            order.shuffle(&mut rng);
            Self { order }
        }

        fn offset(&self, round: u64, window_bytes: usize) -> usize {
            self.order[(round % self.order.len() as u64) as usize] * window_bytes
        }
    }

    fn expired(start: Instant, args: &RunArgs) -> bool {
        args.time_limit_seconds > 0.0 && start.elapsed().as_secs_f64() >= args.time_limit_seconds
    }

    fn score(engine: &mut Engine, snapshot: &Snapshot, bytes: &[u8]) -> Result<f64> {
        ensure!(!bytes.is_empty(), "cannot score empty data");
        let bodies: Vec<_> = snapshot
            .ecology
            .organisms
            .iter()
            .map(|o| &o.genome.predictor)
            .collect();
        if bodies.is_empty() {
            return Ok(8.0);
        }
        let chunk_bytes = snapshot.args.evaluation_chunk_bytes(bodies.len())?;
        let mut total_bits = 0.0;
        for chunk in bytes.chunks(chunk_bytes) {
            let predictions = engine.predict_borrowed(
                &bodies,
                snapshot.args.evolved_authority(),
                chunk,
                snapshot.args.window_bytes,
            )?;
            let mixture = engine.mixture(predictions)?;
            total_bits += engine.loss(&mixture)? * chunk.len() as f64;
        }
        let bpb = total_bits / bytes.len() as f64;
        ensure!(
            bpb.is_finite() && bpb >= 0.0,
            "non-finite collective evaluation"
        );
        Ok(bpb)
    }

    fn summary(ecology: &Ecology, args: &RunArgs) -> Value {
        let n = ecology.organisms.len();
        let mean = |sum: f64| if n == 0 { 0.0 } else { sum / n as f64 };
        json!({
            "population": n,
            "trial_contexts": args.trial_contexts,
            "protected_population": ecology.organisms.iter().filter(|o| o.evaluated_contexts < args.trial_contexts as u64).count(),
            "replacement_eligible_population": ecology.organisms.iter().filter(|o| o.evaluated_contexts >= args.trial_contexts as u64).count(),
            "birth_credit": ecology.birth_credit,
            "mean_evaluated_contexts": mean(ecology.organisms.iter().map(|o| o.evaluated_contexts as f64).sum()),
            "min_evaluated_contexts": ecology.organisms.iter().map(|o| o.evaluated_contexts).min(),
            "max_evaluated_contexts": ecology.organisms.iter().map(|o| o.evaluated_contexts).max(),
            "mean_selection_rank": mean(ecology.organisms.iter().map(|o| o.selection_rank()).sum()),
            "min_selection_rank": ecology.organisms.iter().map(|o| o.selection_rank()).reduce(f64::min),
            "max_selection_rank": ecology.organisms.iter().map(|o| o.selection_rank()).reduce(f64::max),
            "mean_age": mean(ecology.organisms.iter().map(|o| ecology.round as f64 - o.born_at).sum()),
            "mean_predictor_nodes": mean(ecology.organisms.iter().map(|o| o.genome.predictor.graph.nodes.len() as f64).sum()),
            "mean_lifecycle_nodes": mean(ecology.organisms.iter().map(|o| o.genome.life.nodes.len() as f64).sum()),
            "logical_storage_bytes": ecology.organisms.iter().map(|o| o.genome.memory_bytes()).sum::<usize>(),
            "parents_with_offspring": ecology.organisms.iter().filter(|o| o.offspring > 0).count(),
            "capacity": args.max_population,
        })
    }

    fn log_tb(tb: &mut TbLogger, value: &Value) -> Result<()> {
        let step = value.get("round").and_then(Value::as_u64).unwrap_or(0) as i64;
        if let Some(v) = value.get("collective_train_bpb").and_then(Value::as_f64) {
            tb.add_scalar("collective/collective_train_bpb", v, step)?;
        }
        for group in ["ecology", "turnover", "actions", "timing", "advantage"] {
            if let Some(fields) = value.get(group).and_then(Value::as_object) {
                for (key, v) in fields {
                    if let Some(v) = v.as_f64() {
                        tb.add_scalar(&format!("{group}/{key}"), v, step)?;
                    }
                }
            }
        }
        tb.flush()?;
        Ok(())
    }

    fn rebuild_tb(args: &RunArgs) -> Result<TbLogger> {
        let root = args.run_dir.join("tb");
        if root.exists() {
            fs::remove_dir_all(&root)?;
        }
        let mut tb = TbLogger::create(&root)?;
        for record in BufReader::new(File::open(args.run_dir.join("metrics.jsonl"))?).lines() {
            log_tb(&mut tb, &serde_json::from_str::<Value>(&record?)?)?;
        }
        Ok(tb)
    }

    fn action_summary(outputs: &[LifeOutput]) -> Value {
        let mut sums = [0.0; CONTROL_COUNT];
        for output in outputs {
            for (sum, value) in sums.iter_mut().zip(output.actions.values()) {
                *sum += value;
            }
        }
        let names = ["mutation_events", "structural_probability"];
        Value::Object(
            names
                .into_iter()
                .zip(sums)
                .map(|(name, sum)| {
                    (
                        name.into(),
                        json!(if outputs.is_empty() {
                            0.0
                        } else {
                            sum / outputs.len() as f64
                        }),
                    )
                })
                .collect(),
        )
    }

    fn advance(
        engine: &mut Engine,
        state: &Recovery,
        train: &[u8],
        windows: &TrainingWindows,
        start: Instant,
    ) -> Result<Option<(Snapshot, RoundOutcome, Counters, Value)>> {
        let args = &state.snapshot.args;
        let cfg = args.ecology_config();
        let mut ecology = state.snapshot.ecology.clone();
        let plan = ecology.prepare(&cfg)?;
        let offset = windows.offset(ecology.round, args.window_bytes);
        let window = &train[offset..offset + args.window_bytes];
        let bodies: Vec<_> = plan
            .active_rows
            .iter()
            .map(|&i| &ecology.organisms[i].genome.predictor)
            .collect();
        let nodes = bodies.iter().map(|m| m.graph.nodes.len() as u64).sum();
        let prediction_start = Instant::now();
        let (train_bpb, advantages, terminal) = if bodies.is_empty() {
            (8.0, Vec::new(), None)
        } else {
            let (predictions, terminal) =
                engine.predict_terminal(&bodies, args.evolved_authority(), window)?;
            let mixture = engine.mixture(predictions)?;
            let loss = engine.loss(&mixture)?;
            let advantages = engine.predictive_advantages(&mixture)?;
            (loss, advantages, Some(terminal))
        };
        let prediction_seconds = prediction_start.elapsed().as_secs_f64();
        if expired(start, args) {
            return Ok(None);
        }
        let selection = ecology.record_advantages(&cfg, &plan, &advantages)?;
        let protected_evaluated = ecology
            .organisms
            .iter()
            .filter(|o| o.evaluated_contexts < args.trial_contexts as u64)
            .count();
        let sensors = ecology.sensors(&cfg);
        let mut body_rows = vec![None; ecology.organisms.len()];
        for (row, &organism) in plan.active_rows.iter().enumerate() {
            body_rows[organism] = Some(row);
        }
        let lifes: Vec<_> = ecology.organisms.iter().map(|o| &o.genome.life).collect();
        let states: Vec<_> = ecology
            .organisms
            .iter()
            .map(|o| o.controller_state.as_slice())
            .collect();
        let controller_start = Instant::now();
        let outputs = if lifes.is_empty() {
            Vec::new()
        } else {
            engine.life_actions(&lifes, &states, &sensors, terminal.as_ref(), &body_rows)?
        };
        let controller_seconds = controller_start.elapsed().as_secs_f64();
        drop(terminal);
        if expired(start, args) {
            return Ok(None);
        }
        let outcome = ecology.finish(&cfg, plan, selection, &outputs, args.seed)?;
        let next = Snapshot {
            ecology,
            state_sha256: String::new(),
            schema: SCHEMA,
            args: args.clone(),
            train: state.snapshot.train.clone(),
            provenance: state.snapshot.provenance.clone(),
        };
        if expired(start, args) {
            return Ok(None);
        }
        let mut counters = state.counters.clone();
        counters.add_round(&outcome, window, nodes, outputs.len());
        counters.validate(&next.ecology, args)?;
        let mut rank_sums = [0.0; 2];
        let mut recent_rank_sums = [0.0; 2];
        let mut event_counts = [0usize; 2];
        for event in &outcome.events {
            let index = match event.reason.as_str() {
                "birth" => 0,
                "competitive_death" => 1,
                _ => continue,
            };
            rank_sums[index] += event.predictive_rank;
            recent_rank_sums[index] += event.selection_rank;
            event_counts[index] += 1;
        }
        let mean_ranks: [Option<f64>; 2] = std::array::from_fn(|i| {
            (event_counts[i] > 0).then(|| rank_sums[i] / event_counts[i] as f64)
        });
        let mean_recent_ranks: [Option<f64>; 2] = std::array::from_fn(|i| {
            (event_counts[i] > 0).then(|| recent_rank_sums[i] / event_counts[i] as f64)
        });
        let record = json!({
            "kind": "round", "round": next.ecology.round,
            "training_window_offset": offset, "training_window_bytes": window.len(),
            "collective_train_bpb": train_bpb,
            "ecology": summary(&next.ecology, args),
            "turnover": {
                "evaluated": outcome.active,
                "births": outcome.births, "competitive_deaths": outcome.competitive_deaths,
                "birth_opportunities": outcome.birth_opportunities,
                "deferred_births": outcome.deferred_births,
                "protected_evaluated": protected_evaluated,
                "population_before": outcome.population_before,
                "population_after": outcome.population_after,
                "birth_parent_mean_rank": mean_ranks[0],
                "competitive_death_mean_rank": mean_ranks[1],
                "birth_parent_mean_selection_rank": mean_recent_ranks[0],
                "competitive_death_mean_selection_rank": mean_recent_ranks[1],
            },
            "advantage": {
                "mean_bpb": if advantages.is_empty() { 0.0 } else { advantages.iter().sum::<f64>() / advantages.len() as f64 },
                "min_bpb": advantages.iter().copied().reduce(f64::min),
                "max_bpb": advantages.iter().copied().reduce(f64::max),
                "positive": advantages.iter().filter(|v| **v > 0.0).count(),
                "negative": advantages.iter().filter(|v| **v < 0.0).count(),
            },
            "actions": action_summary(&outputs),
            "timing": {"prediction_seconds": prediction_seconds, "controller_seconds": controller_seconds},
        });
        Ok(Some((next, outcome, counters, record)))
    }

    fn evolve(
        mut state: Recovery,
        train: Vec<u8>,
        mut engine: Engine,
        resuming: bool,
    ) -> Result<()> {
        let start = Instant::now();
        let elapsed_before = state.counters.elapsed_seconds;
        let args = state.snapshot.args.clone();
        let windows = TrainingWindows::new(&args, &state.snapshot.train);
        let mut metrics = journal(
            &args.run_dir.join("metrics.jsonl"),
            state.metrics_len,
            resuming,
        )?;
        let mut events = journal(
            &args.run_dir.join("events.jsonl"),
            state.events_len,
            resuming,
        )?;
        let mut tb = rebuild_tb(&args)?;
        if resuming
            && (state.snapshot.ecology.organisms.is_empty()
                || state.snapshot.ecology.round >= args.rounds)
        {
            checkpoint(&mut state, &metrics, &events)?;
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "round":state.snapshot.ecology.round, "stop_reason":state.stop_reason,
                    "population":state.snapshot.ecology.organisms.len(),
                    "checkpoint":args.run_dir.join("latest.json"), "resumed_rounds":0
                }))?
            );
            return Ok(());
        }
        state.stop_reason = None;
        if !resuming {
            for organism in &state.snapshot.ecology.organisms {
                line(
                    &mut events,
                    &json!({"kind":"founder", "round":0, "time":0.0,
                    "organism_id":organism.id, "parent_id":null}),
                )?;
            }
            line(
                &mut metrics,
                &json!({"kind":"initial", "round":0,
                "ecology":summary(&state.snapshot.ecology, &args)}),
            )?;
            atomic_json(&args.run_dir.join("initial.json"), &state.snapshot)?;
        }
        // Commit a resumable initial state before the first sampled training round.
        checkpoint(&mut state, &metrics, &events)?;
        let mut last_checkpoint = Instant::now();
        let result: Result<()> = (|| {
            loop {
                let reason = if state.snapshot.ecology.organisms.is_empty() {
                    Some("extinction")
                } else if state.snapshot.ecology.round >= args.rounds {
                    Some("rounds")
                } else if expired(start, &args) {
                    Some("time_limit")
                } else {
                    None
                };
                if let Some(reason) = reason {
                    state.stop_reason = Some(reason.into());
                    break;
                }
                let Some((snapshot, outcome, counters, mut record)) =
                    advance(&mut engine, &state, &train, &windows, start)?
                else {
                    state.counters.interrupted_rounds += 1;
                    state.stop_reason = Some("time_limit".into());
                    break;
                };
                // No authoritative state changes until the sampled training round finishes.
                state.snapshot = snapshot;
                state.counters = counters;
                state.counters.elapsed_seconds = elapsed_before + start.elapsed().as_secs_f64();
                record["counters"] = serde_json::to_value(&state.counters)?;
                for event in &outcome.events {
                    line(
                        &mut events,
                        &json!({"kind":"life", "round":outcome.round, "event":event}),
                    )?;
                }
                line(&mut metrics, &record)?;
                log_tb(&mut tb, &record)?;
                if last_checkpoint.elapsed().as_secs_f64() >= args.checkpoint_seconds {
                    checkpoint(&mut state, &metrics, &events)?;
                    last_checkpoint = Instant::now();
                }
            }
            Ok(())
        })();
        state.counters.elapsed_seconds = elapsed_before + start.elapsed().as_secs_f64();
        if let Err(error) = &result {
            state.stop_reason = Some(format!("error: {error:#}"));
        }
        // On journal failure, keep the previous durable transaction rather than
        // blessing a partially written event/metric suffix as a checkpoint.
        if result.is_ok() {
            line(
                &mut metrics,
                &json!({"kind":"stop", "round":state.snapshot.ecology.round,
                "reason":state.stop_reason, "counters":state.counters}),
            )?;
            checkpoint(&mut state, &metrics, &events)?;
        }
        result?;
        println!(
            "{}",
            serde_json::to_string(&json!({"round":state.snapshot.ecology.round,
            "stop_reason":state.stop_reason, "population":state.snapshot.ecology.organisms.len(),
            "checkpoint":args.run_dir.join("latest.json")}))?
        );
        Ok(())
    }

    pub(super) fn run(mut args: RunArgs) -> Result<()> {
        let (train_bytes, train) = training_source(&args)?;
        // Prove device availability before creating a run; never silently use CPU.
        let engine = Engine::new().context("collective ecology requires working CUDA")?;
        if let Some(parent) = args.run_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(&args.run_dir).context("run directory must not already exist")?;
        args.run_dir = args.run_dir.canonicalize()?;
        args.train = train.path.clone();
        let _lock = lock_run(&args.run_dir)?;
        let genomes = (0..args.initial_population)
            .map(|i| {
                let mut rng = stream_rng(args.seed ^ FOUNDER, i as u64);
                let mut authority_rng = stream_rng(args.seed ^ AUTHORITY, i as u64);
                EcologicalGenome::random(
                    &mut rng,
                    &mut authority_rng,
                    args.graph_initial_nodes,
                    args.life_initial_nodes,
                )
            })
            .collect();
        let ecology = Ecology::new(genomes, &args.ecology_config())?;
        let counters = Counters {
            founders: ecology.organisms.len() as u64,
            ..Counters::default()
        };
        let mut snapshot = Snapshot {
            schema: SCHEMA,
            args,
            train,
            ecology,
            provenance: provenance(),
            state_sha256: String::new(),
        };
        snapshot.refresh_hash()?;
        let manifest = json!({"schema":SCHEMA, "args":snapshot.args,
            "train":snapshot.train,
            "provenance":snapshot.provenance,
            "selection":"evaluation-paced free birth; K-context replacement protection; recent mean percentile-rank-biased reproduction and quota replacement; no independent mortality or quality admission",
            "training_sampling":{"schedule":"seeded shuffled cyclic nonoverlapping full windows",
                "complete_windows":snapshot.train.bytes / snapshot.args.window_bytes,
                "ignored_tail_bytes":snapshot.train.bytes % snapshot.args.window_bytes},
            "evaluation":"separate read-only experiment on explicitly supplied held-out data",
            "created_unix":SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs()});
        atomic_json(&snapshot.args.run_dir.join("manifest.json"), &manifest)?;
        evolve(
            Recovery {
                snapshot,
                counters,
                metrics_len: 0,
                events_len: 0,
                stop_reason: None,
            },
            train_bytes,
            engine,
            false,
        )
    }

    pub(super) fn resume(run_dir: &Path, additional_rounds: Option<u64>) -> Result<()> {
        let run_dir = run_dir.canonicalize()?;
        let _lock = lock_run(&run_dir)?;
        let path = run_dir.join("latest.json");
        let validated = read_snapshot(&path)?;
        let mut state: Recovery = serde_json::from_slice(&fs::read(&path)?)?;
        ensure!(
            state.snapshot.state_sha256 == validated.state_sha256,
            "checkpoint changed during loading"
        );
        state.snapshot.validate()?;
        state
            .counters
            .validate(&state.snapshot.ecology, &state.snapshot.args)?;
        state.snapshot.args.run_dir = run_dir;
        if let Some(additional) = additional_rounds {
            ensure!(additional > 0, "additional_rounds must be positive");
            state.snapshot.args.rounds = state
                .snapshot
                .ecology
                .round
                .checked_add(additional)
                .context("round target overflow")?;
        }
        state.snapshot.args.validate()?;
        let (train, source) = training_source(&state.snapshot.args)?;
        ensure!(
            source.path == state.snapshot.train.path
                && source.sha256 == state.snapshot.train.sha256
                && source.bytes == state.snapshot.train.bytes,
            "training source changed; refusing resume"
        );
        state.snapshot.refresh_hash()?;
        let engine = Engine::new().context("collective ecology requires working CUDA")?;
        evolve(state, train, engine, true)
    }

    pub(super) fn evaluate(checkpoint: &Path, data: &Path) -> Result<()> {
        let snapshot = read_snapshot(checkpoint)?;
        let bytes = load_source(data)?;
        ensure!(!bytes.is_empty(), "held-out data must be nonempty");
        let source = identity(data, &bytes)?;
        ensure!(
            source.path != snapshot.train.path && source.sha256 != snapshot.train.sha256,
            "held-out data must differ from training in both path and content"
        );
        let mut engine = Engine::new().context("collective evaluation requires working CUDA")?;
        let bpb = score(&mut engine, &snapshot, &bytes)?;
        println!(
            "{}",
            serde_json::to_string(&json!({"schema":SCHEMA,
            "collective_bpb":bpb, "scored_bytes":bytes.len(), "source":source,
            "population":snapshot.ecology.organisms.len(),
            "round":snapshot.ecology.round, "state_sha256":snapshot.state_sha256,
            "provenance":snapshot.provenance, "read_only":true,
            "ecology_advanced":false}))?
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires real CUDA; run through mlq with BITLEARN_REQUIRE_CUDA=1"]
    fn interrupted_round_preserves_evidence_credit_and_next_sample() {
        assert!(std::env::var_os("BITLEARN_REQUIRE_CUDA").is_some());
        let args = RunArgs {
            train: PathBuf::from("training-fixture.txt"),
            run_dir: PathBuf::from("unused-fixture-run"),
            initial_population: 2,
            max_population: 2,
            window_bytes: 16,
            trial_contexts: 8,
            graph_initial_nodes: 3,
            life_initial_nodes: 3,
            authority: AuthorityMode::Uniform,
            work_per_bit: 4,
            memory_bytes: 65_536,
            gpu_memory_bytes: 600_000,
            seed: 1,
            rounds: 21,
            time_limit_seconds: 0.0,
            checkpoint_seconds: 30.0,
        };
        args.validate().unwrap();
        let train = "Aé€𐍈Bé€".repeat(9).into_bytes();
        let source = SourceIdentity {
            path: args.train.clone(),
            bytes: train.len(),
            sha256: format!("{:x}", Sha256::digest(&train)),
        };
        let windows = TrainingWindows::new(&args, &source);
        let genomes = (0..args.initial_population)
            .map(|i| {
                EcologicalGenome::random(
                    &mut stream_rng(args.seed ^ FOUNDER, i as u64),
                    &mut stream_rng(args.seed ^ AUTHORITY, i as u64),
                    args.graph_initial_nodes,
                    args.life_initial_nodes,
                )
            })
            .collect();
        let ecology = Ecology::new(genomes, &args.ecology_config()).unwrap();
        let mut state = Recovery {
            snapshot: Snapshot {
                schema: SCHEMA,
                args,
                train: source,
                ecology,
                provenance: provenance(),
                state_sha256: String::new(),
            },
            counters: Counters {
                founders: 2,
                ..Counters::default()
            },
            metrics_len: 0,
            events_len: 0,
            stop_reason: None,
        };
        let mut engine = Engine::new().unwrap();
        let (snapshot, _, counters, _) =
            advance(&mut engine, &state, &train, &windows, Instant::now())
                .unwrap()
                .unwrap();
        state.snapshot = snapshot;
        state.counters = counters;
        assert_eq!(state.snapshot.ecology.birth_credit, 2);
        assert!(state
            .snapshot
            .ecology
            .organisms
            .iter()
            .all(|o| o.evaluated_contexts == 1));
        state.snapshot.args.time_limit_seconds = 1.0;
        state.snapshot.refresh_hash().unwrap();
        let before = serde_json::to_value(&state).unwrap();
        // Guarantee expiry at the first post-predictor boundary without timing races.
        let expired_start = Instant::now() - std::time::Duration::from_secs(2);
        assert!(
            advance(&mut engine, &state, &train, &windows, expired_start)
                .unwrap()
                .is_none()
        );
        assert_eq!(serde_json::to_value(&state).unwrap(), before);
        state.snapshot.args.time_limit_seconds = 0.0;
        let (actual, actual_events, actual_counters, mut actual_record) =
            advance(&mut engine, &state, &train, &windows, Instant::now())
                .unwrap()
                .unwrap();
        let mut clean_engine = Engine::new().unwrap();
        let (expected, expected_events, expected_counters, mut expected_record) =
            advance(&mut clean_engine, &state, &train, &windows, Instant::now())
                .unwrap()
                .unwrap();
        assert_eq!(
            serde_json::to_value(&actual.ecology).unwrap(),
            serde_json::to_value(&expected.ecology).unwrap()
        );
        assert_eq!(
            serde_json::to_value(actual_events.events).unwrap(),
            serde_json::to_value(expected_events.events).unwrap()
        );
        assert_eq!(
            serde_json::to_value(actual_counters).unwrap(),
            serde_json::to_value(expected_counters).unwrap()
        );
        actual_record.as_object_mut().unwrap().remove("timing");
        expected_record.as_object_mut().unwrap().remove("timing");
        assert_eq!(actual_record, expected_record);
    }
}
