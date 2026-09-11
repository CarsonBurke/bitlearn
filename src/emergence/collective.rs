//! Overlapping, resource-funded collective lives. Only CUDA performs inference.
//! Development observes a frozen awake guild; it never funds or advances life.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::collective_ecology::{Ecology, EcologyConfig};
use super::collective_life::{EcologicalGenome, MAX_LIFE_NODES};
use super::runner::SourceIdentity;

pub const SCHEMA: u32 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorityMode {
    Uniform,
    Evolved,
}

#[derive(Args, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunArgs {
    /// Raw UTF-8 training file; resource income uses this split only.
    #[arg(long)]
    pub train: PathBuf,
    /// Distinct raw UTF-8 development file, scored in its entirety.
    #[arg(long)]
    pub development: PathBuf,
    /// Must not already exist. Checkpoints include all ecological state.
    #[arg(long)]
    pub run_dir: PathBuf,
    #[arg(long, default_value_t = 64)]
    pub initial_population: usize,
    /// Safety ceiling, not a target population or a replacement tournament.
    #[arg(long, default_value_t = 1024)]
    pub max_population: usize,
    /// Fixed purchasing-power supply per round; unearned supply is discarded.
    #[arg(long, default_value_t = 64.0)]
    pub resource_supply: f64,
    /// Founder endowment in multiples of its own awake-round cost.
    #[arg(long, default_value_t = 8.0)]
    pub initial_reserve: f64,
    #[arg(long, default_value_t = 8192)]
    pub window_bytes: usize,
    #[arg(long, default_value_t = 32)]
    pub graph_initial_nodes: usize,
    #[arg(long, default_value_t = 8)]
    pub life_initial_nodes: usize,
    #[arg(long, value_enum, default_value_t = AuthorityMode::Uniform)]
    pub authority: AuthorityMode,
    /// Maximum recurrent predictor node updates per observed input bit.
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
    #[arg(long, default_value_t = 5)]
    pub development_every: u64,
    /// Per-invocation native wall limit; zero disables it.
    #[arg(long, default_value_t = 570.0)]
    pub time_limit_seconds: f64,
    #[arg(long, default_value_t = 30.0)]
    pub checkpoint_seconds: f64,
    /// Development evaluations without improvement; zero disables stopping.
    #[arg(long, default_value_t = 0)]
    pub patience: u64,
}

impl RunArgs {
    pub fn max_body_nodes(&self) -> usize {
        self.work_per_bit
            .min(EcologicalGenome::max_body_nodes_for_memory(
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
            resource_supply: self.resource_supply,
            initial_reserve: self.initial_reserve,
        }
    }

    // Bound parameter/state staging for both inference engines. Actual buffers
    // grow on demand; this planner does not allocate the configured maximum.
    fn staging_bytes(&self) -> u128 {
        self.max_population as u128
            * (12 * 1024 + 40 * self.max_body_nodes() as u128 + 40 * MAX_LIFE_NODES as u128 + 512)
    }

    fn byte_working_set(&self, awake: usize) -> u128 {
        // Trace + authority, optional leave-one-out residuals, mixture sums.
        // One f64 per row-byte conservatively covers tiled reduction scratch.
        awake as u128 * (1028 + 8 + if self.evolved_authority() { 16 } else { 0 }) + 16
    }

    pub fn evaluation_chunk_bytes(&self, awake: usize) -> Result<usize> {
        ensure!(self.window_bytes > 0, "window_bytes must be positive");
        ensure!(
            awake <= self.max_population,
            "awake population exceeds capacity"
        );
        let usable = (self.gpu_memory_bytes as u128 * 15 / 16)
            .checked_sub(self.staging_bytes())
            .context("GPU budget cannot hold parameter staging")?;
        let per_life = self.byte_working_set(awake) * self.window_bytes as u128;
        let lives = (usable / per_life)
            .min(i32::MAX as u128 / self.window_bytes as u128)
            .min(i32::MAX as u128 / (7 * awake.max(1) as u128));
        ensure!(
            lives > 0,
            "GPU budget cannot hold one complete scoring life"
        );
        usize::try_from(lives * self.window_bytes as u128).context("evaluation chunk size overflow")
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.train.as_os_str().is_empty()
                && !self.development.as_os_str().is_empty()
                && !self.run_dir.as_os_str().is_empty(),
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
            self.development_every > 0,
            "development_every must be positive"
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
            "GPU budget cannot hold the maximum awake guild and terminal states"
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
        backend: "cuda categorical-4; frozen forecasts; resource ecology; recurrent lifecycle"
            .into(),
        epsilon_bits: crate::config::DEFAULT_EPS.to_bits(),
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub schema: u32,
    pub args: RunArgs,
    pub train: SourceIdentity,
    pub development: SourceIdentity,
    pub ecology: Ecology,
    pub development_bpb: Option<f64>,
    pub provenance: Provenance,
    /// Digest of configuration, data identities, complete ecology and score.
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
                &self.development,
                &self.ecology,
                self.development_bpb,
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
            "unsupported collective schema {}; expected {SCHEMA}",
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
            self.development_bpb
                .is_none_or(|v| v.is_finite() && v >= 0.0),
            "invalid stored development loss"
        );
        ensure!(
            self.args.train == self.train.path && self.args.development == self.development.path,
            "configured data paths disagree with recorded identities"
        );
        ensure!(
            self.train.bytes >= self.args.window_bytes && self.development.bytes > 0,
            "recorded sources are too short"
        );
        ensure!(
            self.train.path != self.development.path
                && self.train.sha256 != self.development.sha256,
            "training and development must be distinct sources"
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

pub fn evaluate(checkpoint: &Path, data: &Path, fresh_test: bool) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        runtime::evaluate(checkpoint, data, fresh_test)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (checkpoint, data, fresh_test);
        anyhow::bail!("collective ecology requires CUDA")
    }
}

#[cfg(feature = "cuda")]
mod runtime {
    use std::fs::{self, File, OpenOptions};
    use std::io::{BufRead, BufReader, Write};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use rand::Rng;
    use serde_json::{json, Value};

    use super::super::collective_cuda::Engine;
    use super::super::collective_ecology::{awake_cost, RoundOutcome};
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
        development_evaluations: u64,
        development_bytes: u64,
        births: u64,
        starvation_deaths: u64,
        programmed_deaths: u64,
        interrupted_rounds: u64,
        founder_endowment: f64,
        income: f64,
        maintenance: f64,
        construction: f64,
        death_discarded: f64,
        elapsed_seconds: f64,
    }

    impl Counters {
        fn validate(&self, ecology: &Ecology) -> Result<()> {
            let amounts = [
                self.founder_endowment,
                self.income,
                self.maintenance,
                self.construction,
                self.death_discarded,
                self.elapsed_seconds,
            ];
            ensure!(
                amounts.iter().all(|v| v.is_finite() && *v >= 0.0),
                "invalid accumulated counters"
            );
            let available = self.founder_endowment + self.income;
            let accounted = ecology.total_balance()
                + self.maintenance
                + self.construction
                + self.death_discarded;
            ensure!((available - accounted).abs() <= 1e-10 * available.max(accounted).max(1.0),
                "cumulative resource conservation failed: supplied {available}, accounted {accounted}");
            Ok(())
        }

        fn add_round(
            &mut self,
            outcome: &RoundOutcome,
            bytes: usize,
            nodes: u64,
            controllers: usize,
        ) {
            self.training_lives += outcome.active as u64;
            self.training_bytes += outcome.active as u64 * bytes as u64;
            self.predictor_node_updates += nodes * bytes as u64 * 8;
            self.forecast_distributions += outcome.active as u64 * bytes as u64;
            self.lifecycle_ticks += controllers as u64;
            self.births += outcome.births as u64;
            self.starvation_deaths += outcome.starvation_deaths as u64;
            self.programmed_deaths += outcome.programmed_deaths as u64;
            self.income += outcome.income;
            self.maintenance += outcome.maintenance;
            self.construction += outcome.construction;
            self.death_discarded += outcome.death_discarded;
        }
    }

    #[derive(Serialize, Deserialize)]
    struct Recovery {
        #[serde(flatten)]
        snapshot: Snapshot,
        champion: Option<Snapshot>,
        counters: Counters,
        metrics_len: u64,
        events_len: u64,
        development_without_improvement: u64,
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
        state.counters.validate(&state.snapshot.ecology)?;
        metrics.sync_all()?;
        events.sync_all()?;
        state.metrics_len = metrics.metadata()?.len();
        state.events_len = events.metadata()?.len();
        atomic_json(&state.snapshot.args.run_dir.join("latest.json"), state)?;
        // Embedded champion is authoritative; this export is repairable on resume.
        if let Some(champion) = &state.champion {
            atomic_json(&state.snapshot.args.run_dir.join("champion.json"), champion)?;
        }
        Ok(())
    }

    fn sources(args: &RunArgs) -> Result<(Vec<u8>, Vec<u8>, SourceIdentity, SourceIdentity)> {
        let train = load_source(&args.train)?;
        let development = load_source(&args.development)?;
        ensure!(
            train.len() >= args.window_bytes && !development.is_empty(),
            "training needs one complete context and development must be nonempty"
        );
        let t = identity(&args.train, &train)?;
        let d = identity(&args.development, &development)?;
        ensure!(
            t.path != d.path && t.sha256 != d.sha256,
            "training and development must be distinct sources"
        );
        Ok((train, development, t, d))
    }

    fn expired(start: Instant, args: &RunArgs) -> bool {
        args.time_limit_seconds > 0.0 && start.elapsed().as_secs_f64() >= args.time_limit_seconds
    }

    fn score(
        engine: &mut Engine,
        snapshot: &Snapshot,
        bytes: &[u8],
        deadline: Option<Instant>,
    ) -> Result<Option<f64>> {
        ensure!(!bytes.is_empty(), "cannot score empty data");
        let bodies: Vec<_> = snapshot
            .ecology
            .organisms
            .iter()
            .filter(|o| o.awake)
            .map(|o| &o.genome.predictor)
            .collect();
        if bodies.is_empty() {
            return Ok(Some(8.0));
        }
        let chunk_bytes = snapshot.args.evaluation_chunk_bytes(bodies.len())?;
        let mut total_bits = 0.0;
        for chunk in bytes.chunks(chunk_bytes) {
            if deadline.is_some_and(|start| expired(start, &snapshot.args)) {
                return Ok(None);
            }
            let predictions = engine.predict_borrowed(
                &bodies,
                snapshot.args.evolved_authority(),
                chunk,
                snapshot.args.window_bytes,
            )?;
            let mixture = engine.mixture(predictions)?;
            total_bits += engine.loss(&mixture)? * chunk.len() as f64;
            if deadline.is_some_and(|start| expired(start, &snapshot.args)) {
                return Ok(None);
            }
        }
        let bpb = total_bits / bytes.len() as f64;
        ensure!(
            bpb.is_finite() && bpb >= 0.0,
            "non-finite collective evaluation"
        );
        Ok(Some(bpb))
    }

    fn choose_champion(state: &mut Recovery, bpb: f64) -> Result<()> {
        state.snapshot.development_bpb = Some(bpb);
        if state
            .champion
            .as_ref()
            .is_none_or(|c| bpb < c.development_bpb.expect("validated champion"))
        {
            state.snapshot.refresh_hash()?;
            state.champion = Some(state.snapshot.clone());
            state.development_without_improvement = 0;
        } else {
            state.development_without_improvement += 1;
        }
        Ok(())
    }

    fn summary(ecology: &Ecology, args: &RunArgs) -> Value {
        let n = ecology.organisms.len();
        let mean = |sum: f64| if n == 0 { 0.0 } else { sum / n as f64 };
        json!({
            "population": n,
            "awake": ecology.organisms.iter().filter(|o| o.awake).count(),
            "balance": ecology.total_balance(),
            "mean_balance": mean(ecology.total_balance()),
            "mean_age": mean(ecology.organisms.iter().map(|o| ecology.round as f64 - o.born_at).sum()),
            "mean_runway": mean(ecology.organisms.iter().map(|o| o.balance / awake_cost(&o.genome, args.window_bytes)).sum()),
            "mean_predictor_nodes": mean(ecology.organisms.iter().map(|o| o.genome.predictor.graph.nodes.len() as f64).sum()),
            "mean_lifecycle_nodes": mean(ecology.organisms.iter().map(|o| o.genome.life.nodes.len() as f64).sum()),
            "logical_storage_bytes": ecology.organisms.iter().map(|o| o.genome.memory_bytes()).sum::<usize>(),
            "parents_with_offspring": ecology.organisms.iter().filter(|o| o.offspring > 0).count(),
            "capacity": args.max_population,
        })
    }

    fn log_tb(tb: &mut TbLogger, value: &Value) -> Result<()> {
        let step = value.get("round").and_then(Value::as_u64).unwrap_or(0) as i64;
        for key in [
            "collective_train_bpb",
            "collective_development_bpb",
            "champion_development_bpb",
        ] {
            if let Some(v) = value.get(key).and_then(Value::as_f64) {
                tb.add_scalar(&format!("collective/{key}"), v, step)?;
            }
        }
        for group in ["ecology", "resources", "actions", "timing", "credits"] {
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
        let names = [
            "activity",
            "birth_rate",
            "investment",
            "mutation_events",
            "structural_probability",
            "death_probability",
            "maturity",
            "cooldown",
            "birth_phase",
        ];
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
        development: &[u8],
        start: Instant,
    ) -> Result<Option<(Snapshot, RoundOutcome, Counters, Value)>> {
        let args = &state.snapshot.args;
        let cfg = args.ecology_config();
        let mut ecology = state.snapshot.ecology.clone();
        let plan = ecology.prepare(&cfg)?;
        let mut rng = stream_rng(args.seed ^ WINDOW, ecology.round);
        let offset = rng.gen_range(0..=train.len() - args.window_bytes);
        let window = &train[offset..offset + args.window_bytes];
        let bodies: Vec<_> = plan
            .active_rows
            .iter()
            .map(|&i| &ecology.organisms[i].genome.predictor)
            .collect();
        let nodes = bodies.iter().map(|m| m.graph.nodes.len() as u64).sum();
        let prediction_start = Instant::now();
        let (train_bpb, credits, terminal) = if bodies.is_empty() {
            (8.0, Vec::new(), None)
        } else {
            let (predictions, terminal) =
                engine.predict_terminal(&bodies, args.evolved_authority(), window)?;
            let mixture = engine.mixture(predictions)?;
            let loss = engine.loss(&mixture)?;
            let credits = engine.compression_credits(&mixture)?;
            (loss, credits, Some(terminal))
        };
        let prediction_seconds = prediction_start.elapsed().as_secs_f64();
        if expired(start, args) {
            return Ok(None);
        }
        let credit_sum: f64 = credits.iter().sum();
        ensure!(
            (credit_sum - (8.0 - train_bpb)).abs() <= 1e-8 * credit_sum.abs().max(8.0),
            "CUDA compression attribution does not conserve collective log gain"
        );
        let income = ecology.distribute_income(&cfg, &plan, &credits)?;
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
        let outcome = ecology.finish(&cfg, plan, income, &outputs, args.seed)?;
        let mut next = Snapshot {
            ecology,
            development_bpb: None,
            state_sha256: String::new(),
            schema: SCHEMA,
            args: args.clone(),
            train: state.snapshot.train.clone(),
            development: state.snapshot.development.clone(),
            provenance: state.snapshot.provenance.clone(),
        };
        let development_start = Instant::now();
        let evaluate =
            next.ecology.round % args.development_every == 0 || next.ecology.organisms.is_empty();
        if evaluate {
            let Some(bpb) = score(engine, &next, development, Some(start))? else {
                return Ok(None);
            };
            next.development_bpb = Some(bpb);
        }
        if expired(start, args) {
            return Ok(None);
        }
        let mut counters = state.counters.clone();
        counters.add_round(&outcome, window.len(), nodes, outputs.len());
        if evaluate {
            counters.development_evaluations += 1;
            counters.development_bytes += development.len() as u64;
        }
        counters.validate(&next.ecology)?;
        let record = json!({
            "kind": "round", "round": next.ecology.round,
            "training_window_offset": offset, "training_window_bytes": window.len(),
            "collective_train_bpb": train_bpb,
            "collective_development_bpb": next.development_bpb,
            "ecology": summary(&next.ecology, args),
            "resources": {
                "active": outcome.active, "dormant": outcome.dormant,
                "income": outcome.income, "unclaimed_supply": outcome.unclaimed_supply,
                "maintenance": outcome.maintenance, "construction": outcome.construction,
                "death_discarded": outcome.death_discarded,
                "balance_before": outcome.balance_before, "balance_after": outcome.balance_after,
                "conservation_residual": outcome.balance_after - (outcome.balance_before + outcome.income
                    - outcome.maintenance - outcome.construction - outcome.death_discarded),
                "births": outcome.births, "starvation_deaths": outcome.starvation_deaths,
                "programmed_deaths": outcome.programmed_deaths,
                "blocked_capacity": outcome.blocked_capacity, "blocked_funding": outcome.blocked_funding,
                "blocked_maturity": outcome.blocked_maturity, "blocked_cooldown": outcome.blocked_cooldown,
            },
            "credits": {"sum": credit_sum, "additivity_residual": credit_sum - (8.0 - train_bpb),
                "positive": credits.iter().filter(|v| **v > 0.0).count(),
                "negative": credits.iter().filter(|v| **v < 0.0).count()},
            "actions": action_summary(&outputs),
            "timing": {"prediction_seconds": prediction_seconds, "controller_seconds": controller_seconds,
                "development_seconds": development_start.elapsed().as_secs_f64()},
        });
        Ok(Some((next, outcome, counters, record)))
    }

    fn evolve(
        mut state: Recovery,
        train: Vec<u8>,
        development: Vec<u8>,
        mut engine: Engine,
        resuming: bool,
    ) -> Result<()> {
        let start = Instant::now();
        let elapsed_before = state.counters.elapsed_seconds;
        let args = state.snapshot.args.clone();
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
            && state.champion.is_some()
            && (state.snapshot.ecology.organisms.is_empty()
                || state.snapshot.ecology.round >= args.rounds
                || (args.patience > 0 && state.development_without_improvement >= args.patience))
        {
            checkpoint(&mut state, &metrics, &events)?;
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "round":state.snapshot.ecology.round, "stop_reason":state.stop_reason,
                    "population":state.snapshot.ecology.organisms.len(),
                    "champion_development_bpb":state.champion.as_ref().and_then(|s| s.development_bpb),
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
                    "organism_id":organism.id, "parent_id":null, "endowment":organism.balance}),
                )?;
            }
            line(
                &mut metrics,
                &json!({"kind":"initial", "round":0,
                "ecology":summary(&state.snapshot.ecology, &args)}),
            )?;
            atomic_json(&args.run_dir.join("initial.json"), &state.snapshot)?;
        }
        // Commit a resumable initial state before an expensive first evaluation.
        checkpoint(&mut state, &metrics, &events)?;
        if state.champion.is_none() {
            if let Some(bpb) = score(&mut engine, &state.snapshot, &development, Some(start))? {
                state.counters.development_evaluations += 1;
                state.counters.development_bytes += development.len() as u64;
                choose_champion(&mut state, bpb)?;
                let record = json!({"kind":"development", "round":state.snapshot.ecology.round,
                    "collective_development_bpb":bpb, "champion_development_bpb":bpb,
                    "ecology":summary(&state.snapshot.ecology, &args)});
                line(&mut metrics, &record)?;
                log_tb(&mut tb, &record)?;
                if state.snapshot.ecology.round == 0 {
                    atomic_json(&args.run_dir.join("initial.json"), &state.snapshot)?;
                }
                checkpoint(&mut state, &metrics, &events)?;
            } else {
                state.stop_reason = Some("time_limit".into());
            }
        }
        let mut last_checkpoint = Instant::now();
        let result: Result<()> = (|| {
            loop {
                if state.stop_reason.is_some() {
                    break;
                }
                let reason = if state.snapshot.ecology.organisms.is_empty() {
                    Some("extinction")
                } else if state.snapshot.ecology.round >= args.rounds {
                    Some("rounds")
                } else if expired(start, &args) {
                    Some("time_limit")
                } else if args.patience > 0
                    && state.development_without_improvement >= args.patience
                {
                    Some("development_patience")
                } else {
                    None
                };
                if let Some(reason) = reason {
                    state.stop_reason = Some(reason.into());
                    break;
                }
                let Some((snapshot, outcome, counters, mut record)) =
                    advance(&mut engine, &state, &train, &development, start)?
                else {
                    state.counters.interrupted_rounds += 1;
                    state.stop_reason = Some("time_limit".into());
                    break;
                };
                // No authoritative state changes until inference and full development finish.
                state.snapshot = snapshot;
                state.counters = counters;
                state.counters.elapsed_seconds = elapsed_before + start.elapsed().as_secs_f64();
                if !state.snapshot.ecology.organisms.is_empty() {
                    if let Some(bpb) = state.snapshot.development_bpb {
                        choose_champion(&mut state, bpb)?;
                    }
                }
                record["champion_development_bpb"] =
                    json!(state.champion.as_ref().and_then(|c| c.development_bpb));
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
            "champion_development_bpb":state.champion.as_ref().and_then(|s| s.development_bpb),
            "checkpoint":args.run_dir.join("latest.json")}))?
        );
        Ok(())
    }

    pub(super) fn run(mut args: RunArgs) -> Result<()> {
        let (train_bytes, development_bytes, train, development) = sources(&args)?;
        // Prove device availability before creating a run; never silently use CPU.
        let engine = Engine::new().context("collective ecology requires working CUDA")?;
        if let Some(parent) = args.run_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(&args.run_dir).context("run directory must not already exist")?;
        args.run_dir = args.run_dir.canonicalize()?;
        args.train = train.path.clone();
        args.development = development.path.clone();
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
            founder_endowment: ecology.total_balance(),
            ..Counters::default()
        };
        let mut snapshot = Snapshot {
            schema: SCHEMA,
            args,
            train,
            development,
            ecology,
            development_bpb: None,
            provenance: provenance(),
            state_sha256: String::new(),
        };
        snapshot.refresh_hash()?;
        let manifest = json!({"schema":SCHEMA, "args":snapshot.args,
            "train":snapshot.train, "development":snapshot.development,
            "provenance":snapshot.provenance,
            "resource_unit_semantic_work":super::super::collective_life::REFERENCE_WORK,
            "selection":"resource-funded births; starvation/programmed death; no quality admission",
            "evaluation":"full development, frozen awake guild, independent predictive lives",
            "created_unix":SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs()});
        atomic_json(&snapshot.args.run_dir.join("manifest.json"), &manifest)?;
        evolve(
            Recovery {
                snapshot,
                champion: None,
                counters,
                metrics_len: 0,
                events_len: 0,
                development_without_improvement: 0,
                stop_reason: None,
            },
            train_bytes,
            development_bytes,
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
        state.counters.validate(&state.snapshot.ecology)?;
        if let Some(champion) = &state.champion {
            champion.validate()?;
            ensure!(
                champion.development_bpb.is_some(),
                "champion lacks development score"
            );
            ensure!(
                champion.ecology.round <= state.snapshot.ecology.round,
                "champion is from a future round"
            );
            ensure!(
                champion.train.sha256 == state.snapshot.train.sha256
                    && champion.development.sha256 == state.snapshot.development.sha256,
                "champion data identities differ from live ecology"
            );
            let mut champion_args = champion.args.clone();
            champion_args.rounds = state.snapshot.args.rounds;
            champion_args.run_dir = state.snapshot.args.run_dir.clone();
            ensure!(
                champion_args == state.snapshot.args,
                "champion experimental configuration differs from live ecology"
            );
        }
        state.snapshot.args.run_dir = run_dir.clone();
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
        let (train, development, t, d) = sources(&state.snapshot.args)?;
        ensure!(
            t.sha256 == state.snapshot.train.sha256
                && t.bytes == state.snapshot.train.bytes
                && d.sha256 == state.snapshot.development.sha256
                && d.bytes == state.snapshot.development.bytes,
            "training/development source changed; refusing resume"
        );
        if let Some(champion) = &mut state.champion {
            champion.args.run_dir = run_dir;
            champion.refresh_hash()?;
        }
        state.snapshot.refresh_hash()?;
        let engine = Engine::new().context("collective ecology requires working CUDA")?;
        evolve(state, train, development, engine, true)
    }

    pub(super) fn evaluate(checkpoint: &Path, data: &Path, fresh_test: bool) -> Result<()> {
        let snapshot = read_snapshot(checkpoint)?;
        let bytes = load_source(data)?;
        let source = identity(data, &bytes)?;
        if !fresh_test {
            ensure!(
                source.path == snapshot.development.path
                    && source.sha256 == snapshot.development.sha256
                    && source.bytes == snapshot.development.bytes,
                "without --fresh-test only the recorded development source may be replayed"
            );
        } else {
            ensure!(
                source.sha256 != snapshot.train.sha256
                    && source.sha256 != snapshot.development.sha256
                    && source.path != snapshot.train.path
                    && source.path != snapshot.development.path,
                "fresh test must differ from training and development"
            );
        }
        let mut engine = Engine::new().context("collective evaluation requires working CUDA")?;
        let bpb = score(&mut engine, &snapshot, &bytes, None)?.expect("unlimited scoring");
        println!(
            "{}",
            serde_json::to_string(&json!({"schema":SCHEMA,
            "collective_bpb":bpb, "scored_bytes":bytes.len(), "source":source,
            "population":snapshot.ecology.organisms.len(),
            "awake":snapshot.ecology.organisms.iter().filter(|o| o.awake).count(),
            "round":snapshot.ecology.round, "state_sha256":snapshot.state_sha256,
            "provenance":snapshot.provenance, "read_only":true,
            "ecology_advanced":false, "fresh_test":fresh_test}))?
        );
        Ok(())
    }
}
