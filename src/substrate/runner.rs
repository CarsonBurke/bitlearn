//! External evolution of initial conditions, never of the substrate's physics.
//! Every generation receives the same K raw-byte windows before any births.
//! Development can select the exported champion, but cannot select parents.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{validate_state, Boundary, Shape};

pub const SCHEMA: u32 = 1;
const KIND: &str = "substrate_checkpoint";

#[derive(Args, Debug, Clone, Serialize, Deserialize)]
pub struct RunArgs {
    /// Nonempty raw-byte source; no UTF-8 parsing or container decoding.
    #[arg(long)]
    pub train: PathBuf,
    /// Optional distinct read-only source for champion selection, never births.
    #[arg(long)]
    pub development: Option<PathBuf>,
    #[arg(long)]
    pub run_dir: PathBuf,
    /// Dedicated live TensorBoard directory; defaults to RUN_DIR/tb.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tb_logdir: Option<PathBuf>,
    #[arg(long, default_value_t = 4)]
    pub dimensions: usize,
    #[arg(long, default_value_t = 8)]
    pub side: usize,
    #[arg(long, default_value_t = 128)]
    pub population: usize,
    #[arg(long, default_value_t = 256)]
    pub window_bytes: usize,
    /// Identical complete evaluation windows per candidate before reproduction.
    #[arg(long, default_value_t = 8)]
    pub trials: usize,
    /// Partition phases per revealed bit; 0 selects one complete all-plane cycle.
    #[arg(long, default_value_t = 0)]
    pub phases_per_bit: u32,
    #[arg(long, default_value_t = 10000)]
    pub generations: u64,
    /// Per-invocation wall budget; 0 disables. Finish the current evidence round.
    #[arg(long, default_value_t = 720)]
    pub time_limit_seconds: u64,
    #[arg(long, default_value_t = 30)]
    pub checkpoint_seconds: u64,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Local-walk mutation events per birth: 25% uniform resets, 75% perturbations.
    #[arg(long, default_value_t = 8)]
    pub mutation_sites: usize,
    #[arg(long, default_value_t = 0.1)]
    pub mutation_step: f32,
    /// Probability of also copying one periodic spatial segment within a world.
    #[arg(long, default_value_t = 0.25)]
    pub spatial_copy_probability: f64,
}

impl RunArgs {
    pub fn validate(&self) -> Result<()> {
        let shape = Shape::uniform(self.dimensions, self.side)?;
        ensure!(self.population >= 2, "population must be at least two");
        ensure!(
            self.population
                .checked_mul(shape.volume())
                .and_then(|n| n.checked_mul(4))
                .is_some(),
            "population storage overflows"
        );
        ensure!(
            self.population
                .checked_add(1)
                .and_then(|n| self.population.checked_mul(n))
                .is_some(),
            "rank weights overflow"
        );
        ensure!(
            self.window_bytes > 0 && self.window_bytes.checked_mul(8).is_some(),
            "window-bytes must be positive and fit bit indexing"
        );
        ensure!(
            self.trials > 0 && self.trials.checked_mul(self.window_bytes).is_some(),
            "trials must be positive and fit evidence indexing"
        );
        ensure!(
            self.checkpoint_seconds > 0,
            "checkpoint-seconds must be positive"
        );
        ensure!(self.mutation_sites > 0, "mutation-sites must be positive");
        ensure!(
            self.mutation_step.is_finite() && self.mutation_step > 0.0 && self.mutation_step <= 1.0,
            "mutation-step must be in (0,1]"
        );
        ensure!(
            self.spatial_copy_probability.is_finite()
                && (0.0..=1.0).contains(&self.spatial_copy_probability),
            "spatial-copy-probability must be in [0,1]"
        );
        ensure!(
            self.generations
                .checked_add(1)
                .and_then(|n| n.checked_mul(self.population as u64))
                .is_some(),
            "generation/individual namespace overflows"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Source {
    /// Original canonical path is provenance only: replay reads the isolated copy.
    pub path: PathBuf,
    pub bytes: usize,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Individual {
    pub id: u64,
    pub parent: Option<u64>,
    pub state: Vec<f32>,
    pub train_bpb: f64,
    pub trials: usize,
    pub scored_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Champion {
    pub individual: Individual,
    pub generation: u64,
    /// development or training_windows; training-window scores are not held-out evidence.
    pub selection_source: String,
    pub bpb: f64,
    pub scored_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Snapshot {
    pub schema: u32,
    pub kind: String,
    pub args: RunArgs,
    pub shape: Shape,
    pub boundary: Boundary,
    pub train: Source,
    pub development: Option<Source>,
    pub implementation_sha256: String,
    /// Generation zero is the evaluated random founder population.
    pub generation: u64,
    pub train_cursor: usize,
    pub population: Vec<Individual>,
    pub best: Champion,
    pub evaluated_bytes: u64,
    pub block_updates: u64,
    pub mutation_dose: u64,
    pub copied_sites: u64,
    pub elapsed_seconds: f64,
    pub metrics_bytes: u64,
    pub metrics_sha256: String,
    pub state_sha256: String,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn implementation_sha256() -> String {
    let mut hash = Sha256::new();
    for source in [
        include_bytes!("runner.rs").as_slice(),
        include_bytes!("mod.rs").as_slice(),
        include_bytes!("cuda.rs").as_slice(),
        include_bytes!("../rng.rs").as_slice(),
        include_bytes!("../../kernels/substrate.cu").as_slice(),
        include_bytes!("../../build.rs").as_slice(),
        include_bytes!("../../Cargo.toml").as_slice(),
        include_bytes!("../../Cargo.lock").as_slice(),
    ] {
        hash.update((source.len() as u64).to_le_bytes());
        hash.update(source);
    }
    #[cfg(feature = "cuda")]
    hash.update(include_bytes!(concat!(env!("OUT_DIR"), "/substrate.ptx")));
    #[cfg(not(feature = "cuda"))]
    hash.update(b"CUDA unavailable");
    format!("{:x}", hash.finalize())
}

impl Snapshot {
    fn digest(&self) -> Result<String> {
        // Hash the parsed representation so insignificant JSON whitespace is harmless.
        let mut value = serde_json::to_value(self)?;
        value.as_object_mut().unwrap().remove("state_sha256");
        Ok(digest(&serde_json::to_vec(&value)?))
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema == SCHEMA && self.kind == KIND,
            "unsupported substrate checkpoint schema/kind"
        );
        ensure!(
            self.state_sha256 == self.digest()?,
            "substrate checkpoint integrity digest mismatch"
        );
        ensure!(
            self.implementation_sha256 == implementation_sha256(),
            "substrate implementation changed; use the original executable for replay"
        );
        self.args.validate()?;
        ensure!(
            self.shape == Shape::uniform(self.args.dimensions, self.args.side)?,
            "shape disagrees with configuration"
        );
        self.boundary.validate(&self.shape)?;
        let expected = Boundary::for_shape(&self.shape, self.args.phases_per_bit);
        ensure!(
            serde_json::to_value(&self.boundary)? == serde_json::to_value(expected)?,
            "boundary disagrees with configuration"
        );
        ensure!(
            self.generation <= self.args.generations,
            "generation exceeds target"
        );
        ensure!(
            self.train.bytes > 0 && self.train_cursor < self.train.bytes,
            "invalid training source/cursor"
        );
        ensure!(
            self.args.train == self.train.path
                && self.args.development.as_ref() == self.development.as_ref().map(|s| &s.path),
            "source identity disagrees with configuration"
        );
        if let Some(development) = &self.development {
            ensure!(
                development.bytes > 0
                    && development.path != self.train.path
                    && development.sha256 != self.train.sha256,
                "invalid or overlapping development source"
            );
        }
        ensure!(
            self.population.len() == self.args.population,
            "population size mismatch"
        );
        for (index, individual) in self.population.iter().enumerate() {
            self.validate_individual(individual)?;
            ensure!(
                individual.id == self.generation * self.args.population as u64 + index as u64,
                "individual ID disagrees with generation"
            );
            if self.generation == 0 {
                ensure!(individual.parent.is_none(), "founder has a parent");
            } else {
                ensure!(
                    individual
                        .parent
                        .is_some_and(|p| p >= (self.generation - 1) * self.args.population as u64
                            && p < self.generation * self.args.population as u64),
                    "parent is not from previous generation"
                );
            }
        }
        ensure!(
            self.population
                .iter()
                .all(|p| p.scored_bytes == self.population[0].scored_bytes),
            "unequal evidence denominators"
        );
        self.validate_individual(&self.best.individual)?;
        ensure!(
            self.best.generation <= self.generation
                && self.best.bpb.is_finite()
                && self.best.bpb >= 0.0
                && self.best.scored_bytes > 0,
            "invalid champion evidence"
        );
        ensure!(
            self.best.individual.id / self.args.population as u64 == self.best.generation,
            "champion ID disagrees with its generation"
        );
        ensure!(
            self.best.selection_source
                == if self.development.is_some() {
                    "development"
                } else {
                    "training_windows"
                },
            "champion source mismatch"
        );
        ensure!(
            self.elapsed_seconds.is_finite() && self.elapsed_seconds >= 0.0,
            "invalid elapsed time"
        );
        Ok(())
    }

    fn validate_individual(&self, individual: &Individual) -> Result<()> {
        validate_state(&self.shape, &individual.state)?;
        ensure!(
            individual.train_bpb.is_finite() && individual.train_bpb >= 0.0,
            "invalid fitness"
        );
        ensure!(
            individual.trials == self.args.trials
                && individual.scored_bytes >= self.args.trials
                && individual.scored_bytes <= self.args.trials * self.args.window_bytes,
            "candidate lacks the complete K-window evidence"
        );
        Ok(())
    }
}

pub fn read_snapshot(path: &Path) -> Result<Snapshot> {
    let value: serde_json::Value = serde_json::from_slice(
        &std::fs::read(path).with_context(|| format!("read checkpoint {}", path.display()))?,
    )?;
    ensure!(
        value.get("schema").and_then(|v| v.as_u64()) == Some(SCHEMA as u64)
            && value.get("kind").and_then(|v| v.as_str()) == Some(KIND),
        "unsupported substrate checkpoint schema/kind"
    );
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
        anyhow::bail!("substrate evolution requires CUDA; no CPU inference fallback exists")
    }
}

pub fn resume(run_dir: &Path, additional_generations: Option<u64>) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        runtime::resume(run_dir, additional_generations)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (run_dir, additional_generations);
        anyhow::bail!("substrate evolution requires CUDA")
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
        anyhow::bail!("substrate evaluation requires CUDA")
    }
}

/// Read a frozen champion without opening or changing its training run.
pub fn load_champion(path: &Path) -> Result<(Shape, Boundary, Vec<f32>)> {
    let state = read_snapshot(path)?;
    Ok((state.shape, state.boundary, state.best.individual.state))
}

#[cfg(feature = "cuda")]
mod runtime {
    use super::*;
    use crate::rng::stream_rng;
    use crate::substrate::{cuda::Engine, ScoreRequest};
    use rand::Rng;
    use serde_json::{json, Value};
    use std::{
        fs::{self, File, OpenOptions},
        io::{Seek, SeekFrom, Write},
        time::Instant,
    };

    fn source(path: &Path) -> Result<(Source, Vec<u8>)> {
        let path = path
            .canonicalize()
            .with_context(|| format!("open source {}", path.display()))?;
        ensure!(path.is_file(), "source must be a regular raw-byte file");
        let bytes = fs::read(&path)?;
        ensure!(!bytes.is_empty(), "source must be nonempty");
        ensure!(
            bytes.len().checked_mul(8).is_some(),
            "source exceeds bit indexing"
        );
        Ok((
            Source {
                path,
                bytes: bytes.len(),
                sha256: digest(&bytes),
            },
            bytes,
        ))
    }

    fn distinct(a: &Source, b: &Source) -> Result<()> {
        ensure!(a.path != b.path && a.sha256 != b.sha256, "evaluation/development source must differ from training and development in path and content");
        Ok(())
    }

    fn isolated(run_dir: &Path, name: &str, identity: &Source) -> Result<Vec<u8>> {
        let bytes = fs::read(run_dir.join("sources").join(name)).context("read isolated source")?;
        ensure!(
            bytes.len() == identity.bytes && digest(&bytes) == identity.sha256,
            "isolated source integrity mismatch: {name}"
        );
        Ok(bytes)
    }

    fn lock_run(dir: &Path) -> Result<File> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("run.lock"))?;
        file.try_lock()
            .context("another process already owns this substrate run")?;
        Ok(file)
    }

    fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
        let temporary = path.with_extension("pending");
        let mut file = File::create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        File::open(path.parent().context("output has no parent")?)?.sync_all()?;
        Ok(())
    }

    struct Journal {
        file: File,
        hash: Sha256,
        bytes: u64,
        tb: crate::tb::TbLogger,
    }

    impl Journal {
        fn create(path: &Path, tb_dir: &Path) -> Result<Self> {
            Ok(Self {
                file: OpenOptions::new()
                    .write(true)
                    .read(true)
                    .create_new(true)
                    .open(path)?,
                hash: Sha256::new(),
                bytes: 0,
                tb: crate::tb::TbLogger::create(tb_dir, 0)?,
            })
        }

        fn recover(path: &Path, snapshot: &Snapshot, tb_dir: &Path) -> Result<Self> {
            let mut file = OpenOptions::new().read(true).write(true).open(path)?;
            let (hash, rows) = super::super::tensorboard::read_committed(
                &mut file,
                snapshot.metrics_bytes,
                &snapshot.metrics_sha256,
            )?;
            file.set_len(snapshot.metrics_bytes)?;
            file.seek(SeekFrom::Start(snapshot.metrics_bytes))?;
            let tb = super::super::tensorboard::replay(tb_dir, &rows)?;
            Ok(Self {
                file,
                hash,
                bytes: snapshot.metrics_bytes,
                tb,
            })
        }

        fn append(&mut self, value: &Value) -> Result<()> {
            let mut bytes = serde_json::to_vec(value)?;
            bytes.push(b'\n');
            self.file.write_all(&bytes)?;
            self.hash.update(&bytes);
            self.bytes += bytes.len() as u64;
            super::super::tensorboard::write_row(&mut self.tb, value)?;
            println!("{value}");
            Ok(())
        }

        fn checkpoint(&mut self, dir: &Path, state: &mut Snapshot, initial: bool) -> Result<()> {
            self.file.sync_all()?;
            state.metrics_bytes = self.bytes;
            state.metrics_sha256 = format!("{:x}", self.hash.clone().finalize());
            state.state_sha256 = state.digest()?;
            let bytes = serde_json::to_vec(state)?;
            if initial {
                atomic_write(&dir.join("initial.json"), &bytes)?;
            }
            // latest is the transaction commit point. best is a derived export;
            // resume repairs it from latest if a crash interrupted its write.
            atomic_write(&dir.join("latest.json"), &bytes)?;
            atomic_write(&dir.join("best.json"), &bytes)?;
            Ok(())
        }
    }

    fn work(state: &mut Snapshot, bytes_per_world: usize, worlds: usize) -> Result<()> {
        let bytes = (bytes_per_world as u64)
            .checked_mul(worlds as u64)
            .context("byte counter overflow")?;
        let blocks = bytes
            .checked_mul(8)
            .and_then(|n| n.checked_mul(state.boundary.phases_per_bit as u64))
            .and_then(|n| n.checked_mul((state.shape.volume() / 4) as u64))
            .context("block-update counter overflow")?;
        state.evaluated_bytes = state
            .evaluated_bytes
            .checked_add(bytes)
            .context("byte counter overflow")?;
        state.block_updates = state
            .block_updates
            .checked_add(blocks)
            .context("block-update counter overflow")?;
        Ok(())
    }

    fn losses(
        engine: &mut Engine,
        worlds: &[Vec<f32>],
        bytes: &[u8],
        boundary: &Boundary,
    ) -> Result<Vec<f64>> {
        let result = engine.score(
            worlds,
            bytes,
            bytes,
            &ScoreRequest {
                boundary: boundary.clone(),
                neutral_prefix_bits: 0,
                score_start_bit: 0,
                score_end_bit: bytes.len() * 8,
                capture_terminal: false,
            },
        )?;
        ensure!(
            result.loss_bits.len() == worlds.len()
                && result.loss_bits.iter().all(|x| x.is_finite() && *x >= 0.0),
            "CUDA returned invalid losses"
        );
        Ok(result.loss_bits)
    }

    fn full_source(
        engine: &mut Engine,
        worlds: &[Vec<f32>],
        bytes: &[u8],
        window: usize,
        boundary: &Boundary,
    ) -> Result<Vec<f64>> {
        let mut sums = vec![0.0; worlds.len()];
        // Each window is a fresh life, including the final short byte window.
        for chunk in bytes.chunks(window) {
            for (sum, loss) in sums
                .iter_mut()
                .zip(losses(engine, worlds, chunk, boundary)?)
            {
                *sum += loss;
            }
        }
        for sum in &mut sums {
            *sum /= bytes.len() as f64;
        }
        Ok(sums)
    }

    fn assess(
        engine: &mut Engine,
        state: &mut Snapshot,
        train: &[u8],
        development: Option<&[u8]>,
    ) -> Result<()> {
        let worlds: Vec<_> = state
            .population
            .iter_mut()
            .map(|p| std::mem::take(&mut p.state))
            .collect();
        let mut sums = vec![0.0; worlds.len()];
        let mut scored_bytes = 0usize;
        for _ in 0..state.args.trials {
            let end = state
                .train_cursor
                .saturating_add(state.args.window_bytes)
                .min(train.len());
            let chunk = &train[state.train_cursor..end];
            for (sum, loss) in sums
                .iter_mut()
                .zip(losses(engine, &worlds, chunk, &state.boundary)?)
            {
                *sum += loss;
            }
            scored_bytes += chunk.len();
            state.train_cursor = if end == train.len() { 0 } else { end };
        }
        work(state, scored_bytes, worlds.len())?;
        for (individual, sum) in state.population.iter_mut().zip(sums) {
            individual.train_bpb = sum / scored_bytes as f64;
            individual.scored_bytes = scored_bytes;
            individual.trials = state.args.trials;
        }
        let (scores, source, denominator) = if let Some(bytes) = development {
            let scores = full_source(
                engine,
                &worlds,
                bytes,
                state.args.window_bytes,
                &state.boundary,
            )?;
            work(state, bytes.len(), worlds.len())?;
            (scores, "development", bytes.len())
        } else {
            (
                state.population.iter().map(|p| p.train_bpb).collect(),
                "training_windows",
                scored_bytes,
            )
        };
        for (individual, world) in state.population.iter_mut().zip(worlds) {
            individual.state = world;
        }
        let winner = (0..scores.len())
            .min_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)))
            .unwrap();
        // Rotating training cohorts are incomparable across generations. Without
        // fixed development evidence, export the current cohort's winner instead
        // of retaining whichever historical world encountered the easiest text.
        if development.is_none() || state.generation == 0 || scores[winner] < state.best.bpb {
            state.best = Champion {
                individual: state.population[winner].clone(),
                generation: state.generation,
                selection_source: source.into(),
                bpb: scores[winner],
                scored_bytes: denominator,
            };
        }
        Ok(())
    }

    fn neighbor(
        site: usize,
        axis: usize,
        forward: bool,
        shape: &Shape,
        strides: &[usize],
    ) -> usize {
        let stride = strides[axis];
        let coordinate = site / stride % shape.dims[axis];
        if forward {
            if coordinate + 1 == shape.dims[axis] {
                site - (shape.dims[axis] - 1) * stride
            } else {
                site + stride
            }
        } else if coordinate == 0 {
            site + (shape.dims[axis] - 1) * stride
        } else {
            site - stride
        }
    }

    fn births(state: &mut Snapshot) -> Result<()> {
        ensure!(
            state
                .population
                .iter()
                .all(|p| p.trials == state.args.trials
                    && p.scored_bytes == state.population[0].scored_bytes),
            "births require complete equal evidence"
        );
        let next = state
            .generation
            .checked_add(1)
            .context("generation overflow")?;
        let count = state.population.len();
        let mut order: Vec<_> = (0..count).collect();
        order.sort_by(|&a, &b| {
            state.population[a]
                .train_bpb
                .total_cmp(&state.population[b].train_bpb)
                .then(state.population[a].id.cmp(&state.population[b].id))
        });
        // Doubled average ranks keep every tied candidate equiprobable without
        // rounding half-ranks or consuming an extra random permutation.
        let mut weights = vec![0usize; count];
        let mut start = 0;
        while start < count {
            let mut end = start + 1;
            while end < count
                && state.population[order[end]].train_bpb
                    == state.population[order[start]].train_bpb
            {
                end += 1;
            }
            weights[start..end].fill(2 * count - start - end + 1);
            start = end;
        }
        let strides = state.shape.strides();
        let mut children = Vec::with_capacity(count);
        for index in 0..count {
            let id = next * count as u64 + index as u64;
            let mut rng = stream_rng(state.args.seed, id);
            let selected = if rng.gen_bool(0.05) {
                rng.gen_range(0..count)
            } else {
                let mut draw = rng.gen_range(0..count * (count + 1));
                let mut rank = 0;
                while draw >= weights[rank] {
                    draw -= weights[rank];
                    rank += 1;
                }
                order[rank]
            };
            let parent = &state.population[selected];
            let mut world = parent.state.clone();
            if rng.gen_bool(state.args.spatial_copy_probability) {
                let axis = rng.gen_range(0..state.shape.dims.len());
                let length = rng.gen_range(1..=state.shape.dims[axis]);
                let mut source = rng.gen_range(0..world.len());
                let mut destination = rng.gen_range(0..world.len());
                for _ in 0..length {
                    world[destination] = parent.state[source];
                    source = neighbor(source, axis, true, &state.shape, &strides);
                    destination = neighbor(destination, axis, true, &state.shape, &strides);
                }
                state.copied_sites = state
                    .copied_sites
                    .checked_add(length as u64)
                    .context("copy dose overflow")?;
            }
            let mut site = rng.gen_range(0..world.len());
            for _ in 0..state.args.mutation_sites {
                world[site] = if rng.gen_bool(0.25) {
                    // Finite jumps allow departures from a local soft configuration.
                    rng.gen::<f32>()
                } else {
                    let value = world[site]
                        + rng.gen_range(-state.args.mutation_step..=state.args.mutation_step);
                    // Reflect rather than accumulate mass at the physical boundary.
                    if value < 0.0 {
                        -value
                    } else if value > 1.0 {
                        2.0 - value
                    } else {
                        value
                    }
                };
                site = neighbor(
                    site,
                    rng.gen_range(0..state.shape.dims.len()),
                    rng.gen_bool(0.5),
                    &state.shape,
                    &strides,
                );
            }
            state.mutation_dose = state
                .mutation_dose
                .checked_add(state.args.mutation_sites as u64)
                .context("mutation dose overflow")?;
            children.push(Individual {
                id,
                parent: Some(parent.id),
                state: world,
                train_bpb: 0.0,
                trials: 0,
                scored_bytes: 0,
            });
        }
        state.population = children;
        state.generation = next;
        Ok(())
    }

    fn metrics(state: &Snapshot, event: &str, mode: &str, round_seconds: f64) -> Value {
        let mut ranked: Vec<_> = state.population.iter().map(|p| p.train_bpb).collect();
        ranked.sort_by(f64::total_cmp);
        let mut variance = 0.0;
        for site in 0..state.shape.volume() {
            let mean = state
                .population
                .iter()
                .map(|p| p.state[site] as f64)
                .sum::<f64>()
                / state.population.len() as f64;
            variance += state
                .population
                .iter()
                .map(|p| (p.state[site] as f64 - mean).powi(2))
                .sum::<f64>()
                / state.population.len() as f64;
        }
        json!({"schema": SCHEMA, "kind": "substrate_metrics", "event": event,
            "generation": state.generation, "population": state.population.len(),
            "train_mean_bpb": ranked.iter().sum::<f64>() / ranked.len() as f64,
            "train_best_bpb": ranked[0], "train_median_bpb": ranked[ranked.len()/2],
            "evidence_windows_per_candidate": state.args.trials,
            "scored_bytes_per_candidate": state.population[0].scored_bytes,
            "train_cursor": state.train_cursor, "best_bpb": state.best.bpb,
            "best_generation": state.best.generation, "best_selection_source": state.best.selection_source,
            "best_scored_bytes": state.best.scored_bytes, "evaluated_bytes": state.evaluated_bytes,
            "block_updates": state.block_updates, "mutation_dose": state.mutation_dose,
            "copied_sites": state.copied_sites, "mean_site_variance": variance / state.shape.volume() as f64,
            "elapsed_seconds": state.elapsed_seconds, "round_seconds": round_seconds,
            "execution_mode": mode, "parent_selection": "tie_averaged_linear_rank_plus_0.05_uniform",
            "mutation_policy": "local_walk_0.25_uniform_reset_0.75_reflected_step_plus_spatial_copy",
            "scoring": "raw_bytes_msb_first_fresh_window_lives", "held_out_learning_claim": false})
    }

    pub(super) fn run(mut args: RunArgs) -> Result<()> {
        let started = Instant::now();
        ensure!(
            !args.run_dir.exists(),
            "run directory already exists; use substrate-resume"
        );
        let (train_identity, train) = source(&args.train)?;
        let development = args.development.as_deref().map(source).transpose()?;
        if let Some((identity, _)) = &development {
            distinct(&train_identity, identity)?;
        }
        args.train = train_identity.path.clone();
        args.development = development.as_ref().map(|(s, _)| s.path.clone());
        let shape = Shape::uniform(args.dimensions, args.side)?;
        let boundary = Boundary::for_shape(&shape, args.phases_per_bit);
        let mut engine = Engine::new(&shape)?;
        let population: Vec<_> = (0..args.population)
            .map(|index| {
                let mut rng = stream_rng(args.seed, index as u64);
                Individual {
                    id: index as u64,
                    parent: None,
                    state: (0..shape.volume()).map(|_| rng.gen::<f32>()).collect(),
                    train_bpb: 0.0,
                    trials: 0,
                    scored_bytes: 0,
                }
            })
            .collect();
        let best = Champion {
            individual: population[0].clone(),
            generation: 0,
            selection_source: String::new(),
            bpb: 0.0,
            scored_bytes: 0,
        };
        let dir = args.run_dir.clone();
        if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(&dir).context("create fresh run directory")?;
        let _lock = lock_run(&dir)?;
        fs::create_dir(dir.join("sources"))?;
        atomic_write(&dir.join("sources/train.bin"), &train)?;
        if let Some((_, bytes)) = &development {
            atomic_write(&dir.join("sources/development.bin"), bytes)?;
        }
        args.run_dir = dir.canonicalize()?;
        let mut state = Snapshot {
            schema: SCHEMA,
            kind: KIND.into(),
            args,
            shape,
            boundary,
            train: train_identity,
            development: development.as_ref().map(|(s, _)| s.clone()),
            implementation_sha256: implementation_sha256(),
            generation: 0,
            train_cursor: 0,
            population,
            best,
            evaluated_bytes: 0,
            block_updates: 0,
            mutation_dose: 0,
            copied_sites: 0,
            elapsed_seconds: 0.0,
            metrics_bytes: 0,
            metrics_sha256: String::new(),
            state_sha256: String::new(),
        };
        let tb_dir = state
            .args
            .tb_logdir
            .clone()
            .unwrap_or_else(|| dir.join("tb"));
        let mut journal = Journal::create(&dir.join("metrics.jsonl"), &tb_dir)?;
        if state.args.tb_logdir.is_some() {
            state.args.tb_logdir = Some(journal.tb.dir().canonicalize()?);
        }
        let development = development.as_ref().map(|(_, bytes)| bytes.as_slice());
        assess(&mut engine, &mut state, &train, development)?;
        state.elapsed_seconds = started.elapsed().as_secs_f64();
        journal.append(&metrics(
            &state,
            "initial",
            engine.execution_mode(),
            state.elapsed_seconds,
        ))?;
        journal.checkpoint(&dir, &mut state, true)?;
        evolve(
            &mut engine,
            &mut state,
            &train,
            development,
            journal,
            started,
            0.0,
        )
    }

    pub(super) fn resume(dir: &Path, additional: Option<u64>) -> Result<()> {
        let started = Instant::now();
        let dir = dir.canonicalize()?;
        let _lock = lock_run(&dir)?;
        let latest = dir.join("latest.json");
        // A crash can occur after initial is durable but before the first latest
        // rename. Never fall back from an existing but corrupt latest checkpoint.
        let checkpoint = if latest.try_exists()? {
            latest
        } else {
            dir.join("initial.json")
        };
        let mut state = read_snapshot(&checkpoint)?;
        let train = isolated(&dir, "train.bin", &state.train)?;
        let development = state
            .development
            .as_ref()
            .map(|s| isolated(&dir, "development.bin", s))
            .transpose()?;
        if let Some(additional) = additional {
            state.args.generations = state
                .args
                .generations
                .checked_add(additional)
                .context("generation target overflow")?;
        }
        state.args.run_dir = dir.clone();
        state.args.validate()?;
        let mut engine = Engine::new(&state.shape)?;
        let tb_dir = state
            .args
            .tb_logdir
            .clone()
            .unwrap_or_else(|| dir.join("tb"));
        let journal = Journal::recover(&dir.join("metrics.jsonl"), &state, &tb_dir)?;
        let elapsed = state.elapsed_seconds;
        evolve(
            &mut engine,
            &mut state,
            &train,
            development.as_deref(),
            journal,
            started,
            elapsed,
        )
    }

    fn evolve(
        engine: &mut Engine,
        state: &mut Snapshot,
        train: &[u8],
        development: Option<&[u8]>,
        mut journal: Journal,
        started: Instant,
        previous_elapsed: f64,
    ) -> Result<()> {
        let dir = state.args.run_dir.clone();
        let mut checkpointed = Instant::now();
        while state.generation < state.args.generations
            && (state.args.time_limit_seconds == 0
                || started.elapsed().as_secs() < state.args.time_limit_seconds)
        {
            let round = Instant::now();
            births(state)?;
            assess(engine, state, train, development)?;
            state.elapsed_seconds = previous_elapsed + started.elapsed().as_secs_f64();
            journal.append(&metrics(
                state,
                "round",
                engine.execution_mode(),
                round.elapsed().as_secs_f64(),
            ))?;
            if checkpointed.elapsed().as_secs() >= state.args.checkpoint_seconds {
                journal.checkpoint(&dir, state, false)?;
                checkpointed = Instant::now();
            }
        }
        state.elapsed_seconds = previous_elapsed + started.elapsed().as_secs_f64();
        let mut stop = metrics(state, "stop", engine.execution_mode(), 0.0);
        stop["reason"] = json!(if state.generation == state.args.generations {
            "generation_target"
        } else {
            "wall_budget"
        });
        journal.append(&stop)?;
        journal.checkpoint(&dir, state, false)
    }

    pub(super) fn evaluate(checkpoint: &Path, data: &Path) -> Result<()> {
        let started = Instant::now();
        let state = read_snapshot(checkpoint)?;
        let (identity, bytes) = source(data)?;
        distinct(&state.train, &identity)?;
        if let Some(development) = &state.development {
            distinct(development, &identity)?;
        }
        let mut engine = Engine::new(&state.shape)?;
        let worlds = vec![state.best.individual.state];
        let scores = full_source(
            &mut engine,
            &worlds,
            &bytes,
            state.args.window_bytes,
            &state.boundary,
        )?;
        println!(
            "{}",
            json!({"schema": SCHEMA, "kind": "substrate_evaluation",
            "checkpoint": checkpoint, "checkpoint_sha256": state.state_sha256,
            "individual_id": state.best.individual.id, "champion_generation": state.best.generation,
            "selection_source": state.best.selection_source, "source": identity,
            "bpb": scores[0], "loss_bits": scores[0] * bytes.len() as f64, "scored_bytes": bytes.len(),
            "window_bytes": state.args.window_bytes, "scoring": "raw_bytes_msb_first_fresh_window_lives",
            "execution_mode": engine.execution_mode(), "elapsed_seconds": started.elapsed().as_secs_f64()})
        );
        Ok(())
    }
}
