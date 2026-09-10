//! CUDA-only paired experiments. Training and development are explicit byte
//! files; test data is never opened by evolution. Development selects a saved
//! champion, not parents. All comparison arms share window and birth namespaces.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use clap::{Args, ValueEnum};
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::environment::{self, Environment};
use super::graph::{self, Graph};
use super::select::{self, Ecology};
use crate::config::{Config, Device, ABSOLUTE_N_MAX};
use crate::data::BitSlice;
use crate::rng::stream_rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Substrate {
    Vm,
    Graph,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Protocol {
    Thin,
    Native,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    Raw,
    Charged,
}

const SCHEMA: u32 = 2;

#[derive(Args, Clone, Debug, Serialize, Deserialize)]
pub struct RunArgs {
    /// Explicit raw UTF-8 training file. Directories/JSONL containers are not accepted.
    #[arg(long)]
    pub train: PathBuf,
    /// Explicit raw UTF-8 development file. Used for champion selection, NOT a final test.
    #[arg(long)]
    pub development: PathBuf,
    #[arg(long)]
    pub run_dir: PathBuf,
    #[arg(long, value_enum, default_value = "vm")]
    pub substrate: Substrate,
    #[arg(long, value_enum, default_value = "global")]
    pub ecology: Ecology,
    #[arg(long, value_enum, default_value = "thin")]
    pub protocol: Protocol,
    #[arg(long, value_enum, default_value = "raw")]
    pub objective: Objective,
    /// Text or hidden-regime curriculum; synthetic bpb is never text bpb.
    #[arg(long, value_enum, default_value = "text")]
    pub environment: Environment,
    /// Independent, complementary synthetic lives per training batch.
    #[arg(long, default_value_t = 2)]
    pub environment_lives: usize,
    /// Square population, identical for local/global controls.
    #[arg(long, default_value_t = 16384)]
    pub pop: usize,
    #[arg(long, default_value_t = 10000)]
    pub generations: usize,
    #[arg(long, default_value_t = 8192)]
    pub window_bytes: usize,
    /// VM opcode-cost units or graph node updates per bit; these are NOT equal FLOPs.
    #[arg(long, default_value_t = 128)]
    pub work_per_bit: usize,
    /// Semantic organism storage (germline + life state); excludes evaluator diagnostics/padding.
    #[arg(long, default_value_t = 65536)]
    pub memory_bytes: usize,
    #[arg(long, default_value_t = 1024)]
    pub vm_initial_cells: usize,
    #[arg(long, default_value_t = 32)]
    pub graph_initial_nodes: usize,
    #[arg(long, default_value_t = 2.0)]
    pub mutation_events: f64,
    #[arg(long, default_value_t = 0.02)]
    pub length_p: f64,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    #[arg(long, default_value_t = 5)]
    pub development_every: usize,
    /// Birth-pair diagnostics cadence; 0 disables. Extra evaluations are counted separately.
    #[arg(long, default_value_t = 25)]
    pub diagnostics_every: usize,
    #[arg(long, default_value_t = 32)]
    pub diagnostic_pairs: usize,
    #[arg(long, default_value_t = 600)]
    pub checkpoint_seconds: u64,
    /// 0 disables early stopping; locality is not assumed to improve monotonically.
    #[arg(long, default_value_t = 0)]
    pub patience: usize,
    #[arg(long, default_value_t = 0.002)]
    pub improvement_delta: f64,
}

impl RunArgs {
    fn validate(&self) -> Result<()> {
        select::grid_side(self.pop)?;
        ensure!(
            self.generations > 0 && self.generations < (1usize << 30),
            "generations must be in 1..2^30"
        );
        ensure!(
            self.pop <= u32::MAX as usize,
            "population exceeds RNG namespace"
        );
        ensure!(
            self.window_bytes > 0
                && self
                    .window_bytes
                    .checked_mul(8)
                    .and_then(|n| n.checked_mul(self.work_per_bit))
                    .is_some(),
            "invalid or overflowing per-life budget"
        );
        ensure!(
            self.work_per_bit > 0 && self.work_per_bit <= i32::MAX as usize,
            "invalid work-per-bit"
        );
        ensure!(
            self.memory_bytes <= u32::MAX as usize,
            "memory budget exceeds device index range"
        );
        ensure!(
            self.mutation_events.is_finite() && (0.0..=64.0).contains(&self.mutation_events),
            "mutation-events must be finite in 0..=64"
        );
        ensure!(
            self.length_p.is_finite() && (0.0..=1.0).contains(&self.length_p),
            "length-p must be in 0..=1"
        );
        ensure!(
            self.development_every > 0 && self.checkpoint_seconds > 0,
            "development/checkpoint cadence must be positive"
        );
        ensure!(
            self.diagnostic_pairs > 0 && self.diagnostic_pairs <= self.pop,
            "diagnostic-pairs must be in 1..=pop"
        );
        ensure!(
            self.improvement_delta.is_finite() && self.improvement_delta >= 0.0,
            "invalid improvement delta"
        );
        if self.environment != Environment::Text {
            ensure!(
                self.substrate == Substrate::Vm
                    && self.protocol == Protocol::Thin
                    && self.objective == Objective::Raw,
                "curriculum requires the unseeded thin/raw VM, not a supplied recurrent architecture"
            );
            ensure!(
                self.environment_lives > 0 && self.environment_lives % 2 == 0,
                "environment-lives must be positive and even"
            );
            ensure!(
                self.window_bytes
                    .checked_mul(self.environment_lives)
                    .and_then(|n| n.checked_mul(4))
                    .and_then(|n| n.checked_mul(self.pop))
                    .is_some(),
                "curriculum evaluation size overflow"
            );
        }
        match self.substrate {
            Substrate::Vm => {
                ensure!(
                    self.work_per_bit >= 64,
                    "VM work cap must afford the 64-unit tile operation"
                );
                ensure!(
                    self.vm_initial_cells >= 1024 && self.vm_initial_cells <= self.vm_max_cells(),
                    "VM initial tape must fit the address floor and memory cap"
                );
            }
            Substrate::Graph => {
                ensure!(
                    self.protocol == Protocol::Thin && self.objective == Objective::Raw,
                    "graph challenger supports only thin/raw: native and charged are VM controls"
                );
                ensure!(
                    self.graph_initial_nodes > 0
                        && self.graph_initial_nodes <= self.graph_max_nodes(),
                    "initial graph exceeds compute or memory cap"
                );
            }
        }
        Ok(())
    }
    fn vm_max_cells(&self) -> usize {
        (self.memory_bytes / 8).min(ABSOLUTE_N_MAX)
    }
    fn graph_max_nodes(&self) -> usize {
        self.work_per_bit
            .min(graph::max_nodes_for_memory(self.memory_bytes))
    }
    fn vm_config(&self) -> Config {
        Config {
            thin_io: self.protocol == Protocol::Thin,
            n_init: self.vm_initial_cells,
            n_min: 1024,
            n_max: self.vm_max_cells(),
            ops_per_step: self.work_per_bit,
            hard_ops_budget: self.work_per_bit * self.window_bytes * 8,
            train_bytes: self.window_bytes,
            device: Device::Cuda,
            parallel: false,
            replication_ops: 0,
            crossover_p: 0.0,
            birth_mutation_cells: self.mutation_events,
            birth_heavy_tail_p: 0.0,
            birth_length_p: self.length_p,
            seed_frac: 0.0,
            ..Config::default()
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "substrate", content = "genome", rename_all = "snake_case")]
pub enum Organism {
    Vm(Vec<f32>),
    Graph(Graph),
}
impl Organism {
    fn memory_bytes(&self) -> usize {
        match self {
            Self::Vm(g) => 8 * g.len(),
            Self::Graph(g) => g.memory_bytes(),
        }
    }
    fn size(&self) -> usize {
        match self {
            Self::Vm(g) => g.len(),
            Self::Graph(g) => g.node_count(),
        }
    }
    fn validate(&self, args: &RunArgs) -> Result<()> {
        ensure!(
            self.memory_bytes() <= args.memory_bytes,
            "organism exceeds memory budget"
        );
        match self {
            Self::Vm(g) => {
                ensure!(
                    args.substrate == Substrate::Vm
                        && (1024..=args.vm_max_cells()).contains(&g.len()),
                    "invalid VM shape"
                );
                ensure!(
                    g.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                    "invalid VM cell"
                );
            }
            Self::Graph(g) => {
                ensure!(
                    args.substrate == Substrate::Graph,
                    "checkpoint substrate mismatch"
                );
                g.validate(args.graph_max_nodes())?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Evaluation {
    bpb: f64,
    selection: f64,
    work: u64,
}

// The evaluator APIs consume homogeneous owned batches. Avoid repeatedly
// cloning the whole population by keeping it homogeneous throughout evolution.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "substrate", content = "genomes", rename_all = "snake_case")]
enum Population {
    Vm(Vec<Vec<f32>>),
    Graph(Vec<Graph>),
}
impl Population {
    fn initial(args: &RunArgs) -> Self {
        match args.substrate {
            Substrate::Vm => Self::Vm(crate::genome::seeds::unseeded_population(
                args.pop,
                args.vm_initial_cells,
                args.seed,
            )),
            Substrate::Graph => {
                let mut rng = stream_rng(args.seed, 0);
                Self::Graph(
                    (0..args.pop)
                        .map(|_| Graph::random(&mut rng, args.graph_initial_nodes))
                        .collect(),
                )
            }
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Vm(g) => g.len(),
            Self::Graph(g) => g.len(),
        }
    }
    fn get(&self, index: usize) -> Organism {
        match self {
            Self::Vm(g) => Organism::Vm(g[index].clone()),
            Self::Graph(g) => Organism::Graph(g[index].clone()),
        }
    }
    fn subset(&self, indices: &[usize]) -> Self {
        match self {
            Self::Vm(g) => Self::Vm(indices.iter().map(|&i| g[i].clone()).collect()),
            Self::Graph(g) => Self::Graph(indices.iter().map(|&i| g[i].clone()).collect()),
        }
    }
    fn one(g: &Organism) -> Self {
        match g {
            Organism::Vm(g) => Self::Vm(vec![g.clone()]),
            Organism::Graph(g) => Self::Graph(vec![g.clone()]),
        }
    }
    fn evaluate(&self, args: &RunArgs, bytes: &[u8], mask: bool) -> Result<Vec<Evaluation>> {
        let window = BitSlice { bytes };
        let result: Vec<_> = match self {
            Self::Vm(genomes) => {
                let mut cfg = args.vm_config();
                cfg.hard_ops_budget = args
                    .work_per_bit
                    .checked_mul(window.n_bits())
                    .context("evaluation budget overflow")?;
                if args.objective == Objective::Raw {
                    crate::eval::evaluate_pop_raw_cuda(genomes, &window, &cfg, mask)?
                        .into_iter()
                        .map(|s| Evaluation {
                            bpb: s.bpb,
                            selection: s.bpb,
                            work: s.work,
                        })
                        .collect()
                } else {
                    let scored = if mask {
                        crate::eval::evaluate_pop_cross_byte_ablated(genomes, &window, &cfg)?
                    } else {
                        crate::eval::evaluate_pop(genomes, &window, &cfg)?
                    };
                    scored
                        .into_iter()
                        .map(|s| Evaluation {
                            bpb: s.bpb,
                            selection: s.score,
                            work: s.ops_executed as u64,
                        })
                        .collect()
                }
            }
            Self::Graph(genomes) => graph::evaluate_cuda(genomes, &window, mask)?
                .into_iter()
                .map(|s| Evaluation {
                    bpb: s.bpb,
                    selection: s.bpb,
                    work: s.work,
                })
                .collect(),
        };
        ensure!(
            result.len() == self.len()
                && result
                    .iter()
                    .all(|s| s.bpb.is_finite() && s.selection.is_finite()),
            "nonfinite or missing evaluation"
        );
        Ok(result)
    }
    fn evaluate_training(
        &self,
        args: &RunArgs,
        bytes: &[u8],
        mask: bool,
    ) -> Result<Vec<Evaluation>> {
        if args.environment == Environment::Text {
            return self.evaluate(args, bytes, mask);
        }
        Ok(score_file(self, args, bytes, mask)?
            .into_iter()
            .map(|bpb| Evaluation {
                bpb,
                selection: bpb,
                // Windowed CUDA returns pooled NLL, not an executed-work census.
                // Curriculum metrics explicitly omit mean_work rather than invent it.
                work: 0,
            })
            .collect())
    }
    fn children(&self, args: &RunArgs, generation: usize, parents: &[usize]) -> Self {
        let birth_rng = |i: usize| {
            stream_rng(
                args.seed,
                (1u64 << 63) | ((generation as u64) << 32) | i as u64,
            )
        };
        match self {
            Self::Vm(g) => {
                let cfg = args.vm_config();
                Self::Vm(
                    parents
                        .par_iter()
                        .enumerate()
                        .map(|(i, &p)| crate::genome::birth(&mut birth_rng(i), &g[p], None, &cfg).0)
                        .collect(),
                )
            }
            Self::Graph(g) => Self::Graph(
                parents
                    .par_iter()
                    .enumerate()
                    .map(|(i, &p)| {
                        let mut child = g[p].clone();
                        child.mutate(
                            &mut birth_rng(i),
                            args.graph_max_nodes(),
                            args.mutation_events,
                            args.length_p,
                        );
                        child
                    })
                    .collect(),
            ),
        }
    }
    fn size_memory(&self) -> (f64, f64) {
        match self {
            Self::Vm(g) => {
                let size = g.iter().map(Vec::len).sum::<usize>() as f64 / g.len() as f64;
                (size, size * 8.0)
            }
            Self::Graph(g) => (
                g.iter().map(Graph::node_count).sum::<usize>() as f64 / g.len() as f64,
                g.iter().map(Graph::memory_bytes).sum::<usize>() as f64 / g.len() as f64,
            ),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct SourceIdentity {
    pub(super) path: PathBuf,
    pub(super) bytes: usize,
    pub(super) sha256: String,
}
pub(super) fn identity(path: &Path, bytes: &[u8]) -> Result<SourceIdentity> {
    Ok(SourceIdentity {
        path: path.canonicalize()?,
        bytes: bytes.len(),
        sha256: format!("{:x}", Sha256::digest(bytes)),
    })
}
pub(super) fn load_source(path: &Path) -> Result<Vec<u8>> {
    ensure!(
        path.is_file(),
        "expected a raw UTF-8 file: {}",
        path.display()
    );
    ensure!(
        !path.extension().is_some_and(
            |ext| ext.eq_ignore_ascii_case("jsonl") || ext.eq_ignore_ascii_case("ndjson")
        ),
        "extract record text to an explicit raw UTF-8 file before running emergence"
    );
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    std::str::from_utf8(&bytes)
        .context("source must be raw UTF-8, not a binary/token container")?;
    ensure!(!bytes.is_empty(), "empty source");
    Ok(bytes)
}
fn load_inputs(args: &RunArgs) -> Result<(Vec<u8>, Vec<u8>, SourceIdentity, SourceIdentity)> {
    let train = load_source(&args.train)?;
    let development = load_source(&args.development)?;
    ensure!(
        train.len() >= args.window_bytes && development.len() >= args.window_bytes,
        "each split must contain a complete life"
    );
    let t = identity(&args.train, &train)?;
    let d = identity(&args.development, &development)?;
    ensure!(
        t.path != d.path && t.sha256 != d.sha256,
        "training and development must be distinct sources"
    );
    Ok((train, development, t, d))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Champion {
    schema: u32,
    args: RunArgs,
    train: SourceIdentity,
    development: SourceIdentity,
    generation: usize,
    development_bpb: f64,
    organism: Organism,
    environment_bpb: Option<f64>,
    environment_masked_bpb: Option<f64>,
}
#[derive(Serialize, Deserialize)]
struct Recovery {
    schema: u32,
    args: RunArgs,
    train: SourceIdentity,
    development: SourceIdentity,
    next_generation: usize,
    population: Population,
    founders: Vec<usize>,
    champion: Option<Champion>,
    environment_champion: Option<Champion>,
    last_material_generation: usize,
    material_best: Option<f64>,
    metrics_len: u64,
    ancestry_len: u64,
    evaluated_bytes: u64,
    evaluator_wall_seconds: f64,
    elapsed_seconds: f64,
}

pub(super) fn atomic_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    let mut file = BufWriter::new(File::create(&tmp)?);
    serde_json::to_writer(&mut file, value)?;
    file.write_all(b"\n")?;
    file.flush()?;
    file.get_ref().sync_all()?;
    fs::rename(tmp, path)?;
    File::open(path.parent().context("checkpoint needs parent directory")?)?.sync_all()?;
    Ok(())
}
pub(super) fn json_line(file: &mut File, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *file, value)?;
    file.write_all(b"\n")?;
    Ok(())
}

fn export_champion(args: &RunArgs, champion: &Champion) -> Result<()> {
    atomic_json(
        &args
            .run_dir
            .join(format!("champion-{:08}.json", champion.generation)),
        champion,
    )?;
    atomic_json(&args.run_dir.join("champion.json"), champion)
}

fn export_environment_champion(args: &RunArgs, champion: &Champion) -> Result<()> {
    atomic_json(
        &args.run_dir.join(format!(
            "environment-champion-{:08}.json",
            champion.generation
        )),
        champion,
    )?;
    atomic_json(&args.run_dir.join("environment-champion.json"), champion)
}

/// A fixed development pass includes the last short life and weights by bytes,
/// not number of windows. State resets at exactly the training window length.
fn score_file(pop: &Population, args: &RunArgs, bytes: &[u8], mask: bool) -> Result<Vec<f64>> {
    let losses = match pop {
        Population::Vm(genomes) => crate::eval::evaluate_pop_windowed_cuda(
            genomes,
            bytes,
            args.window_bytes,
            &args.vm_config(),
            mask,
        )?,
        Population::Graph(graphs) => {
            graph::evaluate_windowed_cuda(graphs, bytes, args.window_bytes, mask)?
        }
    };
    ensure!(
        losses.len() == pop.len() && losses.iter().all(|v| v.is_finite()),
        "nonfinite or missing windowed evaluation"
    );
    Ok(losses)
}

pub(super) fn lock_run(run_dir: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(run_dir.join("run.lock"))?;
    file.try_lock()
        .context("another process already owns this emergence run")?;
    Ok(file)
}

pub fn run(mut args: RunArgs) -> Result<()> {
    args.validate()?;
    let (train_bytes, development_bytes, train, development) = load_inputs(&args)?;
    // create_dir is deliberately exclusive: no mixed metrics from a rerun.
    args.train = train.path.clone();
    args.development = development.path.clone();
    if let Some(parent) = args.run_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&args.run_dir).with_context(|| {
        format!(
            "creating fresh run directory {}; use emerge-resume for an existing run",
            args.run_dir.display()
        )
    })?;
    let population = Population::initial(&args);
    args.run_dir = args.run_dir.canonicalize()?;
    let _lock = lock_run(&args.run_dir)?;
    let state = Recovery {
        schema: SCHEMA,
        founders: (0..args.pop).collect(),
        population,
        train,
        development,
        next_generation: 0,
        champion: None,
        environment_champion: None,
        last_material_generation: 0,
        material_best: None,
        metrics_len: 0,
        ancestry_len: 0,
        evaluated_bytes: 0,
        evaluator_wall_seconds: 0.0,
        elapsed_seconds: 0.0,
        args,
    };
    atomic_json(
        &state.args.run_dir.join("manifest.json"),
        &serde_json::json!({
            "schema": SCHEMA, "args": state.args, "train": state.train, "development": state.development,
            "initialization": "unseeded; see substrate implementation distributions",
            "test": "not opened; development is selection data",
            "work_units": "VM retired opcode-cost units or graph node updates; not equal FLOPs",
            "memory_units": "semantic germline and life-state bytes; excludes diagnostic buffers, allocator and device padding",
            "local_neighbourhood": "square torus, self+north+south+east+west",
            "tournament": "two draws with replacement, lower score wins, random exact ties; synchronous replacement",
            "mutation": "fixed expected dose; no heavy-tail dose, crossover or replication chemistry",
            "curriculum": "hidden task parameters are not organism inputs; only prediction NLL selects parents",
            "synthetic_validation": "fixed independent regime stream, complementary reset lives; not natural text",
            "thin_boundary": "only the input cell and execution-control IP are externally managed",
        }),
    )?;
    atomic_json(&state.args.run_dir.join("latest.json"), &state)?;
    evolve(state, false, train_bytes, development_bytes)
}

pub fn resume(run_dir: &Path) -> Result<()> {
    let _lock = lock_run(run_dir)?;
    let mut state: Recovery = serde_json::from_reader(File::open(run_dir.join("latest.json"))?)?;
    ensure!(
        state.schema == SCHEMA,
        "unsupported recovery schema; old thin sensor semantics cannot be replayed by this build"
    );
    state.args.run_dir = run_dir.canonicalize()?;
    let (train, development, t, d) = load_inputs(&state.args)?;
    ensure!(
        t.sha256 == state.train.sha256 && d.sha256 == state.development.sha256,
        "data changed since checkpoint"
    );
    evolve(state, true, train, development)
}

/// Transfer the entire evolved population, never a handcrafted seed or cloned
/// champion. A fresh directory separates incomparable environment score axes.
pub fn stage(
    from_run: &Path,
    run_dir: &Path,
    environment: Environment,
    generations: usize,
) -> Result<()> {
    ensure!(
        generations > 0,
        "stage needs positive additional generations"
    );
    let _source_lock = lock_run(from_run)?;
    let checkpoint_bytes = fs::read(from_run.join("latest.json"))?;
    let mut state: Recovery = serde_json::from_slice(&checkpoint_bytes)?;
    ensure!(
        state.schema == SCHEMA,
        "unsupported curriculum source schema"
    );
    ensure!(
        state.args.substrate == Substrate::Vm
            && state.args.protocol == Protocol::Thin
            && state.args.objective == Objective::Raw,
        "curriculum stages require an evolved thin/raw VM population"
    );
    let source_environment = state.args.environment;
    let previous_generation_limit = state.args.generations;
    state.args.environment = environment;
    state.args.generations = state
        .next_generation
        .checked_add(generations)
        .context("stage generation limit overflow")?;
    state.args.validate()?;
    let (train, development, t, d) = load_inputs(&state.args)?;
    ensure!(
        t.sha256 == state.train.sha256 && d.sha256 == state.development.sha256,
        "data changed since source checkpoint"
    );
    ensure!(
        state.population.len() == state.args.pop
            && state.founders.len() == state.args.pop
            && state.founders.iter().all(|&f| f < state.args.pop),
        "invalid source population/ancestry"
    );
    for i in 0..state.population.len() {
        state.population.get(i).validate(&state.args)?;
    }
    if let Some(parent) = run_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(run_dir).context("curriculum stage requires a fresh output directory")?;
    state.args.run_dir = run_dir.canonicalize()?;
    let _destination_lock = lock_run(run_dir)?;
    state.champion = None;
    state.environment_champion = None;
    state.material_best = None;
    state.last_material_generation = state.next_generation;
    state.metrics_len = 0;
    state.ancestry_len = 0;
    state.evaluated_bytes = 0;
    state.evaluator_wall_seconds = 0.0;
    state.elapsed_seconds = 0.0;
    atomic_json(
        &run_dir.join("manifest.json"),
        &serde_json::json!({
            "schema":SCHEMA,"args":state.args,"train":state.train,"development":state.development,
            "source_run":from_run.canonicalize()?,
            "source_checkpoint_sha256":format!("{:x}",Sha256::digest(&checkpoint_bytes)),
            "source_environment":source_environment,
            "source_generation_limit":previous_generation_limit,
            "starting_generation":state.next_generation,
            "initialization":"entire source population and founder identities preserved; no seed insertion",
            "test":"not opened; development is selection data",
        }),
    )?;
    atomic_json(&run_dir.join("latest.json"), &state)?;
    evolve(state, false, train, development)
}

fn evolve(mut state: Recovery, resuming: bool, train: Vec<u8>, development: Vec<u8>) -> Result<()> {
    state.args.validate()?;
    let args = state.args.clone();
    ensure!(
        state.population.len() == args.pop
            && state.founders.len() == args.pop
            && state.founders.iter().all(|&f| f < args.pop),
        "invalid recovery population/ancestry"
    );
    for i in 0..state.population.len() {
        state.population.get(i).validate(&args)?;
    }
    ensure!(
        state.next_generation <= args.generations,
        "invalid recovery generation"
    );
    let open_log = |name: &str, len: u64| -> Result<File> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(args.run_dir.join(name))?;
        if resuming {
            ensure!(
                file.metadata()?.len() >= len,
                "{name} is shorter than checkpoint"
            );
            file.set_len(len)?;
        }
        Ok(file)
    };
    let mut metrics = open_log("metrics.jsonl", state.metrics_len)?;
    let mut ancestry = open_log("ancestry.jsonl", state.ancestry_len)?;
    if let Some(champion) = &state.champion {
        // Repair a crash after durable population commit but before publication.
        export_champion(&args, champion)?;
    }
    if let Some(champion) = &state.environment_champion {
        export_environment_champion(&args, champion)?;
    }
    let environment_validation = if args.environment == Environment::Text {
        None
    } else {
        Some(environment::generate(
            args.environment,
            args.seed,
            1u64 << 58,
            args.window_bytes,
            args.environment_lives * 4,
        )?)
    };
    let clock = Instant::now();
    let prior_elapsed = state.elapsed_seconds;
    let mut last_checkpoint = Instant::now();
    for generation in state.next_generation..args.generations {
        let mut window_rng = stream_rng(args.seed, (1u64 << 61) | generation as u64);
        let start = (args.environment == Environment::Text)
            .then(|| window_rng.gen_range(0..=train.len() - args.window_bytes));
        let generated = if args.environment == Environment::Text {
            None
        } else {
            Some(environment::generate(
                args.environment,
                args.seed,
                (1u64 << 59) | generation as u64,
                args.window_bytes,
                args.environment_lives,
            )?)
        };
        let window = match &generated {
            Some(batch) => batch.bytes.as_slice(),
            None => {
                let start = start.unwrap();
                &train[start..start + args.window_bytes]
            }
        };
        println!("evaluation_stage=train generation={generation} state=started");
        let eval_start = Instant::now();
        let scores = state.population.evaluate_training(&args, window, false)?;
        let train_evaluator_seconds = eval_start.elapsed().as_secs_f64();
        println!(
            "evaluation_stage=train generation={generation} seconds={train_evaluator_seconds:.6}"
        );
        state.evaluator_wall_seconds += train_evaluator_seconds;
        state.evaluated_bytes += (args.pop * window.len()) as u64;
        let selection: Vec<_> = scores.iter().map(|s| s.selection).collect();
        let best = (0..args.pop)
            .min_by(|&a, &b| selection[a].total_cmp(&selection[b]))
            .unwrap();
        let raw_best = (0..args.pop)
            .min_by(|&a, &b| scores[a].bpb.total_cmp(&scores[b].bpb))
            .unwrap();
        let mut development_reading = None;
        let mut masked_development_bpb = None;
        let mut champion_improved = false;
        let mut development_evaluator_seconds = 0.0;
        let mut environment_reading = None;
        let mut environment_masked = None;
        if state.champion.is_none()
            || generation % args.development_every == 0
            || generation + 1 == args.generations
        {
            let candidates = if best == raw_best {
                vec![best]
            } else {
                vec![best, raw_best]
            };
            println!("evaluation_stage=development generation={generation} state=started");
            let eval_start = Instant::now();
            let losses = score_file(
                &state.population.subset(&candidates),
                &args,
                &development,
                false,
            )?;
            state.evaluated_bytes += (candidates.len() * development.len()) as u64;
            let j = (0..losses.len())
                .min_by(|&a, &b| losses[a].total_cmp(&losses[b]))
                .unwrap();
            let loss = losses[j];
            development_reading = Some(loss);
            if let Some(validation) = &environment_validation {
                let candidate = state.population.subset(&[candidates[j]]);
                let environmental_loss =
                    score_file(&candidate, &args, &validation.bytes, false)?[0];
                let masked = score_file(&candidate, &args, &validation.bytes, true)?[0];
                state.evaluated_bytes += (2 * validation.bytes.len()) as u64;
                environment_reading = Some(environmental_loss);
                environment_masked = Some(masked);
                if state
                    .environment_champion
                    .as_ref()
                    .is_none_or(|old| environmental_loss < old.environment_bpb.unwrap())
                {
                    state.environment_champion = Some(Champion {
                        schema: SCHEMA,
                        args: args.clone(),
                        train: state.train.clone(),
                        development: state.development.clone(),
                        generation,
                        development_bpb: loss,
                        organism: state.population.get(candidates[j]),
                        environment_bpb: Some(environmental_loss),
                        environment_masked_bpb: Some(masked),
                    });
                    champion_improved = true;
                }
            }
            if state
                .champion
                .as_ref()
                .is_none_or(|old| loss < old.development_bpb)
            {
                let champ = Champion {
                    schema: SCHEMA,
                    args: args.clone(),
                    train: state.train.clone(),
                    development: state.development.clone(),
                    generation,
                    development_bpb: loss,
                    organism: state.population.get(candidates[j]),
                    environment_bpb: environment_reading,
                    environment_masked_bpb: environment_masked,
                };
                champion_improved = true;
                state.champion = Some(champ);
            }
            let progress_loss = environment_reading.unwrap_or(loss);
            if state
                .material_best
                .is_none_or(|old| progress_loss < old - args.improvement_delta)
            {
                state.material_best = Some(progress_loss);
                state.last_material_generation = generation;
            }
            if args.diagnostics_every > 0 && generation % args.diagnostics_every == 0 {
                let champion = state.champion.as_ref().unwrap();
                masked_development_bpb = Some(
                    score_file(
                        &Population::one(&champion.organism),
                        &args,
                        &development,
                        true,
                    )?[0],
                );
                state.evaluated_bytes += development.len() as u64;
            }
            development_evaluator_seconds = eval_start.elapsed().as_secs_f64();
            println!("evaluation_stage=development generation={generation} seconds={development_evaluator_seconds:.6}");
            state.evaluator_wall_seconds += development_evaluator_seconds;
        }
        let stopping = development_reading.is_some()
            && args.patience > 0
            && generation.saturating_sub(state.last_material_generation) >= args.patience;
        let final_generation = stopping || generation + 1 == args.generations;
        let (mean_size, mean_memory_bytes) = state.population.size_memory();
        let mut founder_counts = vec![0usize; args.pop];
        for &f in &state.founders {
            founder_counts[f] += 1;
        }
        let founders_alive = founder_counts.iter().filter(|&&n| n > 0).count();
        let mut parent_counts = vec![0usize; args.pop];
        let mut birth_diagnostic = serde_json::Value::Null;
        let mut birth_seconds = 0.0;
        let mut birth_diagnostic_seconds = 0.0;
        if !final_generation {
            let parents = select::parents(
                &mut stream_rng(args.seed, (1u64 << 60) | generation as u64),
                &selection,
                args.ecology,
            )?;
            for &p in &parents {
                parent_counts[p] += 1;
            }
            let birth_start = Instant::now();
            let children = state.population.children(&args, generation + 1, &parents);
            birth_seconds = birth_start.elapsed().as_secs_f64();
            if args.diagnostics_every > 0 && generation % args.diagnostics_every == 0 {
                // Sample sites, not winners; every pair sees the SAME current
                // train window. Diagnostics cannot alter birth/window RNGs.
                let mut rng = stream_rng(args.seed, (1u64 << 62) | generation as u64);
                let sites: Vec<_> =
                    rand::seq::index::sample(&mut rng, args.pop, args.diagnostic_pairs).into_vec();
                let eval_start = Instant::now();
                let child_scores = children
                    .subset(&sites)
                    .evaluate_training(&args, window, false)?;
                state.evaluated_bytes += (sites.len() * window.len()) as u64;
                birth_diagnostic_seconds = eval_start.elapsed().as_secs_f64();
                state.evaluator_wall_seconds += birth_diagnostic_seconds;
                let pairs: Vec<_> = sites.iter().zip(child_scores).map(|(&i, c)| {
                    let p = parents[i];
                    serde_json::json!({"child_site":i,"parent_site":p,"parent_bpb":scores[p].bpb,"child_bpb":c.bpb,
                        "delta_bpb":c.bpb-scores[p].bpb,"parent_size":state.population.get(p).size(),"child_size":children.get(i).size()})
                }).collect();
                birth_diagnostic = serde_json::json!(pairs);
            }
            json_line(
                &mut ancestry,
                &serde_json::json!({"generation":generation+1,"parents":parents}),
            )?;
            state.founders = parents.iter().map(|&p| state.founders[p]).collect();
            state.population = children;
        }
        state.elapsed_seconds = prior_elapsed + clock.elapsed().as_secs_f64();
        json_line(
            &mut metrics,
            &serde_json::json!({
                "generation":generation,"train_start_byte":start,"train_bytes":window.len(),
                "environment":args.environment,
                "environment_candidate_bpb":environment_reading,
                "environment_candidate_masked_bpb":environment_masked,
                "champion_environment_bpb":state.environment_champion.as_ref().and_then(|c|c.environment_bpb),
                "environment_validation_oracle_bpb":environment_validation.as_ref().map(|v|v.oracle_bpb),
                "environment_validation_lag1_oracle_bpb":environment_validation.as_ref().map(|v|v.lag1_oracle_bpb),
                "environment_training_oracle_bpb":generated.as_ref().map(|v|v.oracle_bpb),
                "environment_lives":generated.as_ref().map_or(1, |v|v.lives),
                "best_train_bpb":scores[raw_best].bpb,"best_selection_score":selection[best],
                "mean_train_bpb":scores.iter().map(|s|s.bpb).sum::<f64>()/args.pop as f64,
                "mean_work":(args.environment == Environment::Text).then(|| scores.iter().map(|s|s.work as f64).sum::<f64>()/args.pop as f64),
                "mean_size":mean_size,"mean_memory_bytes":mean_memory_bytes,
                "development_candidate_bpb":development_reading,
                "champion_development_bpb":state.champion.as_ref().map(|c|c.development_bpb),
                "champion_masked_development_bpb":masked_development_bpb,
                "mask_intervention":if args.protocol == Protocol::Thin {"previous_input_neutral"} else {"cross_byte_history_neutral"},
                "founders_alive":founders_alive,"founder_effective_count":select::effective_count(&founder_counts),
                "parents_used":parent_counts.iter().filter(|&&n|n>0).count(),"parent_effective_count":select::effective_count(&parent_counts),
                "birth_pairs":birth_diagnostic,"evaluated_bytes_including_diagnostics":state.evaluated_bytes,
                "evaluator_wall_seconds":state.evaluator_wall_seconds,"elapsed_seconds":state.elapsed_seconds,
                "train_evaluator_seconds":train_evaluator_seconds,
                "development_evaluator_seconds":development_evaluator_seconds,
                "birth_seconds":birth_seconds,"birth_diagnostic_seconds":birth_diagnostic_seconds,
                "stop":if stopping {Some(if args.environment == Environment::Text {"development_patience"} else {"environment_patience"})} else if final_generation {Some("generation_limit")} else {None}
            }),
        )?;
        println!("generation={generation} train_bpb={:.6} development_bpb={:?} founders={founders_alive} elapsed_s={:.1}", scores[raw_best].bpb, development_reading, state.elapsed_seconds);
        state.next_generation = if stopping {
            args.generations
        } else {
            generation + 1
        };
        if champion_improved
            || final_generation
            || last_checkpoint.elapsed().as_secs() >= args.checkpoint_seconds
        {
            metrics.sync_all()?;
            ancestry.sync_all()?;
            state.metrics_len = metrics.metadata()?.len();
            state.ancestry_len = ancestry.metadata()?.len();
            atomic_json(&args.run_dir.join("latest.json"), &state)?;
            if let Some(champion) = &state.champion {
                export_champion(&args, champion)?;
            }
            if let Some(champion) = &state.environment_champion {
                export_environment_champion(&args, champion)?;
            }
            last_checkpoint = Instant::now();
        }
        if final_generation {
            break;
        }
    }
    Ok(())
}

pub fn evaluate_test(checkpoint: &Path, test_data: &Path, fresh_test: bool) -> Result<()> {
    ensure!(fresh_test, "final-test evaluation requires --fresh-test: attest the source was not used for design, stopping or selection");
    let checkpoint_bytes = fs::read(checkpoint)?;
    let champion: Champion = serde_json::from_slice(&checkpoint_bytes)?;
    ensure!(
        champion.schema == SCHEMA,
        "unsupported champion schema; old thin sensor semantics cannot be replayed by this build"
    );
    champion.args.validate()?;
    champion.organism.validate(&champion.args)?;
    let bytes = load_source(test_data)?;
    let source = identity(test_data, &bytes)?;
    ensure!(
        source.sha256 != champion.train.sha256
            && source.sha256 != champion.development.sha256
            && source.path != champion.train.path
            && source.path != champion.development.path,
        "test source matches training/development provenance"
    );
    let start = Instant::now();
    let bpb = score_file(
        &Population::one(&champion.organism),
        &champion.args,
        &bytes,
        false,
    )?[0];
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "checkpoint":checkpoint,"checkpoint_sha256":format!("{:x}",Sha256::digest(&checkpoint_bytes)),
            "test":source,"test_bpb":bpb,"scored_bytes":bytes.len(),
            "life_window_bytes":champion.args.window_bytes,"evaluator_wall_seconds":start.elapsed().as_secs_f64(),
            "freshness":"user-attested; exact source identity checked, semantic/document deduplication not inferred",
            "selection":"none; frozen germline, ordinary causal within-life adaptation"
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: RunArgs,
    }
    fn args() -> RunArgs {
        TestCli::parse_from([
            "test",
            "--train",
            "train.txt",
            "--development",
            "dev.txt",
            "--run-dir",
            "run",
        ])
        .args
    }
    #[test]
    fn experiment_rejects_unmatched_graph_and_resource_overflow() {
        let mut a = args();
        a.substrate = Substrate::Graph;
        a.protocol = Protocol::Native;
        assert!(a.validate().is_err());
        a.protocol = Protocol::Thin;
        a.memory_bytes = 1;
        assert!(a.validate().is_err());
        a = args();
        a.window_bytes = usize::MAX;
        assert!(a.validate().is_err());
    }
}
