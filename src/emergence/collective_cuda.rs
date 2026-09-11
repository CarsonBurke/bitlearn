//! Device-resident categorical mixtures of causal recurrent graph forecasts.
//!
//! Traces are f32 [row][byte][256], authorities f32 [row][byte]. Four initial
//! forecasts read the initial state. A completed source codepoint is then fully
//! processed MSB-first; surviving commitments stay frozen and only consumed
//! horizons are replenished. Scoring targets never enter graph dynamics.
//! Weighted scoring retains f64 observed-byte numerator/denominator sums and
//! positive prefix/suffix leave-one-out sums to avoid dominant-vote cancellation.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, LazyLock,
};

use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{
    sys::CUdevice_attribute, CudaDevice, CudaSlice, DeviceRepr, DeviceSlice, LaunchAsync,
    LaunchConfig, ValidAsZeroBits,
};
use cudarc::nvrtc::Ptx;

use super::collective_genome::{Member, BYTE_VALUES, LOOKAHEAD_BYTES};
use super::collective_life::{
    LifeActions, LifeGenome, LifeOutput, LifeSource, CONTROL_COUNT, MAX_LIFE_NODES, SENSOR_COUNT,
};
use super::graph::Source;
use crate::config::DEFAULT_EPS;

const MODULE: &str = "bitlearn_collective";
const FUNCTIONS: &[&str] = &[
    "collective_predict",
    "collective_sum",
    "collective_gains",
    "collective_losses",
    "collective_reduce",
    "collective_gather",
    "collective_fingerprints",
    "collective_equal",
    "collective_advantages",
    "collective_life",
];

struct Runtime {
    dev: Arc<CudaDevice>,
    max_shared_bytes: usize,
    max_grid_x: usize,
    max_grid_y: usize,
    max_threads: usize,
}

static RUNTIME: LazyLock<Result<Arc<Runtime>, String>> = LazyLock::new(|| {
    (|| -> Result<Arc<Runtime>> {
        let error = include_str!(concat!(env!("OUT_DIR"), "/collective.error"));
        ensure!(
            error.is_empty(),
            "collective CUDA kernel compilation failed: {error}"
        );
        let dev = CudaDevice::new(0).context("initializing collective CUDA device 0")?;
        let max_shared_bytes = dev
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?
            as usize;
        let max_grid_x =
            dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)? as usize;
        let max_grid_y =
            dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)? as usize;
        let max_threads =
            dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)? as usize;
        ensure!(
            max_threads >= 256,
            "collective CUDA reductions require 256 threads/block"
        );
        dev.load_ptx(
            Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/collective.ptx"))),
            MODULE,
            FUNCTIONS,
        )
        .context("loading collective CUDA PTX")?;
        Ok(Arc::new(Runtime {
            dev,
            max_shared_bytes,
            max_grid_x,
            max_grid_y,
            max_threads,
        }))
    })()
    .map_err(|error| format!("{error:#}"))
});

// Sharing this object keeps both bytes and reset identity alive for predictions
// even after Engine starts a different corpus. Exact equality, not a hash-only
// comparison, guards every mixture/candidate operation.
struct Corpus {
    host: Box<[u8]>,
    device: CudaSlice<u8>,
    window_bytes: usize,
}

// A fresh inference always receives fresh identities, even for equal genomes.
// Only exact device copies propagate them; they prove equality within these
// already-computed lives, never permission to reuse inference on another input.
static NEXT_ROW_ID: AtomicU64 = AtomicU64::new(1);

fn fresh_row_ids(rows: usize) -> Result<std::ops::Range<u64>> {
    let rows = u64::try_from(rows).context("prediction identity count overflow")?;
    let start = NEXT_ROW_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
            next.checked_add(rows)
        })
        .map_err(|_| anyhow!("prediction identities exhausted"))?;
    Ok(start..start + rows)
}

pub struct Predictions {
    traces: CudaSlice<f32>,
    authorities: CudaSlice<f32>,
    evolved: bool,
    corpus: Arc<Corpus>,
    rows: usize,
    row_ids: Vec<u64>,
}

impl Predictions {
    pub fn len(&self) -> usize {
        self.rows
    }
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }
    pub fn n_bytes(&self) -> usize {
        self.corpus.host.len()
    }
}

/// Final predictive state is deliberately not part of clonable/gatherable forecasts.
/// Rows retain stable node identities so lifecycle sources never assume dense IDs.
pub struct TerminalStates {
    device: CudaSlice<f32>,
    stride: usize,
    node_ids: Vec<Vec<u64>>,
    next_ids: Vec<u64>,
}

pub struct Mixture {
    predictions: Predictions,
    sums: CudaSlice<f64>,
    residuals: CudaSlice<f64>,
}

impl Mixture {
    pub fn len(&self) -> usize {
        self.predictions.len()
    }
    pub fn is_empty(&self) -> bool {
        self.predictions.is_empty()
    }
    pub fn n_bytes(&self) -> usize {
        self.predictions.n_bytes()
    }
    pub fn predictions(&self) -> &Predictions {
        &self.predictions
    }
}

/// A cached module/context with grow-only genotype and reduction staging.
/// Prediction ownership allows resident and candidate matrices to coexist;
/// callers bound candidate memory by chunking the graph slice supplied here.
pub struct Engine {
    runtime: Arc<Runtime>,
    corpus: Option<Arc<Corpus>>,
    input_host: Vec<u8>,
    inputs: Option<CudaSlice<u8>>,
    params: Option<CudaSlice<f32>>,
    sources: Option<CudaSlice<i32>>,
    logits: Option<CudaSlice<f32>>,
    logit_sources: Option<CudaSlice<i32>>,
    lives: Option<CudaSlice<i32>>,
    comparisons: Option<CudaSlice<i32>>,
    partials: Option<CudaSlice<f64>>,
    results: Option<CudaSlice<f64>>,
    hashes: Option<CudaSlice<u64>>,
    equal: Option<CudaSlice<u32>>,
    h_params: Vec<f32>,
    h_sources: Vec<i32>,
    h_logits: Vec<f32>,
    h_logit_sources: Vec<i32>,
    h_lives: Vec<i32>,
    h_comparisons: Vec<i32>,
    life_inputs: Option<CudaSlice<f32>>,
    life_states: Option<CudaSlice<f32>>,
    h_life_inputs: Vec<f32>,
}

fn grow<T: DeviceRepr + ValidAsZeroBits>(
    dev: &Arc<CudaDevice>,
    buffer: &mut Option<CudaSlice<T>>,
    count: usize,
) -> Result<()> {
    ensure!(
        count.checked_mul(std::mem::size_of::<T>()).is_some(),
        "CUDA buffer size overflow"
    );
    if buffer.as_ref().is_none_or(|buffer| buffer.len() < count) {
        *buffer = Some(
            dev.alloc_zeros(count)
                .context("allocating collective CUDA staging")?,
        );
    }
    Ok(())
}

fn compatible(a: &Predictions, b: &Predictions) -> Result<()> {
    ensure!(a.evolved == b.evolved, "collective authority modes differ");
    ensure!(
        Arc::ptr_eq(&a.corpus, &b.corpus)
            || (a.corpus.window_bytes == b.corpus.window_bytes && a.corpus.host == b.corpus.host),
        "collective predictions use different corpus bytes or life partitions"
    );
    Ok(())
}

impl Engine {
    pub fn new() -> Result<Self> {
        let runtime = RUNTIME
            .as_ref()
            .map_err(|error| anyhow!("collective CUDA unavailable: {error}"))?
            .clone();
        Ok(Self {
            runtime,
            corpus: None,
            input_host: Vec::new(),
            inputs: None,
            params: None,
            sources: None,
            logits: None,
            logit_sources: None,
            lives: None,
            comparisons: None,
            partials: None,
            results: None,
            hashes: None,
            equal: None,
            h_params: Vec::new(),
            h_sources: Vec::new(),
            h_logits: Vec::new(),
            h_logit_sources: Vec::new(),
            h_lives: Vec::new(),
            h_comparisons: Vec::new(),
            life_inputs: None,
            life_states: None,
            h_life_inputs: Vec::new(),
        })
    }

    /// Collective four-byte forecasts with prediction and authority read from the
    /// same committed state. Every life, including a short tail, starts afresh.
    pub fn predict_members(
        &mut self,
        members: &[Member],
        evolved_authority: bool,
        bytes: &[u8],
        window_bytes: usize,
    ) -> Result<Predictions> {
        self.predict_inputs(members, evolved_authority, bytes, bytes, window_bytes, 0)
    }

    /// Forecast separate scoring targets from source inputs. Source codepoints
    /// are revealed only after consuming their frozen forecasts. Every byte in
    /// `neutral_prefix_bytes` feeds neutral 0.5 for all eight ticks in each life.
    /// Parsing uses inputs; targets never affect boundaries or graph dynamics.
    pub fn predict_inputs(
        &mut self,
        members: &[Member],
        evolved_authority: bool,
        inputs: &[u8],
        targets: &[u8],
        window_bytes: usize,
        neutral_prefix_bytes: usize,
    ) -> Result<Predictions> {
        self.predict_impl(
            members,
            evolved_authority,
            inputs,
            targets,
            window_bytes,
            neutral_prefix_bytes,
            false,
        )
        .map(|(predictions, _)| predictions)
    }

    /// Borrowed multi-life scoring without terminal-state feedback or genotype copies.
    pub fn predict_borrowed(
        &mut self,
        members: &[&Member],
        evolved: bool,
        bytes: &[u8],
        window_bytes: usize,
    ) -> Result<Predictions> {
        self.predict_impl(members, evolved, bytes, bytes, window_bytes, 0, false)
            .map(|(predictions, _)| predictions)
    }

    /// One fresh predictive life per borrowed member, with all input feedback
    /// consumed after its frozen forecasts have been committed.
    pub fn predict_terminal(
        &mut self,
        members: &[&Member],
        evolved: bool,
        bytes: &[u8],
    ) -> Result<(Predictions, TerminalStates)> {
        let (predictions, terminal) =
            self.predict_impl(members, evolved, bytes, bytes, bytes.len(), 0, true)?;
        Ok((
            predictions,
            terminal.expect("capture allocates terminal state"),
        ))
    }

    pub fn download_terminal(&self, terminal: &TerminalStates) -> Result<Vec<Vec<f32>>> {
        let values = self.runtime.dev.dtoh_sync_copy(&terminal.device)?;
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "collective CUDA produced invalid terminal state"
        );
        Ok(terminal
            .node_ids
            .iter()
            .enumerate()
            .map(|(row, ids)| {
                values[row * terminal.stride..row * terminal.stride + ids.len()].to_vec()
            })
            .collect())
    }

    fn predict_impl<M: std::borrow::Borrow<Member>>(
        &mut self,
        members: &[M],
        evolved: bool,
        inputs: &[u8],
        targets: &[u8],
        window_bytes: usize,
        neutral_prefix_bytes: usize,
        capture: bool,
    ) -> Result<(Predictions, Option<TerminalStates>)> {
        let rows = members.len();
        ensure!(
            rows > 0,
            "collective prediction requires at least one graph"
        );
        ensure!(
            !targets.is_empty(),
            "collective prediction requires nonempty targets"
        );
        ensure!(
            inputs.len() == targets.len(),
            "collective input/target lengths differ"
        );
        ensure!(
            window_bytes > 0 && window_bytes <= i32::MAX as usize,
            "collective life window exceeds CUDA indexing range"
        );
        ensure!(
            neutral_prefix_bytes <= window_bytes,
            "neutral prefix exceeds life window"
        );
        ensure!(
            targets.len() <= i32::MAX as usize,
            "collective corpus exceeds CUDA indexing range"
        );
        ensure!(
            rows <= i32::MAX as usize / (2 * LOOKAHEAD_BYTES * BYTE_VALUES),
            "collective categorical heads exceed CUDA indexing range"
        );
        let windows = targets.len().div_ceil(window_bytes);
        let lives = rows
            .checked_mul(windows)
            .ok_or_else(|| anyhow!("collective life count overflow"))?;
        ensure!(
            lives <= self.runtime.max_grid_x && lives <= i32::MAX as usize / 7,
            "collective life batch exceeds CUDA indexing or grid range"
        );
        let total = members
            .iter()
            .try_fold(0usize, |sum, member| {
                sum.checked_add(member.borrow().graph.node_count())
            })
            .ok_or_else(|| anyhow!("collective node count overflow"))?;
        ensure!(
            total <= i32::MAX as usize / 6,
            "collective parameters exceed CUDA indexing range"
        );
        let longest = members
            .iter()
            .map(|member| member.borrow().graph.node_count())
            .max()
            .unwrap_or(0);
        let shared = longest
            .checked_mul(8)
            .ok_or_else(|| anyhow!("collective shared memory overflow"))?;
        let shared_total = shared
            // Padded transpose plus eight warp partials in collective.cu.
            .checked_add((32 * 9 + 8) * std::mem::size_of::<f64>())
            .ok_or_else(|| anyhow!("collective shared memory overflow"))?;
        ensure!(
            shared_total <= self.runtime.max_shared_bytes,
            "collective graph needs {shared_total} shared bytes/block, device supports {}",
            self.runtime.max_shared_bytes
        );
        let threads = BYTE_VALUES;
        ensure!(
            threads <= self.runtime.max_threads,
            "collective categorical prediction exceeds CUDA thread limit"
        );
        let n_bytes = targets.len();
        let sample_count = rows
            .checked_mul(n_bytes)
            .ok_or_else(|| anyhow!("collective sample count overflow"))?;
        let trace_count = sample_count
            .checked_mul(BYTE_VALUES)
            .filter(|&count| count.checked_mul(std::mem::size_of::<f32>()).is_some())
            .ok_or_else(|| anyhow!("collective categorical trace size overflow"))?;
        self.h_params.clear();
        self.h_sources.clear();
        self.h_logits.clear();
        self.h_logit_sources.clear();
        self.h_lives.clear();
        for (row, member) in members.iter().enumerate() {
            let member = member.borrow();
            let graph = &member.graph;
            member.validate(i32::MAX as usize)?;
            let head_start = self.h_logit_sources.len() as i32;
            let indices: std::collections::HashMap<_, _> = graph
                .nodes
                .iter()
                .enumerate()
                .map(|(index, node)| (node.id, index as i32))
                .collect();
            for logit in &member.logits {
                self.h_logits.extend_from_slice(&[logit.weight, logit.bias]);
                self.h_logit_sources
                    .push(*indices.get(&logit.source).unwrap_or(&-3));
            }
            let authority = *indices.get(&member.authority).unwrap_or(&-3);
            let start = (self.h_params.len() / 6) as i32;
            for life in 0..windows {
                let offset = life * window_bytes;
                self.h_lives.extend_from_slice(&[
                    start,
                    graph.node_count() as i32,
                    head_start,
                    offset as i32,
                    window_bytes.min(targets.len() - offset) as i32,
                    row as i32,
                    authority,
                ]);
            }
            for node in &graph.nodes {
                self.h_params.extend_from_slice(&node.q);
                self.h_params
                    .extend_from_slice(&[node.lambda, node.initial]);
                // Source ABI shared with graph_common.cuh; Graph::output is not
                // part of the collective readout and must not be validated here.
                self.h_sources
                    .extend_from_slice(&node.sources.map(|source| match source {
                        Source::Node(id) => *indices.get(&id).unwrap_or(&-3),
                        Source::PreviousInput => -1,
                        Source::Zero => -2,
                        Source::Half => -3,
                        Source::One => -4,
                    }));
            }
        }
        let dev = &self.runtime.dev;
        grow(dev, &mut self.params, total * 6)?;
        grow(dev, &mut self.sources, total * 2)?;
        grow(dev, &mut self.logits, self.h_logits.len())?;
        grow(dev, &mut self.logit_sources, self.h_logit_sources.len())?;
        grow(dev, &mut self.lives, lives * 7)?;
        dev.htod_sync_copy_into(
            &self.h_params,
            &mut self.params.as_mut().unwrap().slice_mut(..total * 6),
        )?;
        dev.htod_sync_copy_into(
            &self.h_sources,
            &mut self.sources.as_mut().unwrap().slice_mut(..total * 2),
        )?;
        dev.htod_sync_copy_into(
            &self.h_logits,
            &mut self
                .logits
                .as_mut()
                .unwrap()
                .slice_mut(..self.h_logits.len()),
        )?;
        dev.htod_sync_copy_into(
            &self.h_logit_sources,
            &mut self
                .logit_sources
                .as_mut()
                .unwrap()
                .slice_mut(..self.h_logit_sources.len()),
        )?;
        dev.htod_sync_copy_into(
            &self.h_lives,
            &mut self.lives.as_mut().unwrap().slice_mut(..lives * 7),
        )?;
        if self
            .corpus
            .as_ref()
            .is_none_or(|corpus| corpus.window_bytes != window_bytes || &*corpus.host != targets)
        {
            self.corpus = Some(Arc::new(Corpus {
                host: targets.into(),
                device: dev.htod_sync_copy(targets)?,
                window_bytes,
            }));
        }
        let corpus = self.corpus.as_ref().unwrap().clone();
        // Ordinary prediction shares the scoring corpus allocation. Diagnostic
        // inputs are independently cached and can never overwrite target bytes.
        if inputs != targets && (self.inputs.is_none() || self.input_host != inputs) {
            grow(dev, &mut self.inputs, inputs.len())?;
            dev.htod_sync_copy_into(
                inputs,
                &mut self.inputs.as_mut().unwrap().slice_mut(..inputs.len()),
            )?;
            self.input_host.clear();
            self.input_host.extend_from_slice(inputs);
        }
        let device_inputs = if inputs == targets {
            &corpus.device
        } else {
            self.inputs.as_ref().unwrap()
        };
        let mut traces =
            unsafe { dev.alloc::<f32>(trace_count) }.context("allocating categorical traces")?;
        let mut authorities =
            unsafe { dev.alloc::<f32>(sample_count) }.context("allocating authority traces")?;
        // Noncapture reuses staging as a dummy pointer and never touches it.
        let mut terminal_device = if capture {
            let count = rows
                .checked_mul(longest)
                .filter(|&count| count.checked_mul(std::mem::size_of::<f32>()).is_some())
                .ok_or_else(|| anyhow!("terminal state size overflow"))?;
            Some(dev.alloc_zeros::<f32>(count)?)
        } else {
            grow(dev, &mut self.life_states, 1)?;
            None
        };
        let function = dev
            .get_func(MODULE, "collective_predict")
            .ok_or_else(|| anyhow!("missing collective predict kernel"))?;
        unsafe {
            function.launch(
                LaunchConfig {
                    grid_dim: (lives as u32, 1, 1),
                    block_dim: (threads as u32, 1, 1),
                    shared_mem_bytes: shared as u32,
                },
                (
                    self.params.as_ref().unwrap(),
                    self.sources.as_ref().unwrap(),
                    self.lives.as_ref().unwrap(),
                    self.logits.as_ref().unwrap(),
                    self.logit_sources.as_ref().unwrap(),
                    device_inputs,
                    &mut traces,
                    &mut authorities,
                    n_bytes as u64,
                    neutral_prefix_bytes as u64,
                    evolved as i32,
                    DEFAULT_EPS,
                    terminal_device
                        .as_mut()
                        .unwrap_or_else(|| self.life_states.as_mut().unwrap()),
                    longest as u64,
                    capture as i32,
                ),
            )
        }
        .context("launching collective graph predictions")?;
        let terminal = capture.then(|| TerminalStates {
            device: terminal_device.expect("capture allocates terminal state"),
            stride: longest,
            node_ids: members
                .iter()
                .map(|m| m.borrow().graph.nodes.iter().map(|node| node.id).collect())
                .collect(),
            next_ids: members.iter().map(|m| m.borrow().graph.next_id).collect(),
        });
        Ok((
            Predictions {
                traces,
                authorities,
                evolved,
                corpus,
                rows,
                row_ids: fresh_row_ids(rows)?.collect(),
            },
            terminal,
        ))
    }

    /// CUDA-only recurrent lifecycle tick and action decoding. Uncaptured predictor
    /// sources are neutral; callers validate their full ecological genomes.
    pub fn life_actions(
        &mut self,
        lifes: &[&LifeGenome],
        states: &[&[f32]],
        sensors: &[[f32; SENSOR_COUNT]],
        terminal: Option<&TerminalStates>,
        body_rows: &[Option<usize>],
    ) -> Result<Vec<LifeOutput>> {
        let rows = lifes.len();
        ensure!(
            states.len() == rows && sensors.len() == rows && body_rows.len() == rows,
            "lifecycle input row counts differ"
        );
        ensure!(
            rows <= self.runtime.max_grid_x && rows <= i32::MAX as usize / (6 * MAX_LIFE_NODES),
            "lifecycle batch exceeds CUDA indexing or grid range"
        );
        ensure!(
            MAX_LIFE_NODES == 32
                && SENSOR_COUNT == 6
                && CONTROL_COUNT == 7
                && MAX_LIFE_NODES <= self.runtime.max_threads
                && 2 * MAX_LIFE_NODES * std::mem::size_of::<f32>() <= self.runtime.max_shared_bytes,
            "lifecycle CUDA ABI or launch limits differ"
        );
        if rows == 0 {
            return Ok(Vec::new());
        }
        self.h_params.clear();
        self.h_sources.clear();
        self.h_logits.clear();
        self.h_logit_sources.clear();
        self.h_lives.clear();
        self.h_life_inputs.clear();
        for (row, life) in lifes.iter().enumerate() {
            life.validate_without_predictor()?;
            ensure!(
                states[row].len() == life.nodes.len()
                    && states[row].iter().all(|x| x.is_finite())
                    && sensors[row]
                        .iter()
                        .all(|x| x.is_finite() && (0.0..=1.0).contains(x)),
                "invalid lifecycle state shape or nonfinite/out-of-range observation"
            );
            let body = if let Some(index) = body_rows[row] {
                let terminal = terminal
                    .ok_or_else(|| anyhow!("mapped lifecycle row requires terminal states"))?;
                ensure!(
                    index < terminal.node_ids.len() && index <= i32::MAX as usize,
                    "lifecycle terminal row out of range"
                );
                Some((index, terminal))
            } else {
                None
            };
            let indices: std::collections::HashMap<_, _> = life
                .nodes
                .iter()
                .enumerate()
                .map(|(index, node)| (node.id, index as i32))
                .collect();
            let predictor_indices: std::collections::HashMap<_, _> = body
                .into_iter()
                .flat_map(|(index, terminal)| terminal.node_ids[index].iter().enumerate())
                .map(|(index, &id)| (id, index))
                .collect();
            let resolve = |source: LifeSource| -> Result<i32> {
                Ok(match source {
                    LifeSource::Node(id) => *indices.get(&id).unwrap_or(&-3),
                    LifeSource::Predictor(id) => {
                        if let Some((row, terminal)) = body {
                            ensure!(
                                id < terminal.next_ids[row],
                                "lifecycle predictor ID was never allocated"
                            );
                            match predictor_indices.get(&id) {
                                Some(&index) => {
                                    i32::try_from(index.checked_add(MAX_LIFE_NODES).ok_or_else(
                                        || anyhow!("lifecycle predictor index overflow"),
                                    )?)
                                    .context("lifecycle predictor exceeds CUDA indexing range")?
                                }
                                None => -3,
                            }
                        } else {
                            -3
                        }
                    }
                    LifeSource::Sensor(sensor) => -5 - sensor.index() as i32,
                    LifeSource::Zero => -2,
                    LifeSource::Half => -3,
                    LifeSource::One => -4,
                })
            };
            for node in &life.nodes {
                self.h_params.extend_from_slice(&node.q);
                self.h_params
                    .extend_from_slice(&[node.lambda, node.initial]);
                self.h_sources
                    .extend_from_slice(&[resolve(node.sources[0])?, resolve(node.sources[1])?]);
            }
            self.h_params.resize((row + 1) * MAX_LIFE_NODES * 6, 0.0);
            self.h_sources.resize((row + 1) * MAX_LIFE_NODES * 2, -3);
            for head in &life.heads {
                self.h_logits.extend_from_slice(&[head.weight, head.bias]);
                self.h_logit_sources.push(resolve(head.source)?);
            }
            self.h_lives.extend_from_slice(&[
                life.nodes.len() as i32,
                body.map_or(-1, |(index, _)| index as i32),
            ]);
            self.h_life_inputs.extend_from_slice(states[row]);
            self.h_life_inputs
                .resize(row * (MAX_LIFE_NODES + SENSOR_COUNT) + MAX_LIFE_NODES, 0.5);
            self.h_life_inputs.extend_from_slice(&sensors[row]);
        }
        let dev = &self.runtime.dev;
        grow(dev, &mut self.params, self.h_params.len())?;
        grow(dev, &mut self.sources, self.h_sources.len())?;
        grow(dev, &mut self.logits, self.h_logits.len())?;
        grow(dev, &mut self.logit_sources, self.h_logit_sources.len())?;
        grow(dev, &mut self.lives, self.h_lives.len())?;
        grow(dev, &mut self.life_inputs, self.h_life_inputs.len())?;
        grow(dev, &mut self.life_states, rows * MAX_LIFE_NODES)?;
        grow(dev, &mut self.results, rows * CONTROL_COUNT)?;
        dev.htod_sync_copy_into(
            &self.h_params,
            &mut self
                .params
                .as_mut()
                .unwrap()
                .slice_mut(..self.h_params.len()),
        )?;
        dev.htod_sync_copy_into(
            &self.h_sources,
            &mut self
                .sources
                .as_mut()
                .unwrap()
                .slice_mut(..self.h_sources.len()),
        )?;
        dev.htod_sync_copy_into(
            &self.h_logits,
            &mut self
                .logits
                .as_mut()
                .unwrap()
                .slice_mut(..self.h_logits.len()),
        )?;
        dev.htod_sync_copy_into(
            &self.h_logit_sources,
            &mut self
                .logit_sources
                .as_mut()
                .unwrap()
                .slice_mut(..self.h_logit_sources.len()),
        )?;
        dev.htod_sync_copy_into(
            &self.h_lives,
            &mut self.lives.as_mut().unwrap().slice_mut(..self.h_lives.len()),
        )?;
        dev.htod_sync_copy_into(
            &self.h_life_inputs,
            &mut self
                .life_inputs
                .as_mut()
                .unwrap()
                .slice_mut(..self.h_life_inputs.len()),
        )?;
        let function = dev
            .get_func(MODULE, "collective_life")
            .ok_or_else(|| anyhow!("missing collective lifecycle kernel"))?;
        unsafe {
            function.launch(
                LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (MAX_LIFE_NODES as u32, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    self.params.as_ref().unwrap(),
                    self.sources.as_ref().unwrap(),
                    self.logits.as_ref().unwrap(),
                    self.logit_sources.as_ref().unwrap(),
                    self.lives.as_ref().unwrap(),
                    self.life_inputs.as_ref().unwrap(),
                    terminal.map_or(self.life_inputs.as_ref().unwrap(), |t| &t.device),
                    terminal.map_or(0, |t| t.stride as u64),
                    self.life_states.as_mut().unwrap(),
                    self.results.as_mut().unwrap(),
                ),
            )
        }
        .context("executing recurrent lifecycle controllers")?;
        let next = dev.dtoh_sync_copy(
            &self
                .life_states
                .as_ref()
                .unwrap()
                .slice(..rows * MAX_LIFE_NODES),
        )?;
        let actions =
            dev.dtoh_sync_copy(&self.results.as_ref().unwrap().slice(..rows * CONTROL_COUNT))?;
        (0..rows)
            .map(|row| {
                let state = next
                    [row * MAX_LIFE_NODES..row * MAX_LIFE_NODES + lifes[row].nodes.len()]
                    .to_vec();
                ensure!(
                    state.iter().all(|x| x.is_finite()),
                    "CUDA lifecycle produced invalid recurrent state"
                );
                let actions = LifeActions::from_values(
                    actions[row * CONTROL_COUNT..(row + 1) * CONTROL_COUNT]
                        .try_into()
                        .unwrap(),
                );
                actions.validate()?;
                Ok(LifeOutput { state, actions })
            })
            .collect()
    }

    /// Full-context per-row loss without this voter minus guild loss, in bpb.
    /// Empty/abstaining leave-one-out guilds predict uniform8. Not additive.
    pub fn predictive_advantages(&mut self, mixture: &Mixture) -> Result<Vec<f64>> {
        let predictions = &mixture.predictions;
        let (tiles, launch) = self.prepare_reduction(predictions.n_bytes(), predictions.len())?;
        let function = self
            .runtime
            .dev
            .get_func(MODULE, "collective_advantages")
            .ok_or_else(|| anyhow!("missing collective advantage kernel"))?;
        unsafe {
            function.launch(
                launch,
                (
                    &predictions.traces,
                    &predictions.authorities,
                    &mixture.sums,
                    &mixture.residuals,
                    &predictions.corpus.device,
                    self.partials.as_mut().unwrap(),
                    predictions.n_bytes() as u64,
                    predictions.len() as i32,
                ),
            )
        }
        .context("scoring collective predictive advantages")?;
        self.finish_reduction(tiles, predictions.len(), predictions.n_bytes())
    }

    fn byte_launch(&self, n_bytes: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (
                n_bytes
                    .div_ceil(256)
                    .min(self.runtime.max_grid_x)
                    .min(65535) as u32,
                1,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    pub fn mixture(&mut self, predictions: Predictions) -> Result<Mixture> {
        ensure!(
            !predictions.is_empty(),
            "collective mixture requires resident rows"
        );
        let n_bytes = predictions.n_bytes();
        let count = n_bytes
            .checked_mul(3)
            .filter(|&count| count.checked_mul(8).is_some())
            .ok_or_else(|| anyhow!("collective sum size overflow"))?;
        let sums = unsafe { self.runtime.dev.alloc::<f64>(count) }?;
        let residual_count = n_bytes
            .checked_mul(2)
            .and_then(|count| count.checked_mul(predictions.rows))
            .filter(|&count| count.checked_mul(8).is_some())
            .ok_or_else(|| anyhow!("collective residual size overflow"))?;
        let residuals = unsafe { self.runtime.dev.alloc::<f64>(residual_count) }?;
        let mut mixture = Mixture {
            predictions,
            sums,
            residuals,
        };
        self.rebuild(&mut mixture)?;
        Ok(mixture)
    }

    fn rebuild(&self, mixture: &mut Mixture) -> Result<()> {
        let predictions = &mixture.predictions;
        let function = self
            .runtime
            .dev
            .get_func(MODULE, "collective_sum")
            .ok_or_else(|| anyhow!("missing collective sum kernel"))?;
        unsafe {
            function.launch(
                self.byte_launch(predictions.n_bytes()),
                (
                    &predictions.traces,
                    &predictions.authorities,
                    &predictions.corpus.device,
                    &mut mixture.sums,
                    &mut mixture.residuals,
                    predictions.n_bytes() as u64,
                    predictions.rows as i32,
                ),
            )
        }
        .context("forming collective weighted mixture")
    }

    fn prepare_reduction(&mut self, n_bytes: usize, rows: usize) -> Result<(usize, LaunchConfig)> {
        let tiles = n_bytes.div_ceil(1024);
        ensure!(
            rows > 0 && rows <= self.runtime.max_grid_y && rows <= self.runtime.max_grid_x,
            "collective reduction rows exceed CUDA grid range"
        );
        ensure!(
            tiles <= self.runtime.max_grid_x,
            "collective reduction tiles exceed CUDA grid range"
        );
        let count = rows
            .checked_mul(tiles)
            .ok_or_else(|| anyhow!("collective reduction size overflow"))?;
        grow(&self.runtime.dev, &mut self.partials, count)?;
        grow(&self.runtime.dev, &mut self.results, rows)?;
        Ok((
            tiles,
            LaunchConfig {
                grid_dim: (tiles as u32, rows as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
        ))
    }

    fn finish_reduction(&mut self, tiles: usize, rows: usize, n_bytes: usize) -> Result<Vec<f64>> {
        let dev = &self.runtime.dev;
        let function = dev
            .get_func(MODULE, "collective_reduce")
            .ok_or_else(|| anyhow!("missing collective reduction kernel"))?;
        unsafe {
            function.launch(
                LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    self.partials.as_ref().unwrap(),
                    self.results.as_mut().unwrap(),
                    tiles as u64,
                    n_bytes as u64,
                ),
            )
        }
        .context("reducing collective byte-normalized scores")?;
        let values = dev.dtoh_sync_copy(&self.results.as_ref().unwrap().slice(..rows))?;
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "collective CUDA produced nonfinite probability or score"
        );
        Ok(values)
    }

    /// Exact byte-normalized log-likelihood improvement for each replacement.
    /// One victim per candidate row; candidates never modify the supplied mix.
    pub fn gains(
        &mut self,
        mixture: &Mixture,
        candidates: &Predictions,
        victims: &[usize],
    ) -> Result<Vec<f64>> {
        ensure!(
            victims.len() == candidates.len(),
            "collective gain needs one victim per candidate"
        );
        self.gains_impl(mixture, candidates, None, victims)
    }

    /// Score arbitrary candidate/victim pairs without repeating graph inference.
    pub fn gains_for(
        &mut self,
        mixture: &Mixture,
        candidates: &Predictions,
        candidate_indices: &[usize],
        victims: &[usize],
    ) -> Result<Vec<f64>> {
        ensure!(
            candidate_indices.len() == victims.len(),
            "collective comparison index counts differ"
        );
        ensure!(
            candidate_indices.iter().all(|&row| row < candidates.len()),
            "collective candidate row out of range"
        );
        self.gains_impl(mixture, candidates, Some(candidate_indices), victims)
    }

    fn gains_impl(
        &mut self,
        mixture: &Mixture,
        candidates: &Predictions,
        candidate_indices: Option<&[usize]>,
        victims: &[usize],
    ) -> Result<Vec<f64>> {
        compatible(&mixture.predictions, candidates)?;
        ensure!(
            victims.iter().all(|&slot| slot < mixture.len()),
            "collective victim slot out of range"
        );
        if victims.is_empty() {
            return Ok(Vec::new());
        }
        let (tiles, launch) = self.prepare_reduction(candidates.n_bytes(), victims.len())?;
        self.h_comparisons.clear();
        for (row, &slot) in victims.iter().enumerate() {
            self.h_comparisons.extend_from_slice(&[
                candidate_indices.map_or(row, |indices| indices[row]) as i32,
                slot as i32,
            ]);
        }
        let dev = &self.runtime.dev;
        grow(dev, &mut self.comparisons, self.h_comparisons.len())?;
        dev.htod_sync_copy_into(
            &self.h_comparisons,
            &mut self
                .comparisons
                .as_mut()
                .unwrap()
                .slice_mut(..self.h_comparisons.len()),
        )?;
        let function = dev
            .get_func(MODULE, "collective_gains")
            .ok_or_else(|| anyhow!("missing collective gain kernel"))?;
        unsafe {
            function.launch(
                launch,
                (
                    &mixture.predictions.traces,
                    &mixture.predictions.authorities,
                    &mixture.sums,
                    &mixture.residuals,
                    &candidates.traces,
                    &candidates.authorities,
                    &candidates.corpus.device,
                    self.comparisons.as_ref().unwrap(),
                    self.partials.as_mut().unwrap(),
                    candidates.n_bytes() as u64,
                    mixture.len() as i32,
                    candidates.evolved as i32,
                ),
            )
        }
        .context("scoring exact collective replacement gains")?;
        self.finish_reduction(tiles, victims.len(), candidates.n_bytes())
    }

    /// Copy both readouts, then rebuild sums without accumulating subtraction error.
    pub fn replace(
        &mut self,
        mixture: &mut Mixture,
        slot: usize,
        candidates: &Predictions,
        candidate: usize,
    ) -> Result<()> {
        compatible(&mixture.predictions, candidates)?;
        ensure!(
            slot < mixture.len(),
            "collective replacement slot out of range"
        );
        ensure!(
            candidate < candidates.len(),
            "collective candidate row out of range"
        );
        self.copy_rows(candidates, &[candidate], &mut mixture.predictions, slot)?;
        self.rebuild(mixture)
    }

    pub fn loss(&mut self, mixture: &Mixture) -> Result<f64> {
        self.loss_range(mixture, 0, mixture.predictions.corpus.window_bytes)
    }

    /// Score [start_byte, end_byte) within every life. A short final life
    /// contributes only its actual included bytes, not an equal-window average.
    pub fn loss_range(
        &mut self,
        mixture: &Mixture,
        start_byte: usize,
        end_byte: usize,
    ) -> Result<f64> {
        let predictions = &mixture.predictions;
        let window = predictions.corpus.window_bytes;
        ensure!(
            start_byte < end_byte && end_byte <= window,
            "invalid collective per-life score range"
        );
        let full = predictions.n_bytes() / window;
        let remainder = predictions.n_bytes() % window;
        let scored =
            full * (end_byte - start_byte) + remainder.min(end_byte).saturating_sub(start_byte);
        ensure!(scored > 0, "collective score range includes no bytes");
        let (tiles, launch) = self.prepare_reduction(predictions.n_bytes(), 1)?;
        let function = self
            .runtime
            .dev
            .get_func(MODULE, "collective_losses")
            .ok_or_else(|| anyhow!("missing collective loss kernel"))?;
        unsafe {
            function.launch(
                launch,
                (
                    &predictions.traces,
                    &mixture.sums,
                    &predictions.corpus.device,
                    self.partials.as_mut().unwrap(),
                    predictions.n_bytes() as u64,
                    0i32,
                    window as u64,
                    start_byte as u64,
                    end_byte as u64,
                ),
            )
        }
        .context("scoring collective mixture loss")?;
        Ok(self.finish_reduction(tiles, 1, scored)?[0])
    }

    pub fn individual_losses(&mut self, predictions: &Predictions) -> Result<Vec<f64>> {
        if predictions.is_empty() {
            return Ok(Vec::new());
        }
        let (tiles, launch) = self.prepare_reduction(predictions.n_bytes(), predictions.len())?;
        let function = self
            .runtime
            .dev
            .get_func(MODULE, "collective_losses")
            .ok_or_else(|| anyhow!("missing collective individual loss kernel"))?;
        unsafe {
            function.launch(
                launch,
                (
                    &predictions.traces,
                    self.results.as_ref().unwrap(),
                    &predictions.corpus.device,
                    self.partials.as_mut().unwrap(),
                    predictions.n_bytes() as u64,
                    1i32,
                    predictions.corpus.window_bytes as u64,
                    0u64,
                    predictions.corpus.window_bytes as u64,
                ),
            )
        }
        .context("scoring individual graph losses")?;
        self.finish_reduction(tiles, predictions.len(), predictions.n_bytes())
    }

    /// Device-to-device copies only; graph dynamics are not evaluated again.
    pub fn clone_predictions(&self, predictions: &Predictions) -> Result<Predictions> {
        Ok(Predictions {
            traces: predictions.traces.try_clone()?,
            authorities: predictions.authorities.try_clone()?,
            evolved: predictions.evolved,
            corpus: predictions.corpus.clone(),
            rows: predictions.rows,
            row_ids: predictions.row_ids.clone(),
        })
    }

    pub fn snapshot(&self, mixture: &Mixture) -> Result<Predictions> {
        self.clone_predictions(&mixture.predictions)
    }

    fn allocate_like(&self, source: &Predictions, rows: usize) -> Result<Predictions> {
        ensure!(
            rows <= i32::MAX as usize,
            "collective row count exceeds CUDA indexing range"
        );
        let samples = rows
            .checked_mul(source.n_bytes())
            .ok_or_else(|| anyhow!("collective sample count overflow"))?;
        let count = samples
            .checked_mul(BYTE_VALUES)
            .filter(|&count| count.checked_mul(std::mem::size_of::<f32>()).is_some())
            .ok_or_else(|| anyhow!("collective categorical trace size overflow"))?;
        Ok(Predictions {
            traces: unsafe { self.runtime.dev.alloc::<f32>(count) }?,
            authorities: unsafe { self.runtime.dev.alloc::<f32>(samples) }?,
            evolved: source.evolved,
            corpus: source.corpus.clone(),
            rows,
            row_ids: fresh_row_ids(rows)?.collect(),
        })
    }

    fn copy_rows(
        &mut self,
        source: &Predictions,
        rows: &[usize],
        dest: &mut Predictions,
        dest_row: usize,
    ) -> Result<()> {
        compatible(source, dest)?;
        ensure!(
            rows.iter().all(|&row| row < source.rows),
            "collective gather row out of range"
        );
        ensure!(
            dest_row <= dest.rows && rows.len() <= dest.rows - dest_row,
            "collective copy destination out of range"
        );
        if rows.is_empty() {
            return Ok(());
        }
        // A failed/partial device copy must not leave a stale equality proof.
        for (id, fresh) in dest.row_ids[dest_row..dest_row + rows.len()]
            .iter_mut()
            .zip(fresh_row_ids(rows.len())?)
        {
            *id = fresh;
        }
        // Single-row replacements and contiguous snapshots need no index upload
        // or gather kernel. Keep arbitrary/repeated row maps on the gather path.
        if rows.windows(2).all(|pair| pair[1] == pair[0] + 1) {
            let samples = rows.len() * source.n_bytes();
            let start = rows[0] * source.n_bytes();
            let dest_start = dest_row * source.n_bytes();
            self.runtime.dev.dtod_copy(
                &source
                    .traces
                    .slice(start * BYTE_VALUES..(start + samples) * BYTE_VALUES),
                &mut dest
                    .traces
                    .slice_mut(dest_start * BYTE_VALUES..(dest_start + samples) * BYTE_VALUES),
            )?;
            self.runtime.dev.dtod_copy(
                &source.authorities.slice(start..start + samples),
                &mut dest.authorities.slice_mut(dest_start..dest_start + samples),
            )?;
            dest.row_ids[dest_row..dest_row + rows.len()]
                .copy_from_slice(&source.row_ids[rows[0]..rows[0] + rows.len()]);
            return Ok(());
        }
        self.h_comparisons.clear();
        self.h_comparisons
            .extend(rows.iter().map(|&row| row as i32));
        let dev = &self.runtime.dev;
        grow(dev, &mut self.comparisons, rows.len())?;
        dev.htod_sync_copy_into(
            &self.h_comparisons,
            &mut self.comparisons.as_mut().unwrap().slice_mut(..rows.len()),
        )?;
        let count = rows.len() * source.n_bytes();
        let function = dev
            .get_func(MODULE, "collective_gather")
            .ok_or_else(|| anyhow!("missing collective gather kernel"))?;
        unsafe {
            function.launch(
                self.byte_launch(count * BYTE_VALUES),
                (
                    &source.traces,
                    &source.authorities,
                    &mut dest.traces,
                    &mut dest.authorities,
                    self.comparisons.as_ref().unwrap(),
                    source.n_bytes() as u64,
                    count as u64,
                    (dest_row * source.n_bytes()) as u64,
                ),
            )
        }
        .context("gathering cached collective rows")?;
        for (to, &from) in dest.row_ids[dest_row..dest_row + rows.len()]
            .iter_mut()
            .zip(rows)
        {
            *to = source.row_ids[from];
        }
        Ok(())
    }

    pub fn gather(&mut self, predictions: &Predictions, rows: &[usize]) -> Result<Predictions> {
        ensure!(
            rows.iter().all(|&row| row < predictions.rows),
            "collective gather row out of range"
        );
        let mut gathered = self.allocate_like(predictions, rows.len())?;
        self.copy_rows(predictions, rows, &mut gathered, 0)?;
        Ok(gathered)
    }

    pub fn concatenate(&mut self, batches: &[&Predictions]) -> Result<Predictions> {
        let first = batches
            .first()
            .ok_or_else(|| anyhow!("collective concatenate needs a batch"))?;
        let mut rows = 0usize;
        for batch in batches {
            compatible(first, batch)?;
            rows = rows
                .checked_add(batch.rows)
                .ok_or_else(|| anyhow!("collective row count overflow"))?;
        }
        let mut combined = self.allocate_like(first, rows)?;
        let mut offset = 0;
        for batch in batches {
            let count = batch.traces.len();
            if count > 0 {
                self.runtime.dev.dtod_copy(
                    &batch.traces,
                    &mut combined.traces.slice_mut(offset..offset + count),
                )?;
                self.runtime.dev.dtod_copy(
                    &batch.authorities,
                    &mut combined
                        .authorities
                        .slice_mut(offset / BYTE_VALUES..(offset + count) / BYTE_VALUES),
                )?;
                let first_row = offset / (first.n_bytes() * BYTE_VALUES);
                combined.row_ids[first_row..first_row + batch.rows].copy_from_slice(&batch.row_ids);
                offset += count;
            }
        }
        Ok(combined)
    }

    pub fn fingerprints(&mut self, predictions: &Predictions) -> Result<Vec<[u64; 2]>> {
        if predictions.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(
            predictions.rows <= self.runtime.max_grid_x,
            "collective fingerprint rows exceed CUDA grid range"
        );
        let count = predictions
            .rows
            .checked_mul(2)
            .ok_or_else(|| anyhow!("collective hash count overflow"))?;
        grow(&self.runtime.dev, &mut self.hashes, count)?;
        let function = self
            .runtime
            .dev
            .get_func(MODULE, "collective_fingerprints")
            .ok_or_else(|| anyhow!("missing collective fingerprint kernel"))?;
        unsafe {
            function.launch(
                LaunchConfig {
                    grid_dim: (predictions.rows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    &predictions.traces,
                    &predictions.authorities,
                    self.hashes.as_mut().unwrap(),
                    predictions.n_bytes() as u64,
                ),
            )
        }
        .context("fingerprinting collective rows")?;
        let hashes = self
            .runtime
            .dev
            .dtoh_sync_copy(&self.hashes.as_ref().unwrap().slice(..count))?;
        Ok(hashes
            .chunks_exact(2)
            .map(|pair| [pair[0], pair[1]])
            .collect())
    }

    /// Exact authority and full active categorical-vector equality.
    /// Abstaining private distributions have no observable mixture effect.
    pub fn equal_rows(
        &mut self,
        a: &Predictions,
        b: &Predictions,
        left: &[usize],
        right: &[usize],
    ) -> Result<Vec<bool>> {
        compatible(a, b)?;
        ensure!(
            left.len() == right.len(),
            "collective equality index counts differ"
        );
        ensure!(
            left.iter().all(|&row| row < a.rows) && right.iter().all(|&row| row < b.rows),
            "collective equality row out of range"
        );
        if left.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(
            left.len() <= self.runtime.max_grid_x,
            "collective equality rows exceed CUDA grid range"
        );
        let mut equal = vec![true; left.len()];
        self.h_comparisons.clear();
        let mut pending = Vec::new();
        for (index, (&l, &r)) in left.iter().zip(right).enumerate() {
            if a.row_ids[l] != b.row_ids[r] {
                self.h_comparisons.extend_from_slice(&[l as i32, r as i32]);
                pending.push(index);
            }
        }
        if pending.is_empty() {
            return Ok(equal);
        }
        let count = self.h_comparisons.len();
        let dev = &self.runtime.dev;
        grow(dev, &mut self.comparisons, count)?;
        grow(dev, &mut self.equal, pending.len())?;
        dev.htod_sync_copy_into(
            &self.h_comparisons,
            &mut self.comparisons.as_mut().unwrap().slice_mut(..count),
        )?;
        let function = dev
            .get_func(MODULE, "collective_equal")
            .ok_or_else(|| anyhow!("missing collective equality kernel"))?;
        unsafe {
            function.launch(
                LaunchConfig {
                    grid_dim: (pending.len() as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    &a.traces,
                    &a.authorities,
                    &b.traces,
                    &b.authorities,
                    self.comparisons.as_ref().unwrap(),
                    self.equal.as_mut().unwrap(),
                    a.n_bytes() as u64,
                ),
            )
        }
        .context("comparing collective rows exactly")?;
        let values = dev.dtoh_sync_copy(&self.equal.as_ref().unwrap().slice(..pending.len()))?;
        for (index, value) in pending.into_iter().zip(values) {
            equal[index] = value != 0;
        }
        Ok(equal)
    }

    /// Download full categorical probabilities in f32 [row][byte][256] order.
    pub fn download_predictions(&self, predictions: &Predictions) -> Result<Vec<f32>> {
        self.runtime
            .dev
            .dtoh_sync_copy(&predictions.traces)
            .context("downloading collective prediction fixture")
    }

    /// Download frozen f32 [row][byte] authority (one in uniform mode).
    pub fn download_authorities(&self, predictions: &Predictions) -> Result<Vec<f32>> {
        self.runtime
            .dev
            .dtoh_sync_copy(&predictions.authorities)
            .context("downloading collective authority fixture")
    }

    /// Download per-byte weighted observed-target numerators, before normalization.
    pub fn download_sums(&self, mixture: &Mixture) -> Result<Vec<f64>> {
        self.runtime
            .dev
            .dtoh_sync_copy(&mixture.sums.slice(..mixture.predictions.n_bytes()))
            .context("downloading collective mixture fixture")
    }

    /// Download per-byte total authority, before normalization.
    pub fn download_authority_sums(&self, mixture: &Mixture) -> Result<Vec<f64>> {
        self.runtime
            .dev
            .dtoh_sync_copy(&mixture.sums.slice(mixture.n_bytes()..2 * mixture.n_bytes()))
            .context("downloading collective total-authority fixture")
    }
}
