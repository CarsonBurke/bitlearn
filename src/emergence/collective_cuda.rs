//! Device-resident arithmetic mixtures of causal production graph predictions.
//!
//! Traces are row-major raw f32 p(1), one row per graph and eight entries per
//! byte. Each life resets graph state and previous input, including a short
//! final life. Mixture sums are f64 sums of clipped *observed-target*
//! probabilities, never logits. Only final per-row scalar reductions cross
//! back to the CPU during normal execution.

use std::sync::{Arc, LazyLock};

use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{
    sys::CUdevice_attribute, CudaDevice, CudaSlice, DeviceRepr, DeviceSlice, LaunchAsync,
    LaunchConfig, ValidAsZeroBits,
};
use cudarc::nvrtc::Ptx;

use super::graph::{resolve, Graph};
use crate::config::DEFAULT_EPS;

const MODULE: &str = "bitlearn_collective";
const FUNCTIONS: &[&str] = &[
    "collective_predict",
    "collective_sum",
    "collective_gains",
    "collective_losses",
    "collective_reduce",
    "collective_replace",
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

pub struct Predictions {
    traces: CudaSlice<f32>,
    corpus: Arc<Corpus>,
    rows: usize,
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
    fn n_bits(&self) -> usize {
        self.n_bytes() * 8
    }
}

pub struct Mixture {
    predictions: Predictions,
    sums: CudaSlice<f64>,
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
}

/// A cached module/context with grow-only genotype and reduction staging.
/// Prediction ownership allows resident and candidate matrices to coexist;
/// callers bound candidate memory by chunking the graph slice supplied here.
pub struct Engine {
    runtime: Arc<Runtime>,
    corpus: Option<Arc<Corpus>>,
    params: Option<CudaSlice<f32>>,
    sources: Option<CudaSlice<i32>>,
    lives: Option<CudaSlice<i32>>,
    comparisons: Option<CudaSlice<i32>>,
    partials: Option<CudaSlice<f64>>,
    results: Option<CudaSlice<f64>>,
    h_params: Vec<f32>,
    h_sources: Vec<i32>,
    h_lives: Vec<i32>,
    h_comparisons: Vec<i32>,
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
            params: None,
            sources: None,
            lives: None,
            comparisons: None,
            partials: None,
            results: None,
            h_params: Vec::new(),
            h_sources: Vec::new(),
            h_lives: Vec::new(),
            h_comparisons: Vec::new(),
        })
    }

    pub fn predict(
        &mut self,
        graphs: &[Graph],
        bytes: &[u8],
        window_bytes: usize,
    ) -> Result<Predictions> {
        ensure!(
            !graphs.is_empty(),
            "collective prediction requires at least one graph"
        );
        ensure!(
            !bytes.is_empty(),
            "collective prediction requires nonempty bytes"
        );
        ensure!(window_bytes > 0, "collective life window must be positive");
        ensure!(
            bytes.len() <= i32::MAX as usize,
            "collective corpus exceeds CUDA byte indexing range"
        );
        ensure!(
            graphs.len() <= i32::MAX as usize,
            "collective graph count exceeds CUDA indexing range"
        );
        let window_bytes = window_bytes.min(bytes.len());
        let windows = bytes.len().div_ceil(window_bytes);
        let lives = graphs
            .len()
            .checked_mul(windows)
            .ok_or_else(|| anyhow!("collective life count overflow"))?;
        ensure!(
            lives <= self.runtime.max_grid_x && lives <= i32::MAX as usize / 6,
            "collective life batch exceeds CUDA indexing or grid range"
        );
        let total = graphs
            .iter()
            .try_fold(0usize, |sum, graph| sum.checked_add(graph.node_count()))
            .ok_or_else(|| anyhow!("collective node count overflow"))?;
        ensure!(
            total <= i32::MAX as usize / 6,
            "collective parameters exceed CUDA indexing range"
        );
        let longest = graphs.iter().map(Graph::node_count).max().unwrap_or(0);
        let shared = longest
            .checked_mul(8)
            .ok_or_else(|| anyhow!("collective shared memory size overflow"))?;
        ensure!(
            shared <= self.runtime.max_shared_bytes,
            "collective graph needs {shared} shared bytes/block, device supports {}",
            self.runtime.max_shared_bytes
        );
        let threads = longest.next_power_of_two().clamp(32, 256);
        ensure!(
            threads <= self.runtime.max_threads,
            "collective graph exceeds CUDA thread limit"
        );
        let n_bits = bytes
            .len()
            .checked_mul(8)
            .ok_or_else(|| anyhow!("collective bit count overflow"))?;
        let trace_count = graphs
            .len()
            .checked_mul(n_bits)
            .ok_or_else(|| anyhow!("collective trace size overflow"))?;
        ensure!(
            trace_count
                .checked_mul(std::mem::size_of::<f32>())
                .is_some(),
            "collective trace byte size overflow"
        );

        self.h_params.clear();
        self.h_sources.clear();
        self.h_lives.clear();
        for (row, graph) in graphs.iter().enumerate() {
            let (sources, output) = resolve(graph)?;
            let start = (self.h_params.len() / 6) as i32;
            for life in 0..windows {
                let offset = life * window_bytes;
                self.h_lives.extend_from_slice(&[
                    start,
                    graph.node_count() as i32,
                    output,
                    offset as i32,
                    window_bytes.min(bytes.len() - offset) as i32,
                    row as i32,
                ]);
            }
            for (node, source) in graph.nodes.iter().zip(sources) {
                self.h_params.extend_from_slice(&node.q);
                self.h_params
                    .extend_from_slice(&[node.lambda, node.initial]);
                self.h_sources.extend_from_slice(&source);
            }
        }
        let dev = &self.runtime.dev;
        grow(dev, &mut self.params, total * 6)?;
        grow(dev, &mut self.sources, total * 2)?;
        grow(dev, &mut self.lives, lives * 6)?;
        dev.htod_sync_copy_into(
            &self.h_params,
            &mut self.params.as_mut().unwrap().slice_mut(..total * 6),
        )?;
        dev.htod_sync_copy_into(
            &self.h_sources,
            &mut self.sources.as_mut().unwrap().slice_mut(..total * 2),
        )?;
        dev.htod_sync_copy_into(
            &self.h_lives,
            &mut self.lives.as_mut().unwrap().slice_mut(..lives * 6),
        )?;
        if self
            .corpus
            .as_ref()
            .is_none_or(|corpus| corpus.window_bytes != window_bytes || &*corpus.host != bytes)
        {
            self.corpus = Some(Arc::new(Corpus {
                host: bytes.into(),
                device: dev.htod_sync_copy(bytes)?,
                window_bytes,
            }));
        }
        let corpus = self.corpus.as_ref().unwrap().clone();
        // Every trace entry is written by exactly one life before any read.
        let mut traces = unsafe { dev.alloc::<f32>(trace_count) }
            .context("allocating collective prediction matrix")?;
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
                    &corpus.device,
                    &mut traces,
                    n_bits as u64,
                ),
            )
        }
        .context("launching collective graph predictions")?;
        Ok(Predictions {
            traces,
            corpus,
            rows: graphs.len(),
        })
    }

    fn bit_launch(&self, n_bits: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (
                n_bits.div_ceil(256).min(self.runtime.max_grid_x).min(65535) as u32,
                1,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    pub fn mixture(&mut self, predictions: Predictions) -> Result<Mixture> {
        let n_bits = predictions.n_bits();
        let dev = &self.runtime.dev;
        // The sum kernel initializes every bit; no redundant matrix zero-fill.
        let mut sums = unsafe { dev.alloc::<f64>(n_bits) }
            .context("allocating collective probability sums")?;
        let function = dev
            .get_func(MODULE, "collective_sum")
            .ok_or_else(|| anyhow!("missing collective sum kernel"))?;
        unsafe {
            function.launch(
                self.bit_launch(n_bits),
                (
                    &predictions.traces,
                    &predictions.corpus.device,
                    &mut sums,
                    n_bits as u64,
                    predictions.rows as i32,
                    DEFAULT_EPS,
                ),
            )
        }
        .context("forming arithmetic collective mixture")?;
        Ok(Mixture { predictions, sums })
    }

    fn prepare_reduction(&mut self, n_bits: usize, rows: usize) -> Result<(usize, LaunchConfig)> {
        let tiles = n_bits.div_ceil(1024);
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

    /// G = sum log2(1 + (p_candidate - p_victim)/(K*P)) / n_bytes.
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
        let (tiles, launch) = self.prepare_reduction(candidates.n_bits(), victims.len())?;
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
                    &mixture.sums,
                    &candidates.traces,
                    &candidates.corpus.device,
                    self.comparisons.as_ref().unwrap(),
                    self.partials.as_mut().unwrap(),
                    candidates.n_bits() as u64,
                    DEFAULT_EPS,
                ),
            )
        }
        .context("scoring exact collective replacement gains")?;
        self.finish_reduction(tiles, victims.len(), candidates.n_bytes())
    }

    /// Update both the live mixture denominator and the replaced resident trace.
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
        let n_bits = candidates.n_bits();
        let function = self
            .runtime
            .dev
            .get_func(MODULE, "collective_replace")
            .ok_or_else(|| anyhow!("missing collective replacement kernel"))?;
        unsafe {
            function.launch(
                self.bit_launch(n_bits),
                (
                    &mut mixture.predictions.traces,
                    &mut mixture.sums,
                    &candidates.traces,
                    &candidates.corpus.device,
                    n_bits as u64,
                    slot as i32,
                    candidate as i32,
                    DEFAULT_EPS,
                ),
            )
        }
        .context("updating collective resident and mixture")?;
        Ok(())
    }

    pub fn loss(&mut self, mixture: &Mixture) -> Result<f64> {
        let predictions = &mixture.predictions;
        let (tiles, launch) = self.prepare_reduction(predictions.n_bits(), 1)?;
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
                    predictions.n_bits() as u64,
                    predictions.len() as i32,
                    0i32,
                    DEFAULT_EPS,
                ),
            )
        }
        .context("scoring collective mixture loss")?;
        Ok(self.finish_reduction(tiles, 1, predictions.n_bytes())?[0])
    }

    pub fn individual_losses(&mut self, predictions: &Predictions) -> Result<Vec<f64>> {
        let (tiles, launch) = self.prepare_reduction(predictions.n_bits(), predictions.len())?;
        let function = self
            .runtime
            .dev
            .get_func(MODULE, "collective_losses")
            .ok_or_else(|| anyhow!("missing collective individual loss kernel"))?;
        unsafe {
            // The sum pointer is unused in individual mode. A valid f64 staging
            // pointer avoids a separate dummy allocation or nullable device ABI.
            function.launch(
                launch,
                (
                    &predictions.traces,
                    self.results.as_ref().unwrap(),
                    &predictions.corpus.device,
                    self.partials.as_mut().unwrap(),
                    predictions.n_bits() as u64,
                    predictions.len() as i32,
                    1i32,
                    DEFAULT_EPS,
                ),
            )
        }
        .context("scoring individual graph losses")?;
        self.finish_reduction(tiles, predictions.len(), predictions.n_bytes())
    }

    /// Correctness fixtures only: download raw row-major f32 p(1) traces.
    pub fn download_predictions(&self, predictions: &Predictions) -> Result<Vec<f32>> {
        self.runtime
            .dev
            .dtoh_sync_copy(&predictions.traces)
            .context("downloading collective prediction fixture")
    }

    /// Correctness fixtures only: per-bit sum of clipped target probabilities.
    pub fn download_sums(&self, mixture: &Mixture) -> Result<Vec<f64>> {
        self.runtime
            .dev
            .dtoh_sync_copy(&mixture.sums)
            .context("downloading collective mixture fixture")
    }
}
