//! Cached CUDA context/module and grow-only device/host staging allocations.
//! One independent life per block; only double-buffered shared h is writable.
//! Genotype upload resolves stable IDs once per graph, shared across its lives.

use std::sync::{Arc, LazyLock, Mutex};

use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{sys::CUdevice_attribute, CudaDevice, CudaSlice, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::Ptx;

use super::{resolve, Graph};
use crate::config::DEFAULT_EPS;
use crate::data::BitSlice;
use crate::emergence::Score;

struct Engine {
    dev: Arc<CudaDevice>,
    max_shared_bytes: usize,
    max_grid_x: usize,
    max_threads: usize,
    params: Option<CudaSlice<f32>>,
    sources: Option<CudaSlice<i32>>,
    lives: Option<CudaSlice<i32>>,
    bytes: Option<CudaSlice<u8>>,
    results: Option<CudaSlice<f64>>,
    h_params: Vec<f32>,
    h_sources: Vec<i32>,
    h_lives: Vec<i32>,
    node_capacity: usize,
    life_capacity: usize,
    byte_capacity: usize,
}

static ENGINE: LazyLock<Result<Mutex<Engine>, String>> = LazyLock::new(|| {
    (|| -> Result<Mutex<Engine>> {
        // Unlike a heuristic PTX length check, the build status preserves
        // the actual compiler error and cannot accept a placeholder module.
        let build_error = include_str!(concat!(env!("OUT_DIR"), "/eval_graph.error"));
        ensure!(
            build_error.is_empty(),
            "graph CUDA kernel compilation failed: {build_error}"
        );
        let dev = CudaDevice::new(0).context("initializing graph CUDA device 0")?;
        let max_shared_bytes = dev
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?
            as usize;
        let max_grid_x =
            dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)? as usize;
        let max_threads =
            dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)? as usize;
        dev.load_ptx(
            Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/eval_graph.ptx"))),
            "bitlearn_graph",
            &["eval_graph"],
        )
        .context("loading graph CUDA PTX")?;
        Ok(Mutex::new(Engine {
            dev,
            max_shared_bytes,
            max_grid_x,
            max_threads,
            params: None,
            sources: None,
            lives: None,
            bytes: None,
            results: None,
            h_params: Vec::new(),
            h_sources: Vec::new(),
            h_lives: Vec::new(),
            node_capacity: 0,
            life_capacity: 0,
            byte_capacity: 0,
        }))
    })()
    .map_err(|error| format!("{error:#}"))
});

fn engine() -> Result<&'static Mutex<Engine>> {
    ENGINE
        .as_ref()
        .map_err(|error| anyhow!("graph CUDA unavailable: {error}"))
}

pub(super) fn evaluate(
    graphs: &[Graph],
    window: &BitSlice<'_>,
    mask_input: bool,
) -> Result<Vec<Score>> {
    evaluate_lives(graphs, window.bytes, window.n_bytes().max(1), mask_input)?
        .into_iter()
        .zip(graphs)
        .map(|(bpb, graph)| {
            Ok(Score {
                bpb,
                work: (graph.node_count() as u64)
                    .checked_mul(window.n_bits() as u64)
                    .ok_or_else(|| anyhow!("graph work count overflow"))?,
            })
        })
        .collect()
}

pub(super) fn evaluate_windowed(
    graphs: &[Graph],
    bytes: &[u8],
    window_bytes: usize,
    mask_input: bool,
) -> Result<Vec<f64>> {
    let mut scores = evaluate_lives(graphs, bytes, window_bytes, mask_input)?;
    let windows = bytes.len().div_ceil(window_bytes);
    // Match the serial evaluator: ascending lives, each life scored in ascending
    // bit order, multiply its bpb by actual bytes before dividing by file bytes.
    // Compact in place; each destination precedes all unread source scores.
    for graph in 0..graphs.len() {
        let mut weighted = 0.0;
        for life in 0..windows {
            let len = window_bytes.min(bytes.len() - life * window_bytes);
            weighted += scores[graph * windows + life] * len as f64;
        }
        scores[graph] = weighted / bytes.len() as f64;
    }
    scores.truncate(graphs.len());
    Ok(scores)
}

fn evaluate_lives(
    graphs: &[Graph],
    corpus: &[u8],
    window_bytes: usize,
    mask_input: bool,
) -> Result<Vec<f64>> {
    // Initialize even an empty batch: a requested CUDA evaluation must not
    // silently succeed on a machine with no usable graph backend.
    let mut engine = engine()?
        .lock()
        .map_err(|_| anyhow!("graph CUDA engine mutex poisoned"))?;
    if graphs.is_empty() {
        return Ok(Vec::new());
    }
    ensure!(
        corpus.len() <= i32::MAX as usize,
        "graph corpus exceeds CUDA byte indexing range"
    );
    // The existing single-window API permits an empty window and still resets
    // one life. The full-file API rejects empty input before reaching here.
    let windows = corpus.len().div_ceil(window_bytes).max(1);
    let lives = graphs
        .len()
        .checked_mul(windows)
        .ok_or_else(|| anyhow!("graph life count overflow"))?;
    ensure!(
        lives <= i32::MAX as usize / 5 && lives <= engine.max_grid_x,
        "graph life batch exceeds CUDA indexing or grid range"
    );
    let total = graphs
        .iter()
        .try_fold(0usize, |n, graph| n.checked_add(graph.node_count()))
        .ok_or_else(|| anyhow!("graph population node count overflow"))?;
    ensure!(
        total <= i32::MAX as usize / 6,
        "graph population exceeds CUDA parameter indexing range"
    );
    let longest = graphs.iter().map(Graph::node_count).max().unwrap_or(0);
    let shared_bytes = longest
        .checked_mul(8)
        .ok_or_else(|| anyhow!("graph shared-memory size overflow"))?;
    ensure!(
        shared_bytes <= engine.max_shared_bytes,
        "graph needs {shared_bytes} shared bytes/block, device supports {}",
        engine.max_shared_bytes
    );
    let threads = longest.next_power_of_two().clamp(32, 256);
    ensure!(
        threads <= engine.max_threads,
        "graph block exceeds CUDA thread limit"
    );

    let Engine {
        h_params,
        h_sources,
        h_lives,
        ..
    } = &mut *engine;
    h_params.clear();
    h_sources.clear();
    h_lives.clear();
    for graph in graphs {
        let (sources, output) = resolve(graph)?;
        let start = (h_params.len() / 6) as i32;
        for life in 0..windows {
            let byte_start = life * window_bytes;
            let byte_len = window_bytes.min(corpus.len() - byte_start);
            h_lives.extend_from_slice(&[
                start,
                graph.node_count() as i32,
                output,
                byte_start as i32,
                byte_len as i32,
            ]);
        }
        for (node, sources) in graph.nodes.iter().zip(sources) {
            h_params.extend_from_slice(&node.q);
            h_params.extend_from_slice(&[node.lambda, node.initial]);
            h_sources.extend_from_slice(&sources);
        }
    }
    let dev = engine.dev.clone();
    if total > engine.node_capacity {
        // Stage both allocations before committing capacity, so any error
        // leaves the cached engine usable by a later evaluation.
        let params = dev
            .alloc_zeros::<f32>(total * 6)
            .context("allocating graph parameters")?;
        let sources = dev
            .alloc_zeros::<i32>(total * 2)
            .context("allocating graph sources")?;
        engine.params = Some(params);
        engine.sources = Some(sources);
        engine.node_capacity = total;
    }
    if lives > engine.life_capacity {
        let metadata = dev
            .alloc_zeros::<i32>(lives * 5)
            .context("allocating graph life metadata")?;
        let results = dev
            .alloc_zeros::<f64>(lives)
            .context("allocating graph scores")?;
        engine.lives = Some(metadata);
        engine.results = Some(results);
        engine.life_capacity = lives;
    }
    // Empty windows still launch a reset life and return infinite bpb, but CUDA
    // must receive a valid byte pointer even when it will not dereference it.
    let byte_need = corpus.len().max(1);
    if byte_need > engine.byte_capacity {
        engine.bytes = Some(
            dev.alloc_zeros::<u8>(byte_need)
                .context("allocating graph corpus buffer")?,
        );
        engine.byte_capacity = byte_need;
    }
    let Engine {
        params,
        sources,
        lives: metadata,
        bytes,
        results,
        h_params,
        h_sources,
        h_lives,
        ..
    } = &mut *engine;
    dev.htod_sync_copy_into(
        h_params,
        &mut params.as_mut().unwrap().slice_mut(..total * 6),
    )?;
    dev.htod_sync_copy_into(
        h_sources,
        &mut sources.as_mut().unwrap().slice_mut(..total * 2),
    )?;
    dev.htod_sync_copy_into(
        h_lives,
        &mut metadata.as_mut().unwrap().slice_mut(..lives * 5),
    )?;
    if !corpus.is_empty() {
        dev.htod_sync_copy_into(
            corpus,
            &mut bytes.as_mut().unwrap().slice_mut(..corpus.len()),
        )?;
    }
    let function = dev
        .get_func("bitlearn_graph", "eval_graph")
        .ok_or_else(|| anyhow!("graph CUDA kernel missing"))?;
    let launch = LaunchConfig {
        grid_dim: (lives as u32, 1, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: shared_bytes as u32,
    };
    // The mutex spans upload, launch and synchronous score download. All device
    // buffers remain owned by the cache even if launch/copy returns an error.
    unsafe {
        function.launch(
            launch,
            (
                params.as_ref().unwrap(),
                sources.as_ref().unwrap(),
                metadata.as_ref().unwrap(),
                bytes.as_ref().unwrap(),
                results.as_mut().unwrap(),
                i32::from(mask_input),
                DEFAULT_EPS,
            ),
        )
    }
    .context("launching graph CUDA evaluator")?;
    dev.dtoh_sync_copy(&results.as_ref().unwrap().slice(..lives))
        .context("downloading graph scores")
}
