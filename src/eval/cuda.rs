//! CUDA batch evaluation: raw bit stream, cell-major layout, hard budget.

use std::sync::{Mutex, OnceLock};

use anyhow::{anyhow, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceRepr, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::Ptx;

use crate::config::Config;
use crate::data::BitSlice;
use crate::fitness::baseline::byte_pos_marginal_bpb;
use crate::fitness::score::{AgentScore, LifeCost};

/// Deterministic execution-cohort key for warp packing.
///
/// One CUDA warp interprets 32 organisms in lockstep. Random child order mixes
/// unrelated control flow, so every divergent path serializes the others. The
/// first 32 words cover all shipped entry bodies and are cheap to fingerprint;
/// exact-prefix siblings become adjacent while unique/random organisms retain
/// deterministic order. Results are scattered back to caller order, so this
/// is a physical layout optimization rather than a selection change.
fn execution_cohort_order(genomes: &[&[f32]]) -> Vec<usize> {
    const PREFIX_CELLS: usize = 32 * crate::config::INSN_STRIDE;
    let mut keyed = genomes
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for value in [
                g.len() as u64,
                g.get(crate::config::IP_IDX)
                    .copied()
                    .unwrap_or_default()
                    .to_bits() as u64,
                g.get(crate::config::K_IN_IDX)
                    .copied()
                    .unwrap_or_default()
                    .to_bits() as u64,
                g.get(crate::config::K_OUT_IDX)
                    .copied()
                    .unwrap_or_default()
                    .to_bits() as u64,
            ] {
                h ^= value;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
            let end = g.len().min(crate::config::BULK_START + PREFIX_CELLS);
            for &cell in &g[crate::config::BULK_START.min(end)..end] {
                h ^= cell.to_bits() as u64;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
            (h, i)
        })
        .collect::<Vec<_>>();
    keyed.sort_unstable();
    keyed.into_iter().map(|(_, i)| i).collect()
}

fn flatten_ordered_cell_major(
    genomes: &[&[f32]],
    order: &[usize],
    stride: usize,
    out: &mut [f32],
) -> Vec<u32> {
    debug_assert_eq!(out.len(), genomes.len().saturating_mul(stride));
    order
        .iter()
        .enumerate()
        .map(|(device_agent, &source_agent)| {
            let g = &genomes[source_agent];
            let len = g.len().min(stride);
            for cell in 0..len {
                out[cell * genomes.len() + device_agent] = g[cell];
            }
            len as u32
        })
        .collect()
}

/// Partition a ragged population into a handful of length cohorts.
///
/// The interpreter's cell-major layout costs `population * longest_tape` for
/// each of genome, soma, and trace storage. A few 9K-cell architectural seeds
/// would otherwise make every 1K-cell organism pay that stride. Power-of-two
/// cohorts cap the padding within a launch while keeping the number of launches
/// logarithmic and deterministic.
fn length_cohorts(genomes: &[Vec<f32>]) -> Vec<Vec<usize>> {
    let mut keyed = genomes
        .iter()
        .enumerate()
        .map(|(i, g)| (g.len().max(1).next_power_of_two(), i))
        .collect::<Vec<_>>();
    keyed.sort_unstable();
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    for (key, i) in keyed {
        if buckets
            .last()
            .and_then(|bucket| bucket.first())
            .map(|&first| genomes[first].len().max(1).next_power_of_two())
            != Some(key)
        {
            buckets.push(Vec::new());
        }
        buckets.last_mut().unwrap().push(i);
    }

    // Separate launches preserve memory for extreme raggedness (the 9K low5
    // species among 1K tapes), but synchronously launching every adjacent
    // power-of-two bucket can leave only a handful of blocks resident. Merge
    // neighbouring buckets when one launch costs at most 50% padding over the
    // actual cells. This recovers cross-bucket occupancy for ordinary gradual
    // growth while still isolating architectural outliers.
    let mut out: Vec<Vec<usize>> = Vec::new();
    for bucket in buckets {
        let Some(prev) = out.last_mut() else {
            out.push(bucket);
            continue;
        };
        let active_cells = prev
            .iter()
            .chain(&bucket)
            .map(|&i| genomes[i].len())
            .sum::<usize>();
        let merged_pop = prev.len() + bucket.len();
        let merged_stride = prev
            .iter()
            .chain(&bucket)
            .map(|&i| genomes[i].len())
            .max()
            .unwrap_or(0);
        let padded_cells = merged_pop.saturating_mul(merged_stride);
        if padded_cells.saturating_mul(2) <= active_cells.saturating_mul(3) {
            prev.extend(bucket);
        } else {
            out.push(bucket);
        }
    }
    out
}

static DEVICE: OnceLock<Result<Mutex<CudaEngine>, String>> = OnceLock::new();
/// Serializes public CUDA operations. The engine mutex protects one launch,
/// while causal L1 is two launches plus a download; holding this outer lock
/// across the whole operation prevents an ordinary concurrent eval from
/// reallocating its shared buffers between those phases.
static CUDA_OPERATION: OnceLock<Mutex<()>> = OnceLock::new();

fn operation_lock() -> std::sync::MutexGuard<'static, ()> {
    CUDA_OPERATION
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Mirrors the by-value CUDA WindowParams; all fields have initialized bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct WindowParams {
    eps: f64,
    genome_pop: i32,
    n_max: i32,
    n_bits: i32,
    window_bits: i32,
    life_start: i32,
    life_count: i32,
    ops_per_step: i32,
    history_mode: i32,
}

// SAFETY: repr(C), no pointers, and exactly the CUDA struct's f64 + eight i32.
unsafe impl DeviceRepr for WindowParams {}
const _: () = assert!(std::mem::size_of::<WindowParams>() == 40);

/// Separate high-water buffers: batching soma must not replicate the immutable
/// genome slab or enlarge the ordinary evaluator's population allocations.
#[derive(Default)]
struct WindowBuffers {
    genomes: Option<CudaSlice<f32>>,
    lengths: Option<CudaSlice<u32>>,
    workspace: Option<CudaSlice<f32>>,
    meta: Option<CudaSlice<u8>>,
    results: Option<CudaSlice<f64>>,
    host_genomes: Vec<f32>,
    cap_genome_cells: usize,
    cap_genomes: usize,
    cap_life_cells: usize,
    cap_lives: usize,
}

struct CudaEngine {
    dev: std::sync::Arc<CudaDevice>,
    d_genomes: Option<CudaSlice<f32>>,
    d_workspace: Option<CudaSlice<f32>>,
    // Per-cell trace meta (role mask + written/read-first bits); zeroed per
    // life by the kernel, reduced to description bits on device.
    d_meta: Option<CudaSlice<u8>>,
    d_lengths: Option<CudaSlice<u32>>,
    d_bits: Option<CudaSlice<u8>>,
    /// Seven cell-major f64 result planes: bpb, ops, granted, scored bits,
    /// description bits, steps, and motor sketch. One slab means one D2H and
    /// one synchronization point per ordinary evaluation.
    d_results: Option<CudaSlice<f64>>,
    // Per-bit normal predictions and per-agent paired L1 distance for the
    // causal QD descriptor. Allocated lazily because pop * probe_bits is much
    // larger than an ordinary scalar output.
    d_causal_ref: Option<CudaSlice<f64>>,
    d_causal_l1: Option<CudaSlice<f64>>,
    h_genomes: Vec<f32>,
    h_lengths: Vec<u32>,
    stream_len: usize,
    stream_hash: u64,
    cap_pop_n: usize,
    cap_pop: usize,
    cap_causal: usize,
    windowed: WindowBuffers,
}

fn ptx_source() -> Result<&'static str> {
    let ptx = include_str!(concat!(env!("OUT_DIR"), "/eval_agents.ptx"));
    if ptx.trim().is_empty() || ptx.len() < 100 {
        return Err(anyhow!("PTX missing; rebuild with nvcc"));
    }
    Ok(ptx)
}

fn simple_hash_stream(bits: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bits {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h ^= bits.len() as u64;
    h
}

fn engine_mutex() -> Result<&'static Mutex<CudaEngine>> {
    let r = DEVICE.get_or_init(|| {
        (|| {
            let dev = CudaDevice::new(0).map_err(|e| format!("CudaDevice::new: {e}"))?;
            let ptx = Ptx::from_src(ptx_source().map_err(|e| e.to_string())?);
            dev.load_ptx(
                ptx,
                "bitlearn_eval",
                &["eval_agents", "eval_agents_raw", "eval_agents_windowed"],
            )
            .map_err(|e| format!("load_ptx: {e}"))?;
            Ok(Mutex::new(CudaEngine {
                dev,
                d_genomes: None,
                d_workspace: None,
                d_meta: None,
                d_lengths: None,
                d_bits: None,
                d_results: None,
                d_causal_ref: None,
                d_causal_l1: None,
                h_genomes: Vec::new(),
                h_lengths: Vec::new(),
                stream_len: 0,
                stream_hash: 0,
                cap_pop_n: 0,
                cap_pop: 0,
                cap_causal: 0,
                windowed: WindowBuffers::default(),
            }))
        })()
    });
    match r {
        Ok(m) => Ok(m),
        Err(e) => Err(anyhow!("CUDA init failed: {e}")),
    }
}

pub fn cuda_available() -> bool {
    engine_mutex().is_ok()
}

/// Score every genome on device.
pub fn evaluate_pop_cuda(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> Result<Vec<AgentScore>> {
    let _operation = operation_lock();
    evaluate_pop_cuda_batched(genomes, stream, cfg, false, false)
}

pub fn evaluate_pop_cuda_cross_byte_ablated(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> Result<Vec<AgentScore>> {
    let _operation = operation_lock();
    evaluate_pop_cuda_batched(genomes, stream, cfg, true, false)
}

pub fn evaluate_pop_raw_cuda(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
    mask_input: bool,
) -> Result<Vec<crate::emergence::Score>> {
    let _operation = operation_lock();
    Ok(
        evaluate_pop_cuda_batched(genomes, stream, cfg, mask_input, true)?
            .into_iter()
            .map(|s| crate::emergence::Score {
                bpb: s.bpb,
                work: s.ops_executed as u64,
            })
            .collect(),
    )
}

fn evaluate_pop_cuda_batched(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
    ablate_cross_byte_history: bool,
    raw: bool,
) -> Result<Vec<AgentScore>> {
    if genomes.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![None; genomes.len()];
    for cohort in length_cohorts(genomes) {
        let views = cohort
            .iter()
            .map(|&i| genomes[i].as_slice())
            .collect::<Vec<_>>();
        let scores = evaluate_cuda_cohort(
            &views,
            stream,
            cfg,
            ablate_cross_byte_history,
            0,
            true,
            true,
            raw,
        )?;
        for (&source, score) in cohort.iter().zip(scores) {
            out[source] = Some(score);
        }
    }
    Ok(out
        .into_iter()
        .map(|score| score.expect("every length cohort produced a score"))
        .collect())
}

/// Mean per-bit absolute prediction change under causal removal of all input
/// in thin mode, or older cross-byte input in native mode. The first launch records the normal
/// prediction for every stream position; the second compares the ablated life
/// at the same positions, so different emission widths remain aligned.
pub fn evaluate_pop_cuda_cross_byte_l1(
    genomes: &[Vec<f32>],
    stream: &BitSlice<'_>,
    cfg: &Config,
) -> Result<Vec<f64>> {
    if genomes.is_empty() || stream.n_bits() == 0 {
        return Ok(vec![0.0; genomes.len()]);
    }
    let _operation = operation_lock();
    let mut restored = vec![0.0; genomes.len()];
    for cohort in length_cohorts(genomes) {
        let views = cohort
            .iter()
            .map(|&i| genomes[i].as_slice())
            .collect::<Vec<_>>();
        let _ = evaluate_cuda_cohort(&views, stream, cfg, false, 1, true, false, false)?;
        // The paired launch consumes the exact same immutable genomes, lengths,
        // and stream. Keep those resident instead of transposing and uploading
        // the population a second time; only the workspace is reset by kernel.
        let _ = evaluate_cuda_cohort(&views, stream, cfg, true, 2, false, false, false)?;
        let mtx = engine_mutex()?;
        let eng = mtx.lock().unwrap_or_else(|e| e.into_inner());
        let all = eng
            .dev
            .dtoh_sync_copy(&eng.d_causal_l1.as_ref().unwrap().slice(..views.len()))
            .context("dtoh causal l1")?;
        let order = execution_cohort_order(&views);
        for (device_agent, local_source) in order.into_iter().enumerate() {
            restored[cohort[local_source]] = all[device_agent];
        }
    }
    Ok(restored)
}

/// Evaluates genome × window lives concurrently with one shared pristine
/// genotype upload per length cohort and one shared corpus upload per call.
pub fn evaluate_pop_windowed_cuda(
    genomes: &[Vec<f32>],
    bytes: &[u8],
    window_bytes: usize,
    cfg: &Config,
    mask_input: bool,
) -> Result<Vec<f64>> {
    let _operation = operation_lock();
    let n_bits = bytes
        .len()
        .checked_mul(8)
        .context("CUDA bit count overflow")?;
    let window_bytes = window_bytes.min(bytes.len());
    let window_bits = window_bytes
        .checked_mul(8)
        .context("CUDA window size overflow")?;
    let n_bits_i32 = i32::try_from(n_bits).context("CUDA bit count exceeds i32")?;
    let window_bits_i32 = i32::try_from(window_bits).context("CUDA window exceeds i32")?;
    let budget = cfg
        .ops_per_step
        .checked_mul(window_bits)
        .context("CUDA life budget overflow")?;
    i32::try_from(budget).context("CUDA life hard budget exceeds i32")?;
    let ops_per_step = i32::try_from(cfg.ops_per_step).context("CUDA ops_per_step exceeds i32")?;
    for (i, genome) in genomes.iter().enumerate() {
        anyhow::ensure!(
            (crate::config::BULK_START..=cfg.n_max).contains(&genome.len()),
            "genome {i} length {} outside [{}, {}]",
            genome.len(),
            crate::config::BULK_START,
            cfg.n_max
        );
    }
    let windows = bytes.len().div_ceil(window_bytes);
    let mtx = engine_mutex()?;
    let mut eng = mtx.lock().unwrap_or_else(|e| e.into_inner());
    let dev = eng.dev.clone();
    let f = dev
        .get_func("bitlearn_eval", "eval_agents_windowed")
        .ok_or_else(|| anyhow!("windowed kernel missing"))?;
    // The bit expansion is shared across all lives, never population × corpus.
    let host_bits = crate::data::bytes_to_bits(bytes);
    let stream_hash = simple_hash_stream(&host_bits);
    if eng.d_bits.is_none() || eng.stream_len != n_bits || eng.stream_hash != stream_hash {
        eng.d_bits = Some(
            dev.htod_sync_copy(&host_bits)
                .context("htod windowed bits")?,
        );
        eng.stream_len = n_bits;
        eng.stream_hash = stream_hash;
    }
    let mut pooled = vec![0.0; genomes.len()];
    for cohort in length_cohorts(genomes) {
        let views = cohort
            .iter()
            .map(|&i| genomes[i].as_slice())
            .collect::<Vec<_>>();
        let order = execution_cohort_order(&views);
        let pop = views.len();
        let stride = views.iter().map(|g| g.len()).max().unwrap();
        let genome_cells = pop
            .checked_mul(stride)
            .context("CUDA genotype size overflow")?;
        let total_lives = pop
            .checked_mul(windows)
            .context("CUDA life count overflow")?;
        i32::try_from(total_lives).context("CUDA life count exceeds i32")?;
        // Bound active soma + trace + seven result planes, independently of
        // corpus length. Enough lives for occupancy without unbounded VRAM.
        const WORKSPACE_BYTES: usize = 256 * 1024 * 1024;
        const MAX_BATCH_LIVES: usize = 65_536;
        let bytes_per_life = stride
            .checked_mul(5)
            .and_then(|n| n.checked_add(7 * 8))
            .context("CUDA life workspace size overflow")?;
        let batch_lives = (WORKSPACE_BYTES / bytes_per_life)
            .max(1)
            .min(MAX_BATCH_LIVES)
            .min(total_lives);
        let life_cells = batch_lives
            .checked_mul(stride)
            .context("CUDA soma size overflow")?;
        let CudaEngine {
            windowed: w,
            d_bits,
            ..
        } = &mut *eng;
        if w.cap_genome_cells < genome_cells {
            w.genomes = Some(
                dev.alloc_zeros::<f32>(genome_cells)
                    .context("alloc windowed genomes")?,
            );
            w.host_genomes.resize(genome_cells, 0.0);
            w.cap_genome_cells = genome_cells;
        }
        if w.cap_genomes < pop {
            w.lengths = Some(
                dev.alloc_zeros::<u32>(pop)
                    .context("alloc windowed lengths")?,
            );
            w.cap_genomes = pop;
        }
        if w.cap_life_cells < life_cells {
            w.workspace = Some(
                dev.alloc_zeros::<f32>(life_cells)
                    .context("alloc windowed soma")?,
            );
            w.meta = Some(
                dev.alloc_zeros::<u8>(life_cells)
                    .context("alloc windowed trace")?,
            );
            w.cap_life_cells = life_cells;
        }
        if w.cap_lives < batch_lives {
            w.results = Some(
                dev.alloc_zeros::<f64>(7 * batch_lives)
                    .context("alloc windowed results")?,
            );
            w.cap_lives = batch_lives;
        }
        let lengths =
            flatten_ordered_cell_major(&views, &order, stride, &mut w.host_genomes[..genome_cells]);
        dev.htod_sync_copy_into(
            &w.host_genomes[..genome_cells],
            &mut w.genomes.as_mut().unwrap().slice_mut(..genome_cells),
        )
        .context("htod windowed genomes")?;
        dev.htod_sync_copy_into(&lengths, &mut w.lengths.as_mut().unwrap().slice_mut(..pop))
            .context("htod windowed lengths")?;
        for life_start in (0..total_lives).step_by(batch_lives) {
            let life_count = batch_lives.min(total_lives - life_start);
            let params = WindowParams {
                eps: cfg.eps,
                genome_pop: i32::try_from(pop).context("CUDA population exceeds i32")?,
                n_max: i32::try_from(stride).context("CUDA stride exceeds i32")?,
                n_bits: n_bits_i32,
                window_bits: window_bits_i32,
                life_start: life_start as i32,
                life_count: life_count as i32,
                ops_per_step,
                history_mode: i32::from(mask_input) | (i32::from(cfg.thin_io) << 1),
            };
            unsafe {
                f.clone().launch(
                    LaunchConfig {
                        // Independent lives need no block-wide cooperation.
                        // One warp/block spreads small development batches
                        // across SMs instead of pinning 490 lives to two SMs.
                        grid_dim: ((life_count as u32).div_ceil(32), 1, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        w.genomes.as_ref().unwrap(),
                        w.lengths.as_ref().unwrap(),
                        w.workspace.as_mut().unwrap(),
                        w.meta.as_mut().unwrap(),
                        d_bits.as_ref().unwrap(),
                        w.results.as_mut().unwrap(),
                        params,
                    ),
                )
            }
            .context("launch windowed lives")?;
            // Only bpb is consumed here; the shared body retains ordinary
            // scoring/trace semantics without a population × bit prediction slab.
            let scores = dev
                .dtoh_sync_copy(&w.results.as_ref().unwrap().slice(..life_count))
                .context("dtoh windowed bpb")?;
            for (local_life, score) in scores.into_iter().enumerate() {
                let life = life_start + local_life;
                let device_genome = life / windows;
                let window = life % windows;
                let actual_bytes = window_bytes.min(bytes.len() - window * window_bytes);
                // Each genome's windows reduce in ascending order, matching
                // serial score_file's byte weighting, including the short tail.
                pooled[cohort[order[device_genome]]] += score * actual_bytes as f64;
            }
        }
    }
    for score in &mut pooled {
        *score /= bytes.len() as f64;
    }
    Ok(pooled)
}

fn evaluate_cuda_cohort(
    genomes: &[&[f32]],
    stream: &BitSlice<'_>,
    cfg: &Config,
    ablate_cross_byte_history: bool,
    causal_mode: i32,
    upload_population: bool,
    download_scores: bool,
    raw: bool,
) -> Result<Vec<AgentScore>> {
    if genomes.is_empty() {
        return Ok(Vec::new());
    }
    if stream.n_bits() < 1 {
        return Ok(genomes
            .iter()
            .map(|g| {
                AgentScore::from_life(
                    LifeCost {
                        bpb: f64::INFINITY,
                        bpb_marg: f64::INFINITY,
                        genome_len: g.len(),
                        ..Default::default()
                    },
                    cfg.mem_coeff,
                    cfg.hard_ops_budget,
                    cfg.efficiency_kappa,
                )
            })
            .collect());
    }
    let bpb_marg = byte_pos_marginal_bpb(stream, cfg.eps);

    let pop = genomes.len();
    let order = execution_cohort_order(genomes);
    // Device layout needs only the longest genome in this batch, not the
    // configured evolutionary ceiling. At the shipping start this changes the
    // transpose/H2D/workspace footprint from pop*16384 to pop*1024 without
    // changing an organism's address frame: every interpreter operation still
    // uses its true L, and IP encoding is framed against ABSOLUTE_N_MAX.
    let batch_n = genomes.iter().map(|g| g.len()).max().unwrap_or(0);
    if batch_n > cfg.n_max {
        return Err(anyhow!(
            "genome length {batch_n} exceeds configured n_max={}",
            cfg.n_max
        ));
    }
    let need = pop
        .checked_mul(batch_n)
        .ok_or_else(|| anyhow!("CUDA population buffer size overflow"))?;
    // The kernel reads one `u8` per stream bit, matching the CPU path's
    // `BitSlice::bit` exactly rather than re-deriving MSB order on device.
    let host_bits = crate::data::bytes_to_bits(stream.bytes);
    let n_bits = host_bits.len();
    let pop_i32 = i32::try_from(pop).map_err(|_| anyhow!("CUDA population exceeds i32"))?;
    let batch_n_i32 = i32::try_from(batch_n).map_err(|_| anyhow!("CUDA stride exceeds i32"))?;
    let n_bits_i32 = i32::try_from(n_bits).map_err(|_| anyhow!("CUDA bit count exceeds i32"))?;
    let ops_per_step_i32 = i32::try_from(cfg.ops_per_step)
        .map_err(|_| anyhow!("ops_per_step exceeds the CUDA kernel's i32 range"))?;
    let stream_hash = simple_hash_stream(&host_bits);

    let mtx = engine_mutex()?;
    let mut eng = mtx.lock().unwrap_or_else(|e| e.into_inner());

    if eng.cap_pop_n < need {
        eng.d_genomes = Some(eng.dev.alloc_zeros::<f32>(need).context("alloc genomes")?);
        eng.d_workspace = Some(
            eng.dev
                .alloc_zeros::<f32>(need)
                .context("alloc workspace")?,
        );
        eng.d_meta = Some(eng.dev.alloc_zeros::<u8>(need).context("alloc meta")?);
        eng.h_genomes.resize(need, 0.0);
        eng.cap_pop_n = need;
    }
    if eng.cap_pop < pop {
        eng.d_lengths = Some(eng.dev.alloc_zeros::<u32>(pop).context("alloc lengths")?);
        eng.d_results = Some(
            eng.dev
                .alloc_zeros::<f64>(7 * pop)
                .context("alloc result slab")?,
        );
        eng.d_causal_l1 = Some(eng.dev.alloc_zeros::<f64>(pop).context("alloc causal l1")?);
        eng.h_lengths.resize(pop, 0);
        eng.cap_pop = pop;
    }
    let causal_need = if causal_mode != 0 {
        pop.checked_mul(n_bits)
            .ok_or_else(|| anyhow!("causal prediction buffer size overflow"))?
    } else {
        1
    };
    if eng.cap_causal < causal_need {
        eng.d_causal_ref = Some(
            eng.dev
                .alloc_zeros::<f64>(causal_need)
                .context("alloc causal prediction reference")?,
        );
        eng.cap_causal = causal_need;
    }
    if eng.d_causal_ref.is_none() {
        eng.d_causal_ref = Some(
            eng.dev
                .alloc_zeros::<f64>(1)
                .context("alloc causal prediction placeholder")?,
        );
        eng.cap_causal = 1;
    }
    if eng.d_bits.is_none() || eng.stream_len != n_bits || eng.stream_hash != stream_hash {
        eng.d_bits = Some(eng.dev.htod_sync_copy(&host_bits).context("htod bits")?);
        eng.stream_len = n_bits;
        eng.stream_hash = stream_hash;
    }

    let lengths = if upload_population {
        flatten_ordered_cell_major(genomes, &order, batch_n, &mut eng.h_genomes[..need])
    } else {
        order.iter().map(|&i| genomes[i].len() as u32).collect()
    };
    if upload_population {
        eng.h_lengths[..pop].copy_from_slice(&lengths);
    }
    // The kernel clamps L to [BULK_START, n_max] as a last defence; reaching
    // that clamp would mean CPU and CUDA silently run different physics
    // (addressing frame, `r_ip`), so refuse it on the host instead.
    for (i, &l) in lengths.iter().enumerate() {
        assert!(
            (crate::config::BULK_START..=batch_n).contains(&(l as usize)),
            "genome {i} length {l} outside [{}, {batch_n}]: the kernel would clamp it and \
             diverge from the CPU interpreter",
            crate::config::BULK_START,
        );
    }
    // The kernel takes the budget as `i32`; a silent `.min()` here would run a
    // genuinely different machine from the CPU past 2^31 ops.
    let hard_ops_budget_i32 = i32::try_from(cfg.hard_ops_budget).map_err(|_| {
        anyhow!(
            "hard_ops_budget {} exceeds the CUDA kernel's i32 range",
            cfg.hard_ops_budget
        )
    })?;

    // Everything fallible happens BEFORE the buffers are taken out of the
    // engine: an early `?` while they are out would drop them, and the next
    // call — capacities unchanged, so no realloc — would panic on `take()`.
    // Under `Device::Auto` that turns a degrade-to-CPU into an abort.

    if upload_population {
        // Allocations retain their high-water capacity, but transfers use only
        // the active prefix. Copying the whole capacity made one historically
        // long batch permanently tax every later short batch.
        let dev = eng.dev.clone();
        {
            let CudaEngine {
                d_genomes,
                h_genomes,
                ..
            } = &mut *eng;
            let mut view = d_genomes.as_mut().unwrap().slice_mut(..need);
            dev.htod_sync_copy_into(&h_genomes[..need], &mut view)
                .context("htod genomes")?;
        }
        {
            let CudaEngine {
                d_lengths,
                h_lengths,
                ..
            } = &mut *eng;
            let mut view = d_lengths.as_mut().unwrap().slice_mut(..pop);
            dev.htod_sync_copy_into(&h_lengths[..pop], &mut view)
                .context("htod lengths")?;
        }
    }

    let f = eng
        .dev
        .get_func(
            "bitlearn_eval",
            if raw {
                "eval_agents_raw"
            } else {
                "eval_agents"
            },
        )
        .ok_or_else(|| anyhow!("kernel missing"))?;

    let d_genomes = eng.d_genomes.take().unwrap();
    let mut d_workspace = eng.d_workspace.take().unwrap();
    let mut d_meta = eng.d_meta.take().unwrap();
    let d_lengths = eng.d_lengths.take().unwrap();
    let d_bits = eng.d_bits.take().unwrap();
    let mut d_results = eng.d_results.take().unwrap();
    let mut d_causal_ref = eng.d_causal_ref.take().unwrap();
    let mut d_causal_l1 = eng.d_causal_l1.take().unwrap();

    let block = 256u32;
    let grid = ((pop as u32) + block - 1) / block;
    let cfg_launch = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    };

    let launch = unsafe {
        f.launch(
            cfg_launch,
            (
                &d_genomes,
                &d_lengths,
                &mut d_workspace,
                &mut d_meta,
                &d_bits,
                &mut d_results,
                &mut d_causal_ref,
                &mut d_causal_l1,
                pop_i32,
                batch_n_i32,
                n_bits_i32,
                ops_per_step_i32,
                hard_ops_budget_i32,
                i32::from(ablate_cross_byte_history) | (i32::from(cfg.thin_io) << 1),
                causal_mode,
                cfg.eps,
            ),
        )
    };

    eng.d_genomes = Some(d_genomes);
    eng.d_workspace = Some(d_workspace);
    eng.d_meta = Some(d_meta);
    eng.d_lengths = Some(d_lengths);
    eng.d_bits = Some(d_bits);
    eng.d_results = Some(d_results);
    eng.d_causal_ref = Some(d_causal_ref);
    eng.d_causal_l1 = Some(d_causal_l1);

    launch.context("launch")?;
    if !download_scores {
        // Paired causal evaluation consumes only `d_causal_l1`. Both launches
        // are enqueued on the same CUDA stream and the final causal D2H is the
        // single synchronization point; downloading seven unused score arrays
        // after each half added fourteen host/device barriers.
        return Ok(Vec::new());
    }
    // The first synchronous result copy waits for the launch. A separate
    // synchronize here was an extra host/device round trip. As with H2D, copy
    // only active output prefixes rather than allocation high-water marks.
    const N_RESULTS: usize = 7;
    let results = eng
        .dev
        .dtoh_sync_copy(&eng.d_results.as_ref().unwrap().slice(..N_RESULTS * pop))?;

    let mut out = Vec::with_capacity(pop);
    for device_agent in 0..pop {
        let source_agent = order[device_agent];
        out.push((
            source_agent,
            AgentScore::from_life(
                LifeCost {
                    bpb: results[device_agent],
                    bpb_marg,
                    ops_executed: results[pop + device_agent] as usize,
                    ops_granted: results[2 * pop + device_agent] as usize,
                    genome_len: genomes[source_agent].len(),
                    n_pred: results[3 * pop + device_agent] as usize,
                    description_bits: results[4 * pop + device_agent],
                    n_steps: results[5 * pop + device_agent] as usize,
                    motor_sketch: results[6 * pop + device_agent],
                },
                cfg.mem_coeff,
                cfg.hard_ops_budget,
                cfg.efficiency_kappa,
            ),
        ));
    }
    out.sort_unstable_by_key(|(source_agent, _)| *source_agent);
    Ok(out.into_iter().map(|(_, score)| score).collect())
}

#[cfg(test)]
mod tests {
    use super::{execution_cohort_order, flatten_ordered_cell_major, length_cohorts};
    use crate::config::{BULK_START, IP_IDX};

    #[test]
    fn cohort_transpose_is_a_permutation_and_preserves_cells() {
        let mut genomes = Vec::new();
        for i in 0..7 {
            let len = BULK_START + 16 + i;
            let mut genome = vec![0.5; len];
            genome[IP_IDX] = i as f32 / 8.0;
            genome[BULK_START] = i as f32 / 7.0;
            genome[len - 1] = 1.0 - i as f32 / 7.0;
            genomes.push(genome);
        }
        let views = genomes.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let order = execution_cohort_order(&views);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..genomes.len()).collect::<Vec<_>>());

        let stride = genomes.iter().map(Vec::len).max().unwrap();
        let mut flat = vec![0.0; genomes.len() * stride];
        let lengths = flatten_ordered_cell_major(&views, &order, stride, &mut flat);
        for (device_agent, &source_agent) in order.iter().enumerate() {
            assert_eq!(lengths[device_agent] as usize, genomes[source_agent].len());
            for (cell, &expected) in genomes[source_agent].iter().enumerate() {
                assert_eq!(flat[cell * genomes.len() + device_agent], expected);
            }
        }
    }

    #[test]
    fn exact_execution_siblings_are_adjacent() {
        let mut a = vec![0.5; BULK_START + 256];
        let mut b = a.clone();
        let mut sibling = a.clone();
        b[BULK_START] = 0.0;
        // Data outside the fingerprinted entry body may differ without changing
        // the control-flow cohort.
        sibling[BULK_START + 200] = 0.75;
        a[BULK_START + 201] = 0.25;
        let genomes = vec![a, b, sibling];
        let views = genomes.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let order = execution_cohort_order(&views);
        let a_pos = order.iter().position(|&i| i == 0).unwrap();
        let sibling_pos = order.iter().position(|&i| i == 2).unwrap();
        assert_eq!(a_pos.abs_diff(sibling_pos), 1);
    }

    #[test]
    fn ragged_population_merges_modest_padding_and_isolates_large_gaps() {
        let lengths = [1024, 1025, 1800, 2048, 2049, 9184, 16384];
        let genomes = lengths.iter().map(|&n| vec![0.5; n]).collect::<Vec<_>>();
        let cohorts = length_cohorts(&genomes);
        let got = cohorts
            .iter()
            .map(|bucket| bucket.iter().map(|&i| genomes[i].len()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(
            got,
            vec![vec![1024, 1025, 1800, 2048, 2049], vec![9184, 16384],]
        );
    }

    #[test]
    fn mixed_two_and_four_k_tapes_share_one_occupancy_friendly_launch() {
        let genomes = (0..4096)
            .map(|i| vec![0.5; if i % 3 == 0 { 4096 } else { 2048 }])
            .collect::<Vec<_>>();
        let cohorts = length_cohorts(&genomes);
        assert_eq!(cohorts.len(), 1);
        assert_eq!(cohorts[0].len(), genomes.len());
    }

    #[test]
    fn sparse_low5_architectures_do_not_pad_the_short_population() {
        let genomes = (0..4096)
            .map(|i| vec![0.5; if i < 52 { 9184 } else { 1024 }])
            .collect::<Vec<_>>();
        let cohorts = length_cohorts(&genomes);
        assert_eq!(cohorts.len(), 2);
        assert_eq!(cohorts[0].len(), 4096 - 52);
        assert_eq!(cohorts[1].len(), 52);
    }
}
