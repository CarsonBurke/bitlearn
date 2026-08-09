//! CUDA batch evaluation: codepoint patches, cell-major layout, hard budget.

use std::sync::{Mutex, OnceLock};

use anyhow::{anyhow, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::Ptx;

use crate::config::Config;
use crate::data::CpSlice;
use crate::fitness::baseline::pos_bit_marginal_bpb;
use crate::fitness::score::AgentScore;

use super::flatten_genomes_cell_major;

static DEVICE: OnceLock<Result<Mutex<CudaEngine>, String>> = OnceLock::new();

struct CudaEngine {
    dev: std::sync::Arc<CudaDevice>,
    d_genomes: Option<CudaSlice<f32>>,
    d_workspace: Option<CudaSlice<f32>>,
    d_lengths: Option<CudaSlice<u32>>,
    d_bits: Option<CudaSlice<u8>>,
    d_byte_lens: Option<CudaSlice<u8>>,
    d_nll: Option<CudaSlice<f64>>,
    d_bpb: Option<CudaSlice<f64>>,
    d_ops: Option<CudaSlice<u32>>,
    d_nbits: Option<CudaSlice<u32>>,
    h_genomes: Vec<f32>,
    h_lengths: Vec<u32>,
    stream_len: usize,
    stream_hash: u64,
    cap_pop_n: usize,
    cap_pop: usize,
}

fn ptx_source() -> Result<&'static str> {
    let ptx = include_str!(concat!(env!("OUT_DIR"), "/eval_agents.ptx"));
    if ptx.trim().is_empty() || ptx.len() < 100 {
        return Err(anyhow!("PTX missing; rebuild with nvcc"));
    }
    Ok(ptx)
}

fn simple_hash_stream(bits: &[u8], byte_lens: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bits {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    for &b in byte_lens {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h ^= bits.len() as u64;
    h ^= (byte_lens.len() as u64) << 32;
    h
}

fn engine_mutex() -> Result<&'static Mutex<CudaEngine>> {
    let r = DEVICE.get_or_init(|| {
        (|| {
            let dev = CudaDevice::new(0).map_err(|e| format!("CudaDevice::new: {e}"))?;
            let ptx = Ptx::from_src(ptx_source().map_err(|e| e.to_string())?);
            dev.load_ptx(ptx, "bitlearn_eval", &["eval_agents"])
                .map_err(|e| format!("load_ptx: {e}"))?;
            Ok(Mutex::new(CudaEngine {
                dev,
                d_genomes: None,
                d_workspace: None,
                d_lengths: None,
                d_bits: None,
                d_byte_lens: None,
                d_nll: None,
                d_bpb: None,
                d_ops: None,
                d_nbits: None,
                h_genomes: Vec::new(),
                h_lengths: Vec::new(),
                stream_len: 0,
                stream_hash: 0,
                cap_pop_n: 0,
                cap_pop: 0,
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

pub fn evaluate_pop_cuda(
    genomes: &[Vec<f32>],
    stream: &CpSlice<'_>,
    cfg: &Config,
) -> Result<Vec<AgentScore>> {
    if genomes.is_empty() {
        return Ok(Vec::new());
    }
    if stream.n_cp < 1 {
        return Ok(genomes
            .iter()
            .map(|g| {
                AgentScore::from_parts(
                    f64::INFINITY,
                    0,
                    g.len(),
                    0,
                    cfg.mem_coeff,
                    cfg.hard_ops_budget,
                    cfg.efficiency_kappa,
                    f64::INFINITY,
                )
            })
            .collect());
    }
    let bpb_marg = pos_bit_marginal_bpb(stream, cfg.eps);

    let pop = genomes.len();
    let n_max = cfg.n_max;
    let need = pop * n_max;
    let n_cp = stream.n_cp;
    let stream_hash = simple_hash_stream(stream.bits, stream.byte_lens);

    let mtx = engine_mutex()?;
    let mut eng = mtx.lock().unwrap_or_else(|e| e.into_inner());

    if eng.cap_pop_n < need {
        eng.d_genomes = Some(eng.dev.alloc_zeros::<f32>(need).context("alloc genomes")?);
        eng.d_workspace = Some(
            eng.dev
                .alloc_zeros::<f32>(need)
                .context("alloc workspace")?,
        );
        eng.h_genomes.resize(need, 0.0);
        eng.cap_pop_n = need;
    }
    if eng.cap_pop < pop {
        eng.d_lengths = Some(eng.dev.alloc_zeros::<u32>(pop).context("alloc lengths")?);
        eng.d_nll = Some(eng.dev.alloc_zeros::<f64>(pop).context("alloc nll")?);
        eng.d_bpb = Some(eng.dev.alloc_zeros::<f64>(pop).context("alloc bpb")?);
        eng.d_ops = Some(eng.dev.alloc_zeros::<u32>(pop).context("alloc ops")?);
        eng.d_nbits = Some(eng.dev.alloc_zeros::<u32>(pop).context("alloc nbits")?);
        eng.h_lengths.resize(pop, 0);
        eng.cap_pop = pop;
    }
    if eng.d_bits.is_none()
        || eng.d_byte_lens.is_none()
        || eng.stream_len != stream.bits.len()
        || eng.stream_hash != stream_hash
    {
        eng.d_bits = Some(eng.dev.htod_sync_copy(stream.bits).context("htod bits")?);
        eng.d_byte_lens = Some(
            eng.dev
                .htod_sync_copy(stream.byte_lens)
                .context("htod byte_lens")?,
        );
        eng.stream_len = stream.bits.len();
        eng.stream_hash = stream_hash;
    }

    let lengths = flatten_genomes_cell_major(genomes, n_max, &mut eng.h_genomes[..need]);
    eng.h_lengths[..pop].copy_from_slice(&lengths);

    let mut d_genomes = eng.d_genomes.take().unwrap();
    let mut d_workspace = eng.d_workspace.take().unwrap();
    let mut d_lengths = eng.d_lengths.take().unwrap();
    let d_bits = eng.d_bits.take().unwrap();
    let d_byte_lens = eng.d_byte_lens.take().unwrap();
    let mut d_nll = eng.d_nll.take().unwrap();
    let mut d_bpb = eng.d_bpb.take().unwrap();
    let mut d_ops = eng.d_ops.take().unwrap();
    let mut d_nbits = eng.d_nbits.take().unwrap();

    // Device buffers are sized to capacity (may exceed this call's pop/n_max).
    // cudarc requires host and device slice lengths match — pad host views to cap.
    let cap_n = eng.cap_pop_n;
    let cap_p = eng.cap_pop;
    if eng.h_genomes.len() < cap_n {
        eng.h_genomes.resize(cap_n, 0.0);
    }
    if eng.h_lengths.len() < cap_p {
        eng.h_lengths.resize(cap_p, 0);
    }
    eng.dev
        .htod_sync_copy_into(&eng.h_genomes[..cap_n], &mut d_genomes)
        .context("htod genomes")?;
    eng.dev
        .htod_sync_copy_into(&eng.h_lengths[..cap_p], &mut d_lengths)
        .context("htod lengths")?;

    let f = eng
        .dev
        .get_func("bitlearn_eval", "eval_agents")
        .ok_or_else(|| anyhow!("kernel missing"))?;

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
                &d_bits,
                &d_byte_lens,
                &mut d_nll,
                &mut d_bpb,
                &mut d_ops,
                &mut d_nbits,
                pop as i32,
                n_max as i32,
                n_cp as i32,
                cfg.ops_per_bit as i32,
                cfg.hard_ops_budget.min(i32::MAX as usize) as i32,
                cfg.eps,
            ),
        )
    };

    eng.d_genomes = Some(d_genomes);
    eng.d_workspace = Some(d_workspace);
    eng.d_lengths = Some(d_lengths);
    eng.d_bits = Some(d_bits);
    eng.d_byte_lens = Some(d_byte_lens);
    eng.d_nll = Some(d_nll);
    eng.d_bpb = Some(d_bpb);
    eng.d_ops = Some(d_ops);
    eng.d_nbits = Some(d_nbits);

    launch.context("launch")?;
    eng.dev.synchronize().context("sync")?;

    // Skip D2H of nll (only bpb/ops/nbits used for selection).
    let bpb = eng.dev.dtoh_sync_copy(eng.d_bpb.as_ref().unwrap())?;
    let ops = eng.dev.dtoh_sync_copy(eng.d_ops.as_ref().unwrap())?;
    let nbits = eng.dev.dtoh_sync_copy(eng.d_nbits.as_ref().unwrap())?;

    let mut out = Vec::with_capacity(pop);
    for i in 0..pop {
        out.push(AgentScore::from_parts(
            bpb[i],
            ops[i] as usize,
            genomes[i].len(),
            nbits[i] as usize,
            cfg.mem_coeff,
            cfg.hard_ops_budget,
            cfg.efficiency_kappa,
            bpb_marg,
        ));
    }
    Ok(out)
}
