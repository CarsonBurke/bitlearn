//! CUDA lives for the soft universal computer: one thread per genome,
//! f32 semantics mirroring the CPU reference in `super`, double loss
//! accumulation. Layout limits match the kernel's local-array bounds.

use std::sync::{Arc, LazyLock};

use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaFunction, DeviceRepr, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::Ptx;

use super::{
    encode_decoded, evolve_with_scorer, EvolveConfig, GenerationStats, Genome, Layout,
    PopulationCheckpoint,
};

const MODULE: &str = "bitlearn_softcpu";
const FUNCTION: &str = "softcpu_lives";
const THREADS: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy)]
struct SoftConfig {
    instr_stride: u64,
    genome_stride: u64,
    total_bytes: u64,
    segment_bytes: u64,
    regs: u32,
    ram: u32,
    prog: u32,
    microsteps: u32,
    n_segments: u32,
    population: u32,
    hard_pc: u32,
    soft_ops: u32,
    fetch_restart: u32,
    life_bytes: u32,
}
// SAFETY: repr(C), scalar fields only; size asserted against the kernel ABI.
unsafe impl DeviceRepr for SoftConfig {}
const _: () = assert!(std::mem::size_of::<SoftConfig>() == 72);

struct Runtime {
    dev: Arc<CudaDevice>,
    function: CudaFunction,
}

static RUNTIME: LazyLock<Result<Arc<Runtime>, String>> = LazyLock::new(|| {
    (|| -> Result<Arc<Runtime>> {
        let error = include_str!(concat!(env!("OUT_DIR"), "/softcpu.error"));
        ensure!(error.is_empty(), "softcpu CUDA kernel compilation failed: {error}");
        let dev = CudaDevice::new(0).context("initializing softcpu CUDA device 0")?;
        dev.load_ptx(
            Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/softcpu.ptx"))),
            MODULE,
            &[FUNCTION],
        )
        .context("loading softcpu PTX")?;
        let function = dev
            .get_func(MODULE, FUNCTION)
            .context("missing softcpu kernel function")?;
        Ok(Arc::new(Runtime { dev, function }))
    })()
    // Preserve the anyhow cause chain; a bare `to_string` here reduced
    // every device failure to the top context line and hid the cause.
    .map_err(|e: anyhow::Error| format!("{e:#}"))
});

pub struct Engine {
    runtime: Arc<Runtime>,
    layout: Layout,
}

impl Engine {
    pub fn new(layout: &Layout) -> Result<Self> {
        layout.validate()?;
        ensure!(
            layout.regs <= 32 && layout.ram <= 128 && layout.prog <= 256,
            "layout exceeds kernel local bounds (regs<=32, ram<=128, prog<=256)"
        );
        ensure!(
            layout.lanes == 1
                && !layout.dynamic_steps
                && !layout.dynamic_emit
                && layout.study_steps == 0
                && layout.energy_cost == 0.0,
            "CUDA kernel currently supports scalar fixed-step layouts only (lanes=1, no dynamic_steps/dynamic_emit/study_steps/energy_cost)"
        );
        let runtime = RUNTIME
            .as_ref()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .clone();
        Ok(Self {
            runtime,
            layout: *layout,
        })
    }

    /// Segment losses for every genome over one window of bytes.
    pub fn segment_losses(
        &self,
        genomes: &[Genome],
        bytes: &[u8],
        segment_bytes: usize,
        life_bytes: usize,
    ) -> Result<Vec<Vec<f64>>> {
        ensure!(!genomes.is_empty() && !bytes.is_empty() && segment_bytes > 0, "empty scoring request");
        let layout = &self.layout;
        let n_segments = bytes.len().div_ceil(segment_bytes);
        let (programs, instr_stride, genome_stride, slots) = encode_decoded(layout, genomes);
        let dev = &self.runtime.dev;
        let d_programs = dev.htod_sync_copy(&programs)?;
        let d_bytes = dev.htod_sync_copy(&bytes.to_vec())?;
        let mut d_losses = dev.alloc_zeros::<f64>(genomes.len() * n_segments)?;
        // Kernel ABI: (programs, bytes, losses, ram_scratch, cfg). The
        // hard-PC path keeps RAM in this per-genome global scratch; an
        // earlier kernel revision used local arrays and needed no
        // pointer, and the launch was never updated — passing `cfg`
        // where the pointer belongs segfaulted every CUDA life.
        let mut d_ram = dev.alloc_zeros::<f32>(genomes.len() * layout.ram)?;
        // SAFETY (below): buffers are sized from the same strides the
        // kernel uses; each thread owns one genome's state and loss row
        // and returns immediately beyond the population.
        let cfg = SoftConfig {
            instr_stride: instr_stride as u64,
            genome_stride: genome_stride as u64,
            total_bytes: bytes.len() as u64,
            segment_bytes: segment_bytes as u64,
            regs: layout.regs as u32,
            ram: layout.ram as u32,
            prog: slots as u32,
            microsteps: layout.microsteps as u32,
            n_segments: n_segments as u32,
            population: genomes.len() as u32,
            hard_pc: u32::from(layout.hard_pc),
            soft_ops: u32::from(layout.soft_ops),
            fetch_restart: u32::from(layout.fetch_restart),
            life_bytes: life_bytes as u32,
        };
        // Thread-per-genome kernel only. A warp-per-genome variant was
        // measured slower (104 vs 88 s/gen at pop 4096) and its kernel
        // entry no longer exists; loading it eagerly broke every CUDA
        // run, so the dead path is removed rather than kept for parity.
        let launch = LaunchConfig {
            grid_dim: ((genomes.len() as u32).div_ceil(THREADS), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let function = &self.runtime.function;
        unsafe {
            function
                .clone()
                .launch(launch, (&d_programs, &d_bytes, &mut d_losses, &mut d_ram, cfg))
        }
        .context("executing softcpu CUDA lives")?;
        let flat = dev.dtoh_sync_copy(&d_losses)?;
        Ok(flat
            .chunks_exact(n_segments)
            .map(|c| c.to_vec())
            .collect())
    }
}

/// The shared evolve loop with CUDA life scoring.
pub fn evolve_cuda(
    layout: &Layout,
    cfg: &EvolveConfig,
    data: &[u8],
    observer: &mut dyn FnMut(&GenerationStats),
    checkpointer: &mut dyn FnMut(&PopulationCheckpoint),
) -> Result<(Vec<Genome>, Vec<GenerationStats>)> {
    let engine = Engine::new(layout)?;
    let segment_bytes = cfg.segment_bytes;
    let life_bytes = cfg.segment_bytes * cfg.segments_per_life;
    Ok(evolve_with_scorer(
        layout,
        cfg,
        data,
        &mut |pop, window| {
            engine
                .segment_losses(pop, window, segment_bytes, life_bytes)
                .expect("CUDA segment scoring")
        },
        observer,
        checkpointer,
    ))
}
