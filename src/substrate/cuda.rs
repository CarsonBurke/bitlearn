//! GPU-only substrate execution. Small worlds run fused in shared memory;
//! larger worlds retain two particle-mask fields on device between launches.

use std::sync::{Arc, LazyLock};

use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{
    sys::CUdevice_attribute, CudaDevice, CudaFunction, CudaSlice, DeviceRepr, DeviceSlice,
    LaunchAsync, LaunchConfig,
};
use cudarc::nvrtc::Ptx;

use super::{validate_state, BatchScore, ScoreRequest, Shape};

const MODULE: &str = "bitlearn_substrate";
const FUNCTIONS: &[&str] = &[
    "substrate_advance_shared",
    "substrate_score_shared",
    "substrate_advance_global",
    "substrate_observe_reveal",
];
const THREADS: u32 = 256;

/// Must match kernels/substrate.cu, including explicit trailing padding.
#[repr(C)]
#[derive(Clone, Copy)]
struct KernelConfig {
    dims: [u64; 4],
    strides: [u64; 4],
    volume: u64,
    worlds: u64,
    input: u64,
    output_start: u64,
    output_count: u64,
    neutral_prefix_bits: u64,
    score_start_bit: u64,
    score_end_bit: u64,
    total_bits: u64,
    steps_per_bit: u32,
    dimensions: u32,
    channels: u32,
    reserved: u32,
}

// SAFETY: repr(C), only fixed-size scalar arrays/scalars, and no host pointers.
unsafe impl DeviceRepr for KernelConfig {}
const _: () = {
    assert!(std::mem::size_of::<KernelConfig>() == 152);
    assert!(std::mem::offset_of!(KernelConfig, total_bits) == 128);
    assert!(std::mem::offset_of!(KernelConfig, steps_per_bit) == 136);
    assert!(std::mem::offset_of!(KernelConfig, channels) == 144);
};

struct Runtime {
    dev: Arc<CudaDevice>,
    shared_bytes: usize,
    grid_x: u32,
    advance_shared: CudaFunction,
    score_shared: CudaFunction,
    advance_global: CudaFunction,
    observe_reveal: CudaFunction,
}

static RUNTIME: LazyLock<Result<Arc<Runtime>, String>> = LazyLock::new(|| {
    (|| -> Result<Arc<Runtime>> {
        let error = include_str!(concat!(env!("OUT_DIR"), "/substrate.error"));
        ensure!(
            error.is_empty(),
            "substrate CUDA kernel compilation failed: {error}"
        );
        let dev = CudaDevice::new(0).context("initializing substrate CUDA device 0")?;
        let shared_bytes =
            dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
        let grid_x = dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)?;
        let threads =
            dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
        ensure!(
            threads >= THREADS as i32 && shared_bytes > 0 && grid_x > 0,
            "CUDA device does not support substrate launch requirements"
        );
        dev.load_ptx(
            Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/substrate.ptx"))),
            MODULE,
            FUNCTIONS,
        )
        .context("loading substrate CUDA PTX")?;
        let function = |name| {
            dev.get_func(MODULE, name)
                .ok_or_else(|| anyhow!("substrate CUDA kernel missing: {name}"))
        };
        Ok(Arc::new(Runtime {
            advance_shared: function(FUNCTIONS[0])?,
            score_shared: function(FUNCTIONS[1])?,
            advance_global: function(FUNCTIONS[2])?,
            observe_reveal: function(FUNCTIONS[3])?,
            dev,
            shared_bytes: shared_bytes as usize,
            // Grid-stride kernels support arbitrary batch sizes without huge grids.
            grid_x: (grid_x as u32).min(65_535),
        }))
    })()
    .map_err(|error| format!("{error:#}"))
});

/// Grow-only allocations and host staging are reused across generations/windows.
/// The public calls upload each fresh initial population exactly once. There are
/// no host transfers between steps or bits, and scoring downloads only losses
/// unless terminal capture was explicitly requested.
pub struct Engine {
    runtime: Arc<Runtime>,
    shape: Shape,
    config: KernelConfig,
    shared_bytes: u32,
    states: Option<CudaSlice<u64>>,
    next: Option<CudaSlice<u64>>,
    inputs: Option<CudaSlice<u8>>,
    targets: Option<CudaSlice<u8>>,
    losses: Option<CudaSlice<f64>>,
    host_states: Vec<u64>,
    host_inputs: Vec<u8>,
    host_targets: Vec<u8>,
}

fn checked_bytes<T>(count: usize) -> Result<usize> {
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| anyhow!("substrate allocation byte count overflow"))?;
    ensure!(
        bytes <= isize::MAX as usize,
        "substrate allocation exceeds addressable size"
    );
    Ok(bytes)
}

fn grow<T: DeviceRepr>(
    dev: &Arc<CudaDevice>,
    buffer: &mut Option<CudaSlice<T>>,
    count: usize,
) -> Result<()> {
    checked_bytes::<T>(count)?;
    if buffer.as_ref().is_none_or(|buffer| buffer.len() < count) {
        // The old staging contents are dead. Release before allocating so growing
        // a legal batch does not temporarily require two complete populations.
        *buffer = None;
        // SAFETY: every live element is written by upload or a kernel before read.
        *buffer = Some(
            unsafe { dev.alloc(count) }
                .context("allocating substrate CUDA staging (no CPU fallback)")?,
        );
    }
    Ok(())
}

fn upload_cached(
    dev: &Arc<CudaDevice>,
    device: &mut Option<CudaSlice<u8>>,
    host: &mut Vec<u8>,
    bytes: &[u8],
) -> Result<()> {
    if host.as_slice() == bytes && device.is_some() {
        return Ok(());
    }
    checked_bytes::<u8>(bytes.len())?;
    // Reserve before modifying the cache, so a failed host allocation cannot
    // make its equality check describe bytes that were never uploaded.
    if host.capacity() < bytes.len() {
        host.try_reserve_exact(bytes.len().saturating_sub(host.len()))
            .context("reserving substrate byte staging")?;
    }
    grow(dev, device, bytes.len())?;
    dev.htod_sync_copy_into(
        bytes,
        &mut device.as_mut().unwrap().slice_mut(..bytes.len()),
    )
    .context("uploading substrate raw bytes")?;
    host.clear();
    host.extend_from_slice(bytes);
    Ok(())
}

fn advance_global(
    runtime: &Runtime,
    states: &mut CudaSlice<u64>,
    next: &mut CudaSlice<u64>,
    config: KernelConfig,
    launch: LaunchConfig,
    steps: u64,
) -> Result<()> {
    for _ in 0..steps {
        // SAFETY: disjoint buffers cover every world. Each launch completes a
        // synchronous stream-collide step before the same stream reads its output.
        unsafe {
            runtime
                .advance_global
                .clone()
                .launch(launch, (&*states, &mut *next, config))
        }
        .context("advancing global substrate stream-collide step")?;
        std::mem::swap(states, next);
    }
    Ok(())
}

impl Engine {
    pub fn new(shape: &Shape) -> Result<Self> {
        shape.validate()?;
        let shared_count = shape
            .volume()
            .checked_mul(2)
            .ok_or_else(|| anyhow!("substrate shared field size overflow"))?;
        let bytes = checked_bytes::<u64>(shared_count)?;
        let runtime = RUNTIME
            .as_ref()
            .map_err(|error| anyhow!("substrate CUDA unavailable: {error}"))?
            .clone();
        let mut config = KernelConfig {
            dims: [1; 4],
            strides: [0; 4],
            volume: shape.volume() as u64,
            worlds: 0,
            input: 0,
            output_start: 0,
            output_count: 0,
            neutral_prefix_bits: 0,
            score_start_bit: 0,
            score_end_bit: 0,
            total_bits: 0,
            steps_per_bit: 0,
            dimensions: shape.dims.len() as u32,
            channels: shape.channel_count() as u32,
            reserved: 0,
        };
        for (axis, stride) in shape.strides().into_iter().enumerate() {
            config.dims[axis] = shape.dims[axis] as u64;
            config.strides[axis] = stride as u64;
        }
        let shared_bytes = if bytes <= runtime.shared_bytes {
            bytes as u32
        } else {
            0
        };
        Ok(Self {
            runtime,
            shape: shape.clone(),
            config,
            shared_bytes,
            states: None,
            next: None,
            inputs: None,
            targets: None,
            losses: None,
            host_states: Vec::new(),
            host_inputs: Vec::new(),
            host_targets: Vec::new(),
        })
    }

    pub fn execution_mode(&self) -> &'static str {
        if self.shared_bytes > 0 {
            "shared-fused"
        } else {
            "global-tiled"
        }
    }

    fn launch_config(&self, work: u64, per_world: bool) -> LaunchConfig {
        let blocks = if per_world {
            work
        } else {
            work.div_ceil(THREADS as u64)
        };
        LaunchConfig {
            grid_dim: (blocks.min(self.runtime.grid_x as u64) as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: if per_world { self.shared_bytes } else { 0 },
        }
    }

    fn upload_states(&mut self, states: &[Vec<u64>]) -> Result<KernelConfig> {
        ensure!(
            !states.is_empty(),
            "substrate batch must contain at least one world"
        );
        let count = states
            .len()
            .checked_mul(self.shape.volume())
            .ok_or_else(|| anyhow!("substrate population size overflow"))?;
        checked_bytes::<u64>(count)?;
        for state in states {
            validate_state(&self.shape, state)?;
        }
        self.host_states.clear();
        self.host_states
            .try_reserve_exact(count)
            .context("reserving substrate population staging")?;
        grow(&self.runtime.dev, &mut self.states, count)?;
        if self.shared_bytes == 0 {
            grow(&self.runtime.dev, &mut self.next, count)?;
        }
        for state in states {
            self.host_states.extend_from_slice(state);
        }
        self.runtime
            .dev
            .htod_sync_copy_into(
                &self.host_states,
                &mut self.states.as_mut().unwrap().slice_mut(..count),
            )
            .context("uploading substrate initial population")?;
        let mut config = self.config;
        config.worlds = states.len() as u64;
        Ok(config)
    }

    fn download_states(&mut self) -> Result<Vec<Vec<u64>>> {
        self.runtime
            .dev
            .dtoh_sync_copy_into(
                &self
                    .states
                    .as_ref()
                    .unwrap()
                    .slice(..self.host_states.len()),
                &mut self.host_states,
            )
            .context("downloading substrate terminal population")?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(self.host_states.len() / self.shape.volume())
            .context("reserving substrate terminal worlds")?;
        for state in self.host_states.chunks_exact(self.shape.volume()) {
            validate_state(&self.shape, state)
                .context("substrate CUDA produced invalid terminal state")?;
            let mut world = Vec::new();
            world
                .try_reserve_exact(state.len())
                .context("reserving substrate terminal state")?;
            world.extend_from_slice(state);
            result.push(world);
        }
        Ok(result)
    }

    pub fn advance(&mut self, states: &[Vec<u64>], steps: u64) -> Result<Vec<Vec<u64>>> {
        let config = self.upload_states(states)?;
        if self.shared_bytes > 0 {
            let launch = self.launch_config(config.worlds, true);
            // SAFETY: validated config/buffers; each block owns one disjoint world.
            unsafe {
                self.runtime
                    .advance_shared
                    .clone()
                    .launch(launch, (self.states.as_mut().unwrap(), config, steps))
            }
            .context("advancing shared-memory substrate")?;
        } else {
            let launch = self.launch_config(config.worlds * config.volume, false);
            advance_global(
                &self.runtime,
                self.states.as_mut().unwrap(),
                self.next.as_mut().unwrap(),
                config,
                launch,
                steps,
            )?;
        }
        self.download_states()
    }

    pub fn score(
        &mut self,
        states: &[Vec<u64>],
        inputs: &[u8],
        targets: &[u8],
        request: &ScoreRequest,
    ) -> Result<BatchScore> {
        request.validate(&self.shape, inputs, targets)?;
        let mut config = self.upload_states(states)?;
        let dev = &self.runtime.dev;
        upload_cached(dev, &mut self.inputs, &mut self.host_inputs, inputs)?;
        if inputs != targets {
            upload_cached(dev, &mut self.targets, &mut self.host_targets, targets)?;
        }
        grow(dev, &mut self.losses, states.len())?;
        config.input = request.boundary.input as u64;
        config.output_start = request.boundary.output_start as u64;
        config.output_count = request.boundary.output_count as u64;
        config.neutral_prefix_bits = request.neutral_prefix_bits as u64;
        config.score_start_bit = request.score_start_bit as u64;
        config.score_end_bit = request.score_end_bit as u64;
        config.total_bits = (inputs.len() * 8) as u64;
        config.steps_per_bit = request.boundary.steps_per_bit;
        let device_targets = if inputs == targets {
            self.inputs.as_ref().unwrap()
        } else {
            self.targets.as_ref().unwrap()
        };
        if self.shared_bytes > 0 {
            let launch = self.launch_config(config.worlds, true);
            // SAFETY: validated ranges and initialized inputs/state; each world
            // exclusively owns its state and one fully written loss element.
            unsafe {
                self.runtime.score_shared.clone().launch(
                    launch,
                    (
                        self.states.as_mut().unwrap(),
                        self.inputs.as_ref().unwrap(),
                        device_targets,
                        self.losses.as_mut().unwrap(),
                        config,
                        u32::from(request.capture_terminal),
                    ),
                )
            }
            .context("scoring fused substrate raw-bit lives")?;
        } else {
            let observe = self.launch_config(config.worlds, false);
            let step = self.launch_config(config.worlds * config.volume, false);
            for bit in 0..config.total_bits {
                // SAFETY: one thread per world, with loss initialized at bit zero.
                unsafe {
                    self.runtime.observe_reveal.clone().launch(
                        observe,
                        (
                            self.states.as_mut().unwrap(),
                            self.inputs.as_ref().unwrap(),
                            device_targets,
                            self.losses.as_mut().unwrap(),
                            config,
                            bit,
                        ),
                    )
                }
                .context("observing and revealing substrate raw bit")?;
                advance_global(
                    &self.runtime,
                    self.states.as_mut().unwrap(),
                    self.next.as_mut().unwrap(),
                    config,
                    step,
                    config.steps_per_bit as u64,
                )?;
            }
        }
        let loss_bits = dev
            .dtoh_sync_copy(&self.losses.as_ref().unwrap().slice(..states.len()))
            .context("downloading substrate f64 losses")?;
        ensure!(
            loss_bits
                .iter()
                .all(|loss| loss.is_finite() && *loss >= 0.0),
            "substrate CUDA produced nonfinite or negative loss"
        );
        let terminal = if request.capture_terminal {
            Some(self.download_states()?)
        } else {
            None
        };
        Ok(BatchScore {
            loss_bits,
            terminal,
        })
    }
}
