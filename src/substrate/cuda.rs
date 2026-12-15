//! GPU-only Boolean-program lives: one fused block per genome, with shared or
//! global wire arenas and precomputed parallel gate levels. No inference fallback.
use std::sync::{Arc, LazyLock};

use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{
    sys::CUdevice_attribute, CudaDevice, CudaFunction, CudaSlice, DeviceRepr, DeviceSlice,
    LaunchAsync, LaunchConfig,
};
use cudarc::nvrtc::Ptx;

use super::{
    circuit_levels, validate_genome, validate_state, BatchScore, Genome, Layout, ScoreRequest,
    State,
};

const MODULE: &str = "bitlearn_substrate";
const FUNCTIONS: &[&str] = &["substrate_shared", "substrate_global"];
const THREADS: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct KernelConfig {
    program_stride: u64,
    arena_stride: u64,
    neutral_prefix_bits: u64,
    score_start_bit: u64,
    score_end_bit: u64,
    total_bits: u64,
    gates: u32,
    state_bits: u32,
    prediction_bits: u32,
    input_count: u32,
}
// SAFETY: repr(C), scalar fields only; mirrored with static assertions in CUDA.
unsafe impl DeviceRepr for KernelConfig {}
const _: () = {
    assert!(std::mem::size_of::<KernelConfig>() == 64);
    assert!(std::mem::offset_of!(KernelConfig, gates) == 48);
};

struct Runtime {
    dev: Arc<CudaDevice>,
    shared_bytes: usize,
    grid_x: u32,
    shared: CudaFunction,
    global: CudaFunction,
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
            threads >= THREADS as i32 && shared_bytes > 16 && grid_x > 0,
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
            shared: function(FUNCTIONS[0])?,
            global: function(FUNCTIONS[1])?,
            dev,
            // Account for the two static shared prediction scalars and padding.
            shared_bytes: shared_bytes as usize - 16,
            grid_x: grid_x as u32,
        }))
    })()
    .map_err(|error| format!("{error:#}"))
});

/// Grow-only device allocations and host staging survive batches. An exact
/// genome equality cache avoids stale schedules and repeated genotype uploads.
/// Every score launch initializes from birth, never the preceding terminal state.
pub struct Engine {
    runtime: Arc<Runtime>,
    layout: Layout,
    config: KernelConfig,
    shared_bytes: u32,
    programs: Option<CudaSlice<u32>>,
    states: Option<CudaSlice<u32>>,
    arena: Option<CudaSlice<u8>>,
    inputs: Option<CudaSlice<u8>>,
    targets: Option<CudaSlice<u8>>,
    losses: Option<CudaSlice<f64>>,
    cached_genomes: Vec<Genome>,
    host_programs: Vec<u32>,
    host_states: Vec<u32>,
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
        *buffer = None;
        // SAFETY: each live element is initialized before a kernel reads it.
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
    host.try_reserve(bytes.len().saturating_sub(host.len()))
        .context("reserving substrate byte cache")?;
    // Invalidate before any device mutation: even failed copies cannot leave a
    // host cache that claims the previous bytes still reside on the device.
    host.clear();
    grow(dev, device, bytes.len().max(1))?;
    if !bytes.is_empty() {
        dev.htod_sync_copy_into(
            bytes,
            &mut device.as_mut().unwrap().slice_mut(..bytes.len()),
        )
        .context("uploading substrate bytes")?;
    }
    host.extend_from_slice(bytes);
    Ok(())
}

impl Engine {
    pub fn new(layout: &Layout) -> Result<Self> {
        layout.validate()?;
        let program_stride = layout
            .gates
            .checked_mul(6)
            .and_then(|n| {
                layout
                    .state_bits
                    .checked_mul(2)
                    .and_then(|m| n.checked_add(m))
            })
            .and_then(|n| n.checked_add(layout.prediction_bits as usize + 3))
            .ok_or_else(|| anyhow!("substrate program size overflow"))?;
        checked_bytes::<u32>(program_stride)?;
        let arena_stride = layout
            .wire_count()
            .checked_add(layout.state_bits)
            .ok_or_else(|| anyhow!("substrate arena size overflow"))?;
        checked_bytes::<u8>(arena_stride)?;
        let runtime = RUNTIME
            .as_ref()
            .map_err(|error| anyhow!("substrate CUDA unavailable: {error}"))?
            .clone();
        let shared_bytes = if arena_stride <= runtime.shared_bytes {
            arena_stride as u32
        } else {
            0
        };
        Ok(Self {
            config: KernelConfig {
                program_stride: program_stride as u64,
                arena_stride: arena_stride as u64,
                neutral_prefix_bits: 0,
                score_start_bit: 0,
                score_end_bit: 0,
                total_bits: 0,
                gates: layout.gates as u32,
                state_bits: layout.state_bits as u32,
                prediction_bits: layout.prediction_bits,
                input_count: layout.input_count() as u32,
            },
            runtime,
            layout: layout.clone(),
            shared_bytes,
            programs: None,
            states: None,
            arena: None,
            inputs: None,
            targets: None,
            losses: None,
            cached_genomes: Vec::new(),
            host_programs: Vec::new(),
            host_states: Vec::new(),
            host_inputs: Vec::new(),
            host_targets: Vec::new(),
        })
    }

    pub fn mode(&self) -> &'static str {
        if self.shared_bytes > 0 {
            "shared-fused"
        } else {
            "global-fused"
        }
    }

    fn prepare(&mut self, genomes: &[Genome]) -> Result<()> {
        ensure!(
            !genomes.is_empty(),
            "substrate batch must contain at least one genome"
        );
        ensure!(
            genomes.len() <= self.runtime.grid_x as usize,
            "substrate batch exceeds CUDA grid capacity"
        );
        let program_count = genomes
            .len()
            .checked_mul(self.config.program_stride as usize)
            .ok_or_else(|| anyhow!("substrate program population size overflow"))?;
        let state_count = genomes
            .len()
            .checked_mul(self.layout.state_bits + 1)
            .ok_or_else(|| anyhow!("substrate memory population size overflow"))?;
        let arena_count = if self.shared_bytes > 0 {
            1
        } else {
            genomes
                .len()
                .checked_mul(self.config.arena_stride as usize)
                .ok_or_else(|| anyhow!("substrate arena population size overflow"))?
        };
        checked_bytes::<u32>(program_count)?;
        checked_bytes::<u32>(state_count)?;
        checked_bytes::<u8>(arena_count)?;
        if self.cached_genomes != genomes {
            for genome in genomes {
                validate_genome(&self.layout, genome)?;
            }
            self.host_programs.clear();
            self.host_programs
                .try_reserve(program_count)
                .context("reserving substrate packed programs")?;
            for genome in genomes {
                let levels = circuit_levels(&self.layout, genome)?;
                for gate in &genome.gates {
                    self.host_programs.extend_from_slice(&gate.sources);
                }
                self.host_programs
                    .extend(genome.gates.iter().map(|gate| u32::from(gate.table)));
                self.host_programs
                    .extend(genome.initial_state.iter().map(|&bit| u32::from(bit)));
                self.host_programs.extend_from_slice(&genome.next_state);
                self.host_programs.extend_from_slice(&genome.outputs);
                self.host_programs.push(genome.initial_prediction);
                for level in &levels {
                    self.host_programs
                        .extend(level.iter().map(|&gate| gate as u32));
                }
                let mut offset = 0;
                self.host_programs.push(offset);
                for level in &levels {
                    offset += level.len() as u32;
                    self.host_programs.push(offset);
                }
                self.host_programs.resize(
                    self.host_programs.len() + self.layout.gates - levels.len(),
                    0,
                );
                self.host_programs.push(levels.len() as u32);
            }
            self.cached_genomes.clear();
            grow(&self.runtime.dev, &mut self.programs, program_count)?;
            self.runtime
                .dev
                .htod_sync_copy_into(
                    &self.host_programs,
                    &mut self.programs.as_mut().unwrap().slice_mut(..program_count),
                )
                .context("uploading substrate programs and level schedules")?;
            self.cached_genomes.extend_from_slice(genomes);
        }
        grow(&self.runtime.dev, &mut self.states, state_count)?;
        grow(&self.runtime.dev, &mut self.arena, arena_count)?;
        grow(&self.runtime.dev, &mut self.losses, genomes.len())?;
        Ok(())
    }

    fn launch(
        &mut self,
        count: usize,
        config: KernelConfig,
        transition: bool,
        capture: bool,
        equal_targets: bool,
    ) -> Result<()> {
        let function = if self.shared_bytes > 0 {
            &self.runtime.shared
        } else {
            &self.runtime.global
        };
        let launch = LaunchConfig {
            grid_dim: (count as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: self.shared_bytes,
        };
        let targets = if equal_targets {
            self.inputs.as_ref().unwrap()
        } else {
            self.targets.as_ref().unwrap()
        };
        // SAFETY: validation proves every wire and schedule index valid; one
        // block exclusively owns each arena/state/loss, including global mode.
        unsafe {
            function.clone().launch(
                launch,
                (
                    self.programs.as_ref().unwrap(),
                    self.states.as_mut().unwrap(),
                    self.arena.as_mut().unwrap(),
                    self.inputs.as_ref().unwrap(),
                    targets,
                    self.losses.as_mut().unwrap(),
                    config,
                    u32::from(transition),
                    u32::from(capture),
                ),
            )
        }
        .context("executing fused Boolean substrate lives")
    }

    fn download_states(&mut self, count: usize) -> Result<Vec<State>> {
        let stride = self.layout.state_bits + 1;
        self.host_states.resize(count * stride, 0);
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
            .context("downloading substrate terminal states")?;
        self.host_states
            .chunks_exact(stride)
            .map(|saved| {
                ensure!(
                    saved[..self.layout.state_bits].iter().all(|&bit| bit <= 1),
                    "substrate CUDA produced nonbinary memory"
                );
                let state = State {
                    bits: saved[..self.layout.state_bits]
                        .iter()
                        .map(|&bit| bit as u8)
                        .collect(),
                    prediction: saved[self.layout.state_bits],
                };
                validate_state(&self.layout, &state)
                    .context("substrate CUDA produced invalid terminal state")?;
                Ok(state)
            })
            .collect()
    }

    pub fn score(
        &mut self,
        genomes: &[Genome],
        inputs: &[u8],
        targets: &[u8],
        request: &ScoreRequest,
    ) -> Result<BatchScore> {
        request.validate(&self.layout, inputs, targets)?;
        self.prepare(genomes)?;
        upload_cached(
            &self.runtime.dev,
            &mut self.inputs,
            &mut self.host_inputs,
            inputs,
        )?;
        if inputs != targets {
            upload_cached(
                &self.runtime.dev,
                &mut self.targets,
                &mut self.host_targets,
                targets,
            )?;
        }
        let mut config = self.config;
        config.neutral_prefix_bits = request.neutral_prefix_bits as u64;
        config.score_start_bit = request.score_start_bit as u64;
        config.score_end_bit = request.score_end_bit as u64;
        config.total_bits = (inputs.len() * 8) as u64;
        self.launch(
            genomes.len(),
            config,
            false,
            request.capture_terminal,
            inputs == targets,
        )?;
        let loss_bits = self
            .runtime
            .dev
            .dtoh_sync_copy(&self.losses.as_ref().unwrap().slice(..genomes.len()))
            .context("downloading substrate f64 losses")?;
        ensure!(
            loss_bits
                .iter()
                .all(|loss| loss.is_finite() && *loss >= 0.0),
            "substrate CUDA produced nonfinite or negative loss"
        );
        let terminal = if request.capture_terminal {
            Some(self.download_states(genomes.len())?)
        } else {
            None
        };
        Ok(BatchScore {
            loss_bits,
            terminal,
        })
    }

    pub fn transition(
        &mut self,
        genomes: &[Genome],
        states: &[State],
        outcomes: &[u8],
        valid: &[u8],
    ) -> Result<Vec<State>> {
        ensure!(
            states.len() == genomes.len()
                && outcomes.len() == genomes.len()
                && valid.len() == genomes.len(),
            "substrate transition batch lengths must match"
        );
        ensure!(
            outcomes.iter().chain(valid).all(|&bit| bit <= 1),
            "substrate transition ports must be binary"
        );
        for state in states {
            validate_state(&self.layout, state)?;
        }
        self.prepare(genomes)?;
        self.host_states.clear();
        self.host_states
            .try_reserve(states.len() * (self.layout.state_bits + 1))
            .context("reserving substrate transition staging")?;
        for state in states {
            self.host_states
                .extend(state.bits.iter().map(|&bit| u32::from(bit)));
            self.host_states.push(state.prediction);
        }
        self.runtime
            .dev
            .htod_sync_copy_into(
                &self.host_states,
                &mut self
                    .states
                    .as_mut()
                    .unwrap()
                    .slice_mut(..self.host_states.len()),
            )
            .context("uploading substrate transition states")?;
        upload_cached(
            &self.runtime.dev,
            &mut self.inputs,
            &mut self.host_inputs,
            outcomes,
        )?;
        upload_cached(
            &self.runtime.dev,
            &mut self.targets,
            &mut self.host_targets,
            valid,
        )?;
        let mut config = self.config;
        config.total_bits = 1;
        self.launch(genomes.len(), config, true, true, false)?;
        self.download_states(genomes.len())
    }
}
