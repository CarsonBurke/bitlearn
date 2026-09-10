//! CUDA-only, development-only diagnostic of frozen graph champions.
//! Run through mlq: cargo run --release --example graph_acquisition --
//! --run-dir PATH [PATH ...] --output NEW.json. --verify runs fixtures only
//! when no run directory is supplied. Fixtures are never exported as organisms.
#[cfg(not(feature = "cuda"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("graph_acquisition requires CUDA; no CPU model fallback exists")
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    diagnostic::run()
}

#[cfg(feature = "cuda")]
mod diagnostic {
    use anyhow::{anyhow, ensure, Context, Result};
    use bitlearn::{
        config::DEFAULT_EPS,
        emergence::{
            graph::{self, Graph, Node, Source},
            runner::{Organism, RunArgs, Substrate},
        },
    };
    use clap::Parser;
    use cudarc::{
        driver::{sys::CUdevice_attribute, CudaDevice, LaunchAsync, LaunchConfig},
        nvrtc::{compile_ptx_with_opts, CompileOptions},
    };
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::{
        collections::HashMap,
        fs::{self, OpenOptions},
        io::Write,
        path::{Path, PathBuf},
        sync::Arc,
    };

    const KERNEL: &str = include_str!("../experiments/graph_acquisition.cu");
    const PRODUCTION: &str = include_str!("../kernels/eval_graph.cu");
    const GRAPH_COMMON: &str = include_str!("../kernels/graph_common.cuh");
    const WINDOW: usize = 8192;
    const PREFIX: usize = 4096;
    const EARLY: usize = 64;
    const TOLERANCE: f64 = 1e-9;

    #[derive(Parser)]
    struct Args {
        #[arg(long, num_args = 1..)]
        run_dir: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        /// Independently verify analytic causal fixtures; also mandatory before champion evaluation.
        #[arg(long)]
        verify: bool,
        /// Maximum deterministic disjoint development windows (not random trials).
        #[arg(long, default_value_t = 64)]
        windows: usize,
    }

    #[derive(Deserialize, Serialize)]
    struct Identity {
        path: PathBuf,
        bytes: usize,
        sha256: String,
    }
    #[derive(Deserialize)]
    struct Champion {
        schema: u32,
        args: RunArgs,
        train: Identity,
        development: Identity,
        generation: usize,
        development_bpb: f64,
        organism: Organism,
    }

    fn hash(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }
    fn close(actual: f64, expected: f64, label: &str) -> Result<()> {
        ensure!(
            actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= TOLERANCE,
            "{label}: actual={actual:.17}, expected={expected:.17}, tolerance={TOLERANCE}"
        );
        Ok(())
    }
    fn source(identity: &Identity) -> Result<Vec<u8>> {
        let bytes = fs::read(&identity.path)
            .with_context(|| format!("reading provenance source {}", identity.path.display()))?;
        ensure!(
            bytes.len() == identity.bytes && hash(&bytes) == identity.sha256,
            "source identity changed: {}",
            identity.path.display()
        );
        Ok(bytes)
    }

    // Same stable-ID ABI as production, including dangling node/output = half.
    fn pack(graph: &Graph) -> Result<(Vec<f32>, Vec<i32>, i32)> {
        graph.validate(i32::MAX as usize / 6)?;
        let ids: HashMap<_, _> = graph
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| (node.id, i as i32))
            .collect();
        let resolve = |s| match s {
            Source::Node(id) => ids.get(&id).copied().unwrap_or(-3),
            Source::PreviousInput => -1,
            Source::Zero => -2,
            Source::Half => -3,
            Source::One => -4,
        };
        let mut params = Vec::with_capacity(graph.nodes.len() * 6);
        let mut sources = Vec::with_capacity(graph.nodes.len() * 2);
        for node in &graph.nodes {
            params.extend_from_slice(&node.q);
            params.extend_from_slice(&[node.lambda, node.initial]);
            sources.extend(node.sources.map(resolve));
        }
        Ok((
            params,
            sources,
            ids.get(&graph.output).copied().unwrap_or(-3),
        ))
    }

    // NVRTC supplies device math intrinsics, but not host C library headers.
    // Replace only those headers; keep all production arithmetic unchanged.
    fn nvrtc_source(source: &str) -> Result<String> {
        let mut source = source.to_owned();
        if source.contains("#include \"graph_common.cuh\"") {
            ensure!(
                source.matches("#include \"graph_common.cuh\"").count() == 1,
                "unexpected shared graph include"
            );
            source = source.replacen("#include \"graph_common.cuh\"", GRAPH_COMMON, 1);
        }
        for (header, definitions) in [
            ("#include <math.h>", "#define INFINITY (__int_as_float(0x7f800000))"),
            ("#include <stdint.h>", "typedef unsigned char uint8_t;\ntypedef long long int64_t;\nstatic_assert(sizeof(int64_t) == 8, \"64-bit loop index required\");"),
        ] {
            ensure!(source.matches(header).count() == 1, "unexpected NVRTC header: {header}");
            source = source.replacen(header, definitions, 1);
        }
        Ok(source)
    }

    struct Engine {
        dev: Arc<CudaDevice>,
        custom_ptx_sha256: String,
        reference_ptx_sha256: String,
        instrumented_source_sha256: String,
        compute_architecture: String,
    }
    impl Engine {
        fn new() -> Result<Self> {
            let dev = CudaDevice::new(0).context("initializing CUDA device 0")?;
            let major =
                dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
            let minor =
                dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
            let compute_architecture = format!("compute_{major}{minor}");
            let options = CompileOptions {
                fmad: Some(false),
                options: vec![
                    "--std=c++17".into(),
                    format!("--gpu-architecture={compute_architecture}"),
                ],
                ..Default::default()
            };
            let ptx = compile_ptx_with_opts(nvrtc_source(KERNEL)?, options.clone())
                .context("NVRTC acquisition kernel")?;
            let custom_ptx_sha256 = hash(ptx.to_src().as_bytes());
            dev.load_ptx(ptx, "acquisition", &["graph_acquisition"])?;
            // Production has no public GPU trace API. Add ONLY a write of its
            // already-computed p, preserving every arithmetic/update statement.
            // Fail closed if production changes the exact instrumentation sites.
            let replacements = [
                ("void eval_graph(", "void acquisition_reference("),
                ("double* results, int mask_input", "double* results, double* traces, int mask_input"),
                ("            const int target =", "            traces[int64_t(life) * n_bits + bit] = p;\n            const int target ="),
            ];
            let mut reference = nvrtc_source(PRODUCTION)?;
            for (from, to) in replacements {
                ensure!(
                    reference.matches(from).count() == 1,
                    "production trace instrumentation site changed: {from}"
                );
                reference = reference.replacen(from, to, 1);
            }
            let instrumented_source_sha256 = hash(reference.as_bytes());
            let ptx = compile_ptx_with_opts(&reference, options)
                .context("NVRTC production trace kernel")?;
            let reference_ptx_sha256 = hash(ptx.to_src().as_bytes());
            dev.load_ptx(ptx, "acquisition_reference", &["acquisition_reference"])?;
            Ok(Self {
                dev,
                custom_ptx_sha256,
                reference_ptx_sha256,
                instrumented_source_sha256,
                compute_architecture,
            })
        }
        fn launch_config(&self, graph: &Graph, count: usize) -> Result<LaunchConfig> {
            let shared = graph
                .nodes
                .len()
                .checked_mul(8)
                .context("shared-memory overflow")?;
            let max_shared = self
                .dev
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?
                as usize;
            let max_grid = self
                .dev
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)?
                as usize;
            ensure!(shared <= max_shared, "graph needs {shared} shared bytes, device supports {max_shared}; no truncation or CPU fallback");
            ensure!(
                count > 0 && count <= max_grid && count <= i32::MAX as usize / 7,
                "invalid life batch size"
            );
            let threads = graph.nodes.len().next_power_of_two().clamp(32, 256);
            ensure!(
                threads
                    <= self
                        .dev
                        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?
                        as usize,
                "device thread limit exceeded"
            );
            Ok(LaunchConfig {
                grid_dim: (count as u32, 1, 1),
                block_dim: (threads as u32, 1, 1),
                shared_mem_bytes: shared as u32,
            })
        }
        fn custom(
            &self,
            graph: &Graph,
            inputs: &[u8],
            targets: &[u8],
            lives: &[[i32; 7]],
        ) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
            ensure!(
                inputs.len() <= i32::MAX as usize && targets.len() <= i32::MAX as usize,
                "byte indexing overflow"
            );
            let mut trace_len = 0usize;
            for &[offset, len, prefix, mode, donor, target, trace] in lives {
                ensure!(
                    offset >= 0
                        && len > 0
                        && prefix >= 0
                        && prefix <= len
                        && (0..=4).contains(&mode)
                        && donor >= 0
                        && target >= 0
                        && trace >= -1,
                    "invalid life metadata"
                );
                ensure!(
                    offset as usize + len as usize <= inputs.len()
                        && target as usize + len as usize <= targets.len()
                        && donor as usize + prefix as usize <= inputs.len(),
                    "life outside buffers"
                );
                if trace >= 0 {
                    trace_len = trace_len.max(trace as usize + len as usize * 8);
                }
            }
            ensure!(trace_len <= i32::MAX as usize, "trace indexing overflow");
            let (params, sources, output) = pack(graph)?;
            let config = self.launch_config(graph, lives.len())?;
            let params = self.dev.htod_sync_copy(&params)?;
            let sources = self.dev.htod_sync_copy(&sources)?;
            let metadata: Vec<_> = lives.iter().flatten().copied().collect();
            let metadata = self.dev.htod_sync_copy(&metadata)?;
            let inputs = self.dev.htod_sync_copy(inputs)?;
            let targets = self.dev.htod_sync_copy(targets)?;
            let mut results = self.dev.alloc_zeros::<f64>(lives.len() * 3)?;
            let mut traces = self.dev.alloc_zeros::<f64>(trace_len.max(1))?;
            let function = self
                .dev
                .get_func("acquisition", "graph_acquisition")
                .context("missing diagnostic kernel")?;
            unsafe {
                function.launch(
                    config,
                    (
                        &params,
                        &sources,
                        &metadata,
                        &inputs,
                        &targets,
                        &mut results,
                        &mut traces,
                        graph.nodes.len() as i32,
                        output,
                        DEFAULT_EPS,
                    ),
                )
            }?;
            let results = self.dev.dtoh_sync_copy(&results)?;
            ensure!(
                results.iter().all(|v| v.is_finite()),
                "nonfinite diagnostic loss"
            );
            let results = results
                .chunks_exact(3)
                .map(|r| [r[0], r[1], r[2]])
                .collect();
            let traces = if trace_len == 0 {
                Vec::new()
            } else {
                self.dev.dtoh_sync_copy(&traces)?
            };
            Ok((results, traces))
        }
        // Equal-sized, independent windows, all batched; used only for parity.
        fn production_trace(
            &self,
            graph: &Graph,
            bytes: &[u8],
            window: usize,
            masked: bool,
        ) -> Result<(Vec<f64>, Vec<f64>)> {
            ensure!(
                window > 0
                    && !bytes.is_empty()
                    && bytes.len() % window == 0
                    && bytes.len() <= i32::MAX as usize / 8,
                "invalid reference trace batch"
            );
            let count = bytes.len() / window;
            let (params, sources, output) = pack(graph)?;
            let config = self.launch_config(graph, count)?;
            let metadata: Vec<_> = (0..count)
                .flat_map(|i| {
                    [
                        0,
                        graph.nodes.len() as i32,
                        output,
                        (i * window) as i32,
                        window as i32,
                    ]
                })
                .collect();
            let params = self.dev.htod_sync_copy(&params)?;
            let sources = self.dev.htod_sync_copy(&sources)?;
            let metadata = self.dev.htod_sync_copy(&metadata)?;
            let bytes_device = self.dev.htod_sync_copy(bytes)?;
            let mut results = self.dev.alloc_zeros::<f64>(count)?;
            let mut traces = self.dev.alloc_zeros::<f64>(bytes.len() * 8)?;
            let function = self
                .dev
                .get_func("acquisition_reference", "acquisition_reference")
                .context("missing instrumented production kernel")?;
            unsafe {
                function.launch(
                    config,
                    (
                        &params,
                        &sources,
                        &metadata,
                        &bytes_device,
                        &mut results,
                        &mut traces,
                        i32::from(masked),
                        DEFAULT_EPS,
                    ),
                )
            }?;
            Ok((
                self.dev.dtoh_sync_copy(&results)?,
                self.dev.dtoh_sync_copy(&traces)?,
            ))
        }
        fn parity(&self, graph: &Graph, bytes: &[u8], window: usize) -> Result<Value> {
            ensure!(
                window > 0
                    && !bytes.is_empty()
                    && bytes.len() % window == 0
                    && bytes.len() <= i32::MAX as usize / 8,
                "invalid parity windows"
            );
            let count = bytes.len() / window;
            let mut max_prediction_error = 0.0f64;
            let mut max_loss_error = 0.0f64;
            for masked in [false, true] {
                let lives: Vec<_> = (0..count)
                    .map(|i| {
                        [
                            (i * window) as i32,
                            window as i32,
                            0,
                            i32::from(masked),
                            0,
                            (i * window) as i32,
                            (i * window * 8) as i32,
                        ]
                    })
                    .collect();
                let (custom, trace) = self.custom(graph, bytes, bytes, &lives)?;
                let (reference, production_trace) =
                    self.production_trace(graph, bytes, window, masked)?;
                ensure!(
                    trace.len() == production_trace.len(),
                    "trace length mismatch"
                );
                for (&actual, &expected) in trace.iter().zip(&production_trace) {
                    close(actual, expected, "production prediction parity")?;
                    max_prediction_error = max_prediction_error.max((actual - expected).abs());
                }
                for (i, chunk) in bytes.chunks_exact(window).enumerate() {
                    // Use the actual production API, not just our instrumented
                    // build, to verify EACH normal/masked per-window score.
                    let production = graph::evaluate_windowed_cuda(
                        std::slice::from_ref(graph),
                        chunk,
                        window,
                        masked,
                    )?[0];
                    let actual = custom[i][0] / window as f64;
                    close(actual, production, "production API per-window loss parity")?;
                    close(
                        reference[i],
                        production,
                        "instrumented production loss parity",
                    )?;
                    max_loss_error = max_loss_error.max((actual - production).abs());
                }
            }
            Ok(
                json!({"windows":count,"bytes_per_window":window,"normal_and_masked":true,
                "predictions_compared":bytes.len() * 8 * 2,"max_prediction_error":max_prediction_error,
                "max_per_window_bpb_error":max_loss_error,"absolute_tolerance":TOLERANCE}),
            )
        }
    }

    // Analytic readout fixtures, solely executable specifications of causality.
    // Neither these graphs nor these bytes enter any training or selection path.
    fn fixtures(engine: &Engine) -> Result<Value> {
        let input_node = Node {
            id: 42,
            sources: [Source::PreviousInput, Source::Half],
            q: [0.0, 0.0, 1.0, 1.0],
            lambda: 1.0,
            initial: 0.5,
        };
        let immediate = Graph {
            nodes: vec![input_node.clone()],
            output: 42,
            next_id: 100,
        };
        let delay = Graph {
            nodes: vec![
                Node {
                    id: 7,
                    sources: [Source::Node(42), Source::Half],
                    q: [0.0, 0.0, 1.0, 1.0],
                    lambda: 1.0,
                    initial: 0.25,
                },
                input_node,
            ],
            output: 7,
            next_id: 100,
        };
        // Real prefix ends 00; donor ends 11. Query targets and previous input
        // at its boundary must remain real in ALL arms, not donor or neutral.
        let bytes = [0x00, 0xa5, 0x3c, 0xff, 0xa5, 0x3c];
        let lives = [
            [0, 3, 1, 2, 3, 0, 0],
            [0, 3, 1, 3, 3, 0, 24],
            [0, 3, 1, 4, 3, 0, 48],
        ];
        let (losses, immediate_trace) = engine.custom(&immediate, &bytes, &bytes, &lives)?;
        let (_, delayed_trace) = engine.custom(&delay, &bytes, &bytes, &lives)?;
        for arm in 0..3 {
            for bit in 8..24 {
                let previous = (bytes[(bit - 1) / 8] >> (7 - ((bit - 1) % 8))) & 1;
                let expected = if previous == 1 {
                    1.0 - DEFAULT_EPS
                } else {
                    DEFAULT_EPS
                };
                close(
                    immediate_trace[arm * 24 + bit],
                    expected,
                    "analytic true query sequence and equal boundary",
                )?;
            }
            let expected = [DEFAULT_EPS, 0.5, 1.0 - DEFAULT_EPS][arm];
            close(
                delayed_trace[arm * 24 + 8],
                expected,
                "carried acquired state at boundary",
            )?;
            close(
                delayed_trace[arm * 24 + 9],
                DEFAULT_EPS,
                "delay transient converges after equal boundary input",
            )?;
            let mut query_nll = 0.0;
            for bit in 8..24 {
                let p = immediate_trace[arm * 24 + bit];
                let target = (bytes[bit / 8] >> (7 - (bit % 8))) & 1;
                query_nll -= if target == 1 {
                    p.log2()
                } else {
                    (1.0 - p).log2()
                };
            }
            close(losses[arm][0], query_nll, "prefix must be unscored")?;
        }
        let inverted: Vec<_> = bytes.iter().map(|b| !b).collect();
        let (inverted_losses, inverted_trace) = engine.custom(&delay, &bytes, &inverted, &lives)?;
        ensure!(
            delayed_trace == inverted_trace,
            "scorer leakage: target-only intervention changed predictions"
        );
        let (original_losses, _) = engine.custom(&delay, &bytes, &bytes, &lives)?;
        ensure!(
            original_losses != inverted_losses,
            "target-only fixture must actually change measured losses"
        );
        let mut changed_input = bytes;
        changed_input[1] ^= 0x80; // Flip current target/input bit at query start.
        let (_, changed_trace) = engine.custom(&immediate, &changed_input, &bytes, &lives)?;
        for arm in 0..3 {
            close(
                changed_trace[arm * 24 + 8],
                immediate_trace[arm * 24 + 8],
                "current target cannot affect current prediction",
            )?;
            ensure!(
                changed_trace[arm * 24 + 9] != immediate_trace[arm * 24 + 9],
                "revealed bit must affect next prediction"
            );
        }
        let mut mixed = delay.clone();
        mixed.nodes[0].q = [0.11, 0.82, 0.31, 0.67];
        mixed.nodes[0].lambda = 0.137;
        mixed.nodes[1].sources = [Source::Node(7), Source::PreviousInput];
        mixed.nodes[1].q = [0.91, 0.22, 0.56, 0.04];
        mixed.nodes[1].lambda = 0.83;
        let parity = engine.parity(&mixed, &bytes, 3)?;
        let mut dangling = mixed.clone();
        dangling.output = 99;
        dangling.nodes[0].sources = [Source::Node(98), Source::One];
        dangling.nodes[1].sources = [Source::Zero, Source::Half];
        let dangling_parity = engine.parity(&dangling, &bytes, 3)?;
        // Exercise the actual 4096/64/4032 scoring boundaries analytically,
        // independently of a learned champion and of any CPU model evaluator.
        let mut constant = immediate.clone();
        constant.nodes[0].lambda = 0.0;
        constant.nodes[0].initial = 0.25;
        let mut segmented = vec![0u8; WINDOW];
        segmented[PREFIX + EARLY..].fill(0xff);
        let segment_lives = [[0, WINDOW as i32, PREFIX as i32, 2, 0, 0, -1]];
        let (segment_loss, _) = engine.custom(&constant, &segmented, &segmented, &segment_lives)?;
        let early_bpb = -8.0 * 0.75f64.log2();
        close(
            segment_loss[0][1] / EARLY as f64,
            early_bpb,
            "analytic first64 query score",
        )?;
        close(
            segment_loss[0][2] / (WINDOW - PREFIX - EARLY) as f64,
            16.0,
            "analytic late query score",
        )?;
        close(
            segment_loss[0][0] / (WINDOW - PREFIX) as f64,
            (early_bpb * EARLY as f64 + 16.0 * (WINDOW - PREFIX - EARLY) as f64)
                / (WINDOW - PREFIX) as f64,
            "analytic query-only pooled score",
        )?;
        let mut prefix_target_flip = segmented.clone();
        prefix_target_flip[..PREFIX].fill(0xff);
        let (prefix_flipped_loss, _) =
            engine.custom(&constant, &segmented, &prefix_target_flip, &segment_lives)?;
        ensure!(
            segment_loss == prefix_flipped_loss,
            "prefix scorer targets must be entirely ignored"
        );
        Ok(
            json!({"passed":true,"analytic_immediate_readout":true,"equal_query_boundary":true,
            "matched_true_query_sequence":true,"carried_delayed_state":true,
            "prefix_unscored":true,"target_only_intervention_no_prediction_change":true,
            "current_target_causal_order":true,"noncontiguous_stable_ids":true,
            "analytic_early_late_segmentation":true,"prefix_target_changes_ignored":true,
            "mixed_arithmetic_parity":parity,"dangling_and_constant_sources_parity":dangling_parity,
            "use":"isolated diagnostic fixtures only; never supplied to organisms"}),
        )
    }

    fn mean_se(values: &[f64]) -> Value {
        let n = values.len();
        let mean = values.iter().sum::<f64>() / n as f64;
        let se = if n > 1 {
            Some(
                (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) * n) as f64)
                    .sqrt(),
            )
        } else {
            None
        };
        json!({"mean":mean,"se":se,"n":n})
    }

    fn diagnose(engine: &Engine, run_dir: &Path, requested: usize) -> Result<Value> {
        let checkpoint = run_dir.join("champion.json");
        let checkpoint_bytes =
            fs::read(&checkpoint).with_context(|| format!("reading {}", checkpoint.display()))?;
        let champion: Champion = serde_json::from_slice(&checkpoint_bytes)?;
        ensure!(
            champion.schema == 2 && champion.args.substrate == Substrate::Graph,
            "unsupported champion schema/substrate"
        );
        let graph = match &champion.organism {
            Organism::Graph(g) => g,
            _ => return Err(anyhow!("expected graph champion")),
        };
        graph.validate(graph::max_nodes_for_memory(champion.args.memory_bytes))?;
        ensure!(
            champion.args.window_bytes > 0,
            "invalid saved window length"
        );
        let train = source(&champion.train)?;
        let development = source(&champion.development)?;
        ensure!(
            champion.train.sha256 != champion.development.sha256
                && champion.train.path.canonicalize()?
                    != champion.development.path.canonicalize()?,
            "training/development identities overlap"
        );
        drop(train);
        // Full natural development replay, INCLUDING a short final life. This
        // is selection/development data, never an untouched-test claim.
        let full_normal = graph::evaluate_windowed_cuda(
            std::slice::from_ref(graph),
            &development,
            champion.args.window_bytes,
            false,
        )?[0];
        close(
            full_normal,
            champion.development_bpb,
            "saved full development champion score",
        )?;
        let full_masked = graph::evaluate_windowed_cuda(
            std::slice::from_ref(graph),
            &development,
            champion.args.window_bytes,
            true,
        )?[0];
        ensure!(full_masked.is_finite(), "nonfinite full masked replay");
        let available = development.len() / WINDOW;
        let count = requested.min(available);
        ensure!(
            count >= 2,
            "need at least two disjoint complete 8192-byte development windows"
        );
        // Evenly spaced whole-window indices, endpoints included; fixed before
        // observing predictions. Donors form a one-step cyclic derangement.
        let offsets: Vec<_> = (0..count)
            .map(|i| {
                ((i as u128 * (available - 1) as u128 / (count - 1) as u128) as usize) * WINDOW
            })
            .collect();
        let mut bytes = Vec::with_capacity(count * WINDOW);
        for &offset in &offsets {
            bytes.extend_from_slice(&development[offset..offset + WINDOW]);
        }
        let parity = engine.parity(graph, &bytes, WINDOW)?;
        let lives: Vec<_> = (0..count)
            .flat_map(|i| {
                (2..=4).map(move |mode| {
                    [
                        (i * WINDOW) as i32,
                        WINDOW as i32,
                        PREFIX as i32,
                        mode,
                        (((i + 1) % count) * WINDOW) as i32,
                        (i * WINDOW) as i32,
                        -1,
                    ]
                })
            })
            .collect();
        let (losses, _) = engine.custom(graph, &bytes, &bytes, &lives)?;
        let mut rows = Vec::with_capacity(count);
        let mut summaries = serde_json::Map::new();
        for i in 0..count {
            let mut row = serde_json::Map::new();
            row.insert("window_index".into(), json!(i));
            row.insert("development_byte_offset".into(), json!(offsets[i]));
            row.insert(
                "mismatch_development_byte_offset".into(),
                json!(offsets[(i + 1) % count]),
            );
            row.insert(
                "window_sha256".into(),
                json!(hash(&bytes[i * WINDOW..(i + 1) * WINDOW])),
            );
            row.insert(
                "query_sha256".into(),
                json!(hash(&bytes[i * WINDOW + PREFIX..(i + 1) * WINDOW])),
            );
            for (segment, slot, length) in [
                ("query", 0, WINDOW - PREFIX),
                ("early", 1, EARLY),
                ("late", 2, WINDOW - PREFIX - EARLY),
            ] {
                let correct = losses[3 * i][slot] / length as f64;
                let neutral = losses[3 * i + 1][slot] / length as f64;
                let mismatch = losses[3 * i + 2][slot] / length as f64;
                row.insert(segment.into(), json!({"scored_bytes":length,"correct_bpb":correct,
                    "neutral_bpb":neutral,"mismatch_bpb":mismatch,
                    "neutral_minus_correct_bpb":neutral-correct,"mismatch_minus_correct_bpb":mismatch-correct}));
            }
            rows.push(Value::Object(row));
        }
        for segment in ["query", "early", "late"] {
            let mut summary = serde_json::Map::new();
            for metric in [
                "correct_bpb",
                "neutral_bpb",
                "mismatch_bpb",
                "neutral_minus_correct_bpb",
                "mismatch_minus_correct_bpb",
            ] {
                let values: Vec<_> = rows
                    .iter()
                    .map(|r| r[segment][metric].as_f64().unwrap())
                    .collect();
                summary.insert(metric.into(), mean_se(&values));
            }
            summaries.insert(segment.into(), Value::Object(summary));
        }
        // Read-only snapshot check: do not accidentally label a moving champion
        // with its earlier hash when diagnostics overlap another process.
        ensure!(
            fs::read(&checkpoint)? == checkpoint_bytes,
            "champion changed during diagnostic; rerun on a stable saved run"
        );
        Ok(
            json!({"run_dir":run_dir.canonicalize()?,"checkpoint":checkpoint.canonicalize()?,
            "checkpoint_sha256":hash(&checkpoint_bytes),"generation":champion.generation,
            "graph_sha256":hash(&serde_json::to_vec(graph)?),"graph_nodes":graph.nodes.len(),
            "saved_args":champion.args,"train":champion.train,"development":champion.development,
            "full_development_replay":{"saved_bpb":champion.development_bpb,"normal_bpb":full_normal,
                "masked_bpb":full_masked,"masked_minus_normal_bpb":full_masked-full_normal,
                "scored_bytes":development.len(),"window_bytes":champion.args.window_bytes,
                "includes_short_final_window":true},
            "coverage":{"requested_windows":requested,"complete_windows_available":available,
                "selected_disjoint_windows":count,"total_selected_bytes":bytes.len(),
                "fraction_of_development_bytes":bytes.len() as f64/development.len() as f64,
                "packed_windows_sha256":hash(&bytes),"window_bytes":WINDOW,
                "experience_bytes":PREFIX,"query_bytes":WINDOW-PREFIX,"early_query_bytes":EARLY,
                "selection":"deterministic evenly spaced nonoverlapping whole windows, endpoints included",
                "mismatch":"next selected disjoint window's prefix, cyclic; same donor schedule for every champion",
                "qualification":"diagnostic development coverage, not training or untouched-test evidence"},
            "runtime_parity":parity,"paired_rows":rows,"summary_bpb":summaries}),
        )
    }

    pub fn run() -> Result<()> {
        let args = Args::parse();
        ensure!(
            args.verify || !args.run_dir.is_empty(),
            "provide --run-dir or --verify"
        );
        ensure!(
            args.windows >= 2 && args.windows <= (i32::MAX as usize / (WINDOW * 8)),
            "invalid window count"
        );
        ensure!(
            !args.output.exists(),
            "output must be a NEW file; existing artifacts are never overwritten"
        );
        let engine = Engine::new()?;
        let fixture_results = fixtures(&engine)?;
        let mut runs = Vec::new();
        for run_dir in &args.run_dir {
            runs.push(diagnose(&engine, run_dir, args.windows)?);
        }
        let report = json!({"schema":1,"diagnostic":"frozen_graph_prefix_acquisition",
            "split":"development (already used for champion selection)",
            "selection":"none in diagnostic; no updater, optimizer, mutation, training or parameter changes",
            "intervention":"only experience input differs; state resets identically, scorer targets never drive dynamics, true previous bit is forced at query boundary, all query inputs/targets are identical",
            "benefit_sign":"positive neutral-minus-correct or mismatch-minus-correct means correct prefix helps",
            "interpretation":"Prefix benefit is necessary evidence of acquired predictive state under this intervention, not sufficient proof of a novel or general learning algorithm. Early-only benefit is consistent with transient context; late benefit is stronger evidence of persistent useful state, still not proof of a learned rule. A null contrast is not a proof that no learning mechanism exists.",
            "uncertainty":"SE is sample SD/sqrt(n) over paired disjoint window contrasts, descriptive only: one seed, development selection bias, natural-text dependence, cyclic donor reuse, and no independent training replications are not accounted for",
            "hashes":{"diagnostic_rust_sha256":hash(include_bytes!("graph_acquisition.rs")),
                "diagnostic_kernel_sha256":hash(KERNEL.as_bytes()),"production_kernel_sha256":hash(PRODUCTION.as_bytes()),
                "production_graph_common_sha256":hash(GRAPH_COMMON.as_bytes()),
                "instrumented_production_source_sha256":engine.instrumented_source_sha256,
                "diagnostic_ptx_sha256":engine.custom_ptx_sha256,"instrumented_production_ptx_sha256":engine.reference_ptx_sha256,
                "production_build_ptx_sha256":hash(include_bytes!(env!("BITLEARN_GRAPH_PTX"))),
                "executable_sha256":hash(&fs::read(std::env::current_exe()?)?)},
            "compile_options":{"fmad":false,"std":"c++17","fast_math":false,
                "gpu_architecture":engine.compute_architecture},
            "fixtures":fixture_results,"runs":runs});
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args.output)?;
        output.write_all(&serde_json::to_vec_pretty(&report)?)?;
        output.write_all(b"\n")?;
        output.sync_all()?;
        println!("diagnostic passed; report={}", args.output.display());
        Ok(())
    }
}
