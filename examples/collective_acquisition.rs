//! Frozen CUDA-only collective acquisition diagnostic. Queue through mlq:
//! cargo run --release --example collective_acquisition -- --run-dir PATH [PATH ...]
//! --development HELD_OUT --output NEW.json --verify. With no run directory,
//! --verify runs fixtures only and does not require a development source.
//! Analytic fixture members are never exported or supplied to an evolutionary run.
#[cfg(not(feature = "cuda"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("collective_acquisition requires CUDA; no CPU inference fallback exists")
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    diagnostic::run()
}

#[cfg(feature = "cuda")]
mod diagnostic {
    use anyhow::{ensure, Context, Result};
    use bitlearn::{
        config::DEFAULT_EPS,
        emergence::{
            collective::{read_snapshot, SCHEMA},
            collective_cuda::Engine,
            collective_genome::{ByteLogit, Member, BYTE_VALUES},
            graph::{Graph, Node, Source},
            runner::SourceIdentity,
        },
    };
    use clap::Parser;
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::{
        fs::{self, OpenOptions},
        io::Write,
        path::{Path, PathBuf},
    };

    const WINDOWS: usize = 64;
    const WINDOW: usize = 8192;
    const PREFIX: usize = 4096;
    const EARLY: usize = 64;
    const TOLERANCE: f64 = 1e-9;

    #[derive(Parser)]
    struct Args {
        #[arg(long, num_args = 1..)]
        run_dir: Vec<PathBuf>,
        /// Explicit held-out source for offline diagnostics; required with --run-dir.
        #[arg(long)]
        development: Option<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        /// Run isolated analytic fixtures (also mandatory before saved-run diagnostics).
        #[arg(long)]
        verify: bool,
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

    fn source(identity: &SourceIdentity) -> Result<Vec<u8>> {
        let bytes = fs::read(&identity.path)
            .with_context(|| format!("reading provenance source {}", identity.path.display()))?;
        ensure!(
            bytes.len() == identity.bytes && hash(&bytes) == identity.sha256,
            "source identity changed: {}",
            identity.path.display()
        );
        Ok(bytes)
    }

    // Source identities are captured independently of the saved executable. A
    // successful numerical replay is reported separately, never equated with
    // having run the checkpoint's original binary.
    fn compiled_sources() -> Value {
        json!({
            "diagnostic_rust_sha256":hash(include_bytes!("collective_acquisition.rs")),
            "collective_runner_sha256":hash(include_bytes!("../src/emergence/collective.rs")),
            "collective_genome_sha256":hash(include_bytes!("../src/emergence/collective_genome.rs")),
            "collective_cuda_sha256":hash(include_bytes!("../src/emergence/collective_cuda.rs")),
            "graph_sha256":hash(include_bytes!("../src/emergence/graph.rs")),
            "rng_sha256":hash(include_bytes!("../src/rng.rs")),
            "collective_kernel_sha256":hash(include_bytes!("../kernels/collective.cu")),
            "graph_common_sha256":hash(include_bytes!("../kernels/graph_common.cuh")),
            "production_graph_kernel_sha256":hash(include_bytes!("../kernels/eval_graph.cu")),
            "build_rs_sha256":hash(include_bytes!("../build.rs")),
            "collective_build_ptx_sha256":hash(include_bytes!(env!("BITLEARN_COLLECTIVE_PTX"))),
            "package_version":env!("CARGO_PKG_VERSION"),
            "epsilon":DEFAULT_EPS,
        })
    }

    fn input_node(id: u64) -> Node {
        Node {
            id,
            sources: [Source::PreviousInput, Source::Half],
            q: [0.0, 0.0, 1.0, 1.0],
            lambda: 1.0,
            initial: 0.5,
        }
    }

    fn constant_node(id: u64, value: f32) -> Node {
        Node {
            id,
            sources: [Source::Half; 2],
            q: [value; 4],
            lambda: 0.0,
            initial: value,
        }
    }

    fn member(nodes: Vec<Node>, output: u64, authority: u64) -> Member {
        Member {
            graph: Graph {
                nodes,
                output,
                next_id: 100,
            },
            authority,
            logits: (0..BYTE_VALUES)
                .map(|index| ByteLogit {
                    source: output,
                    weight: if index == 0 { 1.0 } else { 0.0 },
                    bias: 0.0,
                })
                .collect(),
        }
    }

    fn constant(log_odds: f32, authority: f32) -> Member {
        let mut result = member(
            vec![constant_node(42, 0.5), constant_node(7, authority)],
            42,
            7,
        );
        for (index, logit) in result.logits.iter_mut().enumerate() {
            logit.weight = 0.0;
            logit.bias = if index == 0 { log_odds } else { 0.0 };
        }
        result
    }

    fn query_scores(
        engine: &mut Engine,
        population: &[Member],
        evolved: bool,
        inputs: &[u8],
        targets: &[u8],
        neutral_prefix: usize,
    ) -> Result<[f64; 3]> {
        if population.is_empty() {
            return Ok([8.0; 3]);
        }
        let predictions =
            engine.predict_inputs(population, evolved, inputs, targets, WINDOW, neutral_prefix)?;
        let mixture = engine.mixture(predictions)?;
        let scores = [
            engine.loss_range(&mixture, PREFIX, WINDOW)?,
            engine.loss_range(&mixture, PREFIX, PREFIX + EARLY)?,
            engine.loss_range(&mixture, PREFIX + EARLY, WINDOW)?,
        ];
        ensure!(
            scores.iter().all(|x| x.is_finite()),
            "nonfinite diagnostic score"
        );
        close(
            scores[0],
            (scores[1] * EARLY as f64 + scores[2] * (WINDOW - PREFIX - EARLY) as f64)
                / (WINDOW - PREFIX) as f64,
            "query range byte weighting",
        )?;
        Ok(scores)
    }

    // Independent standard-library Unicode oracle, not the production parser.
    // An incomplete but valid suffix remains pending, even at terminal capture.
    fn unit(bytes: &[u8]) -> (usize, bool) {
        for width in 1..=bytes.len().min(4) {
            if let Ok(text) = std::str::from_utf8(&bytes[..width]) {
                if text.chars().count() == 1 {
                    return (width, true);
                }
            }
        }
        if bytes.len() < 4
            && std::str::from_utf8(bytes)
                .is_err_and(|error| error.valid_up_to() == 0 && error.error_len().is_none())
        {
            (bytes.len(), false)
        } else {
            (1, true)
        }
    }

    fn schedule(bytes: &[u8], window: usize) -> Value {
        let mut units = 0usize;
        let mut pending_bytes = 0usize;
        let mut neutral_ticks = 0usize;
        for life in bytes.chunks(window) {
            let mut position = 0;
            while position < life.len() {
                let (width, complete) = unit(&life[position..]);
                units += 1;
                neutral_ticks += width - 1;
                pending_bytes += if complete { 0 } else { width };
                position += width;
            }
        }
        let feedback_ticks = 8 * (bytes.len() - pending_bytes);
        json!({
            "prediction_bytes":bytes.len(), "units":units, "pending_bytes":pending_bytes,
            "neutral_prediction_ticks":neutral_ticks,
            "full_capture_feedback_ticks":feedback_ticks,
            "full_capture_ticks":feedback_ticks+neutral_ticks,
            "nonterminal_optimization":"may omit feedback for each life's final complete unit only",
        })
    }

    fn first_query_feedback_at(bytes: &[u8]) -> Option<usize> {
        let mut position = 0;
        while position < bytes.len() {
            let (width, complete) = unit(&bytes[position..]);
            position += width;
            if position > PREFIX {
                return complete.then_some(position);
            }
        }
        None
    }

    // Only these isolated specifications use analytic members. All dynamics
    // execute in the public production Engine; CPU arithmetic is analytic
    // expected-value scoring, not an alternative graph evaluator.
    fn fixtures(engine: &mut Engine) -> Result<Value> {
        // Closed-form expectations for these deliberately simple members; no
        // generic graph evaluator or production CPU fallback is used.
        let distribution = |state: f32| {
            let exp = (2.0 * state as f64 - 1.0).exp();
            let mut p = vec![1.0 / (255.0 + exp); BYTE_VALUES];
            p[0] *= exp;
            for value in &mut p {
                *value = (1.0 - DEFAULT_EPS) * *value + DEFAULT_EPS / BYTE_VALUES as f64;
            }
            p
        };
        let probability_close = |actual: f64, expected: f64, label: &str| -> Result<()> {
            ensure!(
                (actual - expected).abs() <= 1e-7,
                "{label}: {actual} != {expected}"
            );
            Ok(())
        };
        let immediate = member(vec![input_node(42)], 42, 42);
        // Explicit complete units of widths 1,2,3,4, then ASCII.
        // Distinct initial states and a one-tick lag expose synchronous timing.
        let inputs = [
            0x01, 0xc2, 0xa2, 0xe2, 0x82, 0xad, 0xf0, 0x9f, 0x98, 0x80, 0x01,
        ];
        let targets = vec![0u8; inputs.len()];
        let cases: &[(&[u8], &[(usize, bool)])] = &[
            (
                &inputs,
                &[(1, true), (2, true), (3, true), (4, true), (1, true)],
            ),
            (
                &[0xff, 0x80, 0xe2, 0x82, 0x00, 0xc2],
                &[
                    (1, true),
                    (1, true),
                    (1, true),
                    (1, true),
                    (1, true),
                    (1, false),
                ],
            ),
            (&[0xe2, 0x82], &[(2, false)]),
            (&[0xe3, 0x83], &[(2, false)]),
            (&[0x01, 0xf0, 0x9f, 0x98], &[(1, true), (3, false)]),
            (
                &[0xc0, 0x80, 0xed, 0xa0, 0x80, 0xf4, 0x90, 0x80, 0x80],
                &[(1, true); 9],
            ),
            (&[0xf4, 0x8f, 0xbf, 0xbf], &[(4, true)]),
        ];
        // Fixture-specific recurrence only: x follows input with leak lambda,
        // y copies the OLD x each tick. No production CPU evaluator or parser.
        let oracle = |source: &[u8], units: &[(usize, bool)], mask: usize, lambda: f32| {
            let mut state = [0.25f32, 0.75f32];
            let tick = |state: &mut [f32; 2], input: f32| {
                *state = [(1.0 - lambda) * state[0] + lambda * input, state[0]];
            };
            let mut expected = Vec::with_capacity(source.len());
            let mut position = 0;
            for &(width, complete) in units {
                for byte in 0..width {
                    if byte != 0 {
                        tick(&mut state, 0.5);
                    }
                    expected.push(state);
                }
                if complete {
                    for byte in position..position + width {
                        for bit in (0..8).rev() {
                            let input = if byte < mask {
                                0.5
                            } else {
                                f32::from((source[byte] >> bit) & 1)
                            };
                            tick(&mut state, input);
                        }
                    }
                }
                position += width;
            }
            (expected, state)
        };
        let mut fixture_schedules = Vec::new();
        for &(source, units) in cases {
            let mut position = 0;
            for &(width, complete) in units {
                ensure!(
                    unit(&source[position..]) == (width, complete),
                    "independent unit oracle"
                );
                position += width;
            }
            ensure!(position == source.len(), "fixture unit coverage");
            fixture_schedules
                .push(json!({"input":source,"schedule":schedule(source, source.len())}));
            for lambda in [1.0, 0.03125] {
                let mut retained = input_node(42);
                retained.lambda = lambda;
                retained.initial = 0.25;
                let mut lag = input_node(7);
                lag.sources[0] = Source::Node(42);
                lag.initial = 0.75;
                let delayed = member(vec![retained, lag], 7, 42);
                for masked_prefix in [0, 2, source.len()] {
                    let targets = vec![0; source.len()];
                    let pred = engine.predict_inputs(
                        std::slice::from_ref(&delayed),
                        true,
                        source,
                        &targets,
                        source.len(),
                        masked_prefix,
                    )?;
                    let probabilities = engine.download_predictions(&pred)?;
                    let authorities = engine.download_authorities(&pred)?;
                    ensure!(
                        probabilities.len() == source.len() * BYTE_VALUES
                            && authorities.len() == source.len(),
                        "full categorical trace dimensions"
                    );
                    let (expected, _) = oracle(source, units, masked_prefix, lambda);
                    for (byte, state) in expected.iter().enumerate() {
                        let actual = &probabilities[byte * BYTE_VALUES..(byte + 1) * BYTE_VALUES];
                        ensure!(
                            actual.iter().all(|p| p.is_finite() && *p >= 0.0),
                            "valid categorical probabilities"
                        );
                        probability_close(
                            actual.iter().map(|&p| p as f64).sum(),
                            1.0,
                            "normalized softmax",
                        )?;
                        for (&actual, expected) in actual.iter().zip(distribution(state[1])) {
                            probability_close(
                                actual as f64,
                                expected,
                                "causal shared next-byte readout",
                            )?;
                        }
                        probability_close(
                            authorities[byte] as f64,
                            state[0] as f64,
                            "synchronous neutral ticks and delayed masked feedback",
                        )?;
                    }
                }
                let (captured, terminal) = engine.predict_terminal(&[&delayed], true, source)?;
                let ordinary = engine.predict_members(
                    std::slice::from_ref(&delayed),
                    true,
                    source,
                    source.len(),
                )?;
                ensure!(
                    engine.download_predictions(&captured)?
                        == engine.download_predictions(&ordinary)?
                        && engine.download_authorities(&captured)?
                            == engine.download_authorities(&ordinary)?,
                    "terminal capture changed predictions"
                );
                let actual = engine.download_terminal(&terminal)?;
                let (_, expected) = oracle(source, units, 0, lambda);
                ensure!(
                    actual.len() == 1 && actual[0].len() == 2,
                    "terminal state dimensions"
                );
                for (&actual, expected) in actual[0].iter().zip(expected) {
                    probability_close(
                        actual as f64,
                        expected as f64,
                        "terminal consumes final complete unit, never pending bytes",
                    )?;
                }
            }
        }

        // A life boundary splits a would-be scalar. The prefix remains pending;
        // the next life's orphan continuation is malformed and starts fresh.
        let split = [0xe2, 0x82, 0xac, 0x01, 0xff];
        let pred = engine.predict_members(std::slice::from_ref(&immediate), true, &split, 2)?;
        let authorities = engine.download_authorities(&pred)?;
        ensure!(
            authorities == [0.5, 0.5, 0.5, 0.0, 0.5],
            "pending suffix, orphan continuation, and short final life reset"
        );
        let probabilities = engine.download_predictions(&pred)?;
        for (byte, state) in [0.5, 0.5, 0.5, 0.0, 0.5].into_iter().enumerate() {
            for (&actual, expected) in probabilities[byte * BYTE_VALUES..(byte + 1) * BYTE_VALUES]
                .iter()
                .zip(distribution(state))
            {
                probability_close(actual as f64, expected, "window-local causal readout")?;
            }
        }
        fixture_schedules
            .push(json!({"input":split,"window_bytes":2,"schedule":schedule(&split, 2)}));

        // Changing only targets, including their UTF-8 segmentation, cannot
        // influence distributions or authority; only scored likelihood changes.
        let original = engine.predict_inputs(
            std::slice::from_ref(&immediate),
            true,
            &inputs,
            &targets,
            inputs.len(),
            0,
        )?;
        let original_p = engine.download_predictions(&original)?;
        let original_a = engine.download_authorities(&original)?;
        let changed_targets = vec![0xff; inputs.len()];
        let changed = engine.predict_inputs(
            std::slice::from_ref(&immediate),
            true,
            &inputs,
            &changed_targets,
            inputs.len(),
            0,
        )?;
        ensure!(
            original_p == engine.download_predictions(&changed)?
                && original_a == engine.download_authorities(&changed)?,
            "targets leaked into categorical dynamics or codepoint parsing"
        );
        let original_mix = engine.mixture(original)?;
        let changed_mix = engine.mixture(changed)?;
        ensure!(
            engine.loss(&original_mix)? != engine.loss(&changed_mix)?,
            "targets must change loss"
        );

        // Changing a character cannot change any of its own predictions, but
        // its feedback must affect the very next character's first prediction.
        let mut altered_inputs = inputs;
        altered_inputs[2] = 0xa3;
        let altered = engine.predict_inputs(
            std::slice::from_ref(&immediate),
            true,
            &altered_inputs,
            &targets,
            inputs.len(),
            0,
        )?;
        let altered_p = engine.download_predictions(&altered)?;
        let altered_a = engine.download_authorities(&altered)?;
        ensure!(
            original_p[..3 * BYTE_VALUES] == altered_p[..3 * BYTE_VALUES]
                && original_a[..3] == altered_a[..3],
            "changed character leaked into its own predictions"
        );
        ensure!(
            original_p[3 * BYTE_VALUES..4 * BYTE_VALUES]
                != altered_p[3 * BYTE_VALUES..4 * BYTE_VALUES]
                && original_a[3] != altered_a[3],
            "completed character did not immediately affect the next readout"
        );

        // Malformed bytes reveal singly; the final valid prefix stays pending.
        let fragments = [0xff, 0x80, 0xe2, 0x82, 0x00, 0xc2];
        let pred = engine.predict_members(
            std::slice::from_ref(&immediate),
            true,
            &fragments,
            fragments.len(),
        )?;
        let a = engine.download_authorities(&pred)?;
        ensure!(
            a == [0.5, 1.0, 0.0, 0.0, 0.0, 0.0],
            "malformed fragments must reveal one byte per unit"
        );

        // Masked source values cannot enter state even when they differ in every
        // bit. Query inputs and segmentation here are identical in both arms.
        let zeros = [0u8; 12];
        let mut mismatch = zeros;
        mismatch[0] = 0xff;
        let masked_zero = engine.predict_inputs(
            std::slice::from_ref(&immediate),
            true,
            &zeros,
            &zeros,
            zeros.len(),
            1,
        )?;
        let masked_other = engine.predict_inputs(
            std::slice::from_ref(&immediate),
            true,
            &mismatch,
            &zeros,
            zeros.len(),
            1,
        )?;
        ensure!(
            engine.download_predictions(&masked_zero)?
                == engine.download_predictions(&masked_other)?
                && engine.download_authorities(&masked_zero)?
                    == engine.download_authorities(&masked_other)?,
            "masked source bits leaked into forecasts"
        );

        let mut retained = input_node(42);
        retained.lambda = 0.03125;
        let persistent = member(vec![retained], 42, 42);
        let mut persistent_traces = Vec::new();
        for (source, mask) in [(&zeros, 0), (&zeros, 1), (&mismatch, 0)] {
            let pred = engine.predict_inputs(
                std::slice::from_ref(&persistent),
                true,
                source,
                &zeros,
                zeros.len(),
                mask,
            )?;
            let mut state = 0.5f32;
            let mut expected = Vec::with_capacity(source.len());
            for (byte, &value) in source.iter().enumerate() {
                expected.push(state);
                for bit in (0..8).rev() {
                    let input = if byte < mask {
                        0.5
                    } else {
                        f32::from((value >> bit) & 1)
                    };
                    state = (1.0 - 0.03125) * state + 0.03125 * input;
                }
            }
            for (&actual, &expected) in engine.download_authorities(&pred)?.iter().zip(&expected) {
                probability_close(
                    actual as f64,
                    expected as f64,
                    "all revealed bits update recurrent state",
                )?;
            }
            persistent_traces.push(engine.download_authorities(&pred)?);
        }
        for byte in 2..zeros.len() {
            ensure!(
                persistent_traces[0][byte] < persistent_traces[1][byte]
                    && persistent_traces[1][byte] < persistent_traces[2][byte],
                "prefix-dependent retained state must survive later character feedback"
            );
        }

        let log_odds = 255.0f32.ln();
        let all_one = [constant(log_odds, 1.0), constant(-log_odds, 1.0)];
        let uniform = engine.predict_members(&all_one, false, &zeros, 5)?;
        let evolved = engine.predict_members(&all_one, true, &zeros, 5)?;
        let p = engine.download_predictions(&uniform)?;
        ensure!(
            p == engine.download_predictions(&evolved)?,
            "authority mode changed categorical forecasts"
        );
        ensure!(
            engine
                .download_authorities(&evolved)?
                .iter()
                .all(|&a| a == 1.0),
            "all-one authority"
        );
        let expected = -((p[0] as f64 + p[zeros.len() * BYTE_VALUES] as f64) / 2.0).log2();
        let uniform_mix = engine.mixture(uniform)?;
        let evolved_mix = engine.mixture(evolved)?;
        close(
            engine.loss(&uniform_mix)?,
            expected,
            "categorical arithmetic mixture",
        )?;
        close(
            engine.loss(&evolved_mix)?,
            expected,
            "all-one equals uniform",
        )?;
        for (authority, label) in [
            (0.0, "all-abstain uniform 256-way"),
            (1e-20, "tiny positive authority has no floor"),
        ] {
            let members = [constant(log_odds, authority), constant(-log_odds, 0.0)];
            let pred = engine.predict_members(&members, true, &zeros, 5)?;
            let actual = engine.download_predictions(&pred)?[0] as f64;
            let mixture = engine.mixture(pred)?;
            close(
                engine.loss(&mixture)?,
                if authority == 0.0 {
                    8.0
                } else {
                    -actual.log2()
                },
                label,
            )?;
        }
        let mut dangling = constant(log_odds, 1.0);
        dangling.authority = 41;
        let pred = engine.predict_members(&[dangling], true, &zeros, 5)?;
        ensure!(
            engine
                .download_authorities(&pred)?
                .iter()
                .all(|&a| a == 0.5),
            "dangling authority is half"
        );

        // Equal realized-target probabilities are not full-vector equality for
        // an active component. At zero authority private values are irrelevant.
        let mut left = constant(0.0, 1.0);
        let mut right = left.clone();
        left.logits[1].bias = 0.5;
        right.logits[2].bias = 0.5;
        let traces = engine.predict_members(&[left, right], true, &zeros, 5)?;
        ensure!(
            !engine.equal_rows(&traces, &traces, &[0], &[1])?[0],
            "equality ignored unrealized categories"
        );
        let hashes = engine.fingerprints(&traces)?;
        ensure!(
            hashes[0] != hashes[1],
            "fingerprint fixture ignored full categorical identity"
        );

        let constants = [constant(log_odds, 1.0)];
        let mut segmented = vec![0u8; WINDOW];
        segmented[PREFIX + EARLY..].fill(0xff);
        let pred = engine.predict_members(&constants, true, &segmented, WINDOW)?;
        let p = engine.download_predictions(&pred)?;
        let zero_bpb = -(p[0] as f64).log2();
        let ff_bpb = -(p[255] as f64).log2();
        probability_close(
            p[0] as f64,
            (1.0 - DEFAULT_EPS) * 0.5 + DEFAULT_EPS / BYTE_VALUES as f64,
            "analytic categorical constant",
        )?;
        drop(pred);
        let scores = query_scores(engine, &constants, true, &segmented, &segmented, 0)?;
        close(scores[1], zero_bpb, "early byte range")?;
        close(scores[2], ff_bpb, "late byte range")?;
        let mut changed_prefix_targets = segmented.clone();
        changed_prefix_targets[..PREFIX].fill(0xff);
        let changed_scores = query_scores(
            engine,
            &constants,
            true,
            &segmented,
            &changed_prefix_targets,
            0,
        )?;
        ensure!(scores == changed_scores, "prefix targets must be unscored");
        let mut short = vec![0u8; 12];
        short[8..].fill(0xff);
        let pred = engine.predict_members(&constants, true, &short, 8)?;
        let mixture = engine.mixture(pred)?;
        close(
            engine.loss_range(&mixture, 2, 8)?,
            (6.0 * zero_bpb + 2.0 * ff_bpb) / 8.0,
            "short life byte weighting",
        )?;
        ensure!(
            engine.loss_range(&mixture, 8, 9).is_err(),
            "out-of-life range rejected"
        );
        ensure!(
            engine.loss_range(&mixture, 2, 2).is_err(),
            "empty range rejected"
        );
        Ok(json!({
            "passed":true, "byte_values":BYTE_VALUES, "readouts":1,
            "full_normalized_categorical_distributions":true,
            "completed_codepoint_widths":[1,2,3,4],
            "causal_shared_readout_and_authority":true,
            "synchronous_neutral_ticks_and_msb_first_feedback":true,
            "malformed_single_byte_units":true,
            "pending_prefix_never_revealed_including_terminal":true,
            "terminal_capture_preserves_predictions":true,
            "window_local_pending_prefix_and_short_life_reset":true,
            "fixture_schedules":fixture_schedules,
            "target_independent_dynamics_and_parsing":true,
            "masked_bits_never_injected":true,
            "persistent_state_after_later_character_feedback":true,
            "categorical_arithmetic_mixture":true,
            "uniform_all_one_all_abstain_and_tiny_authority":true,
            "full_vector_equality_including_abstention":true,
            "prefix_unscored_and_short_life_byte_weighting":true,
            "use":"isolated analytic fixtures only, never exported or supplied as training organisms",
            "inference":"public production CUDA Engine; closed-form fixture expectations only"
        }))
    }

    fn mean_se(values: &[f64]) -> Value {
        let n = values.len();
        let mean = values.iter().sum::<f64>() / n as f64;
        let se = (n > 1).then(|| {
            (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) * n) as f64).sqrt()
        });
        json!({"mean":mean,"se":se,"n":n})
    }

    fn diagnose(engine: &mut Engine, run_dir: &Path, development_path: &Path) -> Result<Value> {
        let checkpoint = run_dir.join("latest.json");
        let checkpoint_bytes =
            fs::read(&checkpoint).with_context(|| format!("reading {}", checkpoint.display()))?;
        let saved = read_snapshot(&checkpoint)?;
        let args = &saved.args;
        // Every living organism participates; evaluation never ticks controllers.
        let population: Vec<Member> = saved
            .ecology
            .organisms
            .iter()
            .map(|organism| organism.genome.predictor.clone())
            .collect();
        let largest_life = args.window_bytes.max(WINDOW) as u128;
        let working =
            largest_life * population.len() as u128 * ((BYTE_VALUES as u128 + 1) * 4 + 16)
                + largest_life * 24
                + population.len() as u128 * args.memory_bytes as u128 * 2;
        ensure!(
            working <= (args.gpu_memory_bytes / 16 * 15) as u128,
            "saved GPU budget cannot hold one full categorical diagnostic life"
        );
        let train = source(&saved.train)?;
        let development = fs::read(development_path).with_context(|| {
            format!("reading development source {}", development_path.display())
        })?;
        ensure!(!development.is_empty(), "empty development corpus");
        std::str::from_utf8(&development).context("development corpus must be UTF-8")?;
        let development_identity = SourceIdentity {
            path: development_path.canonicalize()?,
            bytes: development.len(),
            sha256: hash(&development),
        };
        ensure!(
            saved.train.sha256 != development_identity.sha256
                && saved.train.path != development_identity.path,
            "training and development identities overlap"
        );
        drop(train);
        // One saved life per batch bounds weighted leave-one-out storage; the
        // final short life is included with its real byte count, not equal weight.
        let mut full_bits = 0.0;
        for life in development.chunks(args.window_bytes) {
            if population.is_empty() {
                full_bits += 8.0 * life.len() as f64;
                continue;
            }
            let pred = engine.predict_members(
                &population,
                args.evolved_authority(),
                life,
                args.window_bytes,
            )?;
            let mixture = engine.mixture(pred)?;
            full_bits += engine.loss(&mixture)? * life.len() as f64;
        }
        let full_normal = full_bits / development.len() as f64;
        let available = development.len() / WINDOW;
        let count = WINDOWS.min(available);
        ensure!(
            count >= 2,
            "need at least two disjoint complete 8192-byte development windows"
        );
        // Deterministic endpoint-inclusive coverage, fixed without predictions.
        let offsets: Vec<_> = (0..count)
            .map(|i| (i as u128 * (available - 1) as u128 / (count - 1) as u128) as usize * WINDOW)
            .collect();
        let mut selected = Sha256::new();
        let mut rows = Vec::with_capacity(count);
        for (i, &offset) in offsets.iter().enumerate() {
            let donor_offset = offsets[(i + 1) % count];
            let true_bytes = &development[offset..offset + WINDOW];
            selected.update(true_bytes);
            let mut mismatched = true_bytes.to_vec();
            mismatched[..PREFIX].copy_from_slice(&development[donor_offset..donor_offset + PREFIX]);
            ensure!(
                mismatched[PREFIX..] == true_bytes[PREFIX..],
                "mismatched prefix must preserve every query source byte"
            );
            let correct = query_scores(
                engine,
                &population,
                args.evolved_authority(),
                true_bytes,
                true_bytes,
                0,
            )?;
            let neutral = query_scores(
                engine,
                &population,
                args.evolved_authority(),
                true_bytes,
                true_bytes,
                PREFIX,
            )?;
            let mismatch = query_scores(
                engine,
                &population,
                args.evolved_authority(),
                &mismatched,
                true_bytes,
                0,
            )?;
            let mut row = serde_json::Map::new();
            row.insert("window_index".into(), json!(i));
            row.insert("development_byte_offset".into(), json!(offset));
            row.insert(
                "mismatch_development_byte_offset".into(),
                json!(donor_offset),
            );
            row.insert("window_sha256".into(), json!(hash(true_bytes)));
            row.insert(
                "correct_and_neutral_schedule".into(),
                schedule(true_bytes, WINDOW),
            );
            row.insert("mismatch_schedule".into(), schedule(&mismatched, WINDOW));
            row.insert("neutral_prefix_feedback_ticks".into(), json!(8 * PREFIX));
            row.insert("first_query_feedback_prediction_offset".into(), json!({
                "correct_and_neutral":first_query_feedback_at(true_bytes),
                "mismatch":first_query_feedback_at(&mismatched),
                "indexing":"zero-based window byte index; first prediction after the complete unit containing the first query byte",
            }));
            row.insert("query_sha256".into(), json!(hash(&true_bytes[PREFIX..])));
            row.insert("mismatched_inputs_sha256".into(), json!(hash(&mismatched)));
            row.insert(
                "donor_prefix_sha256".into(),
                json!(hash(&development[donor_offset..donor_offset + PREFIX])),
            );
            row.insert(
                "mismatched_prefix_equals_correct".into(),
                json!(mismatched[..PREFIX] == true_bytes[..PREFIX]),
            );
            for (segment, slot, length) in [
                ("query", 0, WINDOW - PREFIX),
                ("early", 1, EARLY),
                ("late", 2, WINDOW - PREFIX - EARLY),
            ] {
                row.insert(segment.into(), json!({
                    "scored_bytes":length,
                    "correct_bpb":correct[slot], "neutral_bpb":neutral[slot], "mismatch_bpb":mismatch[slot],
                    "neutral_minus_correct_bpb":neutral[slot]-correct[slot],
                    "mismatch_minus_correct_bpb":mismatch[slot]-correct[slot],
                    "mismatch_minus_neutral_bpb":mismatch[slot]-neutral[slot],
                }));
            }
            rows.push(Value::Object(row));
        }
        let mut summaries = serde_json::Map::new();
        for segment in ["query", "early", "late"] {
            let mut summary = serde_json::Map::new();
            for metric in [
                "correct_bpb",
                "neutral_bpb",
                "mismatch_bpb",
                "neutral_minus_correct_bpb",
                "mismatch_minus_correct_bpb",
                "mismatch_minus_neutral_bpb",
            ] {
                let values: Vec<_> = rows
                    .iter()
                    .map(|r| r[segment][metric].as_f64().expect("finite recorded score"))
                    .collect();
                summary.insert(metric.into(), mean_se(&values));
            }
            summaries.insert(segment.into(), Value::Object(summary));
        }
        ensure!(
            fs::read(&checkpoint)? == checkpoint_bytes,
            "checkpoint changed during diagnostic; rerun on a stable saved run"
        );
        Ok(json!({
            "run_dir":run_dir.canonicalize()?, "checkpoint":checkpoint.canonicalize()?,
            "checkpoint_sha256":hash(&checkpoint_bytes), "checkpoint_schema":saved.schema,
            "round":saved.ecology.round, "state_sha256":saved.state_sha256,
            "population_members":saved.ecology.organisms.len(), "awake_members":population.len(),
            "awake_predictor_sha256":hash(&serde_json::to_vec(&population)?),
            "awake_predictor_nodes":population.iter().map(Member::node_count).sum::<usize>(),
            "awake_predictor_logical_memory_bytes":population.iter().map(Member::memory_bytes).sum::<usize>(),
            "authority":args.authority, "saved_args":args,
            "saved_source_provenance":saved.provenance,
            "train":saved.train, "development":development_identity,
            "full_development_evaluation":{
                "normal_bpb":full_normal, "scored_bytes":development.len(),
                "window_bytes":args.window_bytes, "final_life_bytes":(development.len()-1)%args.window_bytes+1,
                "includes_short_final_life":true, "authority_from_saved_args":true,
                "backend":"normal production Engine::predict_members/mixture/loss",
                "schedule":schedule(&development, args.window_bytes),
            },
            "coverage":{
                "requested_windows":WINDOWS, "complete_windows_available":available,
                "selected_disjoint_windows":count, "total_selected_bytes":count*WINDOW,
                "total_scored_query_bytes":count*(WINDOW-PREFIX),
                "fraction_of_development_bytes":(count*WINDOW) as f64/development.len() as f64,
                "incomplete_tail_bytes_excluded_from_intervention":development.len()%WINDOW,
                "packed_windows_sha256":format!("{:x}",selected.finalize()),
                "window_bytes":WINDOW, "prefix_bytes":PREFIX, "query_bytes":WINDOW-PREFIX,
                "early_query_bytes":EARLY, "late_query_bytes":WINDOW-PREFIX-EARLY,
                "early_segment":"first 64 query bytes; each prediction uses evolving recurrent state, with neutral ticks until its character completes",
                "late_segment":"remaining query bytes, beginning 64 bytes after the boundary; prefix-dependent recurrent state can persist through later query feedback",
                "selection":"up to 64 deterministic evenly spaced nonoverlapping aligned whole windows; endpoints included; limited by finite corpus",
                "mismatch":"entire next selected window prefix, cyclic derangement; no matched final prefix byte; segmentation follows intervened input",
                "neutral":"replace each masked prefix feedback bit with half only after its complete character; prediction ticks are always neutral in every arm; pending final prefixes are never revealed; segmentation follows input and state is never reset within a life",
                "qualification":"development diagnostic coverage; no untouched-test or training claim",
            },
            "paired_rows":rows, "summary_bpb":summaries,
        }))
    }

    pub fn run() -> Result<()> {
        let args = Args::parse();
        ensure!(
            args.verify || !args.run_dir.is_empty(),
            "provide --run-dir or --verify"
        );
        ensure!(
            !args.output.exists(),
            "output must be a NEW file; existing artifacts are never overwritten"
        );
        ensure!(
            args.run_dir.is_empty() || args.development.is_some(),
            "provide --development for saved-run diagnostics"
        );
        let mut engine = Engine::new()?;
        let fixture_results = fixtures(&mut engine)?;
        let mut runs = Vec::with_capacity(args.run_dir.len());
        for run_dir in &args.run_dir {
            runs.push(diagnose(
                &mut engine,
                run_dir,
                args.development
                    .as_deref()
                    .context("missing --development")?,
            )?);
        }
        let executable = std::env::current_exe()?;
        let report = json!({
            "schema":5, "diagnostic":"frozen_collective_prefix_acquisition",
            "checkpoint_schema":SCHEMA,
            "protocol":"shared_causal_next_byte_delayed_complete_character_feedback",
            "byte_values":BYTE_VALUES, "readouts":1,
            "timing":"initial next-byte distribution and authority read inherited state without ticks; each further byte in a d-byte unit receives exactly one synchronous tick with input half before the same readout; only after all d predictions consume all complete-character bytes MSB-first, eight ticks each; next unit begins without an extra tick; malformed bytes are singleton units; valid truncated final prefixes get continuation predictions but no feedback, even at terminal capture",
            "full_capture_tick_formula":"8 * revealed_bytes + sum(unit_width - 1); pending suffix bytes are not revealed",
            "nonterminal_optimization":"only final complete-unit feedback may be omitted; predictions match terminal capture",
            "split":"explicit held-out development source, distinct from training by path and content hash; latest state is not selected by this diagnostic",
            "selection":"none in diagnostic: frozen genomes and controllers; no lifecycle tick, selection, mutation or evolutionary update",
            "intervention":"only prefix source input differs; identical initial state and true query source bytes/targets; only feedback bits are masked; boundaries follow input, never targets; no character's bytes influence its own predictions; first query evidence reaches the first prediction after its complete character; prefix targets are never scored",
            "authority":"saved args.authority determines normal collective mixing; evolved life-local readouts remain frozen-genotype dynamics, not diagnostic weight fitting",
            "benefit_sign":"positive neutral-minus-correct or mismatch-minus-correct means correct prefix helps",
            "interpretation":"Prefix benefit supports useful acquired state under this intervention, not proof of a novel/general learning algorithm. Early-only benefit can be transient recurrent context. Late prefix dependence reflects retained state and may include boundary-segmentation effects, not proof of rule learning.",
            "limitations":[
                "Fast adaptation to the common query can erase a useful prefix effect before or within the first 64-byte average: null early or late contrasts are false-negative-prone, not proof of absent learning.",
                "No prefix boundary byte is matched. Characters crossing the intervention boundary delay feedback until completion; mismatch may alter segmentation and neutral-tick counts. Late differences can retain these transient state effects.",
                "This is an offline development diagnostic, not an independent causal comparison of training arms; distinct source identity does not establish untouched-test provenance.",
                "SE is descriptive sample SD/sqrt(n) over paired disjoint windows, not calibrated inferential uncertainty: text dependence, one training seed, cyclic donor reuse and repeated diagnostic use are not accounted for.",
                "Finite corpus may provide fewer than 64 windows; incomplete tails enter full replay but not the fixed-size intervention.",
                "Natural mismatched prefixes can accidentally resemble the correct prefix; exact identical-prefix cases are recorded, not removed after observing outcomes.",
                "Evaluation executes this diagnostic binary and records saved provenance separately; source and binary identities may differ from the training executable.",
            ],
            "compiled_sources":compiled_sources(),
            "binary":{"path":executable,"sha256":hash(&fs::read(&executable)?),"argv":std::env::args().collect::<Vec<_>>()},
            "fixtures":fixture_results, "runs":runs,
        });
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args.output)?;
        output.write_all(&serde_json::to_vec_pretty(&report)?)?;
        output.write_all(b"\n")?;
        output.sync_all()?;
        println!(
            "collective acquisition diagnostic passed; report={}",
            args.output.display()
        );
        Ok(())
    }
}
