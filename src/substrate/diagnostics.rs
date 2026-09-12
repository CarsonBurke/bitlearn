//! Executable correspondence checks and paired causal interventions.
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::{
    fs::{self, OpenOptions},
    io::Write,
};

#[cfg(feature = "cuda")]
use anyhow::Context;
use anyhow::{ensure, Result};
use clap::Args;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

use super::{advance_reference, block_update, Shape, BBM};
#[cfg(feature = "cuda")]
use super::{Boundary, PHYSICS};

#[derive(Args, Clone, Debug)]
pub struct DiagnoseArgs {
    /// Optional integrity-checked evolved champion; otherwise an unseeded random field.
    #[arg(long)]
    pub checkpoint: Option<PathBuf>,
    #[arg(long, default_value_t = 4)]
    pub dimensions: usize,
    #[arg(long, default_value_t = 8)]
    pub side: usize,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Explicit raw-byte source for paired causal diagnostics, never used for mutation.
    #[arg(long)]
    pub data: Option<PathBuf>,
    #[arg(long, default_value_t = 64)]
    pub window_bytes: usize,
    #[arg(long, default_value_t = 8)]
    pub windows: usize,
    #[arg(long, default_value_t = 96)]
    pub phases: u64,
    #[arg(long, default_value_t = 6)]
    pub frame_every: u64,
    #[arg(long, default_value_t = 0.01)]
    pub perturbation: f32,
    /// New output file; existing reports are never overwritten.
    #[arg(long)]
    pub report: PathBuf,
    /// Optional standalone interactive spatial viewer.
    #[arg(long)]
    pub html: Option<PathBuf>,
}

/// Independent Boolean transition oracle: never calls the interpolated rule.
pub fn advance_boolean(shape: &Shape, state: &mut [u8], start: u64, phases: u64) -> Result<()> {
    shape.validate()?;
    ensure!(
        state.len() == shape.volume() && state.iter().all(|&b| b <= 1),
        "invalid Boolean world"
    );
    ensure!(start.checked_add(phases).is_some(), "phase overflow");
    let schedule = shape.schedule();
    for offset in 0..phases {
        let phase = schedule[((start + offset) % schedule.len() as u64) as usize];
        for block in 0..shape.volume() / 4 {
            let sites = shape.corners(block, phase);
            let word = sites
                .iter()
                .enumerate()
                .fold(0u8, |word, (bit, &site)| word | (state[site] << bit));
            let output = BBM[word as usize];
            for (bit, &site) in sites.iter().enumerate() {
                state[site] = (output >> bit) & 1;
            }
        }
    }
    Ok(())
}

/// Checks the finite local correspondence and dimension embedding used by the
/// mathematical argument. It is not a finite test of Turing completeness.
pub fn proof_report() -> Result<Value> {
    for word in 0..16 {
        let input = std::array::from_fn(|bit| ((word >> bit) & 1) as f32);
        let expected: [f32; 4] = std::array::from_fn(|bit| ((BBM[word] >> bit) & 1) as f32);
        ensure!(
            block_update(input) == expected,
            "Boolean local correspondence failed"
        );
    }
    let mut rng = ChaCha8Rng::seed_from_u64(0x42524d);
    let epsilon = 0.01f32;
    let mut max_error = 0.0f32;
    for word in 0..16 {
        for _ in 0..128 {
            let input = std::array::from_fn(|bit| {
                let noise = rng.gen::<f32>() * epsilon;
                if (word >> bit) & 1 == 1 {
                    1.0 - noise
                } else {
                    noise
                }
            });
            for (bit, value) in block_update(input).into_iter().enumerate() {
                let target = ((BBM[word] >> bit) & 1) as f32;
                max_error = max_error.max((value - target).abs());
            }
        }
    }
    ensure!(
        max_error <= 4.0 * epsilon + 2.0 * f32::EPSILON,
        "multiaffine perturbation bound failed"
    );
    let plane = Shape::uniform(2, 4)?;
    let base: Vec<u8> = (0..plane.volume()).map(|_| rng.gen_range(0..=1)).collect();
    for dimensions in 2..=4 {
        let shape = Shape::uniform(dimensions, 4)?;
        let mut world: Vec<f32> = (0..shape.volume())
            .map(|i| base[i % plane.volume()] as f32)
            .collect();
        let mut oracle = base.clone();
        for _ in 0..32 {
            advance_boolean(&plane, &mut oracle, 0, 2)?;
            advance_reference(&shape, &mut world, 0, shape.schedule().len() as u64)?;
            ensure!(
                world
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == oracle[i % plane.volume()] as f32),
                "replicated 2D embedding failed in {dimensions}D"
            );
        }
    }
    Ok(json!({
        "boolean_words_checked":16,
        "embedding_dimensions":[2,3,4],
        "embedding_cycles":32,
        "perturbation_samples":2048,
        "input_error":epsilon,
        "observed_max_output_error":max_error,
        "real_arithmetic_bound":4.0 * epsilon,
        "theorem":"Boolean BBM correspondence plus replicated-layer embedding; universality uses unbounded space, not a finite GPU",
        "reference":"https://www.univ-orleans.fr/lifo/Members/Jerome.Durand-Lose/Recherche/Publications/2001_MVL-BBM.pdf",
        "limitation":"The conservative law has no analog-error contraction guarantee. Generic soft fields can homogenize; exact Boolean computation and graded storage do not establish evolutionary accessibility or acquisition."
    }))
}

#[cfg(feature = "cuda")]
fn causal_report(
    engine: &mut super::cuda::Engine,
    shape: &Shape,
    state: &[f32],
    boundary: &Boundary,
    args: &DiagnoseArgs,
) -> Result<Value> {
    use super::ScoreRequest;
    use sha2::{Digest, Sha256};
    let Some(path) = &args.data else {
        return Ok(Value::Null);
    };
    ensure!(
        args.window_bytes >= 2 && args.windows > 0,
        "causal diagnostics require window_bytes >= 2 and windows > 0"
    );
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let needed = args
        .window_bytes
        .checked_mul(args.windows)
        .context("diagnostic byte count overflow")?;
    ensure!(
        bytes.len() >= needed,
        "source has fewer than {needed} requested diagnostic bytes"
    );
    let states = vec![state.to_vec()];
    let mut rows = Vec::with_capacity(args.windows);
    for (window, input) in bytes[..needed].chunks_exact(args.window_bytes).enumerate() {
        let midpoint = (input.len() / 2) * 8;
        let bits = input.len() * 8;
        let request = ScoreRequest {
            boundary: boundary.clone(),
            neutral_prefix_bits: 0,
            score_start_bit: midpoint,
            score_end_bit: bits,
            capture_terminal: false,
        };
        request.validate(shape, input, input)?;
        let denominator = (bits - midpoint) as f64 / 8.0;
        let actual = engine.score(&states, input, input, &request)?.loss_bits[0] / denominator;
        let neutral = engine
            .score(
                &states,
                input,
                input,
                &ScoreRequest {
                    neutral_prefix_bits: bits,
                    ..request.clone()
                },
            )?
            .loss_bits[0]
            / denominator;
        let neutral_prefix = engine
            .score(
                &states,
                input,
                input,
                &ScoreRequest {
                    neutral_prefix_bits: midpoint,
                    ..request.clone()
                },
            )?
            .loss_bits[0]
            / denominator;
        let mut mismatched = input.to_vec();
        // Same suffix, phase schedule, targets and initial state. Only the
        // previously revealed prefix differs, with its byte frequencies intact.
        mismatched[..input.len() / 2].rotate_left(1);
        let mismatch_prefix = engine
            .score(&states, &mismatched, input, &request)?
            .loss_bits[0]
            / denominator;
        rows.push(json!({"window":window,"true_bpb":actual,"neutral_all_bpb":neutral,"neutral_prefix_bpb":neutral_prefix,"mismatched_prefix_bpb":mismatch_prefix,"neutral_all_minus_true":neutral-actual,"neutral_prefix_minus_true":neutral_prefix-actual,"mismatched_prefix_minus_true":mismatch_prefix-actual}));
    }
    let mean = |key: &str| {
        rows.iter()
            .map(|row| row[key].as_f64().unwrap())
            .sum::<f64>()
            / rows.len() as f64
    };
    Ok(
        json!({"source":fs::canonicalize(path)?,"source_sha256":format!("{:x}",Sha256::digest(&bytes)),"scored_windows":rows.len(),"window_bytes":args.window_bytes,"score_interval":"second half; predict before reveal; full phase schedule identical across interventions","mean_true_bpb":mean("true_bpb"),"mean_neutral_all_minus_true":mean("neutral_all_minus_true"),"mean_neutral_prefix_minus_true":mean("neutral_prefix_minus_true"),"mean_mismatched_prefix_minus_true":mean("mismatched_prefix_minus_true"),"uniform_bpb":8.0,"interpretation":"Positive paired deltas support useful causal input/history dependence, not proof of a discovered learning algorithm. Prefix permutation can be a no-op on constant or one-byte prefixes.","windows":rows}),
    )
}

#[cfg(feature = "cuda")]
pub fn run(args: DiagnoseArgs) -> Result<()> {
    use super::cuda::Engine;
    ensure!(!args.report.exists(), "report already exists");
    ensure!(
        args.html
            .as_ref()
            .is_none_or(|p| !p.exists() && p != &args.report),
        "HTML output exists or collides with report"
    );
    ensure!(
        args.phases > 0 && args.frame_every > 0 && args.phases <= (1u64 << 53) - 1,
        "invalid phase capture interval"
    );
    ensure!(
        args.perturbation.is_finite() && args.perturbation > 0.0 && args.perturbation <= 0.5,
        "perturbation must be in (0,0.5]"
    );
    let (shape, boundary, state) = if let Some(checkpoint) = &args.checkpoint {
        let (shape, boundary, state) = super::runner::load_champion(checkpoint)?;
        (shape, boundary, Some(state))
    } else {
        let shape = Shape::uniform(args.dimensions, args.side)?;
        let boundary = Boundary::for_shape(&shape, 0);
        (shape, boundary, None)
    };
    let frames_count = args
        .phases
        .div_ceil(args.frame_every)
        .checked_add(1)
        .context("frame count overflow")?;
    ensure!(
        frames_count
            .checked_mul(shape.volume() as u64)
            .is_some_and(|n| n <= 16_000_000),
        "trace exceeds 16 million captured scalar sites; increase frame_every"
    );
    let state = state.unwrap_or_else(|| {
        let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
        (0..shape.volume()).map(|_| rng.gen::<f32>()).collect()
    });
    let mut paired = state.clone();
    let changed_site = shape.volume() / 3;
    paired[changed_site] += if paired[changed_site] <= 0.5 {
        args.perturbation
    } else {
        -args.perturbation
    };
    let paired_delta = paired[changed_site] as f64 - state[changed_site] as f64;
    ensure!(
        paired_delta != 0.0,
        "perturbation does not change the selected f32 site"
    );
    let proof = proof_report()?;
    let mut engine = Engine::new(&shape)?;
    let causal = causal_report(&mut engine, &shape, &state, &boundary, &args)?;
    let mut states = vec![state, paired];
    let mut frames = Vec::with_capacity(frames_count as usize);
    let mut phase = 0u64;
    loop {
        let difference: Vec<f32> = states[1]
            .iter()
            .zip(&states[0])
            .map(|(&b, &a)| b - a)
            .collect();
        let max_difference = difference.iter().map(|d| d.abs()).fold(0.0f32, f32::max);
        let changed_sites = difference.iter().filter(|d| d.abs() > 1e-6).count();
        frames.push(json!({"phase":phase,"values":states[0],"difference":difference,"max_difference":max_difference,"changed_sites":changed_sites}));
        if phase == args.phases {
            break;
        }
        let count = args.frame_every.min(args.phases - phase);
        states = engine.advance(&states, phase, count)?;
        phase += count;
    }
    let trace = json!({"schema":1,"kind":"substrate_trace","shape":shape,"boundary":boundary,"frames":frames,"metadata":{"physics":PHYSICS,"execution_mode":engine.execution_mode(),"source_checkpoint":args.checkpoint,"seed":args.seed,"paired_perturbation_site":changed_site,"paired_perturbation_requested":args.perturbation,"paired_perturbation_delta":paired_delta,"difference_convention":"paired minus original","proof":proof,"causal":causal,"warning":"Visible activity is not evidence of prediction or learning. Trace is autonomous physics, not a forced input replay."}});
    if let Some(html) = &args.html {
        super::viewer::write_html(html, &trace)?;
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.report)?;
    serde_json::to_writer(&mut file, &trace)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"report":args.report,"html":args.html,"shape":trace["shape"],"frames":frames_count,"proof":trace["metadata"]["proof"],"causal":trace["metadata"]["causal"],"execution_mode":engine.execution_mode()})
        )?
    );
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub fn run(_args: DiagnoseArgs) -> Result<()> {
    anyhow::bail!("substrate diagnostics require the CUDA feature and a CUDA device; there is no CPU inference fallback")
}
