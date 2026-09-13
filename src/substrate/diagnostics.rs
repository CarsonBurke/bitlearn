//! Exact lattice-gas fixtures and paired single-particle interventions.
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
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

use super::{advance_reference, collide, sample_state, validate_state, Shape};
#[cfg(feature = "cuda")]
use super::{Boundary, PHYSICS};

#[derive(Args, Clone, Debug)]
pub struct DiagnoseArgs {
    /// Optional integrity-checked evolved champion; otherwise independent particle occupancies.
    #[arg(long)]
    pub checkpoint: Option<PathBuf>,
    #[arg(long, default_value_t = 2)]
    pub dimensions: usize,
    #[arg(long, default_value_t = 16)]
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
    pub steps: u64,
    #[arg(long, default_value_t = 6)]
    pub frame_every: u64,
    /// Particle channel to toggle at site zero (channel zero is a rest particle).
    #[arg(long, default_value_t = 1)]
    pub particle: usize,
    /// New output file; existing reports are never overwritten.
    #[arg(long)]
    pub report: PathBuf,
    /// Optional standalone interactive spatial viewer.
    #[arg(long)]
    pub html: Option<PathBuf>,
}

/// Exact finite fixtures of the implemented gas, not a claim about learning.
pub fn proof_report() -> Result<Value> {
    let mut rng = ChaCha8Rng::seed_from_u64(0x43464945);
    let mut fixtures = Vec::new();
    for dimensions in 2..=4 {
        let shape = Shape {
            dims: (0..dimensions).map(|axis| 3 + axis).collect(),
        };
        shape.validate()?;
        let velocities = shape.velocities();
        let channels = shape.channel_count();
        let mut collision_cases = 0;
        // Exhaust every planar word, with and without rest. Other planes are
        // exercised as additional spectators to each active reaction.
        for base in (1..channels).step_by(8) {
            for planar in 0..256u64 {
                for rest in 0..=1 {
                    let mask = (planar << base) | rest;
                    let after = collide(mask);
                    ensure!(
                        after & !shape.valid_mask() == 0,
                        "collision produced an invalid channel"
                    );
                    ensure!(collide(after) == mask, "collision is not an involution");
                    ensure!(
                        conserved(&[mask], &velocities) == conserved(&[after], &velocities),
                        "collision changed mass or momentum"
                    );
                    collision_cases += 1;
                }
            }
            for (left, right, compound) in [(0, 1, 4), (2, 3, 5), (0, 2, 6), (1, 3, 7)] {
                let pair = (1u64 << (base + left)) | (1u64 << (base + right));
                let bound = 1u64 << (base + compound);
                ensure!(
                    collide(pair) == bound && collide(bound) == pair,
                    "collision reaction mismatch"
                );
                for reaction in [pair, bound] {
                    for channel in 0..channels {
                        let spectator = 1u64 << channel;
                        if reaction & spectator == 0 {
                            ensure!(
                                collide(reaction | spectator) == reaction | spectator,
                                "spectator did not inhibit collision"
                            );
                        }
                    }
                }
            }
        }
        let mut vacuum = vec![0; shape.volume()];
        advance_reference(&shape, &mut vacuum, 8)?;
        ensure!(vacuum.iter().all(|&mask| mask == 0), "vacuum is not fixed");
        // Every channel crosses each relevant periodic edge before collision.
        for (channel, velocity) in velocities.iter().enumerate() {
            for source in [0, shape.volume() - 1] {
                let mut state = vec![0; shape.volume()];
                state[source] = 1u64 << channel;
                let mut destination = source;
                for (axis, &component) in velocity.iter().enumerate() {
                    if component != 0 {
                        destination = shape.neighbor(destination, axis, component > 0);
                    }
                }
                let mut expected = vec![0; shape.volume()];
                expected[destination] = collide(1u64 << channel);
                advance_reference(&shape, &mut state, 1)?;
                validate_state(&shape, &state)?;
                ensure!(
                    state == expected,
                    "toroidal stream-then-collide fixture failed"
                );
            }
        }
        let initial = sample_state(&shape, &mut rng);
        validate_state(&shape, &initial)?;
        let totals = conserved(&initial, &velocities);
        let mut evolved = initial.clone();
        for _ in 0..8 {
            advance_reference(&shape, &mut evolved, 1)?;
            validate_state(&shape, &evolved)?;
            ensure!(
                conserved(&evolved, &velocities) == totals,
                "streaming changed mass or momentum"
            );
        }
        for axis in 0..dimensions {
            let mut shifted = vec![0; shape.volume()];
            for (site, &mask) in initial.iter().enumerate() {
                shifted[shape.neighbor(site, axis, true)] = mask;
            }
            advance_reference(&shape, &mut shifted, 8)?;
            validate_state(&shape, &shifted)?;
            for (site, &mask) in evolved.iter().enumerate() {
                ensure!(
                    shifted[shape.neighbor(site, axis, true)] == mask,
                    "toroidal translation covariance failed"
                );
            }
        }
        fixtures.push(json!({
            "shape":shape,"channels":channels,"collision_cases":collision_cases,
            "collision_involution":true,"collision_reactions":true,"spectators_pass_through":true,
            "mass_preserved":true,"momentum_preserved":true,"vacuum_fixed":true,
            "streaming_cases":2*channels,"toroidal_translation_axes":dimensions,
            "steps_checked":8,"all_observed_masks_valid":true
        }));
    }
    Ok(json!({
        "fixtures":fixtures,
        "conserved":"Rest and diagonal particles have mass 1; compounds have mass 2. Momentum is mass times channel velocity.",
        "update":"Synchronous toroidal streaming followed by the same exact-mask collision at every site; collision is an involution.",
        "limitation":"Finite fixtures check the implemented discrete rule. Computational universality applies only to the exact 2D planar subsystem with constructed initialization and scalable resources, not an online learner or UFA under fixed ports. No circuits are seeded in exported traces."
    }))
}

fn conserved(values: &[u64], velocities: &[Vec<i8>]) -> (u64, Vec<i64>) {
    let mut mass = 0;
    let mut momentum = vec![0; velocities[0].len()];
    for &mask in values {
        for (channel, velocity) in velocities.iter().enumerate() {
            if mask & (1u64 << channel) != 0 {
                let weight = if channel > 0 && (channel - 1) % 8 >= 4 {
                    2
                } else {
                    1
                };
                mass += weight as u64;
                for (component, &speed) in momentum.iter_mut().zip(velocity) {
                    *component += weight * i64::from(speed);
                }
            }
        }
    }
    (mass, momentum)
}

#[cfg(feature = "cuda")]
fn field_statistics(shape: &Shape, values: &[u64]) -> Result<Value> {
    validate_state(shape, values)?;
    let moving_channels = (shape.channel_count() - 1) as f64;
    let density = |mask: u64| (mask & !1).count_ones() as f64 / moving_channels;
    let mean = values.iter().map(|&mask| density(mask)).sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|&mask| (density(mask) - mean).powi(2))
        .sum::<f64>()
        / values.len() as f64;
    let (mass, momentum) = conserved(values, &shape.velocities());
    Ok(
        json!({"moving_density":mean,"mean_moving_particles":mean*moving_channels,"spatial_variance":variance,"mass":mass,"momentum":momentum}),
    )
}

#[cfg(feature = "cuda")]
fn causal_report(
    engine: &mut super::cuda::Engine,
    shape: &Shape,
    state: &[u64],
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
        // Same suffix, update count, targets and initial state. Only the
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
        json!({"source":fs::canonicalize(path)?,"source_sha256":format!("{:x}",Sha256::digest(&bytes)),"scored_windows":rows.len(),"window_bytes":args.window_bytes,"score_interval":"second half; predict before reveal; identical full-site step counts across interventions","mean_true_bpb":mean("true_bpb"),"mean_neutral_all_minus_true":mean("neutral_all_minus_true"),"mean_neutral_prefix_minus_true":mean("neutral_prefix_minus_true"),"mean_mismatched_prefix_minus_true":mean("mismatched_prefix_minus_true"),"uniform_bpb":8.0,"interpretation":"Positive paired deltas indicate causal input/history dependence, not acquisition. Neutral input clears injected channel 1 while preserving other particles; unlike the true bitstream it never injects a one-particle reveal, changing particle supply and not just information. Rotated prefixes preserve byte frequencies but can be a no-op on constant or one-byte prefixes. Autonomous patterns are not learners.","windows":rows}),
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
        args.steps > 0 && args.frame_every > 0 && args.steps <= (1u64 << 53) - 1,
        "invalid step capture interval"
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
        .steps
        .div_ceil(args.frame_every)
        .checked_add(1)
        .context("frame count overflow")?;
    ensure!(
        frames_count
            .checked_mul(shape.volume() as u64)
            .is_some_and(|n| n <= 16_000_000),
        "trace exceeds 16 million captured sites; increase frame_every"
    );
    let state = state.unwrap_or_else(|| {
        let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
        sample_state(&shape, &mut rng)
    });
    validate_state(&shape, &state)?;
    ensure!(
        args.particle < shape.channel_count(),
        "particle channel is outside this shape"
    );
    let mut paired = state.clone();
    let changed_site = 0;
    let before_mask = state[changed_site];
    paired[changed_site] ^= 1u64 << args.particle;
    let after_mask = paired[changed_site];
    let paired_delta = after_mask.count_ones() as i32 - before_mask.count_ones() as i32;
    let proof = proof_report()?;
    let mut engine = Engine::new(&shape)?;
    let causal = causal_report(&mut engine, &shape, &state, &boundary, &args)?;
    let mut states = vec![state, paired];
    let mut frames = Vec::with_capacity(frames_count as usize);
    let initial_statistics = field_statistics(&shape, &states[0])?;
    let mut step = 0u64;
    loop {
        validate_state(&shape, &states[1])?;
        let changed_sites = states[0]
            .iter()
            .zip(&states[1])
            .filter(|(a, b)| a != b)
            .count();
        let changed_channels: u64 = states[0]
            .iter()
            .zip(&states[1])
            .map(|(&a, &b)| (a ^ b).count_ones() as u64)
            .sum();
        let statistics = field_statistics(&shape, &states[0])?;
        frames.push(json!({"step":step,"values":states[0],"paired_values":states[1],
            "changed_sites":changed_sites,"changed_channels":changed_channels,
            "moving_density":statistics["moving_density"],"mean_moving_particles":statistics["mean_moving_particles"],
            "spatial_variance":statistics["spatial_variance"],"mass":statistics["mass"],"momentum":statistics["momentum"]}));
        if step == args.steps {
            break;
        }
        let count = args.frame_every.min(args.steps - step);
        states = engine.advance(&states, count)?;
        step += count;
    }
    let trace = json!({"schema":3,"kind":"substrate_trace","shape":shape,"boundary":boundary,"frames":frames,"metadata":{
        "physics":PHYSICS,"execution_mode":engine.execution_mode(),"source_checkpoint":args.checkpoint,"seed":args.seed,
        "initial_statistics":initial_statistics,"channel_count":shape.channel_count(),"velocities":shape.velocities(),
        "paired_perturbation_site":changed_site,"paired_particle":args.particle,
        "paired_before_mask":before_mask,"paired_after_mask":after_mask,"paired_delta_occupancy":paired_delta,
        "difference_convention":"Viewer computes paired minus original moving-particle density or selected-channel occupancy from raw masks.",
        "state_convention":"One u64 particle occupancy mask per site; rest channel 0; independent Bernoulli(1/8) founders, no seeded circuits.",
        "proof":proof,"causal":causal,
        "warning":"Autonomous patterns are not learners. Trace is autonomous physics, not a forced input replay. Neutral input clears the injected channel rather than supplying the true bitstream particles and cannot alone demonstrate acquisition."}});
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
