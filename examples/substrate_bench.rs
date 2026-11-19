//! Default generation-equivalent CUDA workload, without evolution or training.
//! Run exclusively through mlq with BITLEARN_REQUIRE_CUDA=1.
#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    use bitlearn::substrate::{cuda::Engine, sample_genome, Layout, ScoreRequest};
    use rand::{RngCore, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::time::Instant;

    anyhow::ensure!(
        std::env::var_os("BITLEARN_REQUIRE_CUDA").is_some(),
        "run through mlq with BITLEARN_REQUIRE_CUDA=1"
    );
    let repetitions: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "5".into())
        .parse()?;
    anyhow::ensure!(repetitions > 0, "benchmark repetitions must be positive");
    let layout = Layout {
        gates: 256,
        state_bits: 128,
        prediction_bits: 16,
    };
    let population = 128usize;
    let trials = 8usize;
    let window_bytes = 256usize;
    let mut rng = ChaCha8Rng::seed_from_u64(71);
    let mut windows = vec![vec![0u8; window_bytes]; trials];
    for window in &mut windows {
        rng.fill_bytes(window);
    }
    let request = ScoreRequest {
        neutral_prefix_bits: 0,
        score_start_bit: 0,
        score_end_bit: window_bytes * 8,
        capture_terminal: false,
    };
    let mut engine = Engine::new(&layout)?;
    let mut timings = Vec::with_capacity(repetitions);
    let mut checksum = 0u64;
    // The warmup is also one COMPLETE default generation-equivalent workload.
    // Each repetition starts with a different random population (not selected
    // or mutated), so packing/upload is charged once, then reused for 8 lives.
    for repetition in 0..=repetitions {
        let genomes: Vec<_> = (0..population)
            .map(|_| sample_genome(&layout, &mut rng))
            .collect();
        let start = Instant::now();
        let mut losses = Vec::with_capacity(trials);
        for window in &windows {
            losses.push(engine.score(&genomes, window, window, &request)?.loss_bits);
        }
        let elapsed = start.elapsed().as_secs_f64();
        if repetition > 0 {
            timings.push(elapsed);
            for loss in losses.iter().flatten() {
                checksum = checksum.rotate_left(7) ^ loss.to_bits();
            }
        }
    }
    let mut sorted = timings.clone();
    sorted.sort_by(f64::total_cmp);
    let median_seconds = if sorted.len() % 2 == 0 {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    } else {
        sorted[sorted.len() / 2]
    };
    let revealed_bits = (population * trials * window_bytes * 8) as u64;
    let gate_evaluations = revealed_bits * layout.gates as u64;
    println!(
        "{}",
        serde_json::json!({
            "workload": "default-generation-equivalent-no-training",
            "layout": layout, "population": population, "trials": trials, "window_bytes": window_bytes,
            "execution_mode": engine.mode(), "median_seconds": median_seconds, "seconds": timings,
            "gate_evaluations": gate_evaluations,
            "gate_evaluations_per_second": gate_evaluations as f64 / median_seconds,
            "memory_and_output_routes": revealed_bits * (layout.state_bits as u64 + u64::from(layout.prediction_bits)),
            "feedback_port_writes": revealed_bits * layout.port_count() as u64,
            "timing_includes": "program packing, schedule construction, uploads, eight fresh fused lives, and loss downloads; excludes random population generation and CUDA initialization",
            "checksum": checksum,
        })
    );
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    panic!("substrate_bench requires --features cuda");
}
