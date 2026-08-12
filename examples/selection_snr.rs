//! Can selection *see* the prize? Signal-to-noise of the rotating train window.
//!
//! `examples/description_length.rs` measures how big the prize is. This one
//! measures whether a generation of selection can tell it is there, which is a
//! different question and the one that decides whether a long run is worth
//! starting.
//!
//! The train window rotates every generation. All organisms in a generation are
//! scored on the *same* window, so the window's own difficulty is common-mode
//! and cancels out of a within-generation ranking. What does not cancel is the
//! **gap**: how much better a learner is than an emitter varies window to
//! window, and if that variation swamps the mean gap then the ranking is a coin
//! flip and 10 000 generations of it is a random walk.
//!
//! So this fits both organisms **once**, on a reference window, and then scores
//! them on many rotated windows drawn as `pop::evolve` draws them — uniformly
//! over the train pool — except restricted to the region past the fit, and swept
//! over four window sizes rather than just `cfg.train_bytes`. Fitting once is the
//! point: an organism in a real run carries parameters selected across many past
//! windows, not parameters refitted to the window in front of it.
//!
//! Two readouts:
//!
//! * **endpoint** — emitter vs fully-wired learner. `mean/sd` is the per-window
//!   z-score of a single head-to-head, and `win%` is how often the learner
//!   actually places above the emitter. Anything near 50% means selection is
//!   sorting noise.
//! * **ladder** — lanes wired one at a time. Evolution does not arrive at the
//!   full organism; it has to climb through partial ones, so the rung a *single*
//!   lane buys is the increment selection must resolve. The endpoint gap being
//!   visible does not imply the first rung is.
//!
//! **`bpb` stands in for `score` here, and that needs an argument.** Selection
//! ranks `bpb + κ·ln(1 + compute/B_ref)`, not `bpb`. The rent term is equal for
//! these two subjects — same tape length, same `k_out` (hence the same step
//! count and the same granted ops), same budget, hence the same
//! `compute_granted` — so it is a common offset and drops out of the comparison.
//! That is a property of *these* organisms, not of the objective, so it is
//! asserted at run time rather than assumed.
//!
//! And `win%` is a **head-to-head** probability. Real selection is a
//! top-`select_frac` gate against a whole population, and P(beat this one rival)
//! is not P(land in the top quarter). Read it as: how often the ranking between
//! these two has the sign it should.
//!
//! Run: `cargo run --release --example selection_snr`

use bitlearn::chem::eval_genome;
use bitlearn::config::Config;
use bitlearn::data::{BitSlice, ByteStream};
use bitlearn::genome::reference::{lag1_lerp, marginal_emitter, Lag1Fit};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Windows sampled per configuration. Large enough that a `win%` near the
/// decision boundary is not itself noise: the standard error on a proportion is
/// at most 2.5 points at this count, attained at `p = 0.5`.
const TRIALS: usize = 400;

/// Codepoints reserved at the head of the pool to fit on. Big enough that the
/// fitted rates are pool statistics rather than one window's accident, and held
/// out of the evaluation region so no trial scores an organism on its own fit.
const FIT_CP: usize = 400_000;

struct Gap {
    mean: f64,
    sd: f64,
    win_frac: f64,
    worst: f64,
}

/// Paired differences `emitter_bpb - subject_bpb` over the rotated windows.
/// Positive is the subject winning, which is the direction selection rewards.
fn gap(base: &[f64], subject: &[f64]) -> Gap {
    let d: Vec<f64> = base.iter().zip(subject).map(|(&b, &s)| b - s).collect();
    let n = d.len() as f64;
    let mean = d.iter().sum::<f64>() / n;
    // Sample sd: this is a spread over windows, not the precision of `mean`.
    let sd = (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    Gap {
        mean,
        sd,
        win_frac: d.iter().filter(|&&x| x > 0.0).count() as f64 / n,
        worst: d.iter().cloned().fold(f64::INFINITY, f64::min),
    }
}

fn main() -> anyhow::Result<()> {
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &ByteStream = &corpus.stream;
    let cfg = Config::default();
    // Codepoint index of the pool's end: every window below is drawn from
    // `[fit_cp, pool_n_cp)`, and `slice_bytes_in_range` speaks codepoints so
    // that a window never begins mid-character.
    let (pool_n_cp, _) = stream.split_val_bytes(cfg.val_bytes);

    let fit_cp = FIT_CP.min(pool_n_cp / 2);
    let fit_window = stream.slice(0, fit_cp);
    let fit = Lag1Fit::from_window(&fit_window);
    let emitter = marginal_emitter(cfg.n_init, &fit);
    let neg = fit.live.iter().filter(|&&b| fit.rate(b) < 0.0).count();

    // Rung order: by the bpb each lane buys **on its own**, measured, best
    // first. `|rate|` would be the obvious proxy and it is the wrong one — a
    // lane's value is its rate times how often its conditioning bit actually
    // varies, and `Lag1Fit::live` admits a lane on a single varying bit in
    // 400 000, whose large Laplace-dominated `|rate|` would sort it to the top.
    // So measure. This one ranking is taken in-sample on the whole fit window,
    // which is not what a hill climber sees — on a single 4096-byte window the
    // order would itself be noisy, which is the very thing the table below is
    // measuring. It fixes *which* lane each rung means, not how well it scores.
    let ev = |g: &[f32], w: &BitSlice<'_>| {
        eval_genome(g, w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget).bpb()
    };
    let mut ladder: Vec<(usize, f64)> = fit
        .live
        .iter()
        .map(|&b| (b, ev(&lag1_lerp(cfg.n_init, &fit, &[b]), &fit_window)))
        .collect();
    ladder.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let order: Vec<usize> = ladder.iter().map(|&(b, _)| b).collect();

    // The rent term cancels only because these organisms are interchangeable in
    // every input `compute_granted` takes. Checked, not assumed — relocating the
    // state cells or letting a subject drift to `k_out > 1` would silently make
    // every `win%` below a comparison of the wrong scalar.
    let rungs: Vec<usize> = [1usize, 2, 4, 8]
        .into_iter()
        .filter(|&k| k < fit.live.len())
        .chain(std::iter::once(fit.live.len()))
        .collect();
    for &k in &rungs {
        let g = lag1_lerp(cfg.n_init, &fit, &order[..k]);
        assert_eq!(
            g.len(),
            emitter.len(),
            "subjects must share a tape length or the compute rent stops cancelling"
        );
        let w = stream.slice_bytes_in_range(fit_cp, pool_n_cp, cfg.train_bytes);
        let (a, b) = (
            eval_genome(&g, &w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget),
            eval_genome(&emitter, &w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget),
        );
        assert_eq!(
            a.ops_granted, b.ops_granted,
            "subjects must emit at the same k_out: emission length sets the ops \
             term of the rent, so a mismatch means `bpb` is not the whole ranking"
        );
        assert_eq!(
            a.n_bits, b.n_bits,
            "subjects must be scored on the same bits"
        );
    }

    println!(
        "fit on {fit_cp} cp (held out of every trial below) | {} live lanes, {neg} anti-correlated\n\
         {TRIALS} rotated windows per row, drawn as `pop::evolve` draws them.\n\
         Lanes are added in measured single-lane order: {order:?}",
        fit.live.len(),
    );

    for bytes in [cfg.train_bytes, 8192, cfg.val_bytes, 65536] {
        let max_start = stream.max_window_start(pool_n_cp, bytes);
        if max_start <= fit_cp {
            println!("\n{bytes} B: pool leaves no evaluation region past the fit, skipped");
            continue;
        }
        // One RNG per window size, seeded from `cfg`: the rows are then
        // comparable to each other and reproducible across invocations.
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let windows: Vec<BitSlice<'_>> = (0..TRIALS)
            .map(|_| {
                let off = rng.gen_range(fit_cp..=max_start);
                stream.slice_bytes_in_range(off, pool_n_cp, bytes)
            })
            .collect();

        let score = |g: &[f32]| -> Vec<f64> {
            windows
                .iter()
                .map(|w| eval_genome(g, w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget).bpb())
                .collect()
        };
        let base = score(&emitter);
        let base_mean = base.iter().sum::<f64>() / base.len() as f64;
        let base_sd = (base.iter().map(|x| (x - base_mean).powi(2)).sum::<f64>()
            / (base.len() - 1) as f64)
            .sqrt();

        println!(
            "\n=== train_bytes = {bytes} ===\n\
             emitter bpb across windows: {base_mean:.4} +- {base_sd:.4}  \
             <- common-mode, cancels within a generation\n\
             {:<22} {:>8} {:>8} {:>8} {:>7} {:>8}",
            "subject", "mean", "sd", "mean/sd", "win%", "worst"
        );

        let rungs: Vec<usize> = [1usize, 2, 4, 8]
            .into_iter()
            .filter(|&k| k < fit.live.len())
            .chain(std::iter::once(fit.live.len()))
            .collect();
        for k in rungs {
            // Lanes are wired biggest-|rate| first: that is the order a hill
            // climber would find them in, so rung 1 is the *easiest* first step,
            // not an average one. A pessimistic order would understate what
            // evolution can do; this one bounds it from the optimistic side.
            let mut by_strength = fit.live.clone();
            by_strength
                .sort_by(|&x, &y| fit.rate(y).abs().partial_cmp(&fit.rate(x).abs()).unwrap());
            let g = gap(
                &base,
                &score(&lag1_lerp(cfg.n_init, &fit, &by_strength[..k])),
            );
            let label = if k == fit.live.len() {
                format!("lag1_lerp/all({k})")
            } else {
                format!("lag1_lerp/{k}_lane")
            };
            println!(
                "{label:<22} {:>8.4} {:>8.4} {:>8.2} {:>6.1}% {:>8.4}",
                g.mean,
                g.sd,
                g.mean / g.sd,
                100.0 * g.win_frac,
                g.worst
            );
        }
    }

    println!(
        "\nmean = average bpb the subject takes off the emitter, on windows it was \n\
         not fitted to. sd = how much that varies window to window; within a \n\
         generation every organism sees the same window, so the window's own \n\
         difficulty cancels and this spread is what remains. win% = how often the \n\
         head-to-head has the sign it should — 50% is a coin flip however large \n\
         `mean` is. Note mean/sd is *not* monotone in lanes wired: the tail lanes \n\
         fire on rare codepoints, so they add mean more slowly than variance, and \n\
         the most selectable organism here is a partial one."
    );
    Ok(())
}
