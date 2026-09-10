//! What does an organism's own description cost?
//!
//! The selection score prices two things: the ops budget, and `L`. Neither is
//! the organism's **information content**. Two genomes of the same length — one
//! whose motor patch holds a hand-tuned distribution, one whose motor patch is
//! recomputed from scratch every step — are charged identically, even though the
//! first is a lookup table the receiver has to be handed and the second is a
//! program that produces its own numbers.
//!
//! That gap is why `bpb` alone is not a compression figure. A two-part code has
//! to send the model *and* the residual:
//!
//! ```text
//! total = L(model)/bytes + L(data | model)/bytes
//!       = model_bpb      + bpb
//! ```
//!
//! `chem::CellTrace` measures the first term the only way that is honest: a cell
//! is a **parameter** if the life reads it before ever writing it. A cell the
//! program writes first is reconstructed, so its birth value carries no
//! information however specific it looks in the genome. That is exactly the
//! static-table/computed-value distinction, and `L` cannot see it.
//!
//! Bits per parameter is not a knob, and it is not one number. Each parameter
//! is charged at the resolution the physics decodes it at (`chem::CellRole`):
//! 4 bits for an opcode cell, `log2(ADDR_UNITS) = 11` for an address cell,
//! `log2(n)` for the IP, 3 for a soft port width, and `0.5 * log2(steps)` for a
//! fitted magnitude — which resolves to `1/sqrt(steps)` on one observation per
//! **prediction step**, not per scored soft-bit. A plain instruction word is one
//! 4-bit cell and three 11-bit cells, so any single average rate both over- and
//! under-charges the same word, by amounts comparable to the margins below.
//! Every discrete role is charged at `log2(distinct decoded outcomes)`, since
//! behaviour depends on what a cell decodes to and never on its float
//! resolution.
//!
//! ## What it found
//!
//! Under role-derived costing, with every subject refit on the window it is
//! scored on, 64 windows averaged per row, and the budget scaled with the row
//! (`ops_per_step · n_bits`, the `--hard-ops-budget 0` rule), the two-part
//! code cannot separate the degenerate `static/marginal_emitter` from
//! `learner/lag1_lerp` at 4096 bytes, and ranks the learner above it from
//! 8192 up — by a margin that grows monotonically with the window. Measured on
//! the raw bit substrate under the fixed 128-unit share:
//!
//! ```text
//! window   static - learner     verdict
//!   4096   -0.0172 +- 0.0138    unresolved
//!   8192   +0.0558 +- 0.0164    learner wins
//!  16384   +0.0836 +- 0.0060    learner wins
//!  65536   +0.1252 +- 0.0100    learner wins
//! ```
//!
//! An earlier version of this table showed 65536 *regressing* (+0.037), and
//! the docs blamed starvation: `ops_per_step` was auto-derived as
//! `hard_ops_budget / n_bits`, which at 65536 bytes under the old 4194304
//! budget was 8 units/step — too poor to fire a tile op, per-step behaviour a
//! function of the window size. The share is now a fixed physics constant
//! (128) and the budget scales instead, so that regime is unreachable from the
//! shipping config; the monotone column above is what the charge actually
//! does when the physics is held still.
//!
//! So description length is **window-dependent**: charging it at 4096 would
//! rank the constant emitter above every organism worth having. The shipping
//! `train_bytes = 8192` is the smallest window on the right side; larger
//! windows separate better still, and buying them is purely an eval-cost
//! decision (`hard_ops_budget = 0` keeps rent invariant while doing so).
//!
//! This table used to be read off **one** window per row, and said something
//! different — that the crossover sat between 16384 and 65536. It did not: the
//! margins here are a few hundredths of a bpb while single-window totals swing
//! by several tenths, so one draw per row was reporting noise with four decimal
//! places. That is what the `+-` columns are for.
//!
//! The `ceiling/` rows used to be the reason none of this mattered: under the
//! 21-lane codepoint head every subject was a product of independent Bernoullis
//! over a codepoint's bit expansion, no such product can represent a
//! categorical distribution, and the whole prize inside that head was ~0.11 bpb
//! against a categorical unigram that beat it outright. That ceiling is gone.
//! On the raw bit stream the emission length is the organism's own choice, and
//! at one bit per step the sensor holds the true prefix, so the chain rule
//! makes `cat_unigram` — and every finer conditional — **expressible**. The
//! rows are still worth printing, but as *rungs of the ladder the substrate
//! climbs* rather than as a wall: `cat_unigram` sits 0.9-1.1 bpb below the
//! subjects here, and `cat_markov1` a further 0.9 below that. Both are still
//! charged their own alphabet and parameters on the same line, so the
//! comparison is like-for-like. See `fitness::baseline`.
//!
//! Run: `cargo run --release --example description_length [genome.json ...]`

use bitlearn::chem::CellRole;
use bitlearn::chem::{eval_genome, eval_genome_traced};
use bitlearn::config::Config;
use bitlearn::data::{BitSlice, ByteStream};
use bitlearn::fitness::description_rent;
use bitlearn::genome::reference::{lag1_lerp, marginal_emitter, Lag1Fit, LANES};

use bitlearn::genome::seeds::{
    seed_predictor_identity_replicator, seed_predictor_mutating_replicator,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Windows drawn per row. The margins here are a few hundredths of a bpb while
/// single-window totals swing by several tenths, so one draw per row reports
/// noise with four decimal places.
const WINDOWS: usize = 64;

/// Mean and standard error of the mean.
fn mean_sem(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// One subject's totals across the sampled windows.
#[derive(Default)]
struct Row {
    params: Vec<f64>,
    roles: [Vec<f64>; 5],
    model_bpb: Vec<f64>,
    bpb: Vec<f64>,
    total: Vec<f64>,
}

/// The subjects, refit on `window`. Refitting per window is the point: an
/// organism carrying another window's statistics is a different organism, and
/// scoring it here would measure generalisation while claiming to measure
/// description length.
fn subjects_for(
    window: &BitSlice<'_>,
    cfg: &Config,
    extra: &[(String, Vec<f32>)],
) -> Vec<(String, Vec<f32>)> {
    let fit = Lag1Fit::from_window(window);
    let mut out: Vec<(String, Vec<f32>)> = vec![
        (
            "seed/identity_replicator".into(),
            seed_predictor_identity_replicator(cfg.n_init),
        ),
        (
            "seed/mutating_replicator".into(),
            seed_predictor_mutating_replicator(cfg.n_init, cfg.seed_mut_sites),
        ),
        ("static/blank_tape".into(), vec![0.5f32; cfg.n_init]),
        (
            "static/marginal_emitter".into(),
            marginal_emitter(cfg.n_init, &fit),
        ),
        (
            "learner/lag1_lerp".into(),
            lag1_lerp(cfg.n_init, &fit, &fit.live),
        ),
    ];
    out.extend(extra.iter().cloned());
    out
}

fn main() -> anyhow::Result<()> {
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &ByteStream = &corpus.stream;
    let cfg = Config::default();
    // Codepoint index of the pool's end; `slice_bytes_in_range` speaks
    // codepoints, so a drawn window never begins mid-character.
    let (pool_n_cp, _) = stream.split_val_bytes(cfg.val_bytes);

    let extra: Vec<(String, Vec<f32>)> = std::env::args()
        .skip(1)
        .map(|path| {
            let g: Vec<f32> = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
            Ok((path, g))
        })
        .collect::<anyhow::Result<_>>()?;

    println!(
        "each row is {WINDOWS} windows drawn at random from the train pool, mean +- \
         standard error.\nEvery subject is refitted on each window before being scored \
         on it."
    );

    // The answer depends on how much data the model is amortised over, so sweep
    // it. Literal window sizes, not config-derived: the sweep exists to place
    // the shipping `train_bytes` on this curve, so its rows cannot move when
    // the default does.
    for bytes in [4096, 8192, 16384, 65536] {
        let max_start = stream.max_window_start(pool_n_cp, bytes);
        let mut rng = ChaCha8Rng::seed_from_u64(0xD_E5C + bytes as u64);

        let probe = stream.slice_bytes_in_range(0, pool_n_cp, bytes);
        let names: Vec<String> = subjects_for(&probe, &cfg, &extra)
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        let mut rows: Vec<(String, Row)> =
            names.iter().map(|n| (n.clone(), Row::default())).collect();
        let (mut cat_uni, mut cat_m1, mut uni_model) = (Vec::new(), Vec::new(), Vec::new());

        for _ in 0..WINDOWS {
            let off = rng.gen_range(0..=max_start);
            let window = stream.slice_bytes_in_range(off, pool_n_cp, bytes);
            let subjects = subjects_for(&window, &cfg, &extra);
            accumulate(&subjects, &window, &cfg, &mut rows);

            let (u, m) = bitlearn::fitness::baseline::categorical_bpb(&window, cfg.eps);
            cat_uni.push(u);
            cat_m1.push(m);
            // Charged the same way: the alphabet is part of a categorical
            // model's description, and quoting it uncharged against a charged
            // organism is the exact protocol mismatch this file exists to avoid.
            let v = alphabet_size(&window) as f64;
            let steps = window.n_bits();
            uni_model.push(
                (v * LANES as f64 + v * CellRole::Value.bits(cfg.n_init, steps))
                    / window.n_bytes() as f64,
            );
        }

        println!(
            "\nwindow: {bytes} bytes  |  a fitted magnitude costs {:.2} bits \
             (0.5*log2(steps))",
            CellRole::Value.bits(cfg.n_init, probe.n_bits()),
        );
        println!(
            "{:<30} {:>7} {:>19} {:>9} {:>17} {:>17}",
            "subject", "params", "op/addr/ip/k/val", "model_bpb", "bpb", "total"
        );
        for (name, row) in &rows {
            let (params, _) = mean_sem(&row.params);
            let roles: Vec<String> = row
                .roles
                .iter()
                .map(|r| format!("{:.0}", mean_sem(r).0))
                .collect();
            let (model, _) = mean_sem(&row.model_bpb);
            let (bpb, bpb_e) = mean_sem(&row.bpb);
            let (total, total_e) = mean_sem(&row.total);
            println!(
                "{name:<30} {params:>7.0} {:>19} {model:>9.4} {bpb:>10.4}+-{bpb_e:<6.4} \
                 {total:>10.4}+-{total_e:<6.4}",
                roles.join("/"),
            );
        }
        // The comparison the file exists to make, with its own error bar.
        if let (Some(st), Some(le)) = (
            rows.iter().find(|(n, _)| n == "static/marginal_emitter"),
            rows.iter().find(|(n, _)| n == "learner/lag1_lerp"),
        ) {
            let diff: Vec<f64> =
                st.1.total
                    .iter()
                    .zip(&le.1.total)
                    .map(|(a, b)| a - b)
                    .collect();
            let (d, e) = mean_sem(&diff);
            println!(
                "  static - learner: {d:>+7.4} +- {e:.4}  ({})",
                if d.abs() < 2.0 * e {
                    "unresolved at this sample"
                } else if d > 0.0 {
                    "learner wins"
                } else {
                    "static wins"
                }
            );
        }
        let (u, ue) = mean_sem(&cat_uni);
        let (um, _) = mean_sem(&uni_model);
        let (m, me) = mean_sem(&cat_m1);
        println!(
            "{:<30} {:>7} {:>19} {um:>9.4} {u:>10.4}+-{ue:<6.4} {:>10.4}\
             {:<7}  <- expressible rung, charged in full",
            "ceiling/cat_unigram",
            "-",
            "-",
            u + um,
            "",
        );
        println!(
            "{:<30} {:>7} {:>19} {:>9} {m:>10.4}+-{me:<6.4} {:>10}{:<7}  <- in-sample bound only",
            "ceiling/cat_markov1", "-", "-", "-", "-", "",
        );
    }
    println!(
        "\nparams = cells read before ever being written: what a receiver has to be \n\
         handed. Together they form a blank/nonblank flag sequence, coded by a KT \n\
         estimator; nonblank cells then pay at their decoder-role partition (opcode \n\
         4 bits, address 11, ip log2(n), port width log2(168), fitted magnitude \n\
         0.5*log2(steps); joint roles merge). \n\
         total = model_bpb + bpb."
    );
    Ok(())
}

/// Distinct **bytes** in the window: the alphabet a byte-categorical model has
/// to hand its receiver, matching what `categorical_bpb` fits.
fn alphabet_size(w: &BitSlice<'_>) -> usize {
    let mut seen = [false; 256];
    for &b in w.bytes {
        seen[b as usize] = true;
    }
    seen.iter().filter(|&&b| b).count()
}

fn accumulate(
    subjects: &[(String, Vec<f32>)],
    window: &BitSlice<'_>,
    cfg: &Config,
    rows: &mut [(String, Row)],
) {
    // Budget scales with the row (`--hard-ops-budget 0` semantics): a fixed
    // budget caps sub-byte emitters on windows past 8192, and a starved row
    // measures the cap, not description length.
    let hard_ops_budget = cfg.ops_per_step * 8 * window.bytes.len();
    for ((name, g), (row_name, row)) in subjects.iter().zip(rows.iter_mut()) {
        debug_assert_eq!(
            name, row_name,
            "subject order must be stable across windows"
        );
        let (stats, trace) =
            eval_genome_traced(g, window, cfg.ops_per_step, cfg.eps, hard_ops_budget);
        // Physics parity: the traced path must score exactly what the hot path
        // scores, or every number below is about a different organism.
        let plain = eval_genome(g, window, cfg.ops_per_step, cfg.eps, hard_ops_budget);
        assert_eq!(
            (stats.nll_bits, stats.n_bytes, stats.ops_executed),
            (plain.nll_bits, plain.n_bytes, plain.ops_executed),
            "{name}: traced eval diverged from the plain one"
        );

        let r = trace.parameters_by_role();
        // `n_steps`, not `n_cp`: a fitted magnitude gets one observation per
        // prediction step, and a `k_out > 1` organism makes fewer of them.
        let model_bpb = description_rent(trace.description_bits(stats.n_steps), stats.n_bytes);
        let bpb = stats.bpb();
        row.params.push(trace.parameters() as f64);
        for (slot, &count) in row.roles.iter_mut().zip(r.iter()) {
            slot.push(count as f64);
        }
        row.model_bpb.push(model_bpb);
        row.bpb.push(bpb);
        row.total.push(bpb + model_bpb);
    }
}
