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
//! scored on and 64 windows averaged per row, the two-part code ranks the
//! degenerate `static/marginal_emitter` **above** `learner/lag1_lerp` only at
//! `train_bytes = 4096`. The crossover is between 4096 and 8192:
//!
//! ```text
//! window   static - learner     verdict
//!   4096   -0.0413 +- 0.0095    static emitter wins
//!   8192   +0.0255 +- 0.0117    learner wins
//!  16384   +0.0580 +- 0.0077    learner wins
//!  65536   +0.0936 +- 0.0066    learner wins
//! ```
//!
//! So description length is **window-dependent**, and the shipping
//! `train_bytes = 4096` is the one setting on the wrong side of the crossover.
//! Charging it there would rank the constant emitter above every organism worth
//! having; charging it at 8192 or above would not.
//!
//! This table used to be read off **one** window per row, and said something
//! different — that the crossover sat between 16384 and 65536. It did not: the
//! margins here are a few hundredths of a bpb while single-window totals swing
//! by several tenths, so one draw per row was reporting noise with four decimal
//! places. That is what the `+-` columns are for.
//!
//! The `ceiling/` rows are why it barely matters either way. Every subject in
//! this table, seeds included, is a product of 21 independent Bernoullis over a
//! codepoint's bit expansion, and no such product can represent a categorical
//! distribution. The whole prize inside that head is ~0.11 bpb and is
//! essentially flat in window size, while a one-table categorical unigram —
//! charged in full for its own alphabet and parameters, on the same line —
//! clears the best organism by 0.75-0.90 bpb. The head is the binding
//! constraint, not the score. See `fitness::score::description_rent` and
//! `fitness::baseline::categorical_bpb`.
//!
//! Run: `cargo run --release --example description_length [genome.json ...]`

use bitlearn::chem::CellRole;
use bitlearn::chem::{eval_genome, eval_genome_traced};
use bitlearn::config::{Config, CP_BITS};
use bitlearn::data::{CpSlice, CpStream};
use bitlearn::fitness::description_rent;
use bitlearn::genome::reference::{lag1_lerp, marginal_emitter, Lag1Fit};
use bitlearn::genome::seeds::{
    seed_predictor_identity_replicator, seed_predictor_mutating_replicator,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Windows averaged per row. The static-vs-learner margin is a few hundredths of
/// a bpb while single-window totals swing by several tenths, so one draw decides
/// nothing — see the `+-` column, which is the spread this exists to expose.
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

fn main() -> anyhow::Result<()> {
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &CpStream = &corpus.stream;
    let cfg = Config::default();
    let (pool, _) = corpus.train_pool_and_val(cfg.train_bytes, cfg.val_bytes)?;

    let extra: Vec<(String, Vec<f32>)> = std::env::args()
        .skip(1)
        .map(|path| {
            let g: Vec<f32> = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
            Ok((path, g))
        })
        .collect::<anyhow::Result<_>>()?;

    println!(
        "each row is {WINDOWS} windows drawn at random from the train pool, \
         mean +- standard error.\n\
         Every subject is refitted on each window before being scored on it: a \
         static emitter\ncarrying another window's marginals is a different \
         organism, and comparing it would\nmeasure generalisation while claiming \
         to measure description length."
    );

    // The answer depends on how much data the model is amortised over, so sweep
    // it. Windows are *drawn*, not taken from the head of the corpus: the four
    // sizes would otherwise be nested prefixes of one passage, and "window
    // dependence" would conflate size with content.
    for bytes in [cfg.train_bytes, 8192, cfg.val_bytes, 4 * cfg.val_bytes] {
        let max_start = stream.max_window_start(pool.n_cp, bytes);
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let mut rows: Vec<(String, Row)> = Vec::new();
        let mut n_cp = Vec::new();
        let (mut uni_total, mut uni_model_v, mut m1) = (Vec::new(), Vec::new(), Vec::new());

        for _ in 0..WINDOWS {
            let off = if max_start == 0 {
                0
            } else {
                rng.gen_range(0..=max_start)
            };
            let window = stream.slice_bytes_in_range(off, pool.n_cp, bytes);
            let fit = Lag1Fit::from_window(&window);
            n_cp.push(window.n_cp as f64);

            let mut subjects: Vec<(String, Vec<f32>)> = vec![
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
            subjects.extend(extra.iter().cloned());
            if rows.is_empty() {
                rows = subjects
                    .iter()
                    .map(|(n, _)| (n.clone(), Row::default()))
                    .collect();
            }
            accumulate(&subjects, &window, &cfg, &mut rows);

            let (cat_uni, cat_m1) = bitlearn::fitness::baseline::categorical_bpb(&window, cfg.eps);
            // Charged the same way: the alphabet is part of a categorical
            // model's description, and quoting it uncharged against a charged
            // organism is the exact protocol mismatch this file exists to avoid.
            let v = alphabet_size(&window) as f64;
            let um = (v * CP_BITS as f64 + v * CellRole::Value.bits(cfg.n_init, window.n_cp))
                / window.n_bytes() as f64;
            uni_model_v.push(um);
            uni_total.push(cat_uni + um);
            m1.push(cat_m1);
        }

        let (cp_mean, _) = mean_sem(&n_cp);
        println!(
            "\n=== ~{bytes} bytes / ~{cp_mean:.0} cp per window ===\n\
             {:<30} {:>7} {:>19} {:>9} {:>17} {:>17}",
            "subject", "params", "op/addr/ip/k/val", "model_bpb", "bpb", "total"
        );
        for (name, r) in &rows {
            let (p, _) = mean_sem(&r.params);
            let roles: Vec<String> = r
                .roles
                .iter()
                .map(|v| format!("{:.0}", mean_sem(v).0))
                .collect();
            let (mb, _) = mean_sem(&r.model_bpb);
            let (b, b_se) = mean_sem(&r.bpb);
            let (t, t_se) = mean_sem(&r.total);
            println!(
                "{name:<30} {p:>7.0} {:>19} {mb:>9.4} {:>17} {:>17}",
                roles.join("/"),
                format!("{b:.4}+-{b_se:.4}"),
                format!("{t:.4}+-{t_se:.4}"),
            );
        }
        let (um, _) = mean_sem(&uni_model_v);
        let (ut, ut_se) = mean_sem(&uni_total);
        let (cu, cu_se) = mean_sem(
            &uni_total
                .iter()
                .zip(&uni_model_v)
                .map(|(t, m)| t - m)
                .collect::<Vec<_>>(),
        );
        let (cm, cm_se) = mean_sem(&m1);
        println!(
            "{:<30} {:>7} {:>19} {um:>9.4} {:>17} {:>17}  <- unreachable under this head\n\
             {:<30} {:>7} {:>19} {:>9} {:>17} {:>17}  <- in-sample bound only",
            "ceiling/cat_unigram",
            "-",
            "-",
            format!("{cu:.4}+-{cu_se:.4}"),
            format!("{ut:.4}+-{ut_se:.4}"),
            "ceiling/cat_markov1",
            "-",
            "-",
            "-",
            format!("{cm:.4}+-{cm_se:.4}"),
            "-",
        );

        // The verdict this file exists to deliver, stated against its own noise.
        let find = |k: &str| rows.iter().find(|(n, _)| n == k).map(|(_, r)| r);
        if let (Some(s), Some(l)) = (find("static/marginal_emitter"), find("learner/lag1_lerp")) {
            let d: Vec<f64> = s.total.iter().zip(&l.total).map(|(a, b)| a - b).collect();
            let (m, se) = mean_sem(&d);
            let verdict = if m.abs() < 2.0 * se {
                "UNRESOLVED at this sample"
            } else if m > 0.0 {
                "learner wins"
            } else {
                "static emitter wins"
            };
            println!(
                "  two-part verdict: static - learner = {m:+.4} +- {se:.4} bpb  ->  {verdict}"
            );
        }
    }
    println!(
        "\nparams = cells read before ever being written: what a receiver has to be \n\
         handed. Each is charged at the resolution the physics decodes it at \n\
         (opcode 4 bits, address 11, ip log2(n), port width 3, fitted magnitude \n\
         0.5*log2(steps)) — not at one rate someone picked. total = model_bpb + bpb.\n\
         `+-` is the standard error of the mean over windows; a verdict smaller than \n\
         2x it is noise, however many decimals it is printed to."
    );
    Ok(())
}

fn alphabet_size(w: &CpSlice<'_>) -> usize {
    let mut seen = std::collections::HashSet::new();
    for i in 0..w.n_cp {
        seen.insert(w.cp(i));
    }
    seen.len()
}

fn accumulate(
    subjects: &[(String, Vec<f32>)],
    window: &CpSlice<'_>,
    cfg: &Config,
    rows: &mut [(String, Row)],
) {
    for ((name, g), (row_name, row)) in subjects.iter().zip(rows.iter_mut()) {
        debug_assert_eq!(
            name, row_name,
            "subject order must be stable across windows"
        );
        let (stats, trace) =
            eval_genome_traced(g, window, cfg.ops_per_bit, cfg.eps, cfg.hard_ops_budget);
        // Physics parity: the traced path must score exactly what the hot path
        // scores, or every number below is about a different organism.
        let plain = eval_genome(g, window, cfg.ops_per_bit, cfg.eps, cfg.hard_ops_budget);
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
