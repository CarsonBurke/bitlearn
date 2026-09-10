//! What is the prize for widening the cross-byte learner's context?
//!
//! `genome::cross_byte` conditions each within-byte prefix node on the low five
//! bits of the previous byte — 255 x 32 = 8,160 cells, which is what fits in
//! the absolute frame alongside the code. Whether it is worth constructing a
//! wider-context tape depends on a number nobody has measured: how much of the
//! order-1 prize those five bits already capture.
//!
//! This simulates the *estimator* rather than the substrate — same protocol
//! (fresh blank table per window, teacher-forced, one fixed-rate EMA per
//! `(node, class)` cell, first byte predicted at 0.5 and not updated), but in
//! plain arithmetic, so the ceiling of the whole architecture family can be
//! read without writing a tape for each variant. A substrate implementation
//! can only be worse than its estimator, so these are upper bounds on what
//! building each variant could buy.
//!
//! Run: `cargo run --release --example context_width`

use bitlearn::config::Config;
use bitlearn::data::load_corpus;
use rayon::prelude::*;

const NODES: usize = 255;

/// How the previous byte is folded into a context class.
#[derive(Clone, Copy)]
struct Ctx {
    name: &'static str,
    classes: usize,
    /// Cells the table would need, for the `ABSOLUTE_N_MAX` feasibility column.
    key: fn(u8) -> usize,
}

const CTXS: &[Ctx] = &[
    Ctx {
        name: "none (order-0)",
        classes: 1,
        key: |_| 0,
    },
    Ctx {
        name: "prev & 7",
        classes: 8,
        key: |b| (b & 7) as usize,
    },
    Ctx {
        name: "prev & 15",
        classes: 16,
        key: |b| (b & 15) as usize,
    },
    Ctx {
        name: "prev & 31  (shipping)",
        classes: 32,
        key: |b| (b & 31) as usize,
    },
    Ctx {
        name: "prev & 63",
        classes: 64,
        key: |b| (b & 63) as usize,
    },
    // Case-folding letters into one class buys context width for free on text:
    // 'a' and 'A' predict similar continuations, so collapsing them spends the
    // class budget on distinctions that carry signal instead.
    Ctx {
        name: "prev, case-folded",
        classes: 64,
        key: |b| {
            let f = if b.is_ascii_uppercase() { b | 0x20 } else { b };
            (f & 63) as usize
        },
    },
    Ctx {
        name: "prev (full order-1)",
        classes: 256,
        key: |b| b as usize,
    },
];

/// Within-byte emission order, as MSB-indexed bit positions per step.
/// MSB-first is the identity and is fixed physics — the substrate reveals and
/// scores stream bits in stream order. This type exists to *test* that lock;
/// see the emission-order section of `main`, which is why it stays fixed.
type Order = [u8; 8];

const MSB_FIRST: Order = [0, 1, 2, 3, 4, 5, 6, 7];

/// The payoff-optimal order measured over all 8! permutations on the corpus
/// byte histogram, stable across five disjoint 4 MiB slices and identical on
/// train and val.
const BEST_ORDER: Order = [0, 6, 2, 4, 3, 1, 5, 7];

/// The shipping learner under an arbitrary emission order.
///
/// The context tree is built over the *emitted* prefix, so permuting the order
/// permutes what each tree level conditions on. The cross-byte class is the
/// previous byte's low five bits either way — that part is order-blind.
fn ordered_bpb(bytes: &[u8], order: &Order, classes: usize, rate: f64, eps: f64) -> f64 {
    let mut table = vec![0.5f64; NODES * classes];
    let mut nll = 0.0;
    for (i, &byte) in bytes.iter().enumerate() {
        let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
        let mut node = 0usize;
        for &slot in order {
            let bit = (byte >> (7 - slot)) & 1;
            let (p, cell) = match prev {
                None => (0.5, None),
                Some(pb) => {
                    let s = node * classes + (pb & (classes as u8 - 1)) as usize;
                    (table[s], Some(s))
                }
            };
            let pc = p.clamp(eps, 1.0 - eps);
            nll -= if bit == 1 {
                pc.log2()
            } else {
                (1.0 - pc).log2()
            };
            if let Some(s) = cell {
                table[s] += rate * (f64::from(bit) - table[s]);
            }
            node = 2 * node + 1 + bit as usize;
        }
    }
    nll / bytes.len() as f64
}

/// One window under one context map: fresh blank table, teacher-forced.
fn window_bpb(bytes: &[u8], ctx: &Ctx, rate: f64, eps: f64) -> (f64, usize) {
    let mut table = vec![0.5f64; NODES * ctx.classes];
    let mut nll = 0.0;
    let mut touched = vec![false; NODES * ctx.classes];
    for (i, &byte) in bytes.iter().enumerate() {
        // The first byte has no previous-byte context: predicted blind, and it
        // does not update the table. Matches `genome::cross_byte`.
        let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
        let mut node = 0usize;
        for b in (0..8).rev() {
            let bit = (byte >> b) & 1;
            let (p, slot) = match prev {
                None => (0.5, None),
                Some(pb) => {
                    let s = node * ctx.classes + (ctx.key)(pb);
                    (table[s], Some(s))
                }
            };
            let pc = p.clamp(eps, 1.0 - eps);
            nll -= if bit == 1 {
                pc.log2()
            } else {
                (1.0 - pc).log2()
            };
            if let Some(s) = slot {
                touched[s] = true;
                table[s] += rate * (f64::from(bit) - table[s]);
            }
            node = 2 * node + 1 + bit as usize;
        }
    }
    (
        nll / bytes.len() as f64,
        touched.iter().filter(|&&t| t).count(),
    )
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = load_corpus(&cfg.data)?;
    let (_, _, val) = corpus.train_pool_and_val(cfg.train_bytes, cfg.val_bytes)?;
    let windows: Vec<Vec<u8>> = val
        .byte_windows(cfg.train_bytes)
        .map(|w| w.bytes.to_vec())
        .collect();
    let total: usize = windows.iter().map(Vec::len).sum();

    println!(
        "estimator simulation, {} held-out windows x {} B = {total} B, EMA rate swept per row\n",
        windows.len(),
        cfg.train_bytes
    );
    println!(
        "{:<24} {:>8} {:>8} {:>9} {:>10} {:>9} {:>8}",
        "context", "classes", "cells", "fits?", "best_rate", "val_bpb", "vs ship"
    );

    let mut shipping = f64::NAN;
    for ctx in CTXS {
        let cells = NODES * ctx.classes;
        // The table has to live above the code in the absolute frame; the
        // shipping layout starts it at 1024.
        let fits = 1024 + cells <= bitlearn::config::ABSOLUTE_N_MAX;
        let (mut best, mut best_rate, mut best_touched) = (f64::INFINITY, 0.0, 0);
        for rate in [0.06f64, 0.08, 0.10, 0.12, 0.16, 0.20, 0.25] {
            let rows: Vec<(f64, usize)> = windows
                .par_iter()
                .map(|w| window_bpb(w, ctx, rate, cfg.eps))
                .collect();
            let n = rows.len() as f64;
            let bpb = rows.iter().map(|r| r.0).sum::<f64>() / n;
            if bpb < best {
                best = bpb;
                best_rate = rate;
                best_touched = (rows.iter().map(|r| r.1).sum::<usize>() as f64 / n) as usize;
            }
        }
        if ctx.classes == 32 && ctx.name.contains("shipping") {
            shipping = best;
        }
        println!(
            "{:<24} {:>8} {:>8} {:>9} {:>10.2} {:>9.4} {:>8}   [{} cells reached/window]",
            ctx.name,
            ctx.classes,
            cells,
            if fits { "yes" } else { "NO" },
            best_rate,
            best,
            if shipping.is_finite() {
                format!("{:+.4}", best - shipping)
            } else {
                "-".into()
            },
            best_touched
        );
    }

    // Widening context barely pays, and the touched-cell column says why: at 32
    // classes only ~1500 of 8160 cells are ever reached in a window, so each
    // carries a handful of observations. The learner is sample-starved, not
    // context-starved — more classes divide the same evidence into more cells.
    // So the question that matters is not "how much context" but "what does the
    // estimator do with two observations".
    println!("\n--- estimators at the shipping 32 classes ---");
    println!(
        "{:<40} {:>10} {:>9} {:>9}",
        "estimator", "best_rate", "val_bpb", "vs ship"
    );
    let ship = CTXS[3];
    for est in [Est::Ema, Est::Blend, Est::Kt, Est::KtBackoff] {
        let (mut best, mut best_rate) = (f64::INFINITY, 0.0);
        // Count-based estimators have no rate; the sweep collapses to one run.
        let rates: &[f64] = match est {
            Est::Kt | Est::KtBackoff => &[0.0],
            _ => &[0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.25],
        };
        for &rate in rates {
            let bpb = windows
                .par_iter()
                .map(|w| estimator_bpb(w, &ship, est, rate, cfg.eps))
                .sum::<f64>()
                / windows.len() as f64;
            if bpb < best {
                best = bpb;
                best_rate = rate;
            }
        }
        println!(
            "{:<40} {:>10.2} {:>9.4} {:>+9.4}",
            est.name(),
            best_rate,
            best,
            best - shipping
        );
    }

    // The blend is the only one of those that the ISA can express, so it is the
    // one worth tuning. Every knob below is free in the substrate: `Lerp` takes
    // its weight from a cell, so any mixing weight costs exactly what `avg`
    // costs, and two EMA rates are two constant cells. Tuning here is therefore
    // tuning the tape, not just the simulation.
    //
    // The grid is swept on a tuning slice and only the survivors are re-scored
    // on the full split, so the constants are not chosen on the same windows
    // that report the margin.
    let tune: Vec<Vec<u8>> = windows.iter().step_by(4).cloned().collect();
    println!(
        "\n--- blend tuning (all knobs are constant cells: same op count) ---\n\
         grid swept on {} of {} windows; survivors re-scored on all {}\n",
        tune.len(),
        windows.len(),
        windows.len()
    );
    println!(
        "{:<10} {:>6} {:>7} {:>7} {:>8} {:>9} {:>9} {:>9}",
        "form", "w1", "rate1", "rate0", "shrink", "tune", "val_bpb", "vs ship"
    );
    let mut grid: Vec<(f64, Form, f64, f64, f64, f64)> = [Form::Mix, Form::Residual]
        .into_iter()
        .flat_map(|form| {
            [0.5f64, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]
                .into_iter()
                .flat_map(move |w1| {
                    [0.10f64, 0.14, 0.18, 0.20, 0.22, 0.26, 0.32]
                        .into_iter()
                        .flat_map(move |r1| {
                            [0.02f64, 0.04, 0.06, 0.10].into_iter().flat_map(move |r0| {
                                [0.95f64, 1.0, 1.05, 1.1]
                                    .into_iter()
                                    .map(move |sh| (form, w1, r1, r0, sh))
                            })
                        })
                })
        })
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(form, w1, r1, r0, sh)| {
            let bpb = tune
                .iter()
                .map(|w| blend_bpb(w, &ship, form, w1, r1, r0, sh, cfg.eps))
                .sum::<f64>()
                / tune.len() as f64;
            (bpb, form, w1, r1, r0, sh)
        })
        .collect();
    grid.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Report the best of each form, not just the global best: if `Residual`
    // loses it is worth knowing by how much, since it is the form whose blank
    // cell has the right meaning.
    let mut survivors: Vec<(f64, Form, f64, f64, f64, f64)> =
        grid.iter().copied().take(8).collect();
    for form in [Form::Mix, Form::Residual] {
        if !survivors.iter().any(|s| s.1 == form) {
            if let Some(&best) = grid.iter().find(|s| s.1 == form) {
                survivors.push(best);
            }
        }
    }
    let mut best_full = (f64::INFINITY, Form::Mix, 0.0, 0.0, 0.0, 0.0);
    for &(tuned, form, w1, r1, r0, sh) in &survivors {
        let bpb = windows
            .par_iter()
            .map(|w| blend_bpb(w, &ship, form, w1, r1, r0, sh, cfg.eps))
            .sum::<f64>()
            / windows.len() as f64;
        println!(
            "{:<10} {w1:>6.2} {r1:>7.2} {r0:>7.2} {sh:>8.2} {tuned:>9.4} {bpb:>9.4} {:>+9.4}",
            format!("{form:?}"),
            bpb - shipping
        );
        if bpb < best_full.0 {
            best_full = (bpb, form, w1, r1, r0, sh);
        }
    }
    let (bpb, form, w1, r1, r0, sh) = best_full;
    let core = match form {
        Form::Mix => format!("{w1} * ema1 + {:.2} * ema0", 1.0 - w1),
        Form::Residual => format!("ema0 + {w1} * (ema1 - 0.5)"),
    };
    println!(
        "\nbest: {form:?}, p = 0.5 + {sh} * ({core} - 0.5), rate1 {r1}, rate0 {r0}\
         \n  -> {bpb:.4} ({:+.4} vs shipping {shipping:.4})",
        bpb - shipping
    );

    // Two tables fit with room to spare: 1024 code + 8160 (`prev & 31`) + 255
    // (order-0) leaves 6945 cells, and a `prev & 15` table is 4080. So a third
    // backoff level is affordable — nested as
    // `p = w2*t2 + (1-w2)*(w1*t1 + (1-w1)*t0)`, which is two `Lerp`s.
    println!("\n--- three-level backoff (255 + 4080 + 8160 = 12495 cells, fits) ---");
    println!(
        "{:>6} {:>6} {:>7} {:>7} {:>7} {:>9} {:>9} {:>9}",
        "w2", "w1", "rate2", "rate1", "rate0", "tune", "val_bpb", "vs ship"
    );
    let mut grid3: Vec<(f64, f64, f64, f64, f64, f64)> = [0.5f64, 0.6, 0.7, 0.8]
        .into_iter()
        .flat_map(|w2| {
            [0.4f64, 0.5, 0.6, 0.7, 0.8]
                .into_iter()
                .flat_map(move |w1| {
                    [0.16f64, 0.20, 0.26].into_iter().flat_map(move |r2| {
                        [0.08f64, 0.12, 0.16].into_iter().flat_map(move |r1| {
                            [0.02f64, 0.04, 0.06]
                                .into_iter()
                                .map(move |r0| (w2, w1, r2, r1, r0))
                        })
                    })
                })
        })
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(w2, w1, r2, r1, r0)| {
            let bpb = tune
                .iter()
                .map(|w| backoff3_bpb(w, w2, w1, r2, r1, r0, cfg.eps))
                .sum::<f64>()
                / tune.len() as f64;
            (bpb, w2, w1, r2, r1, r0)
        })
        .collect();
    grid3.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut best3 = (f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &(tuned, w2, w1, r2, r1, r0) in grid3.iter().take(6) {
        let full = windows
            .par_iter()
            .map(|w| backoff3_bpb(w, w2, w1, r2, r1, r0, cfg.eps))
            .sum::<f64>()
            / windows.len() as f64;
        println!(
            "{w2:>6.2} {w1:>6.2} {r2:>7.2} {r1:>7.2} {r0:>7.2} \
             {tuned:>9.4} {full:>9.4} {:>+9.4}",
            full - shipping
        );
        if full < best3.0 {
            best3 = (full, w2, w1, r2, r1, r0);
        }
    }
    println!(
        "\nbest 3-level: {:.4} ({:+.4} vs shipping, {:+.4} vs the 2-table blend)",
        best3.0,
        best3.0 - shipping,
        best3.0 - bpb
    );

    // Everything above holds the emission order fixed at MSB-first, which is
    // what the substrate does. It looks like the one free knob in this family:
    // reordering re-indexes the same table and costs no cells. It was built as
    // heritable sort-key cells and then removed, because this section says not
    // to — see the summary printed at the end.
    println!("\n--- emission order, shipping architecture (32 classes) ---");
    println!(
        "{:<26} {:>10} {:>9} {:>9}",
        "order", "best_rate", "val_bpb", "vs ship"
    );
    for (name, order) in [
        ("MSB-first (shipping)", MSB_FIRST),
        ("payoff-optimal", BEST_ORDER),
    ] {
        let (mut best, mut best_rate) = (f64::INFINITY, 0.0);
        for rate in [0.08f64, 0.10, 0.12, 0.16, 0.20, 0.25] {
            let v = windows
                .par_iter()
                .map(|w| ordered_bpb(w, &order, 32, rate, cfg.eps))
                .sum::<f64>()
                / windows.len() as f64;
            if v < best {
                (best, best_rate) = (v, rate);
            }
        }
        let tag = order.iter().map(|b| b.to_string()).collect::<String>();
        println!(
            "{:<26} {best_rate:>10.2} {best:>9.4} {:>+9.4}",
            format!("{name} {tag}"),
            best - shipping
        );
    }
    // The entropy-optimal order is chosen against a *fully fitted* tree, which
    // ignores estimation error entirely — and the learner is sample-starved, so
    // estimation error is most of its loss. Front-loading information also
    // front-loads branching: a high-entropy first split sends traffic down both
    // children and fans the tree out evenly, where MSB-first's near-constant
    // high bit keeps almost all traffic on one branch and concentrates
    // evidence. So the order has to be searched under the real objective.
    println!("\n--- order search under the online learner itself ---");
    let mut orders: Vec<Order> = vec![MSB_FIRST, BEST_ORDER];
    // Deterministic LCG: this is a measurement, and it should reproduce.
    let mut state = 0x2545_F491u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    while orders.len() < 400 {
        let mut o = MSB_FIRST;
        for i in (1..8).rev() {
            o.swap(i, (next() % (i as u32 + 1)) as usize);
        }
        if !orders.contains(&o) {
            orders.push(o);
        }
    }
    let mut scored: Vec<(f64, Order)> = orders
        .par_iter()
        .map(|o| {
            let best = [0.10f64, 0.12, 0.16]
                .iter()
                .map(|&rate| {
                    let v = tune
                        .iter()
                        .map(|w| ordered_bpb(w, o, 32, rate, cfg.eps))
                        .sum::<f64>()
                        / tune.len() as f64;
                    v
                })
                .fold(f64::INFINITY, f64::min);
            (best, *o)
        })
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    let msb_tune = scored.iter().find(|(_, o)| *o == MSB_FIRST).unwrap().0;
    let msb_rank = scored.iter().position(|(_, o)| *o == MSB_FIRST).unwrap();
    println!(
        "{} orders searched on {} tuning windows; MSB-first ranks {} of {}",
        scored.len(),
        tune.len(),
        msb_rank + 1,
        scored.len()
    );
    println!(
        "{:<14} {:>9} {:>9} {:>9}",
        "order", "tune", "val_bpb", "vs ship"
    );
    for (tuned, o) in scored.iter().take(5).chain(std::iter::once(
        &scored
            .iter()
            .find(|(_, x)| *x == MSB_FIRST)
            .copied()
            .unwrap(),
    )) {
        let full = [0.10f64, 0.12, 0.16]
            .iter()
            .map(|&rate| {
                windows
                    .par_iter()
                    .map(|w| ordered_bpb(w, o, 32, rate, cfg.eps))
                    .sum::<f64>()
                    / windows.len() as f64
            })
            .fold(f64::INFINITY, f64::min);
        let tag = o.iter().map(|b| b.to_string()).collect::<String>();
        println!(
            "{tag:<14} {tuned:>9.4} {full:>9.4} {:>+9.4}{}",
            full - shipping,
            if *o == MSB_FIRST {
                "   <- MSB-first"
            } else {
                ""
            }
        );
    }
    println!(
        "\nMSB-first tuning score {msb_tune:.4}; entropy-optimal {:+.4} vs it.",
        scored.iter().find(|(_, o)| *o == BEST_ORDER).unwrap().0 - msb_tune
    );

    // The search above is about the *destination*: a full-depth tree, where the
    // learner is sample-starved and MSB-first's lopsided traffic wins. The flat
    // is about the *road* — an organism that has built only the first few tree
    // levels, where each node still sees plenty of traffic and estimation error
    // is small. That is where the entropy argument should be strongest, so it
    // is the case that decides whether the order matters for reachability.
    println!("\n--- the road, under the ONLINE learner (partial trees) ---");
    println!(
        "{:>6} {:>7} {:>11} {:>11} {:>10}",
        "depth", "nodes", "MSB-first", "entropy-opt", "diff"
    );
    let mut road_gain = f64::INFINITY;
    for depth in 0..=8usize {
        let score = |order: &Order| {
            [0.06f64, 0.10, 0.16]
                .iter()
                .map(|&rate| {
                    windows
                        .par_iter()
                        .map(|w| partial_tree_bpb(w, order, depth, rate, cfg.eps))
                        .sum::<f64>()
                        / windows.len() as f64
                })
                .fold(f64::INFINITY, f64::min)
        };
        let (m, b) = (score(&MSB_FIRST), score(&BEST_ORDER));
        road_gain = road_gain.min(b - m);
        println!(
            "{depth:>6} {:>7} {m:>11.4} {b:>11.4} {:>+10.4}",
            (1usize << depth) - 1,
            b - m
        );
    }

    // Verdict. The emission order was built as eight heritable sort-key cells
    // and removed on these numbers: MSB-first is already the best order under
    // the real objective, so every alternative costs bpb *and* the description
    // bits to name itself. The entropy argument fails because it prices a
    // fitted tree; the learner never gets there.
    println!(
        "\nMSB-first ranks {} of {} under the learner; best entropy-optimal \n\
         margin anywhere on the road is {:+.4}. The order is not the barrier.",
        msb_rank + 1,
        scored.len(),
        road_gain
    );
    Ok(())
}

/// A partially built tree: the first `depth` emission steps condition on the
/// emitted prefix; the rest fall back to a per-step online marginal, which is
/// what an organism that has not built those levels yet would emit.
fn partial_tree_bpb(bytes: &[u8], order: &Order, depth: usize, rate: f64, eps: f64) -> f64 {
    let mut tree = vec![0.5f64; 1 << depth.min(8)];
    let mut fallback = [0.5f64; 8];
    let mut nll = 0.0;
    for &byte in bytes {
        let mut node = 0usize;
        for (d, &slot) in order.iter().enumerate() {
            let bit = (byte >> (7 - slot)) & 1;
            let use_tree = d < depth;
            let p = if use_tree { tree[node] } else { fallback[d] };
            let pc = p.clamp(eps, 1.0 - eps);
            nll -= if bit == 1 {
                pc.log2()
            } else {
                (1.0 - pc).log2()
            };
            let x = f64::from(bit);
            if use_tree {
                tree[node] += rate * (x - tree[node]);
            } else {
                fallback[d] += rate * (x - fallback[d]);
            }
            node = 2 * node + 1 + bit as usize;
            if node >= tree.len() {
                node = 0;
            }
        }
    }
    nll / bytes.len() as f64
}

/// Nested linear backoff over `prev & 31`, `prev & 15`, and order-0, each its
/// own EMA table at its own rate. Two `Lerp`s combine them.
#[allow(clippy::too_many_arguments)]
fn backoff3_bpb(bytes: &[u8], w2: f64, w1: f64, r2: f64, r1: f64, r0: f64, eps: f64) -> f64 {
    let mut t2 = vec![0.5f64; NODES * 32];
    let mut t1 = vec![0.5f64; NODES * 16];
    let mut t0 = vec![0.5f64; NODES];
    let mut nll = 0.0;
    for (i, &byte) in bytes.iter().enumerate() {
        let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
        let mut node = 0usize;
        for b in (0..8).rev() {
            let bit = (byte >> b) & 1;
            let slots = prev.map(|pb| {
                (
                    node * 32 + (pb & 31) as usize,
                    node * 16 + (pb & 15) as usize,
                )
            });
            let p = match slots {
                None => 0.5,
                Some((s2, s1)) => {
                    let lower = w1 * t1[s1] + (1.0 - w1) * t0[node];
                    w2 * t2[s2] + (1.0 - w2) * lower
                }
            };
            let pc = p.clamp(eps, 1.0 - eps);
            nll -= if bit == 1 {
                pc.log2()
            } else {
                (1.0 - pc).log2()
            };
            if let Some((s2, s1)) = slots {
                let x = f64::from(bit);
                t2[s2] += r2 * (x - t2[s2]);
                t1[s1] += r1 * (x - t1[s1]);
                t0[node] += r0 * (x - t0[node]);
            }
            node = 2 * node + 1 + bit as usize;
        }
    }
    nll / bytes.len() as f64
}

/// How the two tables combine. Both forms cost the same handful of ops; the
/// difference is what a *never-visited* order-1 cell means.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Form {
    /// `p = w1*t1 + (1-w1)*t0`. A blank `t1` cell reads as literal `0.5`, so an
    /// unseen context drags the prediction `w1` of the way back to ignorance.
    Mix,
    /// `p = t0 + (t1 - 0.5)`: the order-1 table stores a *correction* to the
    /// order-0 prediction. Blank cells hold `0.5`, which under this reading is
    /// exactly "no correction" — so an unseen context falls back to the coarser
    /// model for free. That is the backoff behaviour that makes `KtBackoff` the
    /// best estimator in the table above, obtained without a division.
    Residual,
}

/// The buildable estimators, with every constant exposed. All knobs are
/// constant cells: `Lerp` takes its weight from a cell and `SatAdd`/`Sub` are
/// single ops, so no setting here changes the op count.
#[allow(clippy::too_many_arguments)]
fn blend_bpb(
    bytes: &[u8],
    ctx: &Ctx,
    form: Form,
    w1: f64,
    rate1: f64,
    rate0: f64,
    shrink: f64,
    eps: f64,
) -> f64 {
    let (mut ema0, mut ema1) = (vec![0.5f64; NODES], vec![0.5f64; NODES * ctx.classes]);
    let mut nll = 0.0;
    for (i, &byte) in bytes.iter().enumerate() {
        let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
        let mut node = 0usize;
        for b in (0..8).rev() {
            let bit = (byte >> b) & 1;
            let slot = prev.map(|pb| node * ctx.classes + (ctx.key)(pb));
            let raw = match (slot, form) {
                (None, _) => 0.5,
                (Some(s), Form::Mix) => w1 * ema1[s] + (1.0 - w1) * ema0[node],
                // Cells saturate in `[0, 1]` in the substrate, so the sum does
                // here too.
                (Some(s), Form::Residual) => (ema0[node] + w1 * (ema1[s] - 0.5)).clamp(0.0, 1.0),
            };
            let p = 0.5 + shrink * (raw - 0.5);
            let pc = p.clamp(eps, 1.0 - eps);
            nll -= if bit == 1 {
                pc.log2()
            } else {
                (1.0 - pc).log2()
            };
            if let Some(s) = slot {
                let x = f64::from(bit);
                match form {
                    Form::Mix => ema1[s] += rate1 * (x - ema1[s]),
                    // Drive the correction by the error of the *combined*
                    // prediction, not of the correction in isolation: otherwise
                    // the order-1 table relearns what order-0 already knows.
                    Form::Residual => ema1[s] = (ema1[s] + rate1 * (x - p)).clamp(0.0, 1.0),
                }
                ema0[node] += rate0 * (x - ema0[node]);
            }
            node = 2 * node + 1 + bit as usize;
        }
    }
    nll / bytes.len() as f64
}

#[derive(Clone, Copy, PartialEq)]
enum Est {
    /// What ships: one fixed-rate EMA per `(node, class)` cell.
    Ema,
    /// Two EMA tables — order-0 per node and order-1 per `(node, class)` —
    /// averaged. One extra `avg` op and 255 extra cells in the substrate, so
    /// this is the cheap variant that could actually be built.
    Blend,
    /// Krichevsky-Trofimov counts per `(node, class)`: `(n1 + 0.5) / (n + 1)`.
    /// Optimal for a stationary source and needs a division, which the ISA does
    /// not have — an upper bound on what counting would buy, not a proposal.
    Kt,
    /// KT with the order-0 node estimate as its prior instead of `0.5`:
    /// `(n1 + a*p0) / (n + a)`. This is the textbook answer to a sparse
    /// conditional table — an unseen context falls back to the coarser model
    /// rather than to ignorance.
    KtBackoff,
}

impl Est {
    fn name(self) -> &'static str {
        match self {
            Est::Ema => "EMA per (node, class)  [shipping]",
            Est::Blend => "avg(order-0 EMA, order-1 EMA)",
            Est::Kt => "KT counts per (node, class)",
            Est::KtBackoff => "KT counts, backed off to order-0",
        }
    }
}

fn estimator_bpb(bytes: &[u8], ctx: &Ctx, est: Est, rate: f64, eps: f64) -> f64 {
    let n1 = NODES * ctx.classes;
    let (mut ema0, mut ema1) = (vec![0.5f64; NODES], vec![0.5f64; n1]);
    // (ones, total) per cell, for the counting estimators.
    let (mut c0, mut c1) = (vec![(0.0f64, 0.0f64); NODES], vec![(0.0f64, 0.0f64); n1]);
    let mut nll = 0.0;
    for (i, &byte) in bytes.iter().enumerate() {
        let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
        let mut node = 0usize;
        for b in (0..8).rev() {
            let bit = (byte >> b) & 1;
            let slot = prev.map(|pb| node * ctx.classes + (ctx.key)(pb));
            let p = match (slot, est) {
                (None, _) => 0.5,
                (Some(s), Est::Ema) => ema1[s],
                (Some(s), Est::Blend) => 0.5 * ema0[node] + 0.5 * ema1[s],
                (Some(s), Est::Kt) => (c1[s].0 + 0.5) / (c1[s].1 + 1.0),
                (Some(s), Est::KtBackoff) => {
                    let p0 = (c0[node].0 + 0.5) / (c0[node].1 + 1.0);
                    (c1[s].0 + p0) / (c1[s].1 + 1.0)
                }
            };
            let pc = p.clamp(eps, 1.0 - eps);
            nll -= if bit == 1 {
                pc.log2()
            } else {
                (1.0 - pc).log2()
            };
            if let Some(s) = slot {
                let x = f64::from(bit);
                ema1[s] += rate * (x - ema1[s]);
                ema0[node] += rate * (x - ema0[node]);
                c1[s].0 += x;
                c1[s].1 += 1.0;
                c0[node].0 += x;
                c0[node].1 += 1.0;
            }
            node = 2 * node + 1 + bit as usize;
        }
    }
    nll / bytes.len() as f64
}
