//! How much predictive signal is *reachable* from the sensor, and how steep is
//! the first step?
//!
//! The population reliably converges onto the position-wise bit marginal and
//! stops (`ctx_dep = 0` exactly). Two very different worlds produce that:
//!
//!   1. There is little conditional signal the machine can express, so the
//!      marginal really is near-optimal and selection is behaving correctly.
//!   2. There is a large prize, but the *first* step toward it loses bpb, so a
//!      hard top-`select_frac` gate never lets a partial reader parent.
//!
//! This measures which. Everything is fit on val window 0 and scored on val
//! window 1 — the same two disjoint windows the `context_dependence` probe uses
//! — so nothing here is an in-sample oracle.
//!
//! Every model here emits a whole **byte** per step, conditioned on whole
//! previous bytes. Shortening the emission is a different and larger lever —
//! see `examples/representation_tax.rs` — and none of these rows can see it.
//!
//! Ladder, cheapest first:
//!   * marginal            — the free static prior (what the population found)
//!   * best single prev bit — one sensor lane → one motor lane; the cheapest
//!     possible context read, roughly one instruction per lane
//!   * ridge affine        — least-squares `W·sensor + b`, the shape one
//!     `BLOCK_MAC` plus a bias can hold. **Not a ceiling**: squared-error
//!     fitting of a log-loss objective is a mismatched criterion and the fit
//!     overfits badly above `k_in = 1`, so this row lower-bounds what the shape
//!     could do, it does not bound it from above.
//!   * order-1 lookup      — P(byte | prev byte) with backoff. Nonlinear ceiling at
//!     `k_in = 1`; not directly expressible, but bounds the prize.
//!
//! Run: `cargo run --release --example context_landscape`

use bitlearn::config::DEFAULT_EPS;
use bitlearn::data::{BitSlice, ByteStream};
use bitlearn::genome::reference::LANES;
use std::collections::HashMap;

/// The `LANES` bits of byte `t`, MSB-first — the symbol every model here codes.
fn sym_bits(w: &BitSlice<'_>, t: usize) -> [u8; LANES] {
    let mut out = [0u8; LANES];
    for (j, o) in out.iter_mut().enumerate() {
        *o = w.bit(t * LANES + j);
    }
    out
}

/// Rows of a fit/score split: `x` is the flattened previous-`k_in` bytes'
/// bits (context), `y` the current byte's bits (target).
struct Rows {
    x: Vec<f64>,
    y: Vec<u8>,
    n: usize,
    d: usize,
    n_bytes: usize,
}

/// Build design rows from a window, dropping the first `k_in` bytes (no
/// context available) so `n_bytes` counts only the bytes actually scored.
fn rows(w: &BitSlice<'_>, k_in: usize) -> Rows {
    let d = k_in * LANES;
    let n = w.n_bytes().saturating_sub(k_in);
    let mut x = Vec::with_capacity(n * d);
    let mut y = Vec::with_capacity(n * LANES);
    let mut n_bytes = 0usize;
    for t in k_in..w.n_bytes() {
        for back in (1..=k_in).rev() {
            x.extend(sym_bits(w, t - back).iter().map(|&b| f64::from(b)));
        }
        y.extend_from_slice(&sym_bits(w, t));
        n_bytes += 1;
    }
    Rows {
        x,
        y,
        n,
        d,
        n_bytes,
    }
}

fn nll_bits(p: f64, bit: u8) -> f64 {
    let p = p.clamp(DEFAULT_EPS, 1.0 - DEFAULT_EPS);
    if bit != 0 {
        -p.log2()
    } else {
        -(1.0 - p).log2()
    }
}

/// Laplace-smoothed P(bit=1) per lane, fit on `r`.
fn marginals(r: &Rows) -> [f64; LANES] {
    let mut p = [0.5; LANES];
    for (j, p) in p.iter_mut().enumerate() {
        let ones: usize = (0..r.n).filter(|&t| r.y[t * LANES + j] != 0).count();
        *p = (ones as f64 + 1.0) / (r.n as f64 + 2.0);
    }
    p
}

/// bpb of a per-lane predictor `f(row, lane) -> p`.
fn score<F: Fn(usize, usize) -> f64>(r: &Rows, f: F) -> f64 {
    let mut bits = 0.0;
    for t in 0..r.n {
        for j in 0..LANES {
            bits += nll_bits(f(t, j), r.y[t * LANES + j]);
        }
    }
    bits / r.n_bytes as f64
}

/// Solve `(A + λI) w = b` in place by Cholesky. `a` is `d×d` row-major.
fn ridge_solve(a: &mut [f64], b: &mut [f64], d: usize, lambda: f64) -> Option<()> {
    for i in 0..d {
        a[i * d + i] += lambda;
    }
    // Cholesky: A = L Lᵀ, overwriting the lower triangle.
    for i in 0..d {
        for j in 0..=i {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= a[i * d + k] * a[j * d + k];
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                a[i * d + i] = s.sqrt();
            } else {
                a[i * d + j] = s / a[j * d + j];
            }
        }
    }
    for i in 0..d {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * d + k] * b[k];
        }
        b[i] = s / a[i * d + i];
    }
    for i in (0..d).rev() {
        let mut s = b[i];
        for k in i + 1..d {
            s -= a[k * d + i] * b[k];
        }
        b[i] = s / a[i * d + i];
    }
    Some(())
}

/// Ridge least-squares of each target lane on `[context bits, 1]`, fit on `fit`.
/// Returns weights `[LANES][d+1]`.
fn fit_affine(fit: &Rows, lambda: f64) -> Vec<Vec<f64>> {
    let d = fit.d + 1; // + intercept
                       // Gram matrix is shared across all lanes; only the rhs changes.
    let mut gram = vec![0.0; d * d];
    for t in 0..fit.n {
        let row = &fit.x[t * fit.d..(t + 1) * fit.d];
        for i in 0..d {
            let xi = if i < fit.d { row[i] } else { 1.0 };
            if xi == 0.0 {
                continue;
            }
            for k in 0..d {
                let xk = if k < fit.d { row[k] } else { 1.0 };
                gram[i * d + k] += xi * xk;
            }
        }
    }
    (0..LANES)
        .map(|j| {
            let mut b = vec![0.0; d];
            for t in 0..fit.n {
                let yv = f64::from(fit.y[t * LANES + j]);
                if yv == 0.0 {
                    continue;
                }
                let row = &fit.x[t * fit.d..(t + 1) * fit.d];
                for (i, b) in b.iter_mut().enumerate() {
                    *b += yv * if i < fit.d { row[i] } else { 1.0 };
                }
            }
            let mut a = gram.clone();
            ridge_solve(&mut a, &mut b, d, lambda).map_or_else(|| vec![0.0; d], |()| b)
        })
        .collect()
}

fn predict_affine(w: &[Vec<f64>], r: &Rows, t: usize, j: usize) -> f64 {
    let row = &r.x[t * r.d..(t + 1) * r.d];
    w[j][r.d] + row.iter().zip(&w[j]).map(|(x, w)| x * w).sum::<f64>()
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../parameter-golf/data/tokenizer_corpus".to_string());
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(&path))?;
    let stream = ByteStream::from_utf8_bytes(&corpus.bytes);
    // `load_dir` concatenates train.jsonl then val.jsonl and `split_val_bytes`
    // takes the tail, so slicing from 0 measures the very pool `evolve` draws
    // its train windows from. Start at the val boundary: these must be the two
    // disjoint held-out windows the `context_dependence` probe compares.
    let cfg = bitlearn::config::Config::default();
    let (val_start, _) = stream.split_val_bytes(cfg.val_bytes);
    let full = stream.slice(val_start, stream.n_cp() - val_start);
    let mut windows = full.byte_windows(cfg.train_bytes);
    let w_fit = windows.next().expect("window 0");
    let w_val = windows.next().expect("window 1");
    println!(
        "fit window: {} B   score window: {} B\n",
        w_fit.n_bytes(),
        w_val.n_bytes()
    );

    println!("every Δ below is held-out bpb minus the marginal's — **negative is better**.\n");
    println!(
        "{:>22}  {:>10}  {:>10}  {:>9}",
        "predictor", "fit bpb", "score bpb", "Δ vs marg"
    );

    // --- marginal: the free static prior the population converges to ---------
    let f1 = rows(&w_fit, 1);
    let v1 = rows(&w_val, 1);
    let marg = marginals(&f1);
    let marg_fit = score(&f1, |_, j| marg[j]);
    let marg_val = score(&v1, |_, j| marg[j]);
    println!(
        "{:>22}  {marg_fit:>10.4}  {marg_val:>10.4}  {:>9.4}",
        "marginal", 0.0
    );

    // --- cheapest possible context read: one sensor lane per motor lane ------
    // For each target lane pick the previous-byte lane with the best
    // *fit-window* conditional bpb, then score that choice out of sample. This
    // is the whole prize available to "one instruction per lane" programs.
    let mut best_src = [0usize; LANES];
    let mut tbl = [[0.5f64; 2]; LANES];
    let mut per_lane_gain = [0.0f64; LANES];
    for j in 0..LANES {
        let mut best = (f64::INFINITY, 0usize, [0.5f64; 2]);
        for k in 0..LANES {
            let mut ones = [1.0f64; 2];
            let mut tot = [2.0f64; 2];
            for t in 0..f1.n {
                let c = usize::from(f1.x[t * f1.d + k] != 0.0);
                tot[c] += 1.0;
                ones[c] += f64::from(f1.y[t * LANES + j]);
            }
            let p = [ones[0] / tot[0], ones[1] / tot[1]];
            let bits: f64 = (0..f1.n)
                .map(|t| {
                    let c = usize::from(f1.x[t * f1.d + k] != 0.0);
                    nll_bits(p[c], f1.y[t * LANES + j])
                })
                .sum();
            if bits < best.0 {
                best = (bits, k, p);
            }
        }
        let marg_bits: f64 = (0..f1.n)
            .map(|t| nll_bits(marg[j], f1.y[t * LANES + j]))
            .sum();
        per_lane_gain[j] = (marg_bits - best.0) / f1.n_bytes as f64;
        best_src[j] = best.1;
        tbl[j] = best.2;
    }
    let one_bit =
        |r: &Rows, t: usize, j: usize| tbl[j][usize::from(r.x[t * r.d + best_src[j]] != 0.0)];
    let ob_fit = score(&f1, |t, j| one_bit(&f1, t, j));
    let ob_val = score(&v1, |t, j| one_bit(&v1, t, j));
    println!(
        "{:>22}  {ob_fit:>10.4}  {ob_val:>10.4}  {:>9.4}",
        "best 1 prev bit/lane",
        ob_val - marg_val
    );

    // --- affine: the ceiling for one BLOCK_MAC + bias ------------------------
    for k_in in [1usize, 2, 4, 8] {
        let f = rows(&w_fit, k_in);
        let v = rows(&w_val, k_in);
        // Ridge scaled with n so the prior strength is comparable across k_in.
        let w = fit_affine(&f, 1.0 + f.n as f64 * 1e-3);
        let a_fit = score(&f, |t, j| predict_affine(&w, &f, t, j));
        let a_val = score(&v, |t, j| predict_affine(&w, &v, t, j));
        // Mismatched criterion (squared error fit, log loss scored) and only
        // ~4k rows against d = 8·k_in + 1, so k_in ≥ 2 overfits: this is a
        // lower bound on the shape's capacity, not an upper one.
        println!(
            "{:>22}  {a_fit:>10.4}  {a_val:>10.4}  {:>9.4}",
            format!("ls-affine k_in={k_in}"),
            a_val - marg_val
        );
    }

    // --- nonlinear ceiling at k_in = 1: full previous-byte lookup -------
    let mut table: HashMap<u32, [f64; LANES]> = HashMap::new();
    let mut counts: HashMap<u32, f64> = HashMap::new();
    let cp_of = |w: &BitSlice<'_>, t: usize| u32::from(w.bytes[t]);
    for t in 1..w_fit.n_bytes() {
        let prev = cp_of(&w_fit, t - 1);
        let e = table.entry(prev).or_insert([0.0; LANES]);
        for (j, e) in e.iter_mut().enumerate() {
            *e += f64::from(sym_bits(&w_fit, t)[j]);
        }
        *counts.entry(prev).or_insert(0.0) += 1.0;
    }
    // Additive backoff to the marginal with pseudo-count 1 (Dirichlet prior).
    let lookup = |w: &BitSlice<'_>, t: usize, j: usize| {
        let prev = cp_of(w, t - 1);
        let n = counts.get(&prev).copied().unwrap_or(0.0);
        let ones = table.get(&prev).map_or(0.0, |e| e[j]);
        (ones + marg[j]) / (n + 1.0)
    };
    let l_fit: f64 = (1..w_fit.n_bytes())
        .flat_map(|t| (0..LANES).map(move |j| (t, j)))
        .map(|(t, j)| nll_bits(lookup(&w_fit, t, j), sym_bits(&w_fit, t)[j]))
        .sum::<f64>()
        / f1.n_bytes as f64;
    let l_val: f64 = (1..w_val.n_bytes())
        .flat_map(|t| (0..LANES).map(move |j| (t, j)))
        .map(|(t, j)| nll_bits(lookup(&w_val, t, j), sym_bits(&w_val, t)[j]))
        .sum::<f64>()
        / v1.n_bytes as f64;
    println!(
        "{:>22}  {l_fit:>10.4}  {l_val:>10.4}  {:>9.4}",
        "order-1 lookup",
        l_val - marg_val
    );

    // --- where the prize lives: per-lane marginal cost and 1-bit gain --------
    println!(
        "\nper-lane (fit window): p(1), marginal bits/byte, gain from its best single prev bit"
    );
    let mut total = 0.0;
    for j in 0..LANES {
        let cost: f64 = (0..f1.n)
            .map(|t| nll_bits(marg[j], f1.y[t * LANES + j]))
            .sum::<f64>()
            / f1.n_bytes as f64;
        total += cost;
        println!(
            "  lane {j:>2}  p={:.4}  marg={cost:>7.4}  best_src={:>2}  gain={:>7.4}",
            marg[j], best_src[j], per_lane_gain[j]
        );
    }
    println!("  total marginal bpb = {total:.4}");

    // --- can the ISA *express* the first step? -------------------------------
    // Conditioning lane j on a context bit means emitting one of two
    // probabilities, (p0, p1). The optimal pair sits close to the marginal.
    // With a hard context bit `s ∈ {0,1}` and a free constant `c`, each single
    // scalar opcode emits a pair whose gap is fixed or anchored:
    //
    //   Copy        → {0, 1}          gap 1, both branches certain
    //   Avg(s,c)    → {c/2, (1+c)/2}  gap fixed at 0.5
    //   Lut(s,c)    → {c−½, c+½}      gap 1 before clamping
    //   Mul(s,c)    → {0, c}          gap free, but anchored at 0
    //   SatAdd(s,c) → {c, 1}          gap free, but anchored at 1
    //   Nand(s,c)   → {1, 1−c}        gap free, but anchored at 1
    //
    // (All of these are symmetric in src_a/src_b except `Copy`, which ignores
    // src_b, so operand order buys nothing.) A branch anchored at 0 or 1 is a
    // certainty claim; under log loss with the `eps` clamp it costs ~20 bits
    // every time it is wrong.
    //
    // **This is a statement about one scalar instruction, not about the ISA.**
    // Two pre-existing instructions already reach the whole family:
    //     Mul  scratch, s, w        → scratch ∈ {0, w}
    //     SatAdd motor, scratch, b  → motor   ∈ {b, b+w}
    // and `Lerp motor, s, w` with the motor holding `m` emits
    // `{m(1−w), m(1−w)+w}` — the *same* two-parameter family. `Lerp` buys
    // mutational distance (1 word instead of 2 plus a scratch cell) and
    // automatic recentring (`m` is the motor's own value rather than a separate
    // constant that must be re-tuned in lockstep with `w`), **not** new
    // expressive power. Both rows are computed below; they should agree.
    println!("\nfirst-step expressibility — held-out Δ bpb vs the marginal, negative is better");
    println!(
        "  {:>4} {:>7} {:>7} {:>7} {:>6} {:>8}",
        "lane", "p0*", "p1*", "gap*", "dir", "opt Δ"
    );
    let counts = |r: &Rows, j: usize, k: usize| -> ([f64; 2], [f64; 2]) {
        let mut n = [0.0f64; 2];
        let mut ones = [0.0f64; 2];
        for t in 0..r.n {
            let c = usize::from(r.x[t * r.d + k] != 0.0);
            n[c] += 1.0;
            ones[c] += f64::from(r.y[t * LANES + j]);
        }
        (n, ones)
    };
    let bits_of = |n: [f64; 2], ones: [f64; 2], p: [f64; 2]| -> f64 {
        (0..2)
            .map(|c| {
                let p = p[c].clamp(DEFAULT_EPS, 1.0 - DEFAULT_EPS);
                -(ones[c] * p.log2() + (n[c] - ones[c]) * (1.0 - p).log2())
            })
            .sum()
    };
    let grid: Vec<f64> = (0..=1000).map(|i| f64::from(i) / 1000.0).collect();
    type Emit = fn(f64, f64) -> f64;
    let ops: [(&str, Emit); 6] = [
        ("Avg", |s, c| 0.5 * (s + c)),
        ("Lut", |s, c| (s + c - 0.5).clamp(0.0, 1.0)),
        ("Mul", |s, c| s * c),
        ("SatAdd", |s, c| (s + c).clamp(0.0, 1.0)),
        ("Nand", |s, c| 1.0 - s * c),
        ("Copy", |s, _| s),
    ];
    let mut totals = [0.0f64; 6];
    let (mut total_opt, mut total_one_sided) = (0.0, 0.0);
    let mut lanes = Vec::new();
    for j in 0..LANES {
        let k = best_src[j];
        let (nf, of) = counts(&f1, j, k);
        let (nv, ov) = counts(&v1, j, k);
        let opt = [(of[0] + 1.0) / (nf[0] + 2.0), (of[1] + 1.0) / (nf[1] + 2.0)];
        let base = bits_of(nv, ov, [marg[j]; 2]);
        let d_opt = (bits_of(nv, ov, opt) - base) / v1.n_bytes as f64;
        total_opt += d_opt;
        // Both `Lerp` and `Mul→SatAdd` emit `{p, p + w}` with `w ≥ 0`: a cell
        // cannot hold a negative weight, so **neither can express a negatively
        // coupled lane** without first inverting the sensor bit (one more
        // instruction). Those lanes fall back to the constant.
        let positive = opt[1] > opt[0];
        if positive {
            total_one_sided += d_opt;
        }
        lanes.push((j, positive));
        for (o, (_, f)) in ops.iter().enumerate() {
            let c = grid
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    bits_of(nf, of, [f(0.0, a), f(1.0, a)]).total_cmp(&bits_of(
                        nf,
                        of,
                        [f(0.0, b), f(1.0, b)],
                    ))
                })
                .unwrap_or(0.5);
            totals[o] += (bits_of(nv, ov, [f(0.0, c), f(1.0, c)]) - base) / v1.n_bytes as f64;
        }
        println!(
            "  {j:>4} {:>7.4} {:>7.4} {:>7.4} {:>6} {d_opt:>+8.4}",
            opt[0],
            opt[1],
            (opt[1] - opt[0]).abs(),
            if positive { "up" } else { "DOWN" }
        );
    }

    // Fit the one-sided family's two free parameters on the fit window and
    // score them out of sample — once as `Lerp` (m, w), once as the
    // `Mul → SatAdd` pair (base, w). Identical reachable sets, so identical
    // numbers; that agreement *is* the finding.
    let mut d_lerp = 0.0;
    let mut d_pair = 0.0;
    let wgrid: Vec<f64> = (0..=200).map(|i| f64::from(i) / 200.0).collect();
    let mut best_lane = (13usize, 0.0f64, 0.0f64);
    for &(j, _) in &lanes {
        let k = best_src[j];
        let (nf, of) = counts(&f1, j, k);
        let (nv, ov) = counts(&v1, j, k);
        let base = bits_of(nv, ov, [marg[j]; 2]);
        let fit_family = |emit: &dyn Fn(f64, f64) -> [f64; 2]| {
            let (mut best, mut arg) = (f64::INFINITY, (marg[j], 0.0));
            for &m in &grid {
                for &w in &wgrid {
                    let b = bits_of(nf, of, emit(m, w));
                    if b < best {
                        best = b;
                        arg = (m, w);
                    }
                }
            }
            (
                (bits_of(nv, ov, emit(arg.0, arg.1)) - base) / v1.n_bytes as f64,
                arg,
            )
        };
        let (dl, arg) = fit_family(&|m, w| [m * (1.0 - w), m + (1.0 - m) * w]);
        let (dp, _) = fit_family(&|b, w| [b, (b + w).min(1.0)]);
        d_lerp += dl;
        d_pair += dp;
        if dl < best_lane.2 {
            best_lane = (j, arg.1, dl);
        }
    }

    println!("\n  {:>24}  {:>10}", "construction", "Σ Δ bpb");
    println!(
        "  {:>24}  {:>+10.4}",
        "optimal 2-value (ceiling)", total_opt
    );
    println!(
        "  {:>24}  {:>+10.4}",
        "…its up-coupled lanes", total_one_sided
    );
    println!("  {:>24}  {:>+10.4}   1 instruction", "Lerp (m, w)", d_lerp);
    println!(
        "  {:>24}  {:>+10.4}   2 instructions + scratch",
        "Mul→SatAdd (base, w)", d_pair
    );
    for (o, (name, _)) in ops.iter().enumerate() {
        println!("  {:>24}  {:>+10.4}   1 instruction", *name, totals[o]);
    }
    println!(
        "  ({} of 8 live lanes are negatively coupled and are out of reach of the one-sided\n   \
         family — inverting the sensor bit first costs another instruction.)",
        lanes.iter().filter(|(_, up)| !*up).count()
    );

    // The ramp: is the improvement a hill a mutation can climb, or a spike it
    // has to land on? Sweep the weight on the best lane, holding m at the
    // marginal, and report where it turns over.
    let j = best_lane.0;
    let k = best_src[j];
    let (nv, ov) = counts(&v1, j, k);
    let base = bits_of(nv, ov, [marg[j]; 2]);
    println!("\n  lane {j} ramp — held-out Δ bpb as the blend weight leaves 0 (m fixed at the marginal):");
    print!("   ");
    for w in [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0] {
        let p = [marg[j] * (1.0 - w), marg[j] + (1.0 - marg[j]) * w];
        print!(
            " {w:.2}:{:+.4}",
            (bits_of(nv, ov, p) - base) / v1.n_bytes as f64
        );
    }
    println!("\n   (Avg sits at w=0.5, Copy at w=1.0.)");
    Ok(())
}
