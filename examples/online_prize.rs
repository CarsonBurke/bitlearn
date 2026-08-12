//! What is the prize for an organism that *learns during its own life*?
//!
//! A frozen predictor fit on one window and scored on another is the wrong
//! model of this machine: an organism has a writable bulk and thousands of
//! prediction steps, so it can accumulate statistics as it goes. The honest comparison is **prequential** — predict, score, then
//! update on the symbol just revealed. Nothing here sees a symbol before
//! paying for it, so every number is a legitimate compressed size.
//!
//! Every model here codes one **byte** per step from whole previous bytes, so
//! these numbers are all above the `m = 8` line — the chain rule inside the
//! byte is a separate and larger prize, measured in
//! `examples/representation_tax.rs`.
//!
//! The static position-wise marginal the population converges to is *not* even
//! achievable online without cost: it is fit in-sample on the very window it
//! scores. The adaptive marginal is the honest floor for a do-nothing organism.
//!
//! Also sweeps window length, because the prize from context is a function of
//! how much data one life sees — a lever the config controls directly via
//! `train_bytes`.
//!
//! Run: `cargo run --release --example online_prize`

use bitlearn::config::{Config, DEFAULT_EPS};
use bitlearn::data::{BitSlice, ByteStream};
use bitlearn::fitness::byte_pos_marginals;
use bitlearn::genome::reference::LANES;
use std::collections::HashMap;

fn nll_bits(p: f64, bit: u8) -> f64 {
    let p = p.clamp(DEFAULT_EPS, 1.0 - DEFAULT_EPS);
    if bit != 0 {
        -p.log2()
    } else {
        -(1.0 - p).log2()
    }
}

/// The eight stream bits of byte `t`, MSB first — the symbol this file predicts.
fn sym_bits(w: &BitSlice<'_>, t: usize) -> [u8; LANES] {
    let mut out = [0u8; LANES];
    for (j, o) in out.iter_mut().enumerate() {
        *o = w.bit(t * LANES + j);
    }
    out
}

/// Byte at `t` packed back from its bits (context key).
fn cp_of(w: &BitSlice<'_>, t: usize) -> u32 {
    sym_bits(w, t)
        .iter()
        .fold(0u32, |a, &b| (a << 1) | u32::from(b != 0))
}

/// Prequential per-lane counts keyed by the previous `order` bytes, with
/// additive backoff to the running order-0 lane marginal. `order = 0` is the
/// adaptive position-wise marginal itself.
fn preq_counts(w: &BitSlice<'_>, order: usize, alpha: f64) -> f64 {
    // The first `order` bytes have no context and are never coded, so their
    // bytes must not sit in the denominator — that deflates bpb by an amount
    // that grows with `order`, i.e. precisely in favour of the higher-order
    // models being advertised.
    let scored_bytes: usize = w.n_bytes() - (order).min(w.n_bytes());
    let mut base = [1.0f64; LANES]; // ones + 1
    let mut base_n = 2.0f64;
    let mut ctx: HashMap<u64, ([f64; LANES], f64)> = HashMap::new();
    let key = |t: usize| -> u64 {
        (0..order).fold(0u64, |a, b| {
            a.wrapping_mul(0x100_0000_01b3) ^ u64::from(cp_of(w, t - 1 - b))
        })
    };
    let mut bits = 0.0;
    for t in order..w.n_bytes() {
        let marg: Vec<f64> = base.iter().map(|o| o / base_n).collect();
        let p: Vec<f64> = if order == 0 {
            marg.clone()
        } else {
            let (ones, n) = ctx.get(&key(t)).copied().unwrap_or(([0.0; LANES], 0.0));
            (0..LANES)
                .map(|j| (ones[j] + alpha * marg[j]) / (n + alpha))
                .collect()
        };
        let y = sym_bits(w, t);
        bits += y.iter().zip(&p).map(|(&b, &p)| nll_bits(p, b)).sum::<f64>();
        if order > 0 {
            let e = ctx.entry(key(t)).or_insert(([0.0; LANES], 0.0));
            for (o, &b) in e.0.iter_mut().zip(y.iter()) {
                *o += f64::from(b);
            }
            e.1 += 1.0;
        }
        for (o, &b) in base.iter_mut().zip(y.iter()) {
            *o += f64::from(b);
        }
        base_n += 1.0;
    }
    bits / scored_bytes.max(1) as f64
}

/// Prequential online logistic regression per lane on the previous `k_in`
/// bytes' bits. This is the *expressible* online learner: a matmul forward
/// (`BLOCK_MAC`) and an outer-product update, both primitives the machine has.
fn preq_logistic(w: &BitSlice<'_>, k_in: usize, lr: f64) -> f64 {
    let scored_bytes: usize = w.n_bytes() - (k_in).min(w.n_bytes());
    let d = k_in * LANES + 1;
    let mut wt = vec![0.0f64; LANES * d];
    let mut x = vec![0.0f64; d];
    let mut bits = 0.0;
    for t in k_in..w.n_bytes() {
        for back in 1..=k_in {
            let src = sym_bits(w, t - back);
            for j in 0..LANES {
                x[(k_in - back) * LANES + j] = f64::from(src[j]);
            }
        }
        x[d - 1] = 1.0;
        let y = sym_bits(w, t);
        for j in 0..LANES {
            let row = &mut wt[j * d..(j + 1) * d];
            let z: f64 = row.iter().zip(&x).map(|(w, x)| w * x).sum();
            let p = 1.0 / (1.0 + (-z).exp());
            bits += nll_bits(p, y[j]);
            let g = (p - f64::from(y[j])) * lr;
            for (w, x) in row.iter_mut().zip(&x) {
                *w -= g * x;
            }
        }
    }
    bits / scored_bytes.max(1) as f64
}

/// Prequential order-1 conditioned on only the **low `m` bits** of the previous
/// byte. Answers the question the per-lane analysis cannot: how much of
/// the previous symbol must an organism read before conditioning starts to pay?
fn preq_partial(w: &BitSlice<'_>, m: usize, alpha: f64) -> f64 {
    let scored_bytes: usize = w.n_bytes() - (1).min(w.n_bytes());
    let mut base = [1.0f64; LANES];
    let mut base_n = 2.0f64;
    let mut ctx: HashMap<u32, ([f64; LANES], f64)> = HashMap::new();
    let mut bits = 0.0;
    for t in 1..w.n_bytes() {
        let key = cp_of(w, t - 1) & ((1u32 << m) - 1);
        let marg: Vec<f64> = base.iter().map(|o| o / base_n).collect();
        let (ones, n) = ctx.get(&key).copied().unwrap_or(([0.0; LANES], 0.0));
        let y = sym_bits(w, t);
        bits += (0..LANES)
            .map(|j| nll_bits((ones[j] + alpha * marg[j]) / (n + alpha), y[j]))
            .sum::<f64>();
        let e = ctx.entry(key).or_insert(([0.0; LANES], 0.0));
        for (o, &b) in e.0.iter_mut().zip(y.iter()) {
            *o += f64::from(b);
        }
        e.1 += 1.0;
        for (o, &b) in base.iter_mut().zip(y.iter()) {
            *o += f64::from(b);
        }
        base_n += 1.0;
    }
    bits / scored_bytes.max(1) as f64
}

/// The same order-1 model an organism can actually *run*: per-lane EMAs
/// selected by one context bit, updated at a fixed rate. `ctx = false` collapses
/// it to a single EMA per lane.
///
/// This is the estimator `adaptive_organism` is built from — `Lerp` is an EMA
/// step and nothing else — so the gap between this and `preq_partial(m=1)` is
/// the price of having no division. Laplace smoothing is
/// `(ones + α·marg)/(n + α)`: it weights a bucket by *how many samples it has
/// seen*, which is exactly the quantity a fixed-rate EMA throws away. Splitting
/// the stream in two halves each bucket's effective sample count, and an EMA has
/// no way to widen its prior in response.
fn preq_ema(w: &BitSlice<'_>, ctx: bool, lr: f64, shrink: f64) -> f64 {
    let scored_bytes: usize = w.n_bytes() - (1).min(w.n_bytes());
    let mut est = [[0.5f64; LANES]; 2];
    let mut bits = 0.0;
    for t in 1..w.n_bytes() {
        let sel = usize::from(ctx && cp_of(w, t - 1) & 1 != 0);
        let y = sym_bits(w, t);
        for j in 0..LANES {
            let p = est[sel][j] + (0.5 - est[sel][j]) * shrink;
            bits += nll_bits(p, y[j]);
            est[sel][j] += (f64::from(y[j]) - est[sel][j]) * lr;
        }
    }
    bits / scored_bytes.max(1) as f64
}

/// The same model again, but with a **decaying** rate — and the point is that
/// this is still only `Lerp`.
///
/// `Lerp r, zero, r` writes `r + (0 − r)·r = r(1 − r)`, whose solution decays as
/// `1/t`. That is the Robbins–Monro schedule, i.e. a running *mean* rather than
/// an exponential window: no division, no counter, one instruction with `src_b`
/// aliased to `dest`. Gating it is the same trick the rates already use —
/// `Lerp rho_a, zero, g_a` with `g_a = rho_a·(1−ctx)` decays bucket A only on
/// the steps where A actually spoke, so each bucket keeps its own sample count
/// implicitly.
///
/// And because `rho ≈ 1/n_bucket`, feeding it straight back in as the shrink
/// weight — `Lerp motor, half, rho` — is Laplace smoothing with `α ≈ 1`: the
/// prior fades exactly as fast as the bucket fills.
///
/// The backoff *target* is the ungated running marginal, not the constant 1/2:
/// a bucket with few samples should borrow the lane's overall rate, which for
/// the near-constant high lanes is ~0, not ~1/2. That is one address, not one
/// instruction. `alpha` scales that shrink (`Mul s, rho, alpha` then `Lerp motor, half, s`),
/// so the prior's strength is one more evolvable cell rather than fixed at 1.
///
/// This mirrors the instruction sequence in `adaptive_organism::build` step for
/// step, so the number it prints is what the machine produces.
fn preq_isa(w: &BitSlice<'_>, ctx: bool, rho0: f64, alpha: f64) -> f64 {
    let scored_bytes: usize = w.n_bytes() - (1).min(w.n_bytes());
    let mut est = [[0.5f64; LANES]; 2];
    let mut marg = [0.5f64; LANES]; // ungated running mean — the backoff target
    let mut rho = [rho0; 2];
    let mut rho_m = rho0;
    let mut bits = 0.0;
    for t in 1..w.n_bytes() {
        let sel = usize::from(ctx && cp_of(w, t - 1) & 1 != 0);
        let y = sym_bits(w, t);
        let r = rho[sel];
        let s = (alpha * r).min(1.0);
        for j in 0..LANES {
            let e = est[sel][j];
            // Back off toward the running *marginal*, not toward 1/2: a bucket
            // with few samples should borrow the lane's overall rate. Same
            // instruction, one different address.
            let p = e + (marg[j] - e) * s;
            bits += nll_bits(p.clamp(DEFAULT_EPS, 1.0 - DEFAULT_EPS), y[j]);
            est[sel][j] = e + (f64::from(y[j]) - e) * r;
            marg[j] += (f64::from(y[j]) - marg[j]) * rho_m;
        }
        rho[sel] = r * (1.0 - r); // Lerp rho, zero, rho  — gated 1/t
        rho_m *= 1.0 - rho_m; // ungated 1/t
    }
    bits / scored_bytes.max(1) as f64
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../parameter-golf/data/tokenizer_corpus".to_string());
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(&path))?;
    let stream = ByteStream::from_utf8_bytes(&corpus.bytes);
    // `load_dir` concatenates train.jsonl then val.jsonl and `split_val_bytes`
    // takes the tail, so slicing from 0 would measure the very pool `evolve`
    // draws train windows from. Start at the val boundary.
    let (val_start, _) = stream.split_val_bytes(Config::default().val_bytes);

    println!(
        "prequential bpb (predict → score → update). every column is an honest compressed size.\n\
         `static marg` is the in-sample oracle the run reports as `pos_marg`; nothing online can\n\
         reach it for free.\n"
    );
    println!(
        "{:>10}  {:>10} | {:>10} {:>10} {:>10} {:>10} | {:>10} {:>10}",
        "bytes/life",
        "static marg",
        "adapt marg",
        "order-1",
        "order-2",
        "order-3",
        "logistic k1",
        "logistic k2"
    );

    // The held-out pool is `val_bytes` wide, so the life-length sweep can only
    // run that far. `4096` is the shipping `train_bytes`.
    let avail = stream.n_bytes().saturating_sub(val_start);
    for target in [512usize, 1024, 2048, 4096, 8192, 16_384] {
        if avail < target {
            break;
        }
        let w = stream.slice_bytes_in_range(val_start, stream.n_cp(), target);
        let (_, static_marg) = byte_pos_marginals(&w, DEFAULT_EPS);
        println!(
            "{:>10}  {:>10.4} | {:>10.4} {:>10.4} {:>10.4} {:>10.4} | {:>10.4} {:>10.4}",
            w.n_bytes(),
            static_marg,
            preq_counts(&w, 0, 0.0),
            preq_counts(&w, 1, 4.0),
            preq_counts(&w, 2, 4.0),
            preq_counts(&w, 3, 4.0),
            preq_logistic(&w, 1, 0.1),
            preq_logistic(&w, 2, 0.1),
        );
    }

    // How much of the previous symbol must be read before conditioning pays?
    // If the curve is flat until most of the byte is in hand, the prize
    // lives in the *joint identity* of the previous symbol, and no amount of
    // per-lane bit-to-bit blending can reach it.
    let w = stream.slice_bytes_in_range(val_start, stream.n_cp(), 4096);
    let flat = preq_counts(&w, 0, 0.0);
    println!("\nprequential order-1 on the low `m` bits of the previous byte (4096 B/life)");
    println!("  adaptive marginal (m=0) = {flat:.4}");
    println!("  {:>3}  {:>9}  {:>10}", "m", "bpb", "Δ vs m=0");
    for m in 1..=LANES {
        let b = preq_partial(&w, m, 4.0);
        println!("  {m:>3}  {b:>9.4}  {:>+10.4}", b - flat);
    }

    // Counts vs the estimator an organism can actually run. `Lerp` gives a
    // fixed-rate EMA and nothing else, so if conditioning pays under counts but
    // not under an EMA, the binding constraint is the *estimator* — no division,
    // hence no sample-count-weighted backoff — not the machine's ability to
    // condition. That distinction decides whether the next ISA change should be
    // a reciprocal or nothing at all.
    let grid = |ctx| {
        let mut best = (f64::NAN, f64::NAN, f64::INFINITY);
        for &lr in &[0.003f64, 0.01, 0.03, 0.06, 0.1, 0.2] {
            for &sh in &[0.0f64, 0.01, 0.03, 0.1] {
                let b = preq_ema(&w, ctx, lr, sh);
                if b < best.2 {
                    best = (lr, sh, b);
                }
            }
        }
        best
    };
    let (lr0, sh0, ema_flat) = grid(false);
    let (lr1, sh1, ema_ctx) = grid(true);
    println!("\nsame order-1 model under the two estimators (1 context bit, 4096 B/life)");
    println!(
        "  {:>26}  {:>9}  {:>10}",
        "estimator", "bpb", "Δ vs its own no-context form"
    );
    println!(
        "  {:>26}  {:>9.4}  {:>+10.4}",
        "Laplace counts",
        preq_partial(&w, 1, 4.0),
        preq_partial(&w, 1, 4.0) - flat
    );
    println!(
        "  {:>26}  {:>9.4}  {:>+10.4}   (lr={lr1}, shrink={sh1}; no-ctx lr={lr0}, shrink={sh0})",
        "fixed-rate EMA",
        ema_ctx,
        ema_ctx - ema_flat
    );
    println!("  no-context reference: counts {flat:.4}, EMA {ema_flat:.4}");

    // Is the estimator really the constraint, or does the ISA already reach a
    // running mean? `Lerp r, zero, r` is a 1/t rate — see `preq_isa`.
    println!("\n`Lerp r, zero, r` as a 1/t rate: still one instruction, no division");
    println!(
        "  {:>28}  {:>9}  {:>10}",
        "model", "bpb", "Δ vs adaptive marginal"
    );
    for &(name, ctx) in &[
        ("decaying rate, no context", false),
        ("decaying rate, 1 context bit", true),
    ] {
        let mut best = (f64::NAN, f64::NAN, f64::INFINITY);
        for &r0 in &[0.2f64, 0.35, 0.5, 0.7, 0.9, 0.99] {
            // `Mul s, rho, alpha` then `Lerp motor, half, s`: one extra cell
            // makes the Laplace strength a tunable rather than fixed at 1.
            for &alpha in &[0.0f64, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0] {
                let b = preq_isa(&w, ctx, r0, alpha);
                if b < best.2 {
                    best = (r0, alpha, b);
                }
            }
        }
        println!(
            "  {name:>28}  {:>9.4}  {:>+10.4}   (rho0={}, alpha={})",
            best.2,
            best.2 - flat,
            best.0,
            best.1
        );
    }
    Ok(())
}
