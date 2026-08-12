//! What does committing to an `m`-bit emission cost, before any evolution
//! happens?
//!
//! The motor patch is a row of independent Bernoullis. Emitting `m` bits in one
//! step therefore asserts that those `m` bits are **conditionally independent
//! given the context that ended `m` bits ago** — the organism cannot see the
//! chunk's own prefix while predicting the rest of it. The gap between that
//! product and the true joint over the chunk is the multi-information (total
//! correlation) of the chunk, and it is paid by every organism at that emission
//! length, no matter how much it computes.
//!
//! This is the counter-pressure that makes emission length a real decision:
//!
//! * **Long emissions are cheap.** A step is one execution episode, so an
//!   organism emitting `m` bits per step runs `1/m` as many steps over the same
//!   window.
//! * **Long emissions are inaccurate.** The tax below is what that costs.
//!
//! Under the old codepoint head this file measured a *fixed* tax: 21 Bernoullis
//! over one codepoint's bit expansion, not a choice, and unpayable. On the raw
//! bit stream **the tax at `m = 1` is exactly zero** — the sensor holds the true
//! prefix, so the chain rule makes the product an identity and any distribution
//! is expressible. Everything below is what an organism gives up to buy steps
//! back. That trade is the design.
//!
//! Two model columns at each `(context, m)`, both fitted the same way and both
//! seeing exactly the same information:
//!
//! * **factorised** — `P(bit_j | ctx)` per chunk offset `j`, multiplied. What a
//!   one-step emission of width `m` can express.
//! * **chain** — `P(bit_j | ctx, bits 0..j of this chunk)`, multiplied. The
//!   exact joint, and equivalently what the *same* organism reaches by emitting
//!   one bit at a time under the same outer context.
//!
//! Run: `cargo run --release --example representation_tax`

use bitlearn::data::{BitSlice, ByteStream};
use std::collections::HashMap;

/// Emission lengths swept. Capped at 16 because the chain column stores one
/// count per observed `(ctx, prefix)` and a 4096-byte window cannot populate a
/// wider chunk alphabet densely enough for the comparison to mean anything —
/// past that the "exact joint" is just memorising the window.
const WIDTHS: [usize; 6] = [1, 2, 4, 8, 12, 16];

/// Context lengths, in bits: none, the preceding byte, the preceding two.
const CONTEXTS: [usize; 3] = [0, 8, 16];

fn nll(x: u8, p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    if x != 0 {
        -p.log2()
    } else {
        -(1.0 - p).log2()
    }
}

/// The `len` bits ending just before `i`, packed MSB-first. `None` if they run
/// off the front of the window — no context is not the same as zero context.
fn ctx_key(w: &BitSlice<'_>, i: usize, len: usize) -> Option<u64> {
    if i < len {
        return None;
    }
    Some((i - len..i).fold(0u64, |a, k| a * 2 + w.bit(k) as u64))
}

/// Chunk starts of width `m` that have `ctx` bits of history and `m` bits left.
fn chunks(w: &BitSlice<'_>, m: usize, ctx: usize) -> impl Iterator<Item = usize> {
    let n = w.n_bits();
    (0..n).step_by(m).filter(move |&i| i >= ctx && i + m <= n)
}

/// Bits to send `w`'s chunks under a model fitted on `fit`.
///
/// `chain` selects which of the two columns is being built: with it, the
/// per-offset count is keyed by the chunk's own already-sent prefix as well as
/// the outer context, which makes the product telescope into the exact joint.
/// Without it, the prefix is dropped and the offsets are independent.
fn model_bits(fit: &BitSlice<'_>, w: &BitSlice<'_>, m: usize, ctx: usize, chain: bool) -> f64 {
    // key = (outer context, offset, prefix) -> [n0, n1].
    let mut cnt: HashMap<(u64, usize, u64), [f64; 2]> = HashMap::new();
    for i in chunks(fit, m, ctx) {
        let Some(c) = ctx_key(fit, i, ctx) else {
            continue;
        };
        let mut prefix = 0u64;
        for j in 0..m {
            let bit = fit.bit(i + j);
            let e = cnt.entry((c, j, prefix)).or_insert([0.0; 2]);
            e[bit as usize] += 1.0;
            if chain {
                prefix = prefix * 2 + bit as u64;
            }
        }
    }
    let mut bits = 0.0;
    for i in chunks(w, m, ctx) {
        let Some(c) = ctx_key(w, i, ctx) else {
            continue;
        };
        let mut prefix = 0u64;
        for j in 0..m {
            let bit = w.bit(i + j);
            let [n0, n1] = cnt.get(&(c, j, prefix)).copied().unwrap_or([0.0; 2]);
            bits += nll(bit, (n1 + 1.0) / (n0 + n1 + 2.0));
            if chain {
                prefix = prefix * 2 + bit as u64;
            }
        }
    }
    bits
}

fn main() -> anyhow::Result<()> {
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &ByteStream = &corpus.stream;
    let w = stream.slice_bytes_in_range(0, stream.n_cp(), 4096);
    let n_bytes = w.n_bytes() as f64;
    // Disjoint and far larger, so the held-out column is a fit that could
    // plausibly have been selected for rather than one window's accident.
    let train = stream.slice_bytes_in_range(200_000, stream.n_cp(), 65536);

    println!(
        "scored window: {} bytes / {} bits; held-out fit: {} bytes\n",
        w.n_bytes(),
        w.n_bits(),
        train.n_bytes()
    );

    // In-sample first (both columns overfit, the richer one more), then the
    // honest version: counts fitted on a disjoint window, scored on this one.
    for (tag, fit) in [("in-sample", &w), ("held-out", &train)] {
        for ctx in CONTEXTS {
            println!(
                "{tag}, context = {}",
                match ctx {
                    0 => "none".to_string(),
                    8 => "prev byte".to_string(),
                    n => format!("prev {} bytes", n / 8),
                }
            );
            println!(
                "  {:>3}  {:>12} {:>12} {:>12} {:>8}",
                "m", "factorised", "chain", "tax (bpb)", "tax %"
            );
            for m in WIDTHS {
                let f = model_bits(fit, &w, m, ctx, false) / n_bytes;
                let c = model_bits(fit, &w, m, ctx, true) / n_bytes;
                println!(
                    "  {m:>3}  {f:>12.4} {c:>12.4} {:>12.4} {:>7.1}%",
                    f - c,
                    if f > 0.0 { 100.0 * (f - c) / f } else { 0.0 }
                );
            }
            println!();
        }
    }

    println!(
        "The `m = 1` row must read 0.0000 in every block: with the chunk's own\n\
         prefix in the context there is nothing left for the product to assert,\n\
         so the two columns are the same model. Every row below it is what an\n\
         organism pays to run 1/m as many steps."
    );
    Ok(())
}
