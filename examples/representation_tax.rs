//! What does the *output parameterisation* cost, before any evolution happens?
//!
//! The scorer is `score_motor_patch`: 21 independent Bernoullis, one per bit of
//! the codepoint, multiplied together. A codepoint is a categorical variable
//! and its binary expansion is an arbitrary numbering of that alphabet, so a
//! product of independent per-bit Bernoullis cannot represent any dependence
//! between the bits. The gap between the true joint and its factorised
//! approximation is the multi-information (total correlation), and it is paid
//! by *every* organism, at *every* level of context, no matter how much it
//! computes. It is a property of the head, not of the search.
//!
//! This measures that gap at three context orders, comparing each factorised
//! model against the categorical model that sees exactly the same information.
//! All numbers are in-sample oracles — upper bounds on what anything can reach.
//!
//! Run: `cargo run --release --example representation_tax`

use bitlearn::config::CP_BITS;
use bitlearn::data::{CpSlice, CpStream};
use std::collections::HashMap;

fn nll(x: u8, p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    if x != 0 {
        -p.log2()
    } else {
        -(1.0 - p).log2()
    }
}

fn key(bits: &[u8]) -> u64 {
    bits.iter().fold(0u64, |a, &b| a * 2 + b as u64)
}

/// Cost in bits of a factorised per-lane model, conditioned on `ctx`.
/// Counts are gathered per (context, lane) and read back Laplace-smoothed.
fn factorised_bits(fit: &CpSlice<'_>, w: &CpSlice<'_>, order: usize) -> f64 {
    let mut cnt: HashMap<Vec<u64>, [f64; 2 * CP_BITS]> = HashMap::new();
    for i in order..fit.n_cp {
        let ctx: Vec<u64> = (1..=order).map(|d| key(fit.cp_bits(i - d))).collect();
        let cur = fit.cp_bits(i);
        let e = cnt.entry(ctx).or_insert([0.0; 2 * CP_BITS]);
        for b in 0..CP_BITS {
            e[2 * b + cur[b] as usize] += 1.0;
        }
    }
    let mut bits = 0.0;
    let zero = [0.0; 2 * CP_BITS];
    for i in order..w.n_cp {
        let ctx: Vec<u64> = (1..=order).map(|d| key(w.cp_bits(i - d))).collect();
        let e = cnt.get(&ctx).unwrap_or(&zero);
        let cur = w.cp_bits(i);
        for b in 0..CP_BITS {
            let (n0, n1) = (e[2 * b], e[2 * b + 1]);
            bits += nll(cur[b], (n1 + 1.0) / (n0 + n1 + 2.0));
        }
    }
    bits
}

/// Cost in bits of a categorical model over whole codepoints, same context.
fn categorical_bits(fit: &CpSlice<'_>, w: &CpSlice<'_>, order: usize, vocab: usize) -> f64 {
    let mut cnt: HashMap<Vec<u64>, HashMap<u64, f64>> = HashMap::new();
    for i in order..fit.n_cp {
        let ctx: Vec<u64> = (1..=order).map(|d| key(fit.cp_bits(i - d))).collect();
        *cnt.entry(ctx)
            .or_default()
            .entry(key(fit.cp_bits(i)))
            .or_insert(0.0) += 1.0;
    }
    let mut bits = 0.0;
    let empty = HashMap::new();
    for i in order..w.n_cp {
        let ctx: Vec<u64> = (1..=order).map(|d| key(w.cp_bits(i - d))).collect();
        let tbl = cnt.get(&ctx).unwrap_or(&empty);
        let total: f64 = tbl.values().sum();
        let k = tbl.get(&key(w.cp_bits(i))).copied().unwrap_or(0.0);
        bits += -((k + 1.0) / (total + vocab as f64)).log2();
    }
    bits
}

fn main() -> anyhow::Result<()> {
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &CpStream = &corpus.stream;
    let w = stream.slice_bytes_in_range(0, stream.n_cp(), 4096);
    let n_bytes = w.n_bytes() as f64;

    let vocab: std::collections::HashSet<u64> = (0..w.n_cp).map(|i| key(w.cp_bits(i))).collect();

    // How many of the 21 output lanes carry any signal at all?
    let mut live = 0usize;
    for b in 0..CP_BITS {
        let ones: f64 = (0..w.n_cp).map(|i| w.cp_bits(i)[b] as f64).sum();
        if ones > 0.0 && ones < w.n_cp as f64 {
            live += 1;
        }
    }

    println!(
        "window: {} codepoints, {} bytes, {} distinct codepoints",
        w.n_cp,
        w.n_bytes(),
        vocab.len()
    );
    println!(
        "output lanes: {CP_BITS} total, {live} ever vary, {} are constant \
         (dead motor cells, dead mutation targets)",
        CP_BITS - live
    );
    println!(
        "\nlog2(vocab) = {:.2} bits/codepoint = {:.2} bpb if characters were uniform",
        (vocab.len() as f64).log2(),
        (vocab.len() as f64).log2() * w.n_cp as f64 / n_bytes
    );

    // In-sample first (both columns overfit, the richer one more), then the
    // honest version: counts fitted on a disjoint window, scored on this one.
    let train = stream.slice_bytes_in_range(200_000, stream.n_cp(), 65536);
    for (tag, fit) in [("in-sample", &w), ("held-out", &train)] {
        println!(
            "\n{tag}   {:<8} {:>12} {:>12} {:>12} {:>8}",
            "context", "factorised", "categorical", "tax (bpb)", "tax %"
        );
        for order in 0..=2 {
            let f = factorised_bits(fit, &w, order) / n_bytes;
            let c = categorical_bits(fit, &w, order, vocab.len()) / n_bytes;
            println!(
                "{:<10} {:<8} {f:>12.4} {c:>12.4} {:>12.4} {:>7.1}%",
                "",
                match order {
                    0 => "none",
                    1 => "prev cp",
                    _ => "prev 2",
                },
                f - c,
                100.0 * (f - c) / f
            );
        }
    }

    println!(
        "\nThe factorised column is what the scorer can express. The categorical\n\
         column is what the same context is worth. No organism can close that gap:\n\
         it is a product of independent Bernoullis by construction."
    );
    Ok(())
}
