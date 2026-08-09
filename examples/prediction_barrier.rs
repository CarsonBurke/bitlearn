//! Is the static emitter a local minimum, and how big is the wall around it?
//!
//! `reach_horizon` showed that an organism which halts immediately and carries
//! 21 tuned motor cells scores far better than any program the search has found.
//! This asks the follow-up that decides whether that is a *trap*:
//!
//! - **The prize.** How much is there to win by being context-dependent at all?
//!   Compared per lane: the cost of the best static per-lane probability against
//!   the cost of the best predictor conditioned on the previous codepoint's bit
//!   in the same lane. Both are oracles — no organism can beat them.
//! - **The barrier.** What does the *cheapest actual mutation* toward
//!   context-dependence cost? Converting one lane from its tuned constant to the
//!   chemistry's natural `COPY sensor → motor` is a single instruction, and it
//!   is the first rung of the ladder every seed is built on.
//!
//! If the barrier exceeds the prize, selection cannot climb, and the population
//! is in a local minimum for reasons that no amount of population size or
//! generations will fix.
//!
//! Run: `cargo run --release --example prediction_barrier`

use bitlearn::chem::isa::{encode_addr_at, encode_opcode, Opcode, INSN_STRIDE};
use bitlearn::config::{Config, CP_BITS, MOTOR_BASE, SENSOR_BASE};
use bitlearn::data::{CpSlice, CpStream};
use bitlearn::fitness::score_genome_bpb;
use bitlearn::genome::seeds::{blank_genome, predict_entry};

/// Laplace-smoothed, matching `fitness::baseline::pos_bit_marginals`.
fn marginals(w: &CpSlice<'_>) -> [f64; CP_BITS] {
    let mut ones = [0.0f64; CP_BITS];
    for i in 0..w.n_cp {
        let bits = w.cp_bits(i);
        for b in 0..CP_BITS {
            ones[b] += bits[b] as f64;
        }
    }
    let mut p = [0.5f64; CP_BITS];
    for b in 0..CP_BITS {
        p[b] = (ones[b] + 1.0) / (w.n_cp as f64 + 2.0);
    }
    p
}

fn nll(x: u8, p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    if x != 0 {
        -p.log2()
    } else {
        -(1.0 - p).log2()
    }
}

/// Build a genome that carries `p` in its motor patch, runs `prog`, then halts
/// back at its own entry so the same program runs every step.
fn organism(n: usize, p: &[f64; CP_BITS], prog: &[(Opcode, usize, usize, usize)]) -> Vec<f32> {
    let mut g = blank_genome(n);
    for b in 0..CP_BITS {
        g[MOTOR_BASE + b] = p[b] as f32;
    }
    let entry = predict_entry(n);
    for (k, &(op, d, a, b)) in prog.iter().enumerate() {
        let at = entry + k * INSN_STRIDE;
        g[at] = encode_opcode(op);
        g[at + 1] = encode_addr_at(d, at);
        g[at + 2] = encode_addr_at(a, at);
        g[at + 3] = encode_addr_at(b, at);
    }
    let at = entry + prog.len() * INSN_STRIDE;
    g[at] = encode_opcode(Opcode::Halt);
    g[at + 1] = encode_addr_at(entry, at);
    g[at + 2] = encode_addr_at(entry, at); // src_a is the halt target
    g[at + 3] = encode_addr_at(entry, at);
    g
}

fn lane_copy(b: usize) -> (Opcode, usize, usize, usize) {
    (
        Opcode::Copy,
        MOTOR_BASE + b,
        SENSOR_BASE + b,
        SENSOR_BASE + b,
    )
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &CpStream = &corpus.stream;
    let w = stream.slice_bytes_in_range(0, stream.n_cp(), 4096);
    let held = stream.slice_bytes_in_range(200_000, stream.n_cp(), 4096);
    let n_bytes = w.n_bytes() as f64;
    let p = marginals(&w);

    // ---- does the static optimum generalize? --------------------------
    let fit_here = organism(cfg.n_init, &p, &[]);
    let fit_there = organism(cfg.n_init, &marginals(&held), &[]);
    println!("static emitter, 21 tuned motor cells");
    println!(
        "  fit on this window, scored on it      bpb = {:.4}",
        score_genome_bpb(&fit_here, &w, 0, cfg.eps, cfg.hard_ops_budget)
    );
    println!(
        "  fit on a held-out window, scored here bpb = {:.4}   <- what selection actually gets",
        score_genome_bpb(&fit_there, &w, 0, cfg.eps, cfg.hard_ops_budget)
    );

    // ---- the prize: oracle static vs oracle lag-1 conditional ---------
    // For each lane, count P(x_b | previous codepoint's bit b).
    let mut cnt = [[[0.0f64; 2]; 2]; CP_BITS]; // [lane][prev][x]
    for i in 1..w.n_cp {
        let (prev, cur) = (w.cp_bits(i - 1), w.cp_bits(i));
        for b in 0..CP_BITS {
            cnt[b][prev[b] as usize][cur[b] as usize] += 1.0;
        }
    }
    let (mut static_bits, mut cond_bits, mut copy_bits) = (0.0, 0.0, 0.0);
    println!("\nper lane, over {} codepoints", w.n_cp);
    println!(
        "{:>4} {:>10} {:>10} {:>10} {:>10}",
        "lane", "P(1)", "static", "lag1-cond", "hard COPY"
    );
    for b in 0..CP_BITS {
        let (mut s, mut c, mut h) = (0.0, 0.0, 0.0);
        for prev in 0..2 {
            let tot = cnt[b][prev][0] + cnt[b][prev][1];
            let pc = if tot > 0.0 {
                (cnt[b][prev][1] + 1.0) / (tot + 2.0)
            } else {
                0.5
            };
            for x in 0..2 {
                let k = cnt[b][prev][x];
                s += k * nll(x as u8, p[b]);
                c += k * nll(x as u8, pc);
                // COPY emits the previous bit as a hard 0/1.
                h += k * nll(x as u8, prev as f64);
            }
        }
        static_bits += s;
        cond_bits += c;
        copy_bits += h;
        if b < 3 || p[b] > 0.001 {
            println!(
                "{b:>4} {:>10.4} {:>10.4} {:>10.4} {:>10.4}",
                p[b],
                s / n_bytes,
                c / n_bytes,
                h / n_bytes
            );
        }
    }
    println!(
        "{:>4} {:>10} {:>10.4} {:>10.4} {:>10.4}   (bpb)",
        "all",
        "",
        static_bits / n_bytes,
        cond_bits / n_bytes,
        copy_bits / n_bytes
    );
    println!(
        "  PRIZE   for perfect lag-1 context: {:.4} bpb",
        (static_bits - cond_bits) / n_bytes
    );

    // ---- the barrier: what one real mutation costs --------------------
    println!("\nmeasured organisms (tuned motor, plus k lanes converted to COPY)");
    let base = score_genome_bpb(&fit_here, &w, 0, cfg.eps, cfg.hard_ops_budget);
    for k in [0usize, 1, 2, 4, 8, 14, CP_BITS] {
        let prog: Vec<_> = (CP_BITS - k..CP_BITS).map(lane_copy).collect();
        let g = organism(cfg.n_init, &p, &prog);
        let bpb = score_genome_bpb(&g, &w, 0, cfg.eps, cfg.hard_ops_budget);
        println!(
            "  {k:>2} lowest lanes COPY   bpb = {bpb:>9.4}   Δ = {:+.4}",
            bpb - base
        );
    }

    // ---- the prize if you condition on the whole previous codepoint ----
    // A lag-1 *character* lookup, not a lag-1 same-lane bit copy. Oracle, and
    // in-sample, so it is an upper bound on what a bigram organism could reach.
    let mut by_prev: std::collections::HashMap<u64, [f64; 2 * CP_BITS]> =
        std::collections::HashMap::new();
    for i in 1..w.n_cp {
        let (prev, cur) = (w.cp_bits(i - 1), w.cp_bits(i));
        let key = prev.iter().fold(0u64, |acc, &b| acc * 2 + b as u64);
        let e = by_prev.entry(key).or_insert([0.0; 2 * CP_BITS]);
        for b in 0..CP_BITS {
            e[2 * b + cur[b] as usize] += 1.0;
        }
    }
    let mut bigram_bits = 0.0;
    for e in by_prev.values() {
        for b in 0..CP_BITS {
            let (n0, n1) = (e[2 * b], e[2 * b + 1]);
            let pc = (n1 + 1.0) / (n0 + n1 + 2.0);
            bigram_bits += n0 * nll(0, pc) + n1 * nll(1, pc);
        }
    }
    println!(
        "\nprize by what you condition on ({} distinct previous codepoints)",
        by_prev.len()
    );
    println!(
        "  nothing (static)             bpb = {:.4}",
        static_bits / n_bytes
    );
    println!(
        "  previous bit, same lane      bpb = {:.4}   prize = {:.4}",
        cond_bits / n_bytes,
        (static_bits - cond_bits) / n_bytes
    );
    println!(
        "  whole previous codepoint     bpb = {:.4}   prize = {:.4}",
        bigram_bits / n_bytes,
        (static_bits - bigram_bits) / n_bytes
    );

    // ---- is the basin flat? -------------------------------------------
    // Children of the idler under the real birth path.
    let mut rng = bitlearn::rng::stream_rng(0xBA511, 0);
    let (mut same, mut better, mut worse) = (0usize, 0usize, 0usize);
    let trials = 2000;
    for _ in 0..trials {
        let (child, _) = bitlearn::genome::replicate_with_stats(&mut rng, &fit_here, &cfg);
        let b = score_genome_bpb(&child, &w, 0, cfg.eps, cfg.hard_ops_budget);
        if (b - base).abs() < 1e-9 {
            same += 1;
        } else if b < base {
            better += 1;
        } else {
            worse += 1;
        }
    }
    println!("\n{trials} children of the idler under the real birth path");
    println!(
        "  score unchanged {:.1}%   better {:.1}%   worse {:.1}%",
        100.0 * same as f64 / trials as f64,
        100.0 * better as f64 / trials as f64,
        100.0 * worse as f64 / trials as f64
    );
    Ok(())
}
