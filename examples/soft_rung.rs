//! `Lerp` is the soft first rung — so why is the barrier still there?
//!
//! `prediction_barrier` measured the *hard* step (`Copy sensor → motor`) at
//! +9.7 bpb against a ~0.11 bpb prize. But bin 9 is `Lerp dest, src_a, src_b`:
//! `dest += (src_a − dest)·src_b`, a blend at strength `src_b`. With
//! `dest = motor[b]`, `src_a = sensor[b]` and a small rate it is exactly the
//! gentle context-dependence the ladder needs, and with the right rate it
//! reaches the lag-1 oracle *exactly*: solving `m(1−w) = q0`,
//! `m(1−w) + w = q1` gives `w = q1 − q0`, `m = q0/(1−w)`.
//!
//! So the expressive power is there. This measures whether it is *reachable*:
//! what rate a newly-arisen `Lerp` is born at, versus what rate it needs.
//!
//! Run: `cargo run --release --example soft_rung`

use bitlearn::chem::isa::{encode_addr_at, encode_opcode, Opcode, INSN_STRIDE};
use bitlearn::config::{Config, BULK_START, CP_BITS, MOTOR_BASE, SENSOR_BASE};
use bitlearn::data::{CpSlice, CpStream};
use bitlearn::fitness::score_genome_bpb;
use bitlearn::genome::seeds::{blank_genome, predict_entry};

/// Lag-1 conditionals P(bit_b = 1 | previous codepoint's bit b), Laplace.
fn conditionals(w: &CpSlice<'_>) -> [[f64; 2]; CP_BITS] {
    let mut cnt = [[[0.0f64; 2]; 2]; CP_BITS];
    for i in 1..w.n_cp {
        let (prev, cur) = (w.cp_bits(i - 1), w.cp_bits(i));
        for b in 0..CP_BITS {
            cnt[b][prev[b] as usize][cur[b] as usize] += 1.0;
        }
    }
    let mut q = [[0.5f64; 2]; CP_BITS];
    for b in 0..CP_BITS {
        for prev in 0..2 {
            let (n0, n1) = (cnt[b][prev][0], cnt[b][prev][1]);
            q[b][prev] = (n1 + 1.0) / (n0 + n1 + 2.0);
        }
    }
    q
}

fn marginals(w: &CpSlice<'_>) -> [f64; CP_BITS] {
    let mut p = [0.5f64; CP_BITS];
    for b in 0..CP_BITS {
        let ones: f64 = (0..w.n_cp).map(|i| w.cp_bits(i)[b] as f64).sum();
        p[b] = (ones + 1.0) / (w.n_cp as f64 + 2.0);
    }
    p
}

/// Which lanes actually vary — the only ones worth wiring up.
fn live_lanes(w: &CpSlice<'_>) -> Vec<usize> {
    (0..CP_BITS)
        .filter(|&b| {
            let ones: f64 = (0..w.n_cp).map(|i| w.cp_bits(i)[b] as f64).sum();
            ones > 0.0 && ones < w.n_cp as f64
        })
        .collect()
}

/// Organism: motor cells at `m`, one `Lerp motor[b], sensor[b], rate_cell[b]`
/// per live lane, then `Halt` back to entry so the body reruns every step.
///
/// The rate cells live in the bulk. `rate = None` leaves them at the blank-tape
/// value the chemistry actually initialises them to.
///
/// **`Lerp` only, so this file is about the correlated lanes.** A caller passing
/// a negative rate writes a cell outside `[0,1]`; the machine does not clamp on
/// load so it evaluates, but birth does, so no evolved organism could hold it.
/// The anti-correlated lanes — 5 of 16 on this corpus — need `NLerp`, and the
/// in-spec construction for both signs is `genome::reference::lag1_lerp`. This
/// example's question is what rate a *newly arisen* `Lerp` is born at, which is
/// unchanged by that; its per-lane totals are not a ceiling.
///
/// The rate/store cells are also placed at the tape's tail, which is only
/// addressable while the tail falls inside `ADDR_ABS_WINDOW` — fine at the
/// `n_init` this example uses, and the reason `genome::reference` places its
/// state absolutely instead. Do not lift this layout into new code.
fn lerp_organism(
    n: usize,
    m: &[f64; CP_BITS],
    lanes: &[usize],
    rate: &dyn Fn(usize) -> Option<f64>,
) -> Vec<f32> {
    lerp_organism_inner(n, m, lanes, rate, false)
}

/// `reset = true` prefixes each `Lerp` with `Copy motor[b] <- store[b]`, which
/// turns the EMA into a true one-shot conditional emitter.
fn lerp_organism_inner(
    n: usize,
    m: &[f64; CP_BITS],
    lanes: &[usize],
    rate: &dyn Fn(usize) -> Option<f64>,
    reset: bool,
) -> Vec<f32> {
    let mut g = blank_genome(n);
    for b in 0..CP_BITS {
        g[MOTOR_BASE + b] = m[b] as f32;
    }
    let entry = predict_entry(n);
    // Rate cells sit far past the program so they are never executed, and
    // inside the absolute window so the instructions can still name them.
    let rate_base = n - 128;
    let store_base = n - 64;
    let per = if reset { 2 } else { 1 };
    for (k, &b) in lanes.iter().enumerate() {
        if let Some(r) = rate(b) {
            g[rate_base + k] = r as f32;
        }
        let mut at = entry + k * per * INSN_STRIDE;
        if reset {
            g[store_base + k] = m[b] as f32;
            g[at] = encode_opcode(Opcode::Copy);
            g[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
            g[at + 2] = encode_addr_at(store_base + k, at);
            g[at + 3] = encode_addr_at(store_base + k, at);
            at += INSN_STRIDE;
        }
        g[at] = encode_opcode(Opcode::Lerp);
        g[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
        g[at + 2] = encode_addr_at(SENSOR_BASE + b, at);
        g[at + 3] = encode_addr_at(rate_base + k, at);
    }
    let at = entry + lanes.len() * per * INSN_STRIDE;
    g[at] = encode_opcode(Opcode::Halt);
    for s in 1..INSN_STRIDE {
        g[at + s] = encode_addr_at(entry, at);
    }
    g
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &CpStream = &corpus.stream;
    let w = stream.slice_bytes_in_range(0, stream.n_cp(), 4096);
    let p = marginals(&w);
    let q = conditionals(&w);
    let lanes = live_lanes(&w);
    let sc = |g: &[f32]| score_genome_bpb(g, &w, 0, cfg.eps, cfg.hard_ops_budget);

    let base = sc(&lerp_organism(cfg.n_init, &p, &[], &|_| None));
    println!("static tuned emitter, no program        bpb = {base:.4}");
    println!("live lanes: {lanes:?}");

    // The rate each lane actually wants, and the motor value that goes with it.
    let want = |b: usize| (q[b][1] - q[b][0]).clamp(0.0, 0.999);
    let mut m_opt = p;
    for &b in &lanes {
        m_opt[b] = (q[b][0] / (1.0 - want(b))).clamp(0.0, 1.0);
    }
    let ideal = sc(&lerp_organism_inner(
        cfg.n_init,
        &m_opt,
        &lanes,
        &|b| Some(want(b)),
        true,
    ));
    println!("\nCopy+Lerp per lane (true conditional emitter), rate + base solved to the oracle");
    println!(
        "  bpb = {ideal:.4}   Δ = {:+.4}   (lag-1 oracle is 5.7455)",
        ideal - base
    );
    let ema_ideal = sc(&lerp_organism(cfg.n_init, &m_opt, &lanes, &|b| {
        Some(want(b))
    }));
    println!("  same params, Lerp alone (no reset -> it is an EMA, not a conditional)");
    println!("  bpb = {ema_ideal:.4}   Δ = {:+.4}", ema_ideal - base);
    println!(
        "  rates it needed: {:?}",
        lanes
            .iter()
            .map(|&b| (want(b) * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );

    // What a Lerp is actually born at: src_b points into blank tape.
    let blank = blank_genome(cfg.n_init)[BULK_START];
    let born = sc(&lerp_organism(cfg.n_init, &p, &lanes, &|_| None));
    println!("\nLerp on every live lane, rate = whatever blank tape holds ({blank})");
    println!("  bpb = {born:.4}   Δ = {:+.4}", born - base);

    // The rate response curve, motor left at the marginal (what a mutation gets).
    println!("\nbpb vs blend rate (motor still at the marginal, as a new Lerp finds it)");
    for r in [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0] {
        let bpb = sc(&lerp_organism(cfg.n_init, &p, &lanes, &|_| Some(r)));
        let mark = if bpb < base {
            "  <- better than static"
        } else {
            ""
        };
        println!(
            "  rate {r:>5.3}   bpb = {bpb:>9.4}   Δ = {:+8.4}{mark}",
            bpb - base
        );
    }

    // One lane at a time, at the blank-tape rate: the actual single mutation.
    println!("\none Lerp on one lane, rate = blank tape ({blank}) — the real single step");
    for &b in &lanes {
        let bpb = sc(&lerp_organism(cfg.n_init, &p, &[b], &|_| None));
        println!("  lane {b:>2}   bpb = {bpb:>9.4}   Δ = {:+8.4}", bpb - base);
    }
    Ok(())
}
