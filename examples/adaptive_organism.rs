//! Can this machine express an organism that *learns during its own life*?
//!
//! `online_prize` shows the prize is only available prequentially: a frozen
//! conditional table fit on one window is worth ~0.02 bpb on the next
//! (`context_landscape`), while an *adaptive* predictor reading a single bit of
//! the previous codepoint is worth ~0.05 and seven bits ~0.62. Since the train
//! window rotates every generation, a frozen table is fit to the wrong text —
//! only within-life estimation gets paid. So the question is not "can the ISA
//! blend softly" but "can it run an online learner at all".
//!
//! Two primitives are needed, and `Lerp d,a,b` → `d + (a−d)·b` is both:
//!
//!   * **multiplexer** — `Lerp d, B, s` with `d = A` and a hard bit `s` emits
//!     `A` or `B`. That is context-indexed state: pick which running estimate
//!     to speak. The machine has no computed addressing (`decode_addr` reads
//!     the *instruction word*, never a value), so selection is the only way to
//!     index anything by the input.
//!   * **EMA update** — `Lerp A, truth, rate` moves a stored estimate toward an
//!     observed bit at a learning rate held in a cell.
//!
//! Neither exists as a single pre-existing opcode. A multiplexer costs four
//! (`Nand`+`Mul`+`Mul`+`SatAdd`, plus three scratch cells); this costs one.
//!
//! With `k_in = 2` the sensor carries both operands at once: slot 1 is codepoint
//! `pos−1` — simultaneously the **context** for this step's prediction and the
//! **truth** for the prediction made last step — and slot 0 is `pos−2`, the
//! context that selected last step. So a full predict-and-learn cycle is eight
//! instructions per lane, all of them `Copy` or `Lerp`.
//!
//! ## Why the body ends in `Halt` and not `Jmp`
//!
//! Writing this organism is what turned up the missing `Halt`. With a tail
//! `Jmp` the IP persists across steps and the loop never closes, so a body of
//! `B` instructions under a per-step share of `S` units runs `S/B` times — and
//! `S = hard_ops_budget / n_preds` comes from the *config*, not the genome. An
//! EMA at rate `lr` applied `R` times is an EMA at rate `1 − (1−lr)^R`, so this
//! exact genome scored 6.14 bpb at `--hard-ops-budget 4194304` (~9 repeats,
//! now the default) and 14.87 at the old `128e6` default (~284 repeats, every
//! estimate driven onto the last observed bit and every backoff onto ½).
//!
//! `Halt` (bin 10) is `Jmp` plus end-of-share, so the tail becomes a real loop
//! boundary and the body runs exactly once per step at any budget. The sweep
//! below reports the same numbers at two budgets 32× apart to show it.
//!
//! Run: `cargo run --release --example adaptive_organism`

use bitlearn::chem::isa::{encode_addr_at, encode_ip, encode_opcode, Opcode};
use bitlearn::config::{
    encode_k, Config, BULK_START, CP_BITS, IP_IDX, K_IN_IDX, K_OUT_IDX, MOTOR_BASE, SENSOR_BASE,
};
use bitlearn::data::CpStream;
use bitlearn::fitness::{pos_bit_marginal_bpb, score_genome_bpb};

/// Build the organism.
///
/// `ctx` selects which lane of the previous codepoint is the shared context
/// bit. Sharing one context across all 21 output lanes is what
/// `online_prize`'s `preq_partial` measures; conditioning each lane on *its
/// own* previous bit is a different and much weaker model (the whole held-out
/// single-bit ceiling for that one is ~0.02 bpb, per `context_landscape`).
///
/// Because the context is shared, the two gated learning rates are computed
/// once per step rather than per lane: 5 instructions per lane plus 4 fixed.
///
/// `ctx = None` wires both context reads to a constant-0 cell, which collapses
/// the multiplexer onto its `A` branch and switches all learning into `A`. That
/// is the *same organism, same instruction count, conditioning removed* — the
/// control that separates "the EMA is a weak estimator" from "the conditioning
/// is pointed at the wrong thing".
pub fn build(ctx: Option<usize>, rho0: f32, doublings: usize) -> Vec<f32> {
    const PER_LANE: usize = 6;
    let n_insn = 9 + doublings + PER_LANE * CP_BITS + 1;
    let prog = BULK_START;
    let data = prog + n_insn * 4;
    let (zero, rho_a, rho_b, rho_m) = (data, data + 1, data + 2, data + 3);
    let (g_a, g_b, s_at) = (data + 4, data + 5, data + 6);
    let a_base = data + 7;
    let b_base = a_base + CP_BITS;
    let m_base = b_base + CP_BITS;
    let n = m_base + CP_BITS;

    let mut g = vec![0.5f32; n];
    g[IP_IDX] = encode_ip(prog);
    g[K_IN_IDX] = encode_k(2);
    g[K_OUT_IDX] = encode_k(1);
    g[zero] = 0.0;
    for r in [rho_a, rho_b, rho_m] {
        g[r] = rho0;
    }

    // slot 0 = codepoint pos−2 (the context that selected last step),
    // slot 1 = codepoint pos−1 (this step's context *and* last step's truth).
    let prev_c = ctx.map_or(zero, |c| SENSOR_BASE + c);
    let cur_c = ctx.map_or(zero, |c| SENSOR_BASE + CP_BITS + c);

    let mut at = prog;
    let mut emit = |g: &mut Vec<f32>, op: Opcode, d: usize, a: usize, b: usize| {
        g[at] = encode_opcode(op);
        g[at + 1] = encode_addr_at(d, at);
        g[at + 2] = encode_addr_at(a, at);
        g[at + 3] = encode_addr_at(b, at);
        at += 4;
    };

    // Gate each bucket's rate by last step's context, so only the estimate that
    // actually spoke is corrected — and only its counter advances.
    emit(&mut g, Opcode::Copy, g_a, rho_a, zero); //  gA = ρA
    emit(&mut g, Opcode::Lerp, g_a, zero, prev_c); // gA = ρA·(1−prev)
    emit(&mut g, Opcode::Copy, g_b, zero, zero); //   gB = 0
    emit(&mut g, Opcode::Lerp, g_b, rho_b, prev_c); //gB = ρB·prev
                                                    // `Lerp r, zero, g` → r(1 − g). With `g = r` that is r ← r(1−r), whose
                                                    // solution decays as 1/t: a Robbins–Monro schedule, i.e. a running *mean*
                                                    // rather than an exponential window. Gated by `g`, each bucket's rate
                                                    // advances only on the steps it saw, so ρ ≈ 1/n_bucket with no counter and
                                                    // no division. A fixed rate instead of this costs 0.11 bpb — see
                                                    // `examples/online_prize.rs`.
    emit(&mut g, Opcode::Lerp, rho_a, zero, g_a);
    emit(&mut g, Opcode::Lerp, rho_b, zero, g_b);
    emit(&mut g, Opcode::Lerp, rho_m, zero, rho_m); // ungated: every step

    // Backoff strength for the bucket that is about to speak: s = min(1, 2^d·ρ).
    // Cells live in [0,1], so a multiplier above 1 is not a cell — but
    // `SatAdd s,s,s` is min(1, 2s), so the strength is set by *how many* of them
    // the genome carries. That makes α an evolvable instruction count rather
    // than a constant that cannot be represented.
    emit(&mut g, Opcode::Copy, s_at, rho_a, zero);
    emit(&mut g, Opcode::Lerp, s_at, rho_b, cur_c); // s = ρ of the speaking bucket
    for _ in 0..doublings {
        emit(&mut g, Opcode::SatAdd, s_at, s_at, s_at);
    }

    for j in 0..CP_BITS {
        let truth = SENSOR_BASE + CP_BITS + j;
        let (a_j, b_j, m_j) = (a_base + j, b_base + j, m_base + j);
        // Learn: pull the selected estimate, and the unconditional one, toward
        // the bit just revealed.
        emit(&mut g, Opcode::Lerp, a_j, truth, g_a);
        emit(&mut g, Opcode::Lerp, b_j, truth, g_b);
        emit(&mut g, Opcode::Lerp, m_j, truth, rho_m);
        // Speak: multiplex the two estimates on this step's context bit.
        emit(&mut g, Opcode::Copy, MOTOR_BASE + j, a_j, zero);
        emit(&mut g, Opcode::Lerp, MOTOR_BASE + j, b_j, cur_c);
        // Back off toward the running *marginal*, not toward ½: a bucket with
        // few samples should borrow the lane's overall rate, which for the 13
        // high codepoint lanes is ≈0. Same instruction, one different address —
        // and worth 0.02 bpb over shrinking to ½.
        emit(&mut g, Opcode::Lerp, MOTOR_BASE + j, m_j, s_at);
    }
    // End the step here and resume at `prog`. With `Jmp` the body would repeat
    // `share / length` times and every rate would be a config setting.
    emit(&mut g, Opcode::Halt, zero, prog, zero);
    g
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    // Per-lane accounting: where do the bits actually go?
    {
        use bitlearn::chem::Machine;
        let corpus = bitlearn::data::load_corpus(&cfg.data)?;
        let stream = CpStream::from_utf8_bytes(&corpus.bytes);
        let (vs, _) = stream.split_val_bytes(cfg.val_bytes);
        let full = stream.slice(vs, stream.n_cp() - vs);
        let win = full.byte_windows(cfg.train_bytes).next().unwrap();
        let (marg, _) = bitlearn::fitness::pos_bit_marginals(&win, cfg.eps);
        let g = build(Some(20), 0.9, 6);
        let budget = 4_194_304usize;
        let mut m = Machine::from_genome(&g, usize::MAX);
        let mut lane_bits = [0.0f64; CP_BITS];
        let mut marg_bits = [0.0f64; CP_BITS];
        for pos in 0..win.n_cp {
            m.inject_sensor_patch(&win, pos, 2);
            m.run_ops(budget / win.n_cp.max(1));
            let y = win.cp_bits(pos);
            for j in 0..CP_BITS {
                let p = (m.c[MOTOR_BASE + j] as f64).clamp(cfg.eps, 1.0 - cfg.eps);
                lane_bits[j] += if y[j] != 0 {
                    -p.log2()
                } else {
                    -(1.0 - p).log2()
                };
                let q = marg[j].clamp(cfg.eps, 1.0 - cfg.eps);
                marg_bits[j] += if y[j] != 0 {
                    -q.log2()
                } else {
                    -(1.0 - q).log2()
                };
            }
        }
        let nb = win.n_bytes() as f64;
        println!("per-lane bits/byte (organism vs static marginal), window #0:");
        for j in 0..CP_BITS {
            let (o, mg) = (lane_bits[j] / nb, marg_bits[j] / nb);
            if o > 0.01 || mg > 0.01 {
                println!(
                    "  lane {j:>2}  p_marg={:.4}  organism={o:>7.4}  marginal={mg:>7.4}  Δ={:+.4}",
                    marg[j],
                    o - mg
                );
            }
        }
        println!(
            "  total  organism={:.4}  marginal={:.4}\n",
            lane_bits.iter().sum::<f64>() / nb,
            marg_bits.iter().sum::<f64>() / nb
        );
    }
    let corpus = bitlearn::data::load_corpus(&cfg.data)?;
    let stream = CpStream::from_utf8_bytes(&corpus.bytes);
    let (val_start, _) = stream.split_val_bytes(cfg.val_bytes);
    let full = stream.slice(val_start, stream.n_cp() - val_start);

    println!(
        "hand-built adaptive organism: L={}, {} instructions/step\n",
        build(Some(20), 0.8, 1).len(),
        9 + 1 + 6 * CP_BITS + 1
    );

    // Hyperparameters are picked on window #0 and *transferred* to #1..#3. The
    // per-window best is shown too, but only the transferred column is an
    // honest held-out number: sweeping 49 configs on the window you then report
    // is in-sample tuning, however small the grid.
    let sweep = |win: &_, ctx| {
        let mut best = (f32::NAN, 0usize, f64::INFINITY);
        for rho0 in [0.4f32, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99] {
            for d in [0usize, 1, 2, 3, 4, 6, 8] {
                let b = score_genome_bpb(
                    &build(ctx, rho0, d),
                    win,
                    cfg.ops_per_bit,
                    cfg.eps,
                    4_194_304,
                );
                if b < best.2 {
                    best = (rho0, d, b);
                }
            }
        }
        best
    };
    let w0 = full.byte_windows(cfg.train_bytes).next().unwrap();
    let (rho_c, d_c, _) = sweep(&w0, Some(20));
    let (rho_f, d_f, _) = sweep(&w0, None);
    println!(
        "  tuned on window #0: ctx (rho0={rho_c}, 2^{d_c})  ·  no-ctx (rho0={rho_f}, 2^{d_f})\n"
    );
    println!(
        "{:>8}  {:>12}  {:>9}  {:>10}  {:>11}  {:>9}",
        "window", "static marg", "bpb", "no-ctx bpb", "Δ vs no-ctx", "if tuned"
    );

    let mut wins = 0usize;
    let mut total = 0usize;
    for (w, win) in full.byte_windows(cfg.train_bytes).enumerate() {
        let marg = pos_bit_marginal_bpb(&win, cfg.eps);
        let at = |ctx, r, d| {
            score_genome_bpb(&build(ctx, r, d), &win, cfg.ops_per_bit, cfg.eps, 4_194_304)
        };
        let (bpb, flat) = (at(Some(20), rho_c, d_c), at(None, rho_f, d_f));
        // The point of the tail `Halt`: 32× the budget must be the same program.
        let far = score_genome_bpb(
            &build(Some(20), rho_c, d_c),
            &win,
            cfg.ops_per_bit,
            cfg.eps,
            134_217_728,
        );
        assert!(
            (far - bpb).abs() < 1e-9,
            "window {w}: budget-dependent semantics survived — {bpb} vs {far}"
        );
        println!(
            "{:>8}  {marg:>12.4}  {bpb:>9.4}  {flat:>10.4}  {:>+11.4}  {:>+9.4}",
            format!("#{w}"),
            bpb - flat,
            sweep(&win, Some(20)).2 - bpb
        );
        wins += usize::from(bpb < flat);
        total += 1;
    }

    // Expressible is not the same as selectable. The organism is 142
    // instructions long and `score = bpb + κ·ln(1 + compute/B)` charges memory
    // rent on every cell of it, every scored step. Does the *ranking* prefer it
    // to a 512-cell tape that stores a good constant and halts?
    {
        use bitlearn::fitness::AgentScore;
        let win = full.byte_windows(cfg.train_bytes).next().unwrap();
        let n_pred = win.n_cp * CP_BITS;
        let learner = build(Some(20), rho_c, d_c);
        let (l_bpb, l_len) = (
            score_genome_bpb(&learner, &win, cfg.ops_per_bit, cfg.eps, 4_194_304),
            learner.len(),
        );
        // The competitor: same organism with conditioning removed, but shrunk to
        // `n_min` — i.e. the cheapest thing that reaches the running marginal.
        // Scoring it at `n_min` is generous to the competitor on purpose.
        let idle_bpb = score_genome_bpb(
            &build(None, rho_f, d_f),
            &win,
            cfg.ops_per_bit,
            cfg.eps,
            4_194_304,
        );
        println!("\ndoes selection prefer the learner? (window #0, n_pred={n_pred})");
        println!(
            "  learner L={l_len} bpb={l_bpb:.4}   vs   idler L={} bpb={idle_bpb:.4}",
            cfg.n_min
        );
        println!(
            "  {:>10}  {:>10}  {:>10}  {:>12}",
            "mem_coeff", "learner", "idler", "Δ score"
        );
        for mc in [0.25f64, 0.1, 0.05, 0.02, 0.01, 0.007, 0.005, 0.002, 0.0] {
            let sc = |bpb, len| {
                AgentScore::from_parts(
                    // Written out rather than read from `Config::default()`.
                    // Rent is `κ·ln(1 + compute/B)`, so `B` sets how steep the
                    // length gradient is; the default used to be 128e6 and
                    // flattered the learner by a factor of 30. It is 4194304
                    // now, but a sweep that silently tracks a default is a
                    // sweep that can be defused by editing one unrelated line.
                    bpb,
                    0,
                    len,
                    n_pred,
                    mc,
                    4_194_304,
                    cfg.efficiency_kappa,
                    0.0,
                )
                .score
            };
            let (a, b) = (sc(l_bpb, l_len), sc(idle_bpb, cfg.n_min));
            println!(
                "  {mc:>10.3}  {a:>10.4}  {b:>10.4}  {:>+12.4}  {}",
                a - b,
                if a < b { "learner wins" } else { "IDLER WINS" }
            );
        }
    }

    println!(
        "\nconditioning pays on {wins}/{total} held-out windows.\n\
         `no-ctx bpb` is the identical organism with both context reads wired to a constant:\n\
         same instructions, multiplexer collapsed — a running-mean marginal, and the honest\n\
         floor for a do-nothing organism. `static marg` is an in-sample oracle fit to the very\n\
         window it scores, so nothing online reaches it for free."
    );
    Ok(())
}
