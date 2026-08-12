//! Can this machine express an organism that *learns during its own life*?
//!
//! The train window rotates every generation, so a frozen conditional table is
//! fit to the wrong text and only within-life estimation gets paid. So the
//! question is not "can the ISA blend softly" but "can it run an online learner
//! at all".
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
//! With a two-byte sensor reach against a one-byte emission, the patch carries
//! both operands at once: the upper half is byte `pos−1` — simultaneously the
//! **context** for this step's prediction and the **truth** for the prediction
//! made last step — and the lower half is `pos−2`, the context that selected
//! last step. So a full predict-and-learn cycle is six instructions per lane,
//! all of them `Copy` or `Lerp`.
//!
//! **This organism commits to a whole byte per step**, which is what makes the
//! previous byte usable as truth without any extra bookkeeping. That is a
//! choice, and it is charged: see `examples/representation_tax.rs` for what
//! asserting independence across those eight bits costs.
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
//! boundary and the body runs exactly once per step at any budget — provided
//! the share can pay for the body at all. The sweep below reports the same
//! numbers at two budgets 32× apart to show it.
//!
//! Run: `cargo run --release --example adaptive_organism`

use bitlearn::config::{Config, MOTOR_BASE};
use bitlearn::data::ByteStream;
use bitlearn::fitness::{byte_pos_marginal_bpb, score_genome_bpb};
use bitlearn::genome::reference::{adaptive_learner as build, LANES};

// The construction itself now lives in the library —
// [`bitlearn::genome::reference::adaptive_learner`] — so economy diagnostics
// (`examples/rung_economics.rs`) can score the same tape under different
// window/rent settings. This example remains its measurement harness.

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    // Per-lane accounting: where do the bits actually go?
    {
        use bitlearn::chem::Machine;
        let corpus = bitlearn::data::load_corpus(&cfg.data)?;
        let stream = ByteStream::from_utf8_bytes(&corpus.bytes);
        let (vs, _) = stream.split_val_bytes(cfg.val_bytes);
        let full = stream.slice(vs, stream.n_cp() - vs);
        let win = full.byte_windows(cfg.train_bytes).next().unwrap();
        let (marg, _) = bitlearn::fitness::byte_pos_marginals(&win, cfg.eps);
        let g = build(Some(LANES - 1), 0.9, 6);
        let mut m = Machine::from_genome(&g, usize::MAX);
        let mut lane_bits = [0.0f64; LANES];
        let mut marg_bits = [0.0f64; LANES];
        let n_steps = win.n_bytes();
        for i in 0..n_steps {
            m.inject_sensor_bits(&win, i * LANES, 2 * LANES);
            // The shipping per-step share — the body halts, so any share that
            // finishes it once gives the same numbers.
            m.run_ops(cfg.ops_per_step);
            for j in 0..LANES {
                let y_j = win.bit(i * LANES + j);
                let p = (m.c[MOTOR_BASE + j] as f64).clamp(cfg.eps, 1.0 - cfg.eps);
                lane_bits[j] += if y_j != 0 {
                    -p.log2()
                } else {
                    -(1.0 - p).log2()
                };
                let q = marg[j].clamp(cfg.eps, 1.0 - cfg.eps);
                marg_bits[j] += if y_j != 0 {
                    -q.log2()
                } else {
                    -(1.0 - q).log2()
                };
            }
        }
        let nb = win.n_bytes() as f64;
        println!("per-lane bits/byte (organism vs static marginal), window #0:");
        for j in 0..LANES {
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
    let stream = ByteStream::from_utf8_bytes(&corpus.bytes);
    let (val_start, _) = stream.split_val_bytes(cfg.val_bytes);
    let full = stream.slice(val_start, stream.n_cp() - val_start);

    println!(
        "hand-built adaptive organism: L={}, {} instructions/step\n",
        build(Some(LANES - 1), 0.8, 1).len(),
        9 + 1 + 6 * LANES + 1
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
                    cfg.ops_per_step,
                    cfg.eps,
                    cfg.hard_ops_budget,
                );
                if b < best.2 {
                    best = (rho0, d, b);
                }
            }
        }
        best
    };
    let w0 = full.byte_windows(cfg.train_bytes).next().unwrap();
    let (rho_c, d_c, _) = sweep(&w0, Some(LANES - 1));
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
        let marg = byte_pos_marginal_bpb(&win, cfg.eps);
        let at = |ctx, r, d| {
            score_genome_bpb(
                &build(ctx, r, d),
                &win,
                cfg.ops_per_step,
                cfg.eps,
                cfg.hard_ops_budget,
            )
        };
        let (bpb, flat) = (at(Some(LANES - 1), rho_c, d_c), at(None, rho_f, d_f));
        // The point of the tail `Halt`: 32× the budget must be the same program.
        let far = score_genome_bpb(
            &build(Some(LANES - 1), rho_c, d_c),
            &win,
            cfg.ops_per_step,
            cfg.eps,
            32 * cfg.hard_ops_budget,
        );
        assert!(
            (far - bpb).abs() < 1e-9,
            "window {w}: budget-dependent semantics survived — {bpb} vs {far}"
        );
        println!(
            "{:>8}  {marg:>12.4}  {bpb:>9.4}  {flat:>10.4}  {:>+11.4}  {:>+9.4}",
            format!("#{w}"),
            bpb - flat,
            sweep(&win, Some(LANES - 1)).2 - bpb
        );
        wins += usize::from(bpb < flat);
        total += 1;
    }

    // Expressible is not the same as selectable. The organism is 142
    // instructions long and `score = bpb + κ·ln(1 + compute/B)` charges memory
    // rent on every cell of it, every scored step. Does the *ranking* prefer it
    // to a 512-cell tape that stores a good constant and halts?
    {
        use bitlearn::chem::eval_genome_traced;
        use bitlearn::fitness::{AgentScore, LifeCost};
        let win = full.byte_windows(cfg.train_bytes).next().unwrap();
        let n_pred = win.n_bits();
        // Traced: the ranked score charges description length, and a sweep
        // that omits it flatters exactly the subject with the most parameters
        // — the learner. Measured +0.078 bpb against the static emitter here.
        let charged = |g: &Vec<f32>| {
            let (s, trace) =
                eval_genome_traced(g, &win, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget);
            (s.bpb(), trace.description_bits(s.n_steps))
        };
        let learner = build(Some(LANES - 1), rho_c, d_c);
        let (l_bpb, l_desc) = charged(&learner);
        let l_len = learner.len();
        // The competitor: same organism with conditioning removed, but shrunk to
        // `n_min` — i.e. the cheapest thing that reaches the running marginal.
        // Scoring it at `n_min` is generous to the competitor on purpose.
        let (idle_bpb, idle_desc) = charged(&build(None, rho_f, d_f));
        println!("\ndoes selection prefer the learner? (window #0, n_pred={n_pred})");
        println!(
            "  learner L={l_len} bpb={l_bpb:.4} desc={l_desc:.0}b   vs   idler L={} bpb={idle_bpb:.4} desc={idle_desc:.0}b",
            cfg.n_min
        );
        println!(
            "  {:>10}  {:>10}  {:>10}  {:>12}",
            "mem_coeff", "learner", "idler", "Δ score"
        );
        for mc in [0.25f64, 0.1, 0.05, 0.02, 0.01, 0.007, 0.005, 0.002, 0.0] {
            let sc = |bpb, len, description_bits| {
                AgentScore::from_life(
                    // Written out rather than read from `Config::default()`.
                    // Rent is `κ·ln(1 + compute/B)`, so `B` sets how steep the
                    // length gradient is; the default used to be 128e6 and
                    // flattered the learner by a factor of 30. It is 8388608
                    // now (the description-length window move doubled it with
                    // `train_bytes`), but a sweep that silently tracks a
                    // default is a sweep that can be defused by editing one
                    // unrelated line.
                    LifeCost {
                        bpb,
                        bpb_marg: 0.0,
                        genome_len: len,
                        n_pred,
                        description_bits,
                        ..Default::default()
                    },
                    mc,
                    8_388_608,
                    cfg.efficiency_kappa,
                )
                .score
            };
            let (a, b) = (sc(l_bpb, l_len, l_desc), sc(idle_bpb, cfg.n_min, idle_desc));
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
