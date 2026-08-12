//! Two questions about what the mutation operators can actually reach.
//!
//! **1. Can a program address its own genome?** Addressing is absolute over
//! `[0, ADDR_ABS_WINDOW)` plus IP-relative beyond it. Both are constants — they
//! have to be, or appending a cell would retarget every relative reference at
//! once. What changed is that the relative map is no longer *linear*: past
//! `ADDR_FINE_REACH` it goes quadratic, out to `ADDR_MAX_REACH`, so the
//! reachable set covers the whole tape at any length while local edits keep
//! one-cell resolution. This prints both the old horizon and the new one.
//!
//! **2. What does the mutation operator reach directly?** `{K_IN, K_OUT}` and
//! the motor patch are heritable, so `mutate_cell` can tune both the emitted
//! probabilities and the *emission length* with no program at all. That makes a
//! static emitter a smooth, low-dimensional optimum sitting in the same search
//! space as prediction — and one that any instruction writing to the motor
//! patch destroys. At an 8-aligned emission length its score is exactly the
//! `byte_pos_marginal` reference line the evolve loop already prints.
//!
//! The sweep over emission length is the part that is new to the raw bit
//! substrate: `decode_width` is deliberately linear, so most widths straddle
//! byte phases and score near the raw-bit marginal, and landing on a multiple
//! of 8 is worth ~1.8 bpb for one cell mutation. That is the first rung of the
//! ladder, and it is reachable by the mutation operator alone.
//!
//! Run: `cargo run --release --example reach_horizon`

use bitlearn::chem::isa::{
    encode_addr_at, encode_opcode, Opcode, ADDR_ABS_WINDOW, ADDR_FINE_REACH, ADDR_MAX_REACH,
    ADDR_REL_REACH, INSN_STRIDE,
};
use bitlearn::config::{encode_width, Config, BULK_START, K_OUT_IDX, MOTOR_BASE, MOTOR_BITS_MAX};
use bitlearn::data::ByteStream;
use bitlearn::fitness::{byte_pos_marginal_bpb, byte_pos_marginals, score_genome_bpb};
use bitlearn::genome::seeds::{
    blank_genome, predict_entry, predictor_words, replicate_entry,
    seed_predictor_identity_replicator,
};

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &ByteStream = &corpus.stream;
    let window = stream.slice_bytes_in_range(0, stream.n_cp(), 4096);

    // ---- 1. the addressing horizon ------------------------------------
    let pred_last = BULK_START + (predictor_words() - 1) * INSN_STRIDE;
    let rep = replicate_entry(cfg.n_init);
    println!("addressing horizon");
    println!("  abs window          [0, {ADDR_ABS_WINDOW})");
    println!("  rel reach           ip ± {ADDR_FINE_REACH} at one-cell resolution, ip ± {ADDR_MAX_REACH} coarse");
    println!(
        "  seed predictor      [{BULK_START}, {})",
        BULK_START + predictor_words() * INSN_STRIDE
    );
    println!("  last predictor word {pred_last}, replicate entry {rep}");
    let horizon = ADDR_ABS_WINDOW
        .max(pred_last + ADDR_REL_REACH)
        .max(rep + ADDR_REL_REACH);
    println!("  highest address the seed can name: {}", horizon - 1);
    for rung in 0..4u32 {
        let l = (0..rung).fold(cfg.n_init, |acc, _| BULK_START + 2 * (acc - BULK_START));
        let copy_at = l;
        println!(
            "  L={l:<6} copy appended at {copy_at:<6} reachable={}  (needs executing code at ip >= {})",
            copy_at < horizon,
            copy_at.saturating_sub(ADDR_MAX_REACH)
        );
    }
    let l_max = cfg.n_max;
    println!(
        "  at n_max={l_max}, a head-resident program can name {} of {} cells ({:.1}%)",
        horizon,
        l_max,
        100.0 * horizon as f64 / l_max as f64
    );

    // ---- 2. what a program-free genome scores -------------------------
    // A genome with *no* running program is not a blank tape: the IP walks off
    // the end of the bulk, wraps to cell 0, and executes the port cells as
    // instructions (`LEN` holds 0.0625, which decodes to COPY). To hold the
    // motor patch still, the organism has to actually halt on itself.
    let halt_at = predict_entry(cfg.n_init);
    let idle = |m: usize, motor: &dyn Fn(usize) -> f32| -> Vec<f32> {
        let mut g = blank_genome(cfg.n_init);
        g[halt_at] = encode_opcode(Opcode::Halt);
        g[halt_at + 1] = encode_addr_at(halt_at, halt_at);
        g[halt_at + 2] = encode_addr_at(halt_at, halt_at);
        g[halt_at + 3] = encode_addr_at(halt_at, halt_at);
        g[K_OUT_IDX] = encode_width(m, MOTOR_BITS_MAX);
        for j in 0..m {
            g[MOTOR_BASE + j] = motor(j);
        }
        g
    };

    // Marginals of the stream bit at each phase of an `m`-bit emission — what a
    // static emitter tuned by the mutation operator alone converges to at that
    // width. At m = 8 this is the byte-position marginal the score reports
    // against, and `byte_pos_marginals` computes exactly that case; the general
    // form is here because the width is the organism's to choose.
    let n_bits = window.n_bits();
    let phase_marginal = |m: usize, j: usize| -> f32 {
        let (mut ones, mut cnt) = (0.0f64, 0.0f64);
        let mut i = j;
        while i < n_bits {
            ones += window.bit(i) as f64;
            cnt += 1.0;
            i += m;
        }
        // Laplace, so a phase that never varies still costs something to send.
        (((ones + 1.0) / (cnt + 2.0)) as f32).clamp(1e-4, 1.0 - 1e-4)
    };

    let score = |g: &[f32]| score_genome_bpb(g, &window, 0, cfg.eps, cfg.hard_ops_budget);
    let seed_bpb = score(&seed_predictor_identity_replicator(cfg.n_init));

    println!("\nwhat the mutation operator reaches with no program at all");
    println!("  (halt-on-self, so the motor patch is whatever the tape holds)\n");
    println!(
        "{:>6}  {:>10}  {:>10}  {:>9}",
        "m", "flat 0.5", "tuned", "aligned?"
    );
    // A spread of widths, byte-aligned and not: the gap between the two columns
    // is what tuning buys at that width, and the gap down the `tuned` column is
    // what *alignment* buys on its own.
    for m in [1usize, 2, 3, 4, 7, 8, 9, 16, 21, 24, 32] {
        let flat = score(&idle(m, &|_| 0.5));
        let tuned = score(&idle(m, &|j| phase_marginal(m, j)));
        println!(
            "{m:>6}  {flat:>10.4}  {tuned:>10.4}  {:>9}",
            if m % 8 == 0 { "yes" } else { "" }
        );
    }

    // Cross-check: the m = 8 tuned emitter is the analytic do-nothing line, and
    // the two are computed by entirely separate code.
    let (_, analytic) = byte_pos_marginals(&window, cfg.eps);
    println!(
        "\n  byte_pos_marginal (analytic)           bpb = {:.4}  (= {:.4} via the scorer)",
        analytic,
        byte_pos_marginal_bpb(&window, cfg.eps)
    );
    println!("  the shipped lag-1 predictor seed        bpb = {seed_bpb:.4}");
    println!(
        "  an 8-lane idler needs {} of {} heritable cells changed, at {} cells/birth",
        8 + 1,
        g_heritable(cfg.n_init),
        cfg.birth_mutation_cells
    );
    Ok(())
}

/// `{K_IN, K_OUT} ∪ [MOTOR_BASE, n)` — see `genome::replicate::is_heritable`.
fn g_heritable(n: usize) -> usize {
    2 + n - MOTOR_BASE
}
