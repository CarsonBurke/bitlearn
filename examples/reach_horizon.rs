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
//! **2. What does the mutation operator reach directly?** The motor patch is
//! heritable, so `mutate_cell` can tune emitted probabilities with no program at
//! all. That makes a static per-bit-position emitter a smooth, low-dimensional
//! optimum sitting in the same search space as prediction — and one that any
//! instruction writing to the motor patch destroys. Its score is the
//! `pos_bit_marginal` reference line the evolve loop already prints.
//!
//! Run: `cargo run --release --example reach_horizon`

use bitlearn::chem::isa::{
    encode_addr_at, encode_opcode, Opcode, ADDR_ABS_WINDOW, ADDR_FINE_REACH, ADDR_MAX_REACH,
    INSN_STRIDE,
};
use bitlearn::config::{Config, BULK_START, CP_BITS, MOTOR_BASE};
use bitlearn::data::CpStream;
use bitlearn::fitness::score_genome_bpb;
use bitlearn::genome::seeds::{
    blank_genome, predict_entry, predictor_words, replicate_entry,
    seed_predictor_identity_replicator,
};

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &CpStream = &corpus.stream;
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
        .max(pred_last + ADDR_MAX_REACH)
        .max(rep + ADDR_MAX_REACH);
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
    let idle = |motor: &dyn Fn(usize) -> f32| -> Vec<f32> {
        let mut g = blank_genome(cfg.n_init);
        g[halt_at] = encode_opcode(Opcode::Halt);
        g[halt_at + 1] = encode_addr_at(halt_at, halt_at);
        g[halt_at + 2] = encode_addr_at(halt_at, halt_at);
        g[halt_at + 3] = encode_addr_at(halt_at, halt_at);
        for b in 0..CP_BITS {
            g[MOTOR_BASE + b] = motor(b);
        }
        g
    };

    // Per-bit-position marginals over the window — what a static emitter that
    // has been tuned by the mutation operator alone converges to.
    let n_cp = window.n_cp;
    let mut ones = [0.0f64; CP_BITS];
    for i in 0..n_cp {
        let bits = window.cp_bits(i);
        for b in 0..CP_BITS {
            ones[b] += bits[b] as f64;
        }
    }
    let marg = |b: usize| (ones[b] / n_cp as f64).clamp(1e-4, 1.0 - 1e-4) as f32;

    let flat = score_genome_bpb(&idle(&|_| 0.5), &window, 0, cfg.eps, cfg.hard_ops_budget);
    let tuned = score_genome_bpb(&idle(&marg), &window, 0, cfg.eps, cfg.hard_ops_budget);
    let seed_bpb = score_genome_bpb(
        &seed_predictor_identity_replicator(cfg.n_init),
        &window,
        0,
        cfg.eps,
        cfg.hard_ops_budget,
    );
    println!("\nwhat the mutation operator reaches with no program at all");
    println!("  halt-on-self, motor = 0.5              bpb = {flat:.4}");
    println!("  halt-on-self, {CP_BITS} motor cells tuned  bpb = {tuned:.4}");
    println!("  the shipped lag-1 predictor seed       bpb = {seed_bpb:.4}");
    println!(
        "  the idler needed {} of {} heritable cells changed, at {} cells/birth",
        CP_BITS,
        g_heritable(cfg.n_init),
        cfg.birth_mutation_cells
    );
    Ok(())
}

/// `{K_IN, K_OUT} ∪ [MOTOR_BASE, n)` — see `genome::replicate::is_heritable`.
fn g_heritable(n: usize) -> usize {
    2 + n - MOTOR_BASE
}
