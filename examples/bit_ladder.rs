//! The ladder on the raw bit substrate, with real tapes.
//!
//! Every organism row is run through `eval_genome`, not arithmetic — the
//! offline calculation says a byte-aligned constant emitter scores 6.0846 bpb
//! and a blank tape 8.0, and this is where that gets checked against the
//! machine. It is also the shape of the first two rungs: tune the emitter cells
//! at any emission length (8.00 -> 7.88), then land on a multiple of 8
//! (7.88 -> 6.08). Both dwarf the 0.11 bpb that was the *entire* prize under
//! codepoint-bit I/O.
//!
//! The upper rungs are harness models rather than tapes, and they are here
//! because on this substrate they are **expressible** — which they were not
//! under the codepoint head. At `m = 1` the sensor holds the already-revealed
//! prefix of the current byte, so the product over steps is the chain rule, an
//! identity: a program that maps that prefix to a probability *is* a byte-level
//! categorical model. Nothing about the I/O contract stands between an organism
//! and `cat_unigram` any more; only the cost of building the multiplexer tree
//! does. That is the difference between a ceiling and a climb.
//!
//! The `granted` column is what makes the ladder a trade rather than a free
//! lunch: the compute allowance is per step, so an `m`-bit emitter runs `1/m`
//! as many steps and is granted `1/m` of the ops (`chem::ops_per_step`). Wide
//! emissions are cheap and inaccurate; narrow ones are the reverse.
//!
//! Run: `cargo run --release --example bit_ladder`
use bitlearn::chem::eval_genome;
use bitlearn::chem::isa::{encode_addr_at, encode_opcode, Opcode, INSN_STRIDE};
use bitlearn::config::{encode_width, Config, K_OUT_IDX, MOTOR_BASE, MOTOR_BITS_MAX};
use bitlearn::data::{BitSlice, ByteStream};
use bitlearn::fitness::score::{compute_granted, compute_rent};
use bitlearn::genome::seeds::{blank_genome, predict_entry};

/// Constant emitter that commits `m` bits per step, cell `j` holding the
/// marginal of stream bits at index ≡ j (mod m). The degenerate attractor at
/// each emission length.
fn const_emitter(n: usize, w: &BitSlice<'_>, m: usize) -> Vec<f32> {
    let mut g = blank_genome(n);
    g[K_OUT_IDX] = encode_width(m, MOTOR_BITS_MAX);
    let nb = w.n_bits();
    for j in 0..m {
        let (mut ones, mut cnt) = (0.0f64, 0.0f64);
        let mut i = j;
        while i < nb {
            ones += w.bit(i) as f64;
            cnt += 1.0;
            i += m;
        }
        g[MOTOR_BASE + j] = ((ones + 1.0) / (cnt + 2.0)) as f32;
    }
    let at = predict_entry(n);
    g[at] = encode_opcode(Opcode::Halt);
    for s in 1..INSN_STRIDE {
        g[at + s] = encode_addr_at(at, at);
    }
    g
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let raw = bitlearn::data::load_bytes_from_path(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let s = ByteStream::from_utf8_bytes(&raw);
    let w = s.slice_bytes_in_range(0, s.n_cp(), 65536);
    println!("window: {} bytes, {} bits\n", w.n_bytes(), w.n_bits());

    let ev = |g: &[f32]| eval_genome(g, &w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget);

    let blank = blank_genome(cfg.n_init);
    let b = ev(&blank);
    println!(
        "blank tape (m = {} from a 0.5 cell)        {:.4} bpb   steps {}",
        bitlearn::config::decode_width(0.5, MOTOR_BITS_MAX),
        b.bpb(),
        b.n_steps
    );

    // The do-nothing line the score reports against. An organism built by hand
    // at m = 8 must reproduce it exactly, or the reference and the substrate
    // disagree about what "no program" means.
    let marg = bitlearn::fitness::byte_pos_marginal_bpb(&w, cfg.eps);
    println!("byte_pos_marginal baseline (no organism)   {marg:.4} bpb");

    println!("\nconstant emitter, by emission length:");
    println!(
        "{:>6}  {:>9}  {:>8}  {:>10}  {:>8}  {:>10}",
        "m", "bpb", "steps", "granted", "rent", "aligned?"
    );
    for m in [1usize, 2, 4, 7, 8, 9, 16, 24, 32, 85, 128, 168] {
        let g = const_emitter(cfg.n_init, &w, m);
        let r = ev(&g);
        // The rent this life pays, in bpb — the price of the `steps` column.
        let rent = compute_rent(
            compute_granted(r.ops_granted, r.genome_len, r.n_bits, cfg.mem_coeff),
            cfg.hard_ops_budget as f64,
            cfg.efficiency_kappa,
        );
        println!(
            "{m:>6}  {:>9.4}  {:>8}  {:>10}  {rent:>8.4}  {:>10}",
            r.bpb(),
            r.n_steps,
            r.ops_granted,
            if m % 8 == 0 { "yes" } else { "" }
        );
    }

    // The rungs above the emitter. Not tapes: these are the harness's own
    // models, priced with zero organism ops, and they are what a chain-rule
    // organism at m = 1 is climbing toward.
    let (uni, mk1) = bitlearn::fitness::baseline::categorical_bpb(&w, cfg.eps);
    println!("\nwhere the ladder goes (harness models, no organism):");
    println!("  byte unigram   (order-0 over bytes) {uni:>9.4} bpb");
    println!("  byte order-1   (bigram over bytes)  {mk1:>9.4} bpb");
    println!(
        "\nrungs, in bpb: blank {:.2} -> aligned emitter {:.2} -> byte unigram {:.2} -> byte order-1 {:.2}",
        b.bpb(),
        marg,
        uni,
        mk1
    );
    println!(
        "The whole emission-length rent spans {:.4} bpb (m = 1 to m = 168) against\n\
         those whole-bit rungs, which is the ratio the design wants: the trade is\n\
         real but accuracy wins it wherever accuracy is actually available.",
        {
            let wide = ev(&const_emitter(cfg.n_init, &w, 168));
            let narrow = ev(&const_emitter(cfg.n_init, &w, 1));
            let r = |s: &bitlearn::chem::EvalStats| {
                compute_rent(
                    compute_granted(s.ops_granted, s.genome_len, s.n_bits, cfg.mem_coeff),
                    cfg.hard_ops_budget as f64,
                    cfg.efficiency_kappa,
                )
            };
            r(&narrow) - r(&wide)
        }
    );
    Ok(())
}
