//! Does a duplicated bulk ever *run*?
//!
//! Ohno's redundant-copy model needs the duplicate to be **expressed**, then to
//! diverge: a duplicated gene brings its own promoter, so it is transcribed the
//! moment it exists. The bitlearn analogue of a promoter is the IP arriving.
//!
//! `length_step` used to grow by copying the whole bulk and appending it at `L`.
//! Nothing about that arranges expression — the copy lands past the end, and a
//! body that ends in a `JMP` back to its own entry never falls through into it.
//! This example is what established that, and the `append` ladder below is kept
//! as the control. For the shipped seeds, which are exactly such a body, four
//! doubling rungs are **bit-identical**: eff_len 22, ip_uniq 22, active 26 and
//! bpb 56.3106 at every rung. Duplication buys rent and nothing else.
//!
//! Evolved genomes are not always inert under it, and that is not a defence of
//! the operator. Their IP does run off the end of the body and so lands in the
//! copy — by *falling out* of the original rather than running alongside it,
//! which is a tail graft, not redundancy. Pass one of `runs/*/best_genome.json`
//! and watch the ladder swing (`full_cp5`: 59.00 → 70.99 → 42.45 → 42.45 bpb).
//! Nothing there is a gene being copied and then left free to diverge.
//!
//! It also rules out the obvious wrong diagnosis. After `chem::isa::rel_offset`
//! made every appended cell nameable from every instruction (see
//! `examples/reach_horizon.rs`), the append ladder measured *exactly* as inert
//! as before. Addressability is necessary and not sufficient.
//!
//! `length_step` now takes an **in-frame tandem** step: it copies a word-aligned
//! segment and inserts the copy directly after its original, so the copy is in
//! the instruction stream and the IP runs it on the child's first step. The
//! `tandem` block samples the real operator and reports how often a single step
//! moves the expressed program at all, and in which direction it moves bpb.
//!
//! What drives the rate is where the insertion point falls relative to the
//! running program. A copy inserted *after* everything the IP reaches changes
//! nothing; one inserted at or before the end of the executed region either runs
//! or displaces what does. So the rate is the share of the bulk the running
//! program spans — 7.8% for a 22-instruction seed in a 1024-cell tape, 94–100%
//! for the evolved genomes in `runs/`, whose bulks are 175–1000 cells. Expression
//! is bought as a tape earns its length; a gen-0 population gets very little.
//!
//! Run: `cargo run --release --example duplication_expression [genome.json]`

use bitlearn::config::{Config, ABSOLUTE_N_MAX, BULK_START};
use bitlearn::data::{BitSlice, ByteStream};
use bitlearn::fitness::score_genome_bpb;
use bitlearn::genome::length_step;
use bitlearn::genome::seeds::{
    seed_predictor_identity_replicator, seed_predictor_mutating_replicator,
};
use bitlearn::pop::analytics::probe_program;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// The old operator: the whole bulk, copied and appended.
fn append_bulk(g: &[f32]) -> Vec<f32> {
    let bulk = g.len() - BULK_START;
    let mut out = g.to_vec();
    out.extend_from_within(BULK_START..BULK_START + bulk);
    out
}

struct Reading {
    eff_len: f64,
    ip_unique: f64,
    active: f64,
    bpb: f64,
}

fn read(g: &[f32], window: &BitSlice<'_>, cfg: &Config) -> Reading {
    let p = probe_program(g, window, 0, cfg.hard_ops_budget, 256);
    Reading {
        eff_len: p.eff_prog_len,
        ip_unique: p.ip_unique,
        active: p.active_cells,
        bpb: score_genome_bpb(g, window, 0, cfg.eps, cfg.hard_ops_budget),
    }
}

fn main() -> anyhow::Result<()> {
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &ByteStream = &corpus.stream;
    let window = stream.slice_bytes_in_range(0, stream.n_cp(), 4096);
    let cfg = Config::default();

    let mut subjects: Vec<(String, Vec<f32>)> = vec![
        (
            "seed/identity_replicator".into(),
            seed_predictor_identity_replicator(cfg.n_init),
        ),
        (
            "seed/mutating_replicator".into(),
            seed_predictor_mutating_replicator(cfg.n_init, cfg.seed_mut_sites),
        ),
    ];
    if let Some(path) = std::env::args().nth(1) {
        let text = std::fs::read_to_string(&path)?;
        let g: Vec<f32> = serde_json::from_str(&text)?;
        subjects.push((path, g));
    }

    for (name, seed) in subjects {
        println!("== {name}");
        println!(
            "{:<24} {:>7} {:>9} {:>9} {:>9} {:>9}",
            "append (old operator)", "L", "eff_len", "ip_uniq", "active", "bpb"
        );
        let mut g = seed.clone();
        for rung in 0..4 {
            let r = read(&g, &window, &cfg);
            println!(
                "{:<24} {:>7} {:>9.1} {:>9.1} {:>9.1} {:>9.4}",
                // The *bulk* doubles; `L = bulk + BULK_START`, so `L` itself
                // grows by 0.738 rungs at 1024 and 0.970 at 16384.
                format!("  bulk x2^{rung}"),
                g.len(),
                r.eff_len,
                r.ip_unique,
                r.active,
                r.bpb
            );
            g = append_bulk(&g);
        }

        // One `length_step` at a time, from the same start, sampled — the step
        // draws its segment length log-uniformly and its insertion point
        // uniformly, so a single draw says nothing about the operator.
        let base = read(&seed, &window, &cfg);
        let mut rng = ChaCha8Rng::seed_from_u64(0xD00D);
        let (mut moved, mut grew, mut d_eff, mut d_bpb, mut n) = (0usize, 0usize, 0.0, 0.0, 0usize);
        let (mut broke, mut helped) = (0usize, 0usize);
        for _ in 0..512 {
            let mut child = seed.clone();
            // `n_min = seed.len()`, so every shrink is infeasible and the
            // operator grows on every firing draw: this measures duplication
            // only. A draw whose deletion would undershoot still grows, so
            // no-ops here are rare.
            if length_step(&mut rng, &mut child, seed.len(), ABSOLUTE_N_MAX).is_none() {
                continue;
            }
            let r = read(&child, &window, &cfg);
            n += 1;
            grew += usize::from(child.len() > seed.len());
            moved += usize::from((r.eff_len - base.eff_len).abs() > 1e-9);
            d_eff += r.eff_len - base.eff_len;
            d_bpb += r.bpb - base.bpb;
            broke += usize::from(r.bpb > base.bpb + 1e-9);
            helped += usize::from(r.bpb < base.bpb - 1e-9);
        }
        let f = n.max(1) as f64;
        println!(
            "\n{:<24} n={n} of 512 draws fired, {grew} grew\n\
             {:<24} moved eff_len {moved}/{n} ({:.1}%)   worse bpb {broke}   better bpb {helped}\n\
             {:<24} mean d_eff_len={:+.2}   mean d_bpb={:+.4}   base eff_len={:.1} bpb={:.4}\n",
            "tandem (new operator)",
            "",
            100.0 * moved as f64 / f,
            "",
            d_eff / f,
            d_bpb / f,
            base.eff_len,
            base.bpb
        );
    }
    println!(
        "append: eff_len flat across rungs = the copy is never entered. True for \
         the shipped seeds, which end in JMP back to their entry; evolved \
         genomes do fall off the end of their body into the copy, which is a \
         tail graft rather than redundancy and reads as an erratic ladder.\n\
         tandem: `moved eff_len` is the fraction of single length steps that \
         changed the expressed program — the property Ohno's model needs and \
         the append operator cannot supply. It is not a claim of benefit: read \
         `worse`/`better` for that, and expect both. On the shipped seeds at \
         n_init the operator moves eff_len on ~5% of steps and bpb on none of \
         them, because a 22-instruction program in a 1024-cell tape is mostly \
         missed. Expression is bought as the tape earns its length, not at gen 0."
    );
    Ok(())
}
