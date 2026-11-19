//! Reachability diagnostics for the within-life context learner under
//! per-life byte relabeling (diagnostics only; nothing here is a seed).
//!
//! Three questions, all scored on relabeled unexposed windows:
//! 1. Do partial assemblies pay incrementally, or only the full learner?
//! 2. Is the full learner heritable at the shipping birth dose
//!    (sigma 0.1 @ rate 0.05) and neighbouring doses?
//! 3. Does the learner's advantage grow with life length (adaptation
//!    suffix vs learning transient)?
//!
//! Run: `cargo run --release --example softcpu_learner_reach -- <data.bin>`

use bitlearn::rng::stream_rng;
use bitlearn::softcpu::{
    mutated, relabeled_window, sample_genome, segment_losses_trials, Genome, Instr, Layout, Op,
    N_OPS, REG_ERR, REG_IN, REG_ONE, REG_PRED,
};
use rayon::prelude::*;

const HI: f32 = 20.0;
const LO: f32 = -20.0;

fn one_hot(n: usize, i: usize) -> Vec<f32> {
    (0..n).map(|j| if j == i { HI } else { LO }).collect()
}

fn instr(layout: &Layout, op: Op, a: usize, b: usize, dst: usize) -> Instr {
    Instr {
        op: one_hot(N_OPS, op as usize),
        a: one_hot(layout.regs, a),
        b: one_hot(layout.regs, b),
        dst: one_hot(layout.regs + 1, dst),
        jump_offset: 0.0,
        imm: 0.0,
        imm_mix: LO,
        jump_bias: LO,
        jump_coef: 0.0,
    }
}

fn genome(layout: &Layout, prog: Vec<Instr>) -> Genome {
    Genome { prog, init_regs: vec![0.0; layout.regs], init_ram: vec![0.0; layout.ram] }
}

fn nop(layout: &Layout) -> Instr {
    instr(layout, Op::Mov, REG_ONE, REG_ONE, layout.regs)
}

/// Full 5-bit context learner padded to the 6-microstep per-bit cycle.
fn learner(layout: &Layout, rate: f32) -> Genome {
    let mut store = instr(layout, Op::Store, 4, REG_ERR, layout.regs);
    store.imm = rate;
    store.imm_mix = HI;
    genome(
        layout,
        vec![
            store,
            instr(layout, Op::Add, 4, 4, 4),
            instr(layout, Op::Add, 4, REG_IN, 4),
            instr(layout, Op::Load, 4, REG_ONE, REG_PRED),
            nop(layout),
            nop(layout),
        ],
    )
}

fn bpb(layout: &Layout, g: &Genome, bytes: &[u8], life: usize) -> f64 {
    segment_losses_trials(layout, g, bytes, 1024, life).iter().sum::<f64>() / bytes.len() as f64
}

fn quantiles(mut xs: Vec<f64>) -> (f64, f64, f64) {
    xs.sort_by(|a, b| a.total_cmp(b));
    (xs[xs.len() / 10], xs[xs.len() / 2], xs[xs.len() * 9 / 10])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("data");
    let mut layout = Layout::default();
    layout.hard_pc = true;
    layout.microsteps = 6;
    layout.prog = 16;

    // 64 KiB of unexposed windows; relabel grain follows the life scored.
    let pool: Vec<u8> = (0..8)
        .flat_map(|w| data[20_000_000 + w * 1_000_000..20_000_000 + w * 1_000_000 + 8192].to_vec())
        .collect();
    let relabeled_1k = relabeled_window(1, 0, &pool, 1024);

    // --- 1. Partial assemblies at the native 1 KiB life ---
    let full = learner(&layout, 0.5);
    let mut no_store = full.clone();
    no_store.prog[0] = nop(&layout);
    let mut no_shift = full.clone();
    no_shift.prog[1] = nop(&layout);
    let mut no_append = full.clone();
    no_append.prog[2] = nop(&layout);
    let mut no_load = full.clone();
    no_load.prog[3] = nop(&layout);
    let mut unigram_store = instr(&layout, Op::Store, 4, REG_ERR, REG_PRED);
    unigram_store.imm = 0.5;
    unigram_store.imm_mix = HI;
    let unigram = genome(
        &layout,
        vec![unigram_store, nop(&layout), nop(&layout), nop(&layout), nop(&layout), nop(&layout)],
    );
    let constant = genome(&layout, vec![nop(&layout)]);
    println!("== partial assemblies (relabeled, life 1024) ==");
    for (name, g) in [
        ("constant", &constant),
        ("unigram (store->PRED)", &unigram),
        ("full - store", &no_store),
        ("full - shift", &no_shift),
        ("full - append", &no_append),
        ("full - load", &no_load),
        ("full learner rate 0.1", &learner(&layout, 0.1)),
        ("full learner rate 0.5", &full),
        ("full learner rate 2.0", &learner(&layout, 2.0)),
    ] {
        println!("{name:26} {:.4}", bpb(&layout, g, &relabeled_1k, 1024));
    }

    // --- 2. Dose neighbourhoods around the full learner ---
    println!("== mutant neighbourhoods (relabeled, life 1024, 128 children) ==");
    let parent_bpb = bpb(&layout, &full, &relabeled_1k, 1024);
    for (sigma, rate) in [(0.1f32, 0.05f32), (0.05, 0.05), (0.1, 0.01), (0.3, 0.05), (0.05, 1.0)] {
        let deltas: Vec<f64> = (0..128)
            .into_par_iter()
            .map(|i| {
                let child = mutated(&full, &mut stream_rng(0xD05E, i), sigma, rate);
                bpb(&layout, &child, &relabeled_1k, 1024) - parent_bpb
            })
            .collect();
        let expressed = deltas.iter().filter(|d| d.abs() > 1e-9).count() as f64 / deltas.len() as f64;
        let (q10, med, q90) = quantiles(deltas);
        println!(
            "sigma {sigma} @ rate {rate}: expressed {expressed:.3} q10 {q10:+.4} median {med:+.4} q90 {q90:+.4}"
        );
    }

    // Founder distribution under the same scoring (where evolution starts).
    let founders: Vec<Genome> = (0..128)
        .map(|i| sample_genome(&layout, &mut stream_rng(1, i)))
        .collect();
    let scores: Vec<f64> = founders
        .par_iter()
        .map(|g| bpb(&layout, g, &relabeled_1k, 1024))
        .collect();
    let (q10, med, q90) = quantiles(scores.clone());
    let best = scores.iter().cloned().fold(f64::INFINITY, f64::min);
    println!("founders: best {best:.4} q10 {q10:.4} median {med:.4} q90 {q90:.4}");

    // --- 3b. Weight-space analysis: single-scalar +1.0 perturbations ---
    // Which weights are load-bearing? Grouped by parameter class, this
    // shows whether a birth dose spends its hits on routing logits that
    // flip argmax decisions or on scalars the behaviour ignores.
    println!("== single-weight sensitivity (relabeled 16 KiB subset, +1.0 per scalar) ==");
    let subset = &relabeled_1k[..16384];
    let base = bpb(&layout, &full, subset, 1024);
    println!("parent on subset: {base:.4}");
    let mut jobs: Vec<(String, Genome)> = Vec::new();
    for (si, ins) in full.prog.iter().enumerate() {
        for (field, vec) in [("op", &ins.op), ("a", &ins.a), ("b", &ins.b), ("dst", &ins.dst)] {
            for idx in 0..vec.len() {
                let mut g = full.clone();
                match field {
                    "op" => g.prog[si].op[idx] += 1.0,
                    "a" => g.prog[si].a[idx] += 1.0,
                    "b" => g.prog[si].b[idx] += 1.0,
                    _ => g.prog[si].dst[idx] += 1.0,
                }
                jobs.push((format!("{field}[{si}.{idx}]"), g));
            }
        }
        for (field, _) in [("imm", 0), ("imm_mix", 0), ("jump_bias", 0), ("jump_coef", 0), ("jump_offset", 0)] {
            let mut g = full.clone();
            match field {
                "imm" => g.prog[si].imm += 1.0,
                "imm_mix" => g.prog[si].imm_mix += 1.0,
                "jump_bias" => g.prog[si].jump_bias += 1.0,
                "jump_coef" => g.prog[si].jump_coef += 1.0,
                _ => g.prog[si].jump_offset += 1.0,
            }
            jobs.push((format!("{field}[{si}]"), g));
        }
    }
    let results: Vec<(String, f64)> = jobs
        .par_iter()
        .map(|(label, g)| (label.clone(), bpb(&layout, g, subset, 1024) - base))
        .collect();
    for group in ["op", "a", "b", "dst", "imm", "imm_mix", "jump_bias", "jump_coef", "jump_offset"] {
        let ds: Vec<f64> = results
            .iter()
            .filter(|(l, _)| l.starts_with(&format!("{group}[")))
            .map(|(_, d)| *d)
            .collect();
        if ds.is_empty() {
            continue;
        }
        let mean = ds.iter().sum::<f64>() / ds.len() as f64;
        let max = ds.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let catastrophic = ds.iter().filter(|d| **d > 1.0).count() as f64 / ds.len() as f64;
        println!(
            "{group:12} n {:3} mean {:+.4} max {:+.4} frac>+1bpb {:.3}",
            ds.len(),
            mean,
            max,
            catastrophic
        );
    }
    let mut ranked = results.clone();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("most sensitive weights:");
    for (label, d) in ranked.iter().take(10) {
        println!("  {label:16} {:+.4}", d);
    }
    // Logit margins (top1 - top2): how sharp is the constructed program?
    println!("learner logit margins (op/a/b/dst per slot):");
    for (si, ins) in full.prog.iter().enumerate() {
        let margin = |v: &Vec<f32>| {
            let mut s: Vec<f32> = v.clone();
            s.sort_by(|x, y| y.total_cmp(x));
            s[0] - s[1]
        };
        println!(
            "  slot {si}: op {:.1} a {:.1} b {:.1} dst {:.1}",
            margin(&ins.op),
            margin(&ins.a),
            margin(&ins.b),
            margin(&ins.dst)
        );
    }

    // --- 3. Learner advantage vs life length (one permutation per life) ---
    println!("== life-length curve (relabeled, one permutation per life) ==");
    for life in [1024usize, 2048, 4096, 8192] {
        let bytes = relabeled_window(1, 0, &pool, life);
        println!(
            "life {life}: learner {:.4} constant {:.4} gap {:+.4}",
            bpb(&layout, &full, &bytes, life),
            bpb(&layout, &constant, &bytes, life),
            bpb(&layout, &constant, &bytes, life) - bpb(&layout, &full, &bytes, life),
        );
    }
}
