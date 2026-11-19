//! Fast CPU physics microscope for `softcpu` evolvability (Level 0, Level 1, Level 2 UTF-8).
//!
//! Strictly a diagnostic testbed for substrate physics (no learner priors, no
//! seeds, zero built-in decay). A/Bs pure `STORE` only (`no_accum=true`) vs
//! pure `STORE + ACCUM` (`no_accum=false`) across `hard_ops` and `soft_ops`,
//! logging live TensorBoard scalars to `<tb_root>/microscope_<slug>/tb`.
//!
//! Run:
//! `RAYON_NUM_THREADS=4 cargo run --release --example softcpu_microscope -- <train.jsonl> [tb_root]`

use bitlearn::rng::stream_rng;
use bitlearn::softcpu::{
    complement_paired_window, describe_program, evolve, relabeled_window, segment_losses_trials,
    suffix_loss_after_prefix, trace_life, EvolveConfig, Genome, Layout, PrefixMode,
};
use bitlearn::tb::TbLogger;
use rand::Rng;
use std::time::Instant;

fn bernoulli_corpus(seed: u64, n_lives: usize, life_bytes: usize) -> Vec<u8> {
    let mut rng = stream_rng(seed, 0);
    let mut out = Vec::with_capacity(n_lives * life_bytes);
    for _ in 0..n_lives {
        let p: f64 = if rng.gen::<bool>() {
            rng.gen_range(0.10..0.30)
        } else {
            rng.gen_range(0.70..0.90)
        };
        for _ in 0..life_bytes {
            let mut b = 0u8;
            for j in 0..8 {
                if rng.gen::<f64>() < p {
                    b |= 1 << (7 - j);
                }
            }
            out.push(b);
        }
    }
    out
}

fn markov_corpus(seed: u64, n_lives: usize, life_bytes: usize) -> Vec<u8> {
    let mut rng = stream_rng(seed, 1);
    let mut out = Vec::with_capacity(n_lives * life_bytes);
    for life_idx in 0..n_lives {
        // Strictly alternate sticky (even) and alternating (odd) lives so with
        // trials=2 every single generation has 1 sticky + 1 alternating life
        // (plus complement twins), locking PRED <- ±IN at >= 8.0 every gen.
        let (p0, p1) = if life_idx % 2 == 0 {
            (rng.gen_range(0.10..0.25), rng.gen_range(0.75..0.90))
        } else {
            (rng.gen_range(0.75..0.90), rng.gen_range(0.10..0.25))
        };
        let mut prev = rng.gen::<bool>();
        for _ in 0..life_bytes {
            let mut b = 0u8;
            for j in 0..8 {
                let p = if prev { p1 } else { p0 };
                let bit = rng.gen::<f64>() < p;
                if bit {
                    b |= 1 << (7 - j);
                }
                prev = bit;
            }
            out.push(b);
        }
    }
    out
}

fn eval_heldout(layout: &Layout, g: &Genome, raw: &[u8], life_bytes: usize) -> (f64, f64, f64, f64) {
    let paired = complement_paired_window(raw, life_bytes);
    let bpb = segment_losses_trials(layout, g, &paired, life_bytes, life_bytes)
        .iter()
        .sum::<f64>()
        / paired.len() as f64;
    let prefix = life_bytes / 2;
    let (mut inf, mut neu, mut opp, mut n) = (0.0, 0.0, 0.0, 0.0);
    for chunk in raw.chunks_exact(life_bytes) {
        inf += suffix_loss_after_prefix(layout, g, chunk, prefix, PrefixMode::Informative);
        neu += suffix_loss_after_prefix(layout, g, chunk, prefix, PrefixMode::Neutral);
        opp += suffix_loss_after_prefix(layout, g, chunk, prefix, PrefixMode::Opposite);
        n += (life_bytes - prefix) as f64;
    }
    (bpb, inf / n, neu / n, opp / n)
}

fn print_prog(layout: &Layout, g: &Genome) {
    let lines = describe_program(layout, g);
    println!("    prog({}):", lines.len());
    for line in lines.iter().take(12) {
        println!("      {line}");
    }
    if lines.len() > 12 {
        println!("      ... ({} more slots)", lines.len() - 12);
    }
}

fn eval_falsification(layout: &Layout, g: &Genome, raw: &[u8], life_bytes: usize) {
    let relabeled = relabeled_window(0xFA15, 0, raw, life_bytes);
    let rel_bpb = segment_losses_trials(layout, g, &relabeled, life_bytes, life_bytes)
        .iter()
        .sum::<f64>()
        / relabeled.len() as f64;
    let orig_bpb = segment_losses_trials(layout, g, raw, life_bytes, life_bytes)
        .iter()
        .sum::<f64>()
        / raw.len() as f64;
    let comp: Vec<u8> = raw.iter().map(|&b| !b).collect();
    let comp_bpb = segment_losses_trials(layout, g, &comp, life_bytes, life_bytes)
        .iter()
        .sum::<f64>()
        / comp.len() as f64;
    let trace = trace_life(layout, g, &raw[..life_bytes]);
    let mut ram_max = vec![0.0f32; layout.ram];
    for b in &trace.bits {
        for (m, &v) in ram_max.iter_mut().zip(&b.ram) {
            *m = m.max(v.abs());
        }
    }
    let ram_active = ram_max.iter().filter(|&&v| v > 1e-2).count();
    println!(
        "    falsify: orig {:.3} | comp {:.3} | 256B-relabeled {:.3} | ram_active {}/{}",
        orig_bpb, comp_bpb, rel_bpb, ram_active, layout.ram
    );
}

#[allow(clippy::too_many_arguments)]
fn run_arm(
    slug: &str,
    label: &str,
    tb_root: &str,
    train: &[u8],
    val: &[u8],
    life_bytes: usize,
    trials: usize,
    gens: usize,
    layout: Layout,
    sigma: f32,
    mutation_rate: f32,
) {
    let t0 = Instant::now();
    let tb_dir = format!("{tb_root}/microscope_{slug}/tb");
    let _ = std::fs::remove_dir_all(&tb_dir);
    let mut tb = TbLogger::create(&tb_dir, 0).expect("create TensorBoard logger");
    let cfg = EvolveConfig {
        population: 256,
        generations: gens,
        segment_bytes: life_bytes / 4,
        segments_per_life: 4,
        trials,
        sigma,
        mutation_rate,
        dup_rate: 0.05,
        del_rate: 0.05,
        seed: 1,
        life_relabel: false,
        life_complement: true,
        resume: None,
        checkpoint_every: 0,
    };
    let mut observe = |h: &bitlearn::softcpu::GenerationStats| {
        let step = h.generation as i64;
        let _ = tb.add_scalar("train/best_bpb", h.best_bpb, step);
        let _ = tb.add_scalar("train/mean_bpb", h.mean_bpb, step);
        let _ = tb.add_scalar("genome/mean_prog_len", h.mean_prog_len, step);
        if h.generation % 25 == 0 || h.generation + 1 == gens {
            let (val_bpb, inf, neu, opp) = eval_heldout(&layout, &h.best_genome, val, life_bytes);
            let _ = tb.add_scalar("val/twin_bpb", val_bpb, step);
            let _ = tb.add_scalar("val/inf_bpb", inf, step);
            let _ = tb.add_scalar("val/prefix_gap", neu - inf, step);
            let _ = tb.add_scalar("val/opposite_gap", opp - inf, step);
        }
        let _ = tb.flush();
    };
    let (_, hist) = evolve(&layout, &cfg, train, &mut observe, &mut |_| {});
    let last = hist.last().unwrap();
    let (val_bpb, inf, neu, opp) = eval_heldout(&layout, &last.best_genome, val, life_bytes);
    println!(
        "{label:32} | tr_best {:.3} tr_mean {:.3} | val_twin {:.3} | suf inf {:.3} neu {:.3} ({:+.3}) opp {:.3} ({:+.3}) | {:.1}s",
        last.best_bpb,
        last.mean_bpb,
        val_bpb,
        inf,
        neu,
        neu - inf,
        opp,
        opp - inf,
        t0.elapsed().as_secs_f64()
    );
    print_prog(&layout, &last.best_genome);
    if slug.starts_with("l2_") {
        eval_falsification(&layout, &last.best_genome, val, life_bytes);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let utf8_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/home/marvin/Documents/repositories/parameter-golf/data/tokenizer_corpus/train.jsonl");
    let tb_root = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("/home/marvin/Documents/repositories/bitlearn/runs");

    let life_bytes = 256usize;
    let l0_train = bernoulli_corpus(0xB001, 120, life_bytes);
    let l0_val = bernoulli_corpus(0xB002, 16, life_bytes);
    let l1_train = markov_corpus(0xA001, 440, life_bytes);
    let l1_val = markov_corpus(0xA002, 16, life_bytes);

    let utf8 = std::fs::read(utf8_path).expect("read utf8 corpus");
    let l2_train = &utf8[..256 * 220];
    let l2_val = &utf8[20_000_000..20_000_000 + 16 * 256];

    // Zero built-in decay A/B: pure STORE only (no_accum=true) vs STORE+ACCUM (no_accum=false).
    let arms: &[(&str, &str, bool, bool, f32, f32)] = &[
        ("hard_store_only", "hard_ops pure STORE (sparse)", false, true, 0.10, 0.05),
        ("hard_store_accum", "hard_ops STORE+ACCUM (sparse)", false, false, 0.10, 0.05),
        ("soft_store_only", "soft_ops pure STORE (dense)", true, true, 0.05, 1.0),
        ("soft_store_accum", "soft_ops STORE+ACCUM (dense)", true, false, 0.05, 1.0),
    ];

    println!("TensorBoard logs -> {tb_root}/microscope_<level>_<arm>/tb");
    println!("=== Level 0: iid Bernoulli p + complement twin (zero decay) ===");
    for &(slug, name, soft_ops, no_accum, sigma, rate) in arms {
        let layout = Layout {
            regs: 12,
            ram: 32,
            prog: 32,
            microsteps: 4,
            hard_pc: true,
            fetch_restart: false,
            soft_ops,
            no_accum,
        };
        run_arm(
            &format!("l0_{slug}"),
            name,
            tb_root,
            &l0_train,
            &l0_val,
            life_bytes,
            1,
            100,
            layout,
            sigma,
            rate,
        );
    }

    println!("=== Level 1: 1-bit Markov (sticky+alt paired, trials=2) + complement twin (zero decay) ===");
    for &(slug, name, soft_ops, no_accum, sigma, rate) in arms {
        let layout = Layout {
            regs: 12,
            ram: 32,
            prog: 32,
            microsteps: 4,
            hard_pc: true,
            fetch_restart: false,
            soft_ops,
            no_accum,
        };
        run_arm(
            &format!("l1_{slug}"),
            name,
            tb_root,
            &l1_train,
            &l1_val,
            life_bytes,
            2,
            200,
            layout,
            sigma,
            rate,
        );
    }

    println!("=== Level 2: Raw UTF-8 + complement twin (zero decay) ===");
    for &(slug, name, soft_ops, no_accum, sigma, rate) in arms {
        let layout = Layout {
            regs: 12,
            ram: 32,
            prog: 32,
            microsteps: 4,
            hard_pc: true,
            fetch_restart: false,
            soft_ops,
            no_accum,
        };
        run_arm(
            &format!("l2_{slug}"),
            name,
            tb_root,
            l2_train,
            l2_val,
            life_bytes,
            1,
            200,
            layout,
            sigma,
            rate,
        );
    }
}
