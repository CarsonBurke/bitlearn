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
    complement_paired_window, delete_segment, describe_program, duplicate_segment, evolve, mutated,
    relabeled_window, sample_genome, segment_losses_trials, segment_parent_weights,
    suffix_loss_after_prefix, trace_life, EvolveConfig, Genome, Layout, PrefixMode,
};
use bitlearn::tb::TbLogger;
use rand::Rng;
use rayon::prelude::*;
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

/// Random `k`-bit Markov truth-table corpus: each life samples 2^k independent
/// transition probabilities `p[ctx] in [0.05..0.15] U [0.85..0.95]`. Because
/// every context's polarity is independently randomized per life (and paired
/// with its complement), NO fixed lag-1/2/3 shortcut can beat 8.0 across lives;
/// the only general solution is a `k`-bit recurrent context-table learner.
fn markov_k_corpus(seed: u64, k: usize, n_lives: usize, life_bytes: usize) -> Vec<u8> {
    let mut rng = stream_rng(seed, k as u64 + 10);
    let mask = (1usize << k) - 1;
    let mut out = Vec::with_capacity(n_lives * life_bytes);
    for _ in 0..n_lives {
        let table: Vec<f64> = (0..(1usize << k))
            .map(|_| {
                if rng.gen::<bool>() {
                    rng.gen_range(0.05..0.15)
                } else {
                    rng.gen_range(0.85..0.95)
                }
            })
            .collect();
        let mut ctx = rng.gen::<usize>() & mask;
        for _ in 0..life_bytes {
            let mut byte = 0u8;
            for j in 0..8 {
                let bit = rng.gen::<f64>() < table[ctx];
                if bit {
                    byte |= 1 << (7 - j);
                }
                ctx = ((ctx << 1) | usize::from(bit)) & mask;
            }
            out.push(byte);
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

/// Level 4: Multi-environment generality stepping stones (Bernoulli + paired
/// sticky/alt Markov + 256B-relabeled UTF-8), all complement-paired so static
/// and lag-1 shortcuts are locked at >= 8.0 on every environment, with
/// per-environment comparative selection preserving stepping stones while
/// rewarding any descendant that breaks into 256B-relabeled UTF-8.
fn run_l4_multienv(utf8: &[u8], tb_root: &str, gens: usize, pop_size: usize) {
    let t0 = Instant::now();
    let life_bytes = 256usize;
    let seg_bytes = 64usize;
    let layout = Layout {
        regs: 12,
        ram: 32,
        prog: 32,
        microsteps: 6,
        hard_pc: true,
        fetch_restart: false,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    let tb_dir = format!("{tb_root}/microscope_l4_multienv/tb");
    let _ = std::fs::remove_dir_all(&tb_dir);
    let mut tb = TbLogger::create(&tb_dir, 0).expect("create TensorBoard logger");

    let l0_train = bernoulli_corpus(0xB001, gens + 4, life_bytes);
    let l1_train = markov_corpus(0xA001, (gens + 4) * 2, life_bytes);
    let l2k_train = markov_k_corpus(0xC001, 3, (gens + 4) * 2, life_bytes);
    let l2_val = &utf8[20_000_000..20_000_000 + 16 * life_bytes];
    let l2_val_rel = relabeled_window(0xFA15, 0, l2_val, life_bytes);

    let mut pop: Vec<Genome> = (0..pop_size)
        .map(|i| sample_genome(&layout, &mut stream_rng(42, i as u64)))
        .collect();

    println!("=== Level 4: Multi-Env Generality (Bernoulli + Markov-1 + Random Markov-3 + 256B-Relabeled UTF-8 + Generalist Cols, microsteps=6, pop={pop_size}, gens={gens}) ===");
    for gen in 0..gens {
        let b_chunk = &l0_train[gen * life_bytes..(gen + 1) * life_bytes];
        let m_chunk = &l1_train[gen * 2 * life_bytes..(gen + 1) * 2 * life_bytes];
        let k_chunk = &l2k_train[gen * 2 * life_bytes..(gen + 1) * 2 * life_bytes];
        let u_start = (gen * life_bytes) % (utf8.len() - life_bytes - 20_000_000);
        let u_raw = &utf8[u_start..u_start + life_bytes];
        let u_rel = relabeled_window(0xCAFE, gen, u_raw, life_bytes);

        let b_win = complement_paired_window(b_chunk, life_bytes); // 2 lives
        let m_win = complement_paired_window(m_chunk, life_bytes); // 4 lives
        let k_win = complement_paired_window(k_chunk, life_bytes); // 4 lives (2 random 3-bit Markov tables + comps)
        let u_win = complement_paired_window(&u_rel, life_bytes); // 2 lives

        // 4 per-env columns each + 4 aggregate generalist columns (sum of mean-bpb across all 4 envs)
        // so true cross-environment generalists beat single-environment specialists.
        let env_losses: Vec<(Vec<f64>, f64, f64, f64, f64)> = pop
            .par_iter()
            .map(|g| {
                let lb = segment_losses_trials(&layout, g, &b_win, seg_bytes, life_bytes);
                let lm = segment_losses_trials(&layout, g, &m_win, seg_bytes, life_bytes);
                let lk = segment_losses_trials(&layout, g, &k_win, seg_bytes, life_bytes);
                let lu = segment_losses_trials(&layout, g, &u_win, seg_bytes, life_bytes);
                let mut cols = vec![0.0f64; 20];
                for (i, &v) in lb.iter().enumerate() {
                    cols[i % 4] += v / 2.0;
                }
                for (i, &v) in lm.iter().enumerate() {
                    cols[4 + (i % 4)] += v / 4.0;
                }
                for (i, &v) in lk.iter().enumerate() {
                    cols[8 + (i % 4)] += v / 4.0;
                }
                for (i, &v) in lu.iter().enumerate() {
                    cols[12 + (i % 4)] += v / 2.0;
                }
                for s in 0..4 {
                    cols[16 + s] = cols[s] + cols[4 + s] + cols[8 + s] + cols[12 + s];
                }
                let b_bpb = lb.iter().sum::<f64>() / b_win.len() as f64;
                let m_bpb = lm.iter().sum::<f64>() / m_win.len() as f64;
                let k_bpb = lk.iter().sum::<f64>() / k_win.len() as f64;
                let u_bpb = lu.iter().sum::<f64>() / u_win.len() as f64;
                (cols, b_bpb, m_bpb, k_bpb, u_bpb)
            })
            .collect();

        let best_b = env_losses.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
        let best_m = env_losses.iter().map(|x| x.2).fold(f64::INFINITY, f64::min);
        let best_k = env_losses.iter().map(|x| x.3).fold(f64::INFINITY, f64::min);
        let (best_g_i, _) = env_losses
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 .1 + a.1 .2 + a.1 .3 + a.1 .4).total_cmp(&(b.1 .1 + b.1 .2 + b.1 .3 + b.1 .4)))
            .unwrap();
        let best_u = env_losses.iter().map(|x| x.4).fold(f64::INFINITY, f64::min);
        let mean_u = env_losses.iter().map(|x| x.4).sum::<f64>() / pop.len() as f64;
        let mean_len = pop.iter().map(|g| g.prog.len() as f64).sum::<f64>() / pop.len() as f64;

        let step = gen as i64;
        let _ = tb.add_scalar("train/bernoulli_best_bpb", best_b, step);
        let _ = tb.add_scalar("train/markov1_best_bpb", best_m, step);
        let _ = tb.add_scalar("train/markov3_best_bpb", best_k, step);
        let _ = tb.add_scalar("train/utf8_relabel_best_bpb", best_u, step);
        let _ = tb.add_scalar("train/utf8_relabel_mean_bpb", mean_u, step);
        let _ = tb.add_scalar("genome/mean_prog_len", mean_len, step);

        if gen % 50 == 0 || gen + 1 == gens {
            let champ = &pop[best_g_i];
            let (val_rel_twin, inf, neu, opp) = eval_heldout(&layout, champ, &l2_val_rel, life_bytes);
            let _ = tb.add_scalar("val/utf8_relabel_twin_bpb", val_rel_twin, step);
            let _ = tb.add_scalar("val/utf8_relabel_prefix_gap", neu - inf, step);
            let _ = tb.add_scalar("val/utf8_relabel_opp_gap", opp - inf, step);
            println!(
                "gen {gen:3} | tr bern {:.3} mk1 {:.3} mk3 {:.3} utf8_rel {:.3} | gen_champ val_utf8_rel {:.3} (inf {:.3} neu {:.3} {:+.3} opp {:.3} {:+.3}) | len {:.1}",
                best_b, best_m, best_k, best_u, val_rel_twin, inf, neu, neu - inf, opp, opp - inf, mean_len
            );
            if gen + 1 == gens {
                print_prog(&layout, champ);
                eval_falsification(&layout, champ, l2_val, life_bytes);
            }
        }
        let _ = tb.flush();

        if gen + 1 == gens {
            break;
        }
        let cols: Vec<Vec<f64>> = env_losses.into_iter().map(|x| x.0).collect();
        let weights = segment_parent_weights(&cols);
        let total: f64 = weights.iter().sum();
        pop = (0..pop_size)
            .into_par_iter()
            .map(|child| {
                let mut rng = stream_rng(0x14_0001, (gen as u64) * pop_size as u64 + child as u64);
                let mut draw = rng.gen_range(0.0..total);
                let mut parent = 0usize;
                while parent + 1 < weights.len() && draw >= weights[parent] {
                    draw -= weights[parent];
                    parent += 1;
                }
                let mut g = mutated(&pop[parent], &mut rng, 0.10, 0.05);
                if rng.gen::<f32>() < 0.05 {
                    duplicate_segment(&mut g, &mut rng, layout.prog);
                }
                if rng.gen::<f32>() < 0.05 {
                    delete_segment(&mut g, &mut rng);
                }
                g
            })
            .collect();
    }
    println!("elapsed {:.1}s", t0.elapsed().as_secs_f64());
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
    life_relabel: bool,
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
        life_relabel,
        life_complement: true,
        life_xor: false,
        islands: 1,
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
    if slug.starts_with("l2_") || slug.starts_with("l3_") {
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

    let only_l3 = args.iter().any(|s| s == "--only-l3");
    let only_l4 = args.iter().any(|s| s == "--only-l4");
    println!("TensorBoard logs -> {tb_root}/microscope_<level>_<arm>/tb");
    if only_l4 {
        run_l4_multienv(&utf8, tb_root, 400, 256);
        return;
    }
    if !only_l3 {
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
                lanes: 1,
                dynamic_steps: false,
                study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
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
                false,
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
                lanes: 1,
                dynamic_steps: false,
                study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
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
                false,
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
                lanes: 1,
                dynamic_steps: false,
                study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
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
                false,
                layout,
                sigma,
                rate,
            );
        }
    }

    println!("=== Level 3: Raw UTF-8 + 256B relabel + complement twin (zero decay, trials=2, 300 gens) ===");
    let l3_train = &utf8[..256 * 2 * 320];
    for &(slug, name, soft_ops, no_accum, sigma, rate) in &arms[..2] {
        let layout = Layout {
            regs: 12,
            ram: 32,
            prog: 32,
            microsteps: 4,
            hard_pc: true,
            fetch_restart: false,
            soft_ops,
            no_accum,
            lanes: 1,
            dynamic_steps: false,
            study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
        };
        run_arm(
            &format!("l3_{slug}"),
            name,
            tb_root,
            l3_train,
            l2_val,
            life_bytes,
            2,
            300,
            true,
            layout,
            sigma,
            rate,
        );
    }
}
