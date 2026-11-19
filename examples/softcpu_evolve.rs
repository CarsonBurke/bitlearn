//! Population of soft-computer programs living on a byte stream.
//!
//! This is the emergent core at CPU scale: random founders, lives split
//! into segments, per-segment comparative selection, continuous mutation.
//! No CUDA, no curriculum, no seeds beyond random programs.
//!
//! Run: `cargo run --release --example softcpu_evolve -- <data.bin> [gens] [pop] [cuda] [out_prefix]`

use bitlearn::softcpu::{evolve, EvolveConfig, Layout, PopulationCheckpoint};
use bitlearn::tb::TbLogger;
use std::time::Instant;

fn flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let generations: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let population: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let use_cuda = args.iter().any(|s| s == "cuda");
    let prefix = args.get(5).cloned();
    let data = std::fs::read(path).expect("read data");
    let has = |f: &str| args.iter().any(|s| s == f);
    let mut layout = Layout::default();
    // Sensible defaults for our active dynamic-SIMD + study-buffer + energy-efficient
    // paradigm (all overridable via CLI flags).
    layout.hard_pc = !has("--no-hard-pc");
    layout.soft_ops = has("--soft-ops");
    layout.no_accum = has("--no-accum");
    layout.fetch_restart = has("--fetch-restart");
    layout.microsteps = flag(&args, "--microsteps", 12usize);
    layout.prog = flag(&args, "--prog-capacity", 32usize);
    layout.ram = flag(&args, "--ram", 1024usize);
    layout.lanes = flag(&args, "--lanes", 8usize);
    layout.dynamic_steps = !has("--no-dynamic-steps");
    layout.dynamic_emit = !has("--no-dynamic-emit");
    layout.study_steps = flag(&args, "--study-steps", 4096usize);
    layout.energy_cost = flag(&args, "--energy-cost", 0.00002f64);
    // `--resume <path>`: resume from a population checkpoint if the file
    // exists, else start from founders (so one command works across
    // retried attempts). The checkpoint's embedded layout wins over flags.
    let resume_path: Option<String> = args
        .iter()
        .position(|a| a == "--resume")
        .and_then(|i| args.get(i + 1).cloned());
    let resume: Option<PopulationCheckpoint> = resume_path
        .as_deref()
        .filter(|p| std::path::Path::new(p).exists())
        .map(|p| {
            let text = std::fs::read_to_string(p).expect("read resume checkpoint");
            serde_json::from_str(&text).expect("parse resume checkpoint")
        });
    if let Some(ck) = &resume {
        println!("resuming from generation {}", ck.generation);
        layout = ck.layout;
    }
    let checkpoint_every: usize = flag(&args, "--checkpoint-every", 100usize);
    let life_xor = has("--life-xor");
    let cfg = EvolveConfig {
        population,
        generations,
        segment_bytes: flag(&args, "--segment-bytes", 256usize),
        segments_per_life: flag(&args, "--segments", 4usize),
        trials: flag(&args, "--trials", 4usize),
        sigma: flag(&args, "--sigma", 0.10f32),
        mutation_rate: flag(&args, "--mutation-rate", 0.05f32),
        dup_rate: flag(&args, "--dup-rate", 0.02f32),
        del_rate: flag(&args, "--del-rate", 0.02f32),
        seed: 1,
        life_relabel: if life_xor { has("--life-relabel") } else { !has("--no-life-relabel") },
        life_complement: !has("--no-life-complement"),
        life_xor,
        islands: flag(&args, "--islands", 8usize),
        resume,
        checkpoint_every,
    };
    println!(
        "config: hard_pc={} soft_ops={} no_accum={} fetch_restart={} lanes={} dynamic_steps={} dynamic_emit={} study_steps={} energy_cost={} ram={} microsteps={} segment_bytes={} segments={} trials={} islands={} sigma={} mutation_rate={} life_relabel={} life_complement={} life_xor={}",
        layout.hard_pc, layout.soft_ops, layout.no_accum, layout.fetch_restart, layout.lanes, layout.dynamic_steps, layout.dynamic_emit, layout.study_steps, layout.energy_cost, layout.ram, layout.microsteps, cfg.segment_bytes, cfg.segments_per_life, cfg.trials, cfg.islands,
        cfg.sigma, cfg.mutation_rate, cfg.life_relabel, cfg.life_complement, cfg.life_xor
    );
    // A resumed segment restarts TB at its first generation so earlier
    // segments' samples stay visible; replayed steps replace themselves.
    let tb_start = cfg.resume.as_ref().map_or(0, |ck| ck.generation as i64);
    let mut tb = prefix
        .as_ref()
        .map(|p| TbLogger::create(format!("{p}/tb"), tb_start).expect("TensorBoard logdir"));
    let ckpt_prefix = prefix.clone();
    let mut observe = |h: &bitlearn::softcpu::GenerationStats| {
        if checkpoint_every > 0 && h.generation % checkpoint_every == 0 {
            if let Some(p) = &ckpt_prefix {
                let _ = std::fs::write(
                    format!("{p}_gen{}.json", h.generation),
                    serde_json::to_string(&h.best_genome).unwrap_or_default(),
                );
            }
        }
        if let Some(tb) = tb.as_mut() {
            let step = h.generation as i64;
            let _ = tb.add_scalar("train/mean_bpb", h.mean_bpb, step);
            let _ = tb.add_scalar("train/best_bpb", h.best_bpb, step);
            let _ = tb.add_scalar("genome/mean_prog_len", h.mean_prog_len, step);
            let _ = tb.add_scalar("heritability/rank_corr", h.rank_heritability, step);
            let _ = tb.add_scalar("heritability/expressed_frac", h.expressed_frac, step);
            let _ = tb.add_scalar(
                "heritability/offspring_median_delta",
                h.offspring_median_delta,
                step,
            );
            for (i, b) in h.best_segment_bpbs.iter().enumerate() {
                let _ = tb.add_scalar(&format!("train/best_segment{i}_bpb"), *b, step);
            }
            if (checkpoint_every > 0 && h.generation % checkpoint_every == 0)
                || (checkpoint_every == 0 && h.generation % 50 == 0)
            {
                let _ = tb.add_text("program/best", &format_program(&h.best_genome), step);
            }
            let _ = tb.flush();
        }
        if h.generation % 20 == 0 {
            println!("gen {}: mean bpb {:.4} best {:.4}", h.generation, h.mean_bpb, h.best_bpb);
        }
    };
    let pop_prefix = prefix.clone();
    let mut checkpoint = |ck: &PopulationCheckpoint| {
        if let Some(p) = &pop_prefix {
            let latest = format!("{p}_pop_latest.json");
            let tmp = format!("{latest}.tmp");
            let write = serde_json::to_string(ck).map_err(std::io::Error::other).and_then(|text| {
                use std::io::Write;
                let mut f = std::fs::File::create(&tmp)?;
                f.write_all(text.as_bytes())?;
                f.sync_all()?;
                drop(f);
                std::fs::rename(&tmp, &latest)?;
                // Make the rename itself durable.
                if let Some(dir) = std::path::Path::new(&latest).parent() {
                    std::fs::File::open(dir)?.sync_all()?;
                }
                Ok(())
            });
            if let Err(e) = write {
                eprintln!("checkpoint write to {latest} failed: {e}");
            }
        }
    };
    let t0 = Instant::now();
    let (pop, history) = if use_cuda {
        #[cfg(feature = "cuda")]
        {
            bitlearn::softcpu::cuda::evolve_cuda(
                &layout,
                &cfg,
                &data,
                &mut observe,
                &mut checkpoint,
            )
            .expect("CUDA evolve")
        }
        #[cfg(not(feature = "cuda"))]
        {
            panic!("built without cuda feature")
        }
    } else {
        evolve(&layout, &cfg, &data, &mut observe, &mut checkpoint)
    };
    for h in &history {
        if h.generation % 5 == 0 || h.generation + 1 == generations {
            println!(
                "gen {}: mean bpb {:.4} best {:.4} best-segments {:?}",
                h.generation,
                h.mean_bpb,
                h.best_bpb,
                h.best_segment_bpbs
                    .iter()
                    .map(|b| format!("{b:.2}"))
                    .collect::<Vec<_>>()
            );
        }
    }
    if let Some(prefix) = &prefix {
        // Save the final generation's actual environment-selected winner (not
        // a plain-text rescore that can pick a lucky static predictor under
        // --life-complement / --life-relabel). Fall back to rescoring only if
        // history is empty (resume already at target generation).
        let best = if let Some(last) = history.last() {
            last.best_genome.clone()
        } else {
            let life = cfg.segment_bytes * cfg.segments_per_life;
            use rayon::prelude::*;
            let scores: Vec<f64> = pop
                .par_iter()
                .map(|g| {
                    bitlearn::softcpu::segment_losses(&layout, g, &data[..life], cfg.segment_bytes)
                        .iter()
                        .sum()
                })
                .collect();
            pop[scores
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0]
                .clone()
        };
        std::fs::write(
            format!("{prefix}_best.json"),
            serde_json::to_string(&best).unwrap(),
        )
        .unwrap();
        let hist: Vec<_> = history
            .iter()
            .map(|h| {
                serde_json::json!({"generation": h.generation, "mean_bpb": h.mean_bpb,
                    "best_bpb": h.best_bpb, "best_segment_bpbs": h.best_segment_bpbs})
            })
            .collect();
        // A resumed segment's history covers only its own generations;
        // TensorBoard holds the full trajectory across segments. An empty
        // segment (resume at the target) must not clobber prior history.
        if history.is_empty() {
            println!("saved {prefix}_best.json (empty segment, history untouched)");
        } else {
            let start = history.first().map_or(0, |h| h.generation);
            let hist_name = if start == 0 {
                format!("{prefix}_history.json")
            } else {
                format!("{prefix}_history_gen{start}.json")
            };
            std::fs::write(&hist_name, serde_json::to_string(&hist).unwrap()).unwrap();
            println!("saved {prefix}_best.json and {hist_name}");
        }
    }
    println!(
        "elapsed {:.1}s ({:.2}s/gen, pop {population})",
        t0.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64() / history.len().max(1) as f64
    );
}

fn format_program(g: &bitlearn::softcpu::Genome) -> String {
    const OPS: [&str; 22] = [
        "MIX", "ADD", "SUB", "MUL", "DIV", "NEG", "ABS", "MIN", "MAX", "GT",
        "LOAD", "STORE", "ACCUM", "SUM", "PERM", "LANE", "YIELD", "READ_BUF",
        "VLOAD", "VSTORE", "VACCUM", "DOT",
    ];
    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    };
    let regs = g.init_regs.len();
    let rn = |r: usize| -> String {
        match r {
            0 => "IN".to_string(),
            1 => "PRED".to_string(),
            2 => "ERR".to_string(),
            3 => "ONE".to_string(),
            n if n >= regs => "SINK".to_string(),
            n => format!("R{n}"),
        }
    };
    let mut out = format!(
        "```\nlen={} regs={} ram={}\n",
        g.prog.len(),
        regs,
        g.init_ram.len()
    );
    for (i, ins) in g.prog.iter().enumerate() {
        let op = OPS.get(argmax(&ins.op)).copied().unwrap_or("?");
        out.push_str(&format!(
            "{i:2}: {op:<8} dst={:<4} a={:<4} b={:<4} imm={:+.2} mix={:+.2} jmp=({:+.2},{:+.2},{:+.2})\n",
            rn(argmax(&ins.dst)),
            rn(argmax(&ins.a)),
            rn(argmax(&ins.b)),
            ins.imm,
            ins.imm_mix,
            ins.jump_bias,
            ins.jump_coef,
            ins.jump_offset,
        ));
    }
    out.push_str("```");
    out
}
