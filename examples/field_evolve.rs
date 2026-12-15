//! Evolve a pure bilinear self-routing field computer on raw UTF-8 using
//! genuine multi-island biological population evolution (zero backprop, zero
//! Adam/optimizers, zero coded gates/layers).
//!
//! Usage:
//!   cargo run --release --example field_evolve -- <corpus> <gens> <pop> [prefix]
//!     [--cells 32] [--steps 2] [--islands 8] [--segment-bytes 256] [--segments 4]
//!     [--trials 4] [--crossover-p 0.25] [--resume <genome.json>]
//!     [--life-xor] [--life-relabel] [--no-life-complement]

use bitlearn::field::{
    evolve_pop, segment_losses_trials, suffix_loss_after_prefix, FieldGenome, FieldLayout,
    PopConfig,
};
use bitlearn::rng::stream_rng;
use bitlearn::softcpu::{relabeled_window, xor_masked_window, PrefixMode};
use bitlearn::tb::TbLogger;
use rand::seq::SliceRandom;
use std::time::Instant;

fn flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn flag_str(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn diagnose(label: &str, layout: &FieldLayout, g: &FieldGenome, window: &[u8]) {
    let bpb = |bytes: &[u8]| {
        segment_losses_trials(layout, g, bytes, 1024, 4096)
            .iter()
            .sum::<f64>()
            / bytes.len() as f64
    };
    let real = bpb(window);
    // Shuffle strictly WITHIN each 4096-byte life so per-life XOR masks and
    // 256B permutations keep their exact unigram distribution.
    let mut shuffled = window.to_vec();
    let mut shuf_rng = stream_rng(7, 7);
    for life in shuffled.chunks_mut(4096) {
        life.shuffle(&mut shuf_rng);
    }
    let shuf = bpb(&shuffled);
    let (mut inf, mut neu, mut opp, mut n) = (0.0, 0.0, 0.0, 0.0);
    for chunk in window.chunks(4096) {
        if chunk.len() <= 2048 {
            continue;
        }
        inf += suffix_loss_after_prefix(layout, g, chunk, 2048, PrefixMode::Informative);
        neu += suffix_loss_after_prefix(layout, g, chunk, 2048, PrefixMode::Neutral);
        opp += suffix_loss_after_prefix(layout, g, chunk, 2048, PrefixMode::Opposite);
        n += (chunk.len() - 2048) as f64;
    }
    println!(
        "=== {label} ===\nlife bpb {real:.4} | byte-shuffled(in-life) {shuf:.4}\nsuffix bpb: informative {:.4} neutral {:.4} (gap {:+.4}) opposite {:.4} (gap {:+.4})",
        inf / n.max(1.0),
        neu / n.max(1.0),
        neu / n.max(1.0) - inf / n.max(1.0),
        opp / n.max(1.0),
        opp / n.max(1.0) - inf / n.max(1.0),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("corpus path");
    let generations: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let pop_size: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(256);
    let prefix = args
        .get(4)
        .filter(|s| !s.starts_with("--"))
        .cloned();
    let has = |f: &str| args.iter().any(|s| s == f);

    let data = std::fs::read(path).expect("read corpus");
    // Strictly disjoint splits:
    // - train: [0 .. 20_000_000)
    // - final untouched test: [20_000_000 .. 20_032_768)
    // - periodic val-champion check: [20_032_768 .. 20_049_152)
    let train_data = if data.len() > 20_000_000 {
        &data[..20_000_000]
    } else {
        &data[..]
    };
    let val_slice: Option<&[u8]> = if data.len() >= 20_049_152 {
        Some(&data[20_032_768..20_049_152])
    } else {
        None
    };
    let val_relab: Option<Vec<u8>> = val_slice.map(|v| relabeled_window(77, 0, v, 4096));
    let val_xor: Option<Vec<u8>> = val_slice.map(|v| xor_masked_window(77, 0, v, 4096));
    let layout = FieldLayout {
        n_cells: flag(&args, "--cells", 256usize),
        n_particles: flag(&args, "--particles", 4usize),
        steps_per_bit: flag(&args, "--steps", 2usize),
    };
    let life_xor = has("--life-xor");
    let cfg = PopConfig {
        pop_size,
        islands: flag(&args, "--islands", 8usize),
        generations,
        segment_bytes: flag(&args, "--segment-bytes", 256usize),
        segments_per_life: flag(&args, "--segments", 4usize),
        trials: flag(&args, "--trials", 4usize),
        select_frac: flag(&args, "--select-frac", 0.25f64),
        select_rank_temp: flag(&args, "--select-rank-temp", 0.15f64),
        explore_frac: flag(&args, "--explore-frac", 0.05f64),
        crossover_p: flag(&args, "--crossover-p", 0.25f64),
        migrate_every: flag(&args, "--migrate-every", 25usize),
        seed: flag(&args, "--seed", 1u64),
        life_relabel: if life_xor {
            has("--life-relabel")
        } else {
            !has("--no-life-relabel")
        },
        life_complement: !has("--no-life-complement"),
        life_xor,
    };
    let resume_seed: Option<FieldGenome> = flag_str(&args, "--resume").map(|p| {
        let s = std::fs::read_to_string(&p).expect("read resume genome");
        serde_json::from_str(&s).expect("parse resume genome")
    });
    println!(
        "field_evolve (particle bio pop): cells={} particles={} steps={} pop={} islands={} gens={} seg={}x{} trials={} xover={} relabel={} xor={} comp={} resume={}",
        layout.n_cells, layout.n_particles, layout.steps_per_bit, cfg.pop_size, cfg.islands, cfg.generations,
        cfg.segment_bytes, cfg.segments_per_life, cfg.trials, cfg.crossover_p,
        cfg.life_relabel, cfg.life_xor, cfg.life_complement, resume_seed.is_some()
    );

    let mut tb = prefix
        .as_ref()
        .map(|p| TbLogger::create(format!("{p}/tb"), 0).expect("TB logdir"));
    let ckpt_prefix = prefix.clone();
    let mut val_best_bpb = f64::INFINITY;
    let mut val_best_genome: Option<FieldGenome> = None;
    let t0 = Instant::now();
    let (last_best, hist) = evolve_pop(&layout, &cfg, train_data, resume_seed.as_ref(), &mut |st| {
        if let Some(tb) = tb.as_mut() {
            let step = st.generation as i64;
            let _ = tb.add_scalar("train/best_bpb", st.best_bpb, step);
            let _ = tb.add_scalar("train/median_bpb", st.median_bpb, step);
            let _ = tb.add_scalar("train/mean_bpb", st.mean_bpb, step);
            let _ = tb.add_scalar("genome/mean_rules", st.mean_rules, step);
            let _ = tb.add_scalar("genome/best_rules", st.best_rules as f64, step);
            let _ = tb.flush();
        }
        if st.generation % 25 == 0 {
            if let (Some(vp), Some(vx), Some(vr)) = (val_slice, val_xor.as_deref(), val_relab.as_deref()) {
                let eval = |bytes: &[u8]| {
                    segment_losses_trials(&layout, &st.best, bytes, 1024, 4096)
                        .iter()
                        .sum::<f64>()
                        / bytes.len() as f64
                };
                let bp = eval(vp);
                let bx = eval(vx);
                let br = eval(vr);
                let key = if cfg.life_relabel && cfg.life_xor {
                    0.5 * (bx + br)
                } else if cfg.life_relabel {
                    br
                } else if cfg.life_xor {
                    bx
                } else {
                    bp
                };
                if key < val_best_bpb {
                    val_best_bpb = key;
                    val_best_genome = Some(st.best.clone());
                }
                if let Some(tb) = tb.as_mut() {
                    let step = st.generation as i64;
                    let _ = tb.add_scalar("val/plain_bpb", bp, step);
                    let _ = tb.add_scalar("val/xor_bpb", bx, step);
                    let _ = tb.add_scalar("val/relabel_bpb", br, step);
                    let _ = tb.flush();
                }
            }
        }
        if st.generation % 10 == 0 {
            println!(
                "gen {:4}: best {:.4}  med {:.4}  mean {:.4}  rules {:.2}(best:{})  val_best {:.4}  ({:.2}s/gen)",
                st.generation,
                st.best_bpb,
                st.median_bpb,
                st.mean_bpb,
                st.mean_rules,
                st.best_rules,
                if val_best_bpb.is_finite() { val_best_bpb } else { 0.0 },
                t0.elapsed().as_secs_f64() / (st.generation + 1) as f64,
            );
        }
        if st.generation > 0 && st.generation % 100 == 0 {
            if let Some(p) = &ckpt_prefix {
                let g_save = val_best_genome.as_ref().unwrap_or(&st.best);
                let _ = std::fs::write(
                    format!("{p}_gen{}.json", st.generation),
                    serde_json::to_string(g_save).unwrap_or_default(),
                );
            }
        }
    });
    let best = val_best_genome.unwrap_or(last_best);
    if let Some(p) = &prefix {
        std::fs::write(
            format!("{p}_best.json"),
            serde_json::to_string(&best).unwrap(),
        )
        .unwrap();
    }
    println!(
        "elapsed {:.1}s ({:.2}s/gen, {} evals/gen)",
        t0.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64() / hist.len().max(1) as f64,
        cfg.pop_size
    );

    if data.len() >= 20_032_768 {
        let raw = &data[20_000_000..20_000_000 + 32_768];
        diagnose("FIELD @20M PLAIN", &layout, &best, raw);
        let xored = xor_masked_window(99, 0, raw, 4096);
        diagnose("FIELD @20M XOR", &layout, &best, &xored);
        let relab = relabeled_window(99, 0, raw, 4096);
        diagnose("FIELD @20M 256B-RELABEL", &layout, &best, &relab);
    }
}
