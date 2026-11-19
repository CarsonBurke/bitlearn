//! Evolve a pure bilinear self-routing field computer on raw UTF-8 with
//! black-box antithetic rank-ES (zero backprop, zero coded gates/layers).
//!
//! Usage:
//!   cargo run --release --example field_evolve -- <corpus> <gens> <pairs> <prefix>
//!     [--cells 32] [--steps 2] [--segment-bytes 256] [--segments 4] [--trials 4]
//!     [--sigma 0.03] [--lr 0.03] [--life-xor] [--life-relabel] [--no-life-complement]

use bitlearn::field::{
    evolve_es, segment_losses_trials, suffix_loss_after_prefix, EsConfig, FieldLayout,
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

fn diagnose(label: &str, layout: &FieldLayout, g: &bitlearn::field::FieldGenome, window: &[u8]) {
    let bpb = |bytes: &[u8]| {
        segment_losses_trials(layout, g, bytes, 1024, 4096)
            .iter()
            .sum::<f64>()
            / bytes.len() as f64
    };
    let real = bpb(window);
    let mut shuffled = window.to_vec();
    shuffled.shuffle(&mut stream_rng(7, 7));
    let shuf = bpb(&shuffled);
    let (mut inf, mut neu, mut opp, mut n) = (0.0, 0.0, 0.0, 0.0);
    for chunk in window.chunks(4096) {
        inf += suffix_loss_after_prefix(layout, g, chunk, 2048, PrefixMode::Informative);
        neu += suffix_loss_after_prefix(layout, g, chunk, 2048, PrefixMode::Neutral);
        opp += suffix_loss_after_prefix(layout, g, chunk, 2048, PrefixMode::Opposite);
        n += (chunk.len() - 2048) as f64;
    }
    println!(
        "=== {label} ===\nlife bpb {real:.4} | byte-shuffled {shuf:.4}\nsuffix bpb: informative {:.4} neutral {:.4} (gap {:+.4}) opposite {:.4} (gap {:+.4})",
        inf / n,
        neu / n,
        neu / n - inf / n,
        opp / n,
        opp / n - inf / n,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("corpus path");
    let generations: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(500);
    let pairs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);
    let prefix = args.get(4).cloned();
    let has = |f: &str| args.iter().any(|s| s == f);

    let data = std::fs::read(path).expect("read corpus");
    let layout = FieldLayout {
        n_cells: flag(&args, "--cells", 32usize),
        steps_per_bit: flag(&args, "--steps", 2usize),
    };
    let life_xor = has("--life-xor");
    let cfg = EsConfig {
        pairs,
        generations,
        segment_bytes: flag(&args, "--segment-bytes", 256usize),
        segments_per_life: flag(&args, "--segments", 4usize),
        trials: flag(&args, "--trials", 4usize),
        sigma: flag(&args, "--sigma", 0.03f32),
        lr: flag(&args, "--lr", 0.03f32),
        seed: flag(&args, "--seed", 1u64),
        life_relabel: if life_xor {
            has("--life-relabel")
        } else {
            !has("--no-life-relabel")
        },
        life_complement: !has("--no-life-complement"),
        life_xor,
    };
    println!(
        "field_evolve: cells={} steps={} pairs={} gens={} seg={}x{} trials={} sigma={} lr={} relabel={} xor={} comp={}",
        layout.n_cells, layout.steps_per_bit, cfg.pairs, cfg.generations, cfg.segment_bytes,
        cfg.segments_per_life, cfg.trials, cfg.sigma, cfg.lr, cfg.life_relabel, cfg.life_xor, cfg.life_complement
    );

    let mut tb = prefix
        .as_ref()
        .map(|p| TbLogger::create(format!("{p}/tb"), 0).expect("TB logdir"));
    let ckpt_prefix = prefix.clone();
    let t0 = Instant::now();
    let (center, hist) = evolve_es(&layout, &cfg, &data, &mut |st| {
        if let Some(tb) = tb.as_mut() {
            let step = st.generation as i64;
            let _ = tb.add_scalar("train/center_bpb", st.center_bpb, step);
            let _ = tb.add_scalar("train/mean_bpb", st.mean_bpb, step);
            let _ = tb.add_scalar("train/best_bpb", st.best_bpb, step);
            let _ = tb.flush();
        }
        if st.generation % 10 == 0 {
            println!(
                "gen {:4}: center {:.4}  mean {:.4}  best {:.4}  ({:.2}s/gen)",
                st.generation,
                st.center_bpb,
                st.mean_bpb,
                st.best_bpb,
                t0.elapsed().as_secs_f64() / (st.generation + 1) as f64,
            );
        }
        if st.generation > 0 && st.generation % 100 == 0 {
            if let Some(p) = &ckpt_prefix {
                let _ = std::fs::write(
                    format!("{p}_gen{}.json", st.generation),
                    serde_json::to_string(&st.center).unwrap_or_default(),
                );
            }
        }
    });
    if let Some(p) = &prefix {
        std::fs::write(
            format!("{p}_center.json"),
            serde_json::to_string(&center).unwrap(),
        )
        .unwrap();
    }
    println!(
        "elapsed {:.1}s ({:.2}s/gen, {} evals/gen)",
        t0.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64() / hist.len().max(1) as f64,
        2 * pairs + 1
    );

    if data.len() >= 20_032_768 {
        let raw = &data[20_000_000..20_000_000 + 32_768];
        diagnose("FIELD @20M PLAIN", &layout, &center, raw);
        let xored = xor_masked_window(99, 0, raw, 4096);
        diagnose("FIELD @20M XOR", &layout, &center, &xored);
        let relab = relabeled_window(99, 0, raw, 4096);
        diagnose("FIELD @20M 256B-RELABEL", &layout, &center, &relab);
    }
}
