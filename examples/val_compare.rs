//! Score saved genomes and the constructed references on the *same* production
//! validation split, under the production windowed protocol.
//!
//! `bitlearn eval` takes a byte offset, which makes reproducing the named val
//! split a hand calculation that is easy to get quietly wrong. This takes the
//! split from `Corpus::train_pool_and_val` — the call the evolve loop itself
//! makes — so every row here is on the axis `fitness/best_val_bpb` reports.
//!
//! Run: `cargo run --release --example val_compare -- <genome.json> ...`

use std::path::Path;

use bitlearn::config::Config;
use bitlearn::data::load_corpus;
use bitlearn::fitness::{score_genome_full, score_genome_windowed_full};
use bitlearn::genome::{cross_byte_chain_scaffold, CROSS_BYTE_CHAIN_MIN_LEN};
use rayon::prelude::*;

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = load_corpus(&cfg.data)?;
    let (_, _, val) = corpus.train_pool_and_val(cfg.train_bytes, cfg.val_bytes)?;
    let lives = val.byte_windows(cfg.train_bytes).count();
    let bytes: usize = val.byte_windows(cfg.train_bytes).map(|w| w.n_bytes()).sum();

    let mut arms: Vec<(String, Vec<f32>)> = vec![(
        "constructed cross-byte learner".into(),
        cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, 0.12),
    )];
    for path in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&path)?;
        let g: Vec<f32> = serde_json::from_str(&text)?;
        let name = Path::new(&path)
            .strip_prefix("runs")
            .unwrap_or(Path::new(&path))
            .display()
            .to_string();
        arms.push((name, g));
    }

    println!(
        "val split: {lives} lives x {} B = {bytes} B",
        cfg.train_bytes
    );
    println!(
        "{:<46} {:>5} {:>10} {:>10} {:>9} {:>9}",
        "genome", "len", "val_bpb", "val_score", "desc_bpb", "rent"
    );
    for (name, g) in &arms {
        let s = score_genome_windowed_full(
            g,
            &val,
            cfg.train_bytes,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            cfg.mem_coeff,
            cfg.efficiency_kappa,
        );
        println!(
            "{:<46} {:>5} {:>10.4} {:>10.4} {:>9.4} {:>9.4}",
            name,
            g.len(),
            s.bpb,
            s.score,
            s.description_bpb,
            s.score - s.bpb - s.description_bpb
        );
    }

    // The pooled row above is the champion/early-stop axis. Selection never
    // sees it: it ranks on *one* rotating window, so what decides whether a
    // lineage survives is the per-window duel, not the average.
    if arms.len() < 2 {
        return Ok(());
    }
    let per_window = |g: &[f32]| -> Vec<f64> {
        val.byte_windows(cfg.train_bytes)
            .collect::<Vec<_>>()
            .par_iter()
            .map(|w| {
                score_genome_full(
                    g,
                    w,
                    cfg.ops_per_step,
                    cfg.eps,
                    cfg.hard_ops_budget,
                    cfg.mem_coeff,
                    cfg.efficiency_kappa,
                )
                .score
            })
            .collect()
    };
    let base = per_window(&arms[0].1);
    println!("\nper-window charged-score duel vs {}", arms[0].0);
    println!(
        "{:<46} {:>9} {:>9} {:>9} {:>7}",
        "challenger", "mean_d", "sd_d", "worst_d", "win%"
    );
    for (name, g) in arms.iter().skip(1) {
        let d: Vec<f64> = per_window(g)
            .iter()
            .zip(&base)
            .map(|(c, b)| c - b)
            .collect();
        let n = d.len() as f64;
        let mean = d.iter().sum::<f64>() / n;
        let sd = (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        // Fraction of windows on which the *first* arm is ranked ahead.
        let wins = d.iter().filter(|&&x| x > 0.0).count() as f64 / n;
        let worst = d.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "{name:<46} {mean:>9.4} {sd:>9.4} {worst:>9.4} {:>6.1}%",
            100.0 * wins
        );
    }
    Ok(())
}
