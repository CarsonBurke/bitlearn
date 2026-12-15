//! Decisive checkpoint evaluation (red-team design): saved checkpoints
//! scored on windows no training cursor ever reached, with order
//! controls (global byte shuffle, 8-byte and 1024-byte block shuffles)
//! that separate cross-byte conditioning from local-frequency adaptation.
//! Plus matched-RMS mutant neighbourhoods around final champions to
//! separate sparsity from total mutation dose. Results go to TensorBoard
//! (scalars + text), not files.
//!
//! Run: `cargo run --release --example softcpu_checkpoint_eval -- <data.bin> <tb_logdir> \
//!        [--microsteps N] label=path@step ...` (hard-PC; microsteps default 4)

use bitlearn::rng::stream_rng;
use bitlearn::softcpu::{mutated, segment_losses, Genome, Layout};
use bitlearn::tb::TbLogger;
use rand::seq::SliceRandom;
use rayon::prelude::*;
use std::fmt::Write as _;

fn bpb(layout: &Layout, g: &Genome, bytes: &[u8]) -> f64 {
    segment_losses(layout, g, bytes, bytes.len()).iter().sum::<f64>() / bytes.len() as f64
}

fn block_shuffle(bytes: &[u8], block: usize, seed: u64) -> Vec<u8> {
    let mut blocks: Vec<&[u8]> = bytes.chunks(block).collect();
    blocks.shuffle(&mut stream_rng(0xB10C, seed));
    blocks.concat()
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("data");
    let mut tb = TbLogger::create(&args[2], 0).expect("tb logdir");
    let mut layout = Layout::default();
    layout.hard_pc = true;
    layout.fetch_restart = args.iter().any(|s| s == "--fetch-restart");
    layout.microsteps = args
        .iter()
        .position(|a| a == "--microsteps")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    layout.prog = 256;

    let windows: Vec<&[u8]> = (0..8)
        .map(|w| &data[20_000_000 + w * 1_000_000..20_000_000 + w * 1_000_000 + 8192])
        .collect();
    let controls: Vec<Vec<Vec<u8>>> = windows
        .iter()
        .enumerate()
        .map(|(w, win)| {
            vec![
                win.to_vec(),
                block_shuffle(win, 1, w as u64),
                block_shuffle(win, 8, 100 + w as u64),
                block_shuffle(win, 1024, 200 + w as u64),
            ]
        })
        .collect();
    const CONTROL_NAMES: [&str; 4] = ["real", "shuffle1", "block8", "block1024"];

    let mut summary = String::from("## Checkpoint evaluation (unexposed windows @20MB+, 8×8KiB)\n\n| checkpoint | real | shuffle1 gap | block8 gap | block1024 gap |\n|---|---|---|---|---|\n");
    let specs: Vec<&String> = args[3..]
        .iter()
        .filter(|a| a.contains('='))
        .collect();
    let mut champions: Vec<(String, Genome)> = Vec::new();
    for spec in specs {
        let (label, rest) = spec.split_once('=').unwrap();
        let (path, step) = rest.rsplit_once('@').unwrap();
        let step: i64 = step.parse().unwrap();
        let genome: Genome =
            serde_json::from_slice(&std::fs::read(path).expect("genome")).expect("parse");
        let mut means = [0.0f64; 4];
        for (ci, name) in CONTROL_NAMES.iter().enumerate() {
            let scores: Vec<f64> = controls
                .par_iter()
                .map(|c| bpb(&layout, &genome, &c[ci]))
                .collect();
            means[ci] = mean(&scores);
            tb.add_scalar(&format!("eval/{label}/{name}_bpb"), means[ci], step)
                .unwrap();
        }
        let _ = writeln!(
            summary,
            "| {label} | {:.4} | {:+.4} | {:+.4} | {:+.4} |",
            means[0],
            means[1] - means[0],
            means[2] - means[0],
            means[3] - means[0]
        );
        println!("{label}: real {:.4} gaps {:+.4} {:+.4} {:+.4}", means[0], means[1] - means[0], means[2] - means[0], means[3] - means[0]);
        if label.ends_with("best") {
            champions.push((label.to_string(), genome));
        }
    }

    // Matched-RMS dose neighbourhoods around final champions.
    let _ = writeln!(summary, "\n## Matched-RMS dose neighbourhoods (256 children, paired 2×4KiB unexposed)\n\n| parent | dose | expressed | q10 Δ | median Δ | q90 Δ |\n|---|---|---|---|---|---|");
    let dose_windows: Vec<u8> = windows[..2].concat();
    for (label, parent) in &champions {
        let parent_bpb = bpb(&layout, parent, &dose_windows);
        for (sigma, rate) in [(0.05f32, 1.0f32), (0.1, 0.05), (0.22, 0.05), (0.022, 1.0)] {
            let mut deltas: Vec<f64> = (0..256)
                .into_par_iter()
                .map(|i| {
                    let child = mutated(parent, &mut stream_rng(0xD05E ^ sigma.to_bits() as u64, i), sigma, rate);
                    bpb(&layout, &child, &dose_windows) - parent_bpb
                })
                .collect();
            deltas.sort_by(|a, b| a.total_cmp(b));
            let expressed =
                deltas.iter().filter(|d| d.abs() > 1e-9).count() as f64 / deltas.len() as f64;
            let _ = writeln!(
                summary,
                "| {label} | σ{sigma}@rate{rate} | {expressed:.3} | {:+.4} | {:+.4} | {:+.4} |",
                deltas[deltas.len() / 10],
                deltas[deltas.len() / 2],
                deltas[deltas.len() * 9 / 10]
            );
            println!("{label} σ{sigma}@{rate}: expressed {expressed:.3} median {:+.4}", deltas[deltas.len() / 2]);
        }
    }
    tb.add_text("checkpoint_eval/summary", &summary, 0).unwrap();
    tb.flush().unwrap();
    print!("{summary}");
}
