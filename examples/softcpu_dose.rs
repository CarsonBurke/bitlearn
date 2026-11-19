//! Birth-operator dose calibration for the hard-PC soft computer:
//! mutant neighbourhoods around the median and best of a small founder
//! sample, per candidate (sigma, rate) and for the structural operators.
//! Pick the dose from expressed/improving fractions, not by feel.
//!
//! Run: `cargo run --release --example softcpu_dose -- <data.bin>`

use bitlearn::rng::stream_rng;
use bitlearn::softcpu::{
    delete_segment, duplicate_segment, mutated, sample_genome, segment_losses, Genome, Layout,
};
use rayon::prelude::*;

fn bpb(layout: &Layout, g: &Genome, window: &[u8]) -> f64 {
    segment_losses(layout, g, window, window.len()).iter().sum::<f64>() / window.len() as f64
}

fn report(label: &str, parent_bpb: f64, deltas: &[f64]) {
    let mut s = deltas.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = deltas.len() as f64;
    let expressed = deltas.iter().filter(|d| d.abs() > 1e-9).count() as f64 / n;
    let improving = deltas.iter().filter(|&&d| d < -1e-9).count() as f64 / n;
    println!(
        "  {label:28} parent {parent_bpb:.3} expressed {expressed:.3} improving {improving:.3} best {:+.3} median {:+.3}",
        s[0],
        s[s.len() / 2]
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("data");
    let window = &data[100_000..101_024];
    let mut layout = Layout::default();
    layout.prog = 256;
    layout.hard_pc = true;
    layout.fetch_restart = args.iter().any(|s| s == "--fetch-restart");
    layout.microsteps = if let Some(i) = args.iter().position(|s| s == "--microsteps") { args[i+1].parse().unwrap() } else { 32 };
    let founders: Vec<Genome> = (0..64)
        .map(|i| sample_genome(&layout, &mut stream_rng(5, i)))
        .collect();
    let mut scored: Vec<(f64, usize)> = founders
        .par_iter()
        .enumerate()
        .map(|(i, g)| (bpb(&layout, g, window), i))
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (name, idx) in [("best founder", scored[0].1), ("median founder", scored[32].1)] {
        let parent = &founders[idx];
        let parent_bpb = bpb(&layout, parent, window);
        println!("{name} (bpb {parent_bpb:.3}, prog_len {})", parent.prog.len());
        for (sigma, rate) in [(0.05f32, 1.0f32), (0.3, 0.01), (0.1, 0.05), (0.5, 0.003), (0.1, 0.01)] {
            let deltas: Vec<f64> = (0..256)
                .into_par_iter()
                .map(|i| {
                    let child = mutated(parent, &mut stream_rng(77 ^ (sigma.to_bits() as u64), i), sigma, rate);
                    bpb(&layout, &child, window) - parent_bpb
                })
                .collect();
            report(&format!("sigma {sigma} rate {rate}"), parent_bpb, &deltas);
        }
        for dup in [true, false] {
            let deltas: Vec<f64> = (0..256)
                .into_par_iter()
                .map(|i| {
                    let mut child = parent.clone();
                    let mut rng = stream_rng(99, i);
                    if dup {
                        duplicate_segment(&mut child, &mut rng, layout.prog);
                    } else {
                        delete_segment(&mut child, &mut rng);
                    }
                    bpb(&layout, &child, window) - parent_bpb
                })
                .collect();
            report(if dup { "duplicate segment" } else { "delete segment" }, parent_bpb, &deltas);
        }
    }
}
