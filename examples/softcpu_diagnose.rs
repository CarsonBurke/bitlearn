//! Diagnose a saved softcpu genome: life bpb, byte-shuffled control, and
//! informative/neutral/opposite prefix suffix losses (what experience put
//! into state during a life).
//!
//! Run: `cargo run --release --example softcpu_diagnose -- <genome.json> <data.bin>`

use bitlearn::rng::stream_rng;
use bitlearn::softcpu::{
    relabeled_window, suffix_loss_after_prefix, Genome, Layout, PrefixMode,
};
use rand::seq::SliceRandom;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let genome: Genome =
        serde_json::from_slice(&std::fs::read(&args[1]).expect("read genome")).expect("genome json");
    let data = std::fs::read(&args[2]).expect("read data");
    let mut layout = Layout::default();
    layout.regs = genome.init_regs.len();
    layout.ram = genome.init_ram.len();
    layout.prog = genome.prog.len().max(layout.prog);
    layout.hard_pc = args.iter().any(|s| s == "--hard-pc");
    layout.soft_ops = args.iter().any(|s| s == "--soft-ops");
    layout.no_accum = args.iter().any(|s| s == "--no-accum");
    layout.fetch_restart = args.iter().any(|s| s == "--fetch-restart");
    let life_relabel = args.iter().any(|s| s == "--life-relabel");
    let life_xor = args.iter().any(|s| s == "--life-xor");
    if let Some(i) = args.iter().position(|s| s == "--microsteps") {
        layout.microsteps = args[i + 1].parse().expect("microsteps");
    }
    if let Some(i) = args.iter().position(|s| s == "--lanes") {
        layout.lanes = args[i + 1].parse().expect("lanes");
    }
    layout.dynamic_steps = args.iter().any(|s| s == "--dynamic-steps");
    layout.dynamic_emit = args.iter().any(|s| s == "--dynamic-emit");
    if let Some(i) = args.iter().position(|s| s == "--study-steps") {
        layout.study_steps = args[i + 1].parse().expect("study_steps");
    }
    let raw = &data[20_000_000..20_000_000 + 32_768];
    let transformed;
    let window: &[u8] = if life_relabel {
        transformed = relabeled_window(99, 0, raw, 4096);
        &transformed
    } else if life_xor {
        transformed = bitlearn::softcpu::xor_masked_window(99, 0, raw, 4096);
        &transformed
    } else {
        raw
    };
    let bpb = |bytes: &[u8]| {
        let seg = 1024usize;
        let life = 4096usize;
        let n_lives = bytes.len() / life;
        let scored = if layout.study_steps > 0 {
            n_lives * (life - seg)
        } else {
            bytes.len()
        };
        bitlearn::softcpu::segment_losses_trials(&layout, &genome, bytes, seg, life)
            .iter()
            .sum::<f64>()
            / scored as f64
    };
    let real = bpb(window);
    let mut shuffled = window.to_vec();
    shuffled.shuffle(&mut stream_rng(7, 7));
    let (mut inf, mut neu, mut opp, mut n) = (0.0, 0.0, 0.0, 0.0);
    for chunk in window.chunks(4096) {
        inf += suffix_loss_after_prefix(&layout, &genome, chunk, 2048, PrefixMode::Informative);
        neu += suffix_loss_after_prefix(&layout, &genome, chunk, 2048, PrefixMode::Neutral);
        opp += suffix_loss_after_prefix(&layout, &genome, chunk, 2048, PrefixMode::Opposite);
        n += (chunk.len() - 2048) as f64;
    }
    println!("life bpb {real:.4} | byte-shuffled {:.4}", bpb(&shuffled));
    println!(
        "suffix bpb: informative {:.4} neutral {:.4} (gap {:+.4}) opposite {:.4} (gap {:+.4})",
        inf / n,
        neu / n,
        neu / n - inf / n,
        opp / n,
        opp / n - inf / n,
    );
}
