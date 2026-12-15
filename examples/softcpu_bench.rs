//! Host-side cost split for CUDA (encode vs births) + CPU `segment_losses_trials` benchmark.
use bitlearn::rng::stream_rng;
use bitlearn::softcpu::{encode_decoded, mutated, sample_genome, segment_losses_trials, Layout};
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let mut layout = Layout::default();
    layout.prog = 256;
    layout.hard_pc = true;
    let pop: Vec<_> = (0..4096)
        .map(|i| sample_genome(&layout, &mut stream_rng(1, i)))
        .collect();
    let t = Instant::now();
    let (enc, _, _, slots) = encode_decoded(&layout, &pop);
    println!("encode_decoded (4096): {:.3}s ({} MB, slots {slots})", t.elapsed().as_secs_f64(), enc.len() * 4 / 1_000_000);
    let t = Instant::now();
    let children: Vec<_> = (0..4096)
        .into_par_iter()
        .map(|i| mutated(&pop[i as usize], &mut stream_rng(3, i), 0.1, 0.05))
        .collect();
    println!("births (4096, rayon): {:.3}s", t.elapsed().as_secs_f64());
    std::hint::black_box(children.len());

    // CPU scoring benchmark: pop=256, 1024B window (4x256B), hard_pc+hard_ops (scalar vs SIMD).
    let bytes: Vec<u8> = (0..1024u32).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    for &(label, prog, ram, microsteps, lanes) in &[
        ("p16 r32 ms6 w1", 16usize, 32usize, 6usize, 1usize),
        ("p16 r64 ms8 w4", 16usize, 64usize, 8usize, 4usize),
        ("p32 r128 ms16 w1", 32usize, 128usize, 16usize, 1usize),
    ] {
        let l = Layout {
            regs: 12,
            ram,
            prog,
            microsteps,
            hard_pc: true,
            fetch_restart: false,
            soft_ops: false,
            no_accum: false,
            lanes,
            dynamic_steps: false,
            study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
        };
        let p: Vec<_> = (0..256)
            .map(|i| {
                let mut g = sample_genome(&l, &mut stream_rng(7, i));
                while g.prog.len() < prog {
                    g.prog.push(g.prog[g.prog.len() % 4].clone());
                }
                g
            })
            .collect();
        let t = Instant::now();
        let total: f64 = p
            .par_iter()
            .map(|g| segment_losses_trials(&l, g, &bytes, 256, 512).iter().sum::<f64>())
            .sum();
        let dt = t.elapsed().as_secs_f64();
        let ms_total = 256.0 * 1024.0 * 8.0 * microsteps as f64;
        println!(
            "cpu hard_ops {label:14} (pop=256, 1KiB): {:.3}s ({:.1} M-microsteps/s, checksum {:.2})",
            dt,
            ms_total / dt / 1e6,
            total
        );
    }
}
