//! Host-side cost split for one CUDA generation: encode vs births.
use bitlearn::rng::stream_rng;
use bitlearn::softcpu::{encode_decoded, mutated, sample_genome, Layout};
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
    println!("encode_decoded: {:.2}s ({} MB, slots {slots})", t.elapsed().as_secs_f64(), enc.len() * 4 / 1_000_000);
    let t = Instant::now();
    let children: Vec<_> = (0..4096)
        .into_par_iter()
        .map(|i| mutated(&pop[i as usize], &mut stream_rng(3, i), 0.1, 0.05))
        .collect();
    println!("births (rayon): {:.2}s", t.elapsed().as_secs_f64());
    std::hint::black_box(children.len());
}
