//! Throughput: CUDA/CPU eval at full-run-like scale (for before/after perf checks).

use std::time::Instant;

use bitlearn::config::{Config, Device};
use bitlearn::data::CpStream;
use bitlearn::eval::{evaluate_pop, evaluate_pop_cpu};
use bitlearn::genome::init_population;
use bitlearn::rng::stream_rng;

fn cfg(pop: usize, n: usize, n_max: usize, hard: usize, device: Device) -> Config {
    Config {
        n_init: n,
        n_min: n.min(1024),
        n_max,
        pop,
        ops_per_bit: 0,
        hard_ops_budget: hard,
        device,
        parallel: true,
        analytics_every: 0,
        ..Config::default()
    }
}

fn time_cuda(
    label: &str,
    genomes: &[Vec<f32>],
    stream: &bitlearn::data::CpSlice<'_>,
    c: &Config,
    trials: usize,
) {
    // warmup
    let _ = evaluate_pop(genomes, stream, c);
    let mut ms = Vec::new();
    for _ in 0..trials {
        let t0 = Instant::now();
        let scores = evaluate_pop(genomes, stream, c).expect("cuda eval");
        let dt = t0.elapsed();
        ms.push(dt.as_secs_f64() * 1000.0);
        let _ = scores[0].bpb;
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    println!(
        "{label}: trials={} min={:.1} med={:.1} mean={:.1} max={:.1} ms  (pop={} n≈{} n_max={} hard_ops={} cps={})",
        trials,
        ms[0],
        ms[ms.len() / 2],
        mean,
        ms[ms.len() - 1],
        genomes.len(),
        genomes[0].len(),
        c.n_max,
        c.hard_ops_budget,
        stream.n_cp,
    );
}

fn main() {
    let hard = 4_194_304usize;
    // ~train_bytes 4096 ASCII codepoints
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(100);
    let stream = CpStream::from_str(&text);
    let train_cps = 4096.min(stream.n_cp());
    let sl = stream.slice(0, train_cps);

    println!("=== bitlearn eval throughput (post-perf) ===");
    println!("stream_cps={train_cps} hard_ops={hard}");

    // Shipped early-gen shape: L = n_min = 1024 (an absolute address names any
    // cell in `ADDR_ABS_WINDOW`, so `Config::validate` rejects shorter tapes),
    // pop=16384.
    for &(pop, n, n_max, label) in &[
        (1024usize, 1024usize, 8192usize, "small_smoke"),
        (4096, 1024, 8192, "mid_4k"),
        (16384, 1024, 8192, "full_cp2_like_n8192"),
        (16384, 1024, 16384, "full_n16384_pad"),
    ] {
        let mut rng = stream_rng(1, 0);
        let genomes = init_population(&mut rng, pop, n, 0.5, 6);
        let c = cfg(pop, n, n_max, hard, Device::Cuda);
        c.validate().unwrap();
        match evaluate_pop(&genomes, &sl, &c) {
            Ok(_) => time_cuda(label, &genomes, &sl, &c, 3),
            Err(e) => println!("{label}: CUDA fail {e}"),
        }
    }

    // CPU single-agent val-like: one genome, 4M ops, longer stream
    let mut rng = stream_rng(2, 0);
    let g = init_population(&mut rng, 1, 1024, 1.0, 6);
    let val_cps = 16384.min(stream.n_cp());
    // extend stream for val length
    let long = CpStream::from_str(&"abcdefghij".repeat(2000));
    let val = long.slice(0, 16384.min(long.n_cp()));
    let cpu_cfg = cfg(1, 1024, 16384, hard, Device::Cpu);
    let t0 = Instant::now();
    let s = evaluate_pop_cpu(&g, &val, &cpu_cfg);
    let dt = t0.elapsed();
    println!(
        "CPU_val_like: 1 genome L={} cps={} hard={} time={:.1} ms bpb={:.4}",
        g[0].len(),
        val.n_cp,
        hard,
        dt.as_secs_f64() * 1000.0,
        s[0].bpb
    );

    // Longer genomes (mean L growth later in run)
    let mut rng = stream_rng(3, 0);
    let mut long_g = init_population(&mut rng, 4096, 2048, 0.3, 4);
    // pad some to larger L
    for (i, g) in long_g.iter_mut().enumerate() {
        if i % 3 == 0 {
            g.resize(4096, 0.5);
        }
    }
    let c = cfg(4096, 2048, 16384, hard, Device::Cuda);
    match evaluate_pop(&long_g, &sl, &c) {
        Ok(_) => time_cuda("mid_4k_Lmix_2k-4k", &long_g, &sl, &c, 2),
        Err(e) => println!("long genomes: {e}"),
    }

    let _ = val_cps;
}
