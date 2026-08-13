//! Throughput: CUDA/CPU eval at full-run-like scale (for before/after perf checks).

use std::time::Instant;

use bitlearn::config::{Config, Device};
use bitlearn::data::{BitSlice, ByteStream};
use bitlearn::eval::{evaluate_pop, evaluate_pop_cpu, evaluate_pop_cross_byte_l1};
use bitlearn::genome::{
    cross_byte_chain_scaffold, init_population, init_population_with_chain_shares,
    CROSS_BYTE_CHAIN_MIN_LEN,
};
use bitlearn::rng::stream_rng;

fn cfg(pop: usize, n: usize, n_max: usize, hard: usize, device: Device) -> Config {
    Config {
        n_init: n,
        n_min: n.min(1024),
        n_max,
        pop,
        ops_per_step: 0,
        hard_ops_budget: hard,
        device,
        parallel: true,
        analytics_every: 0,
        chain_low5_seed_share: 0.0,
        ..Config::default()
    }
}

fn time_cuda(label: &str, genomes: &[Vec<f32>], stream: &BitSlice<'_>, c: &Config, trials: usize) {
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
    // Wall-clock alone cannot separate "fewer steps" from "fewer ops per step":
    // an organism that halts early spends less than its share, so timing has to
    // be read next to what the population actually executed.
    let scores = evaluate_pop(genomes, stream, c).expect("cuda eval");
    let n = scores.len().max(1) as f64;
    let (ex, gr) = (
        scores.iter().map(|s| s.ops_executed as f64).sum::<f64>() / n,
        scores.iter().map(|s| s.ops_granted as f64).sum::<f64>() / n,
    );
    println!(
        "{label}: trials={} min={:.1} med={:.1} mean={:.1} max={:.1} ms  ops_exec={:.0} granted={:.0} spend={:.1}%  (pop={} n≈{} n_max={} hard_ops={} bytes={} bits={})",
        trials,
        ms[0],
        ms[ms.len() / 2],
        mean,
        ms[ms.len() - 1],
        ex,
        gr,
        100.0 * ex / gr.max(1.0),
        genomes.len(),
        genomes[0].len(),
        c.n_max,
        c.hard_ops_budget,
        stream.n_bytes(),
        stream.n_bits(),
    );
}

fn main() {
    let focused = std::env::args().any(|arg| arg == "--focused");
    let hard = 4_194_304usize;
    // The shipped `train_bytes`. Work in bytes rather than codepoints: a step
    // costs the same whatever character it lands in the middle of.
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(100);
    let stream = ByteStream::from_str(&text);
    let whole = stream.slice(0, stream.n_cp());
    let sl = whole.sub(0, 4096);

    println!("=== bitlearn eval throughput (post-perf) ===");
    println!(
        "stream_bytes={} stream_bits={} hard_ops={hard}",
        sl.n_bytes(),
        sl.n_bits()
    );

    // Shipped early-gen shape: L = n_min = 1024 (an absolute address names any
    // cell in `ADDR_ABS_WINDOW`, so `Config::validate` rejects shorter tapes),
    // pop=16384.
    let population_shapes: &[(usize, usize, usize, &str)] = if focused {
        &[(16384, 1024, 8192, "full_cp2_like_n8192")]
    } else {
        &[
            (1024usize, 1024usize, 8192usize, "small_smoke"),
            (4096, 1024, 8192, "mid_4k"),
            (16384, 1024, 8192, "full_cp2_like_n8192"),
            (16384, 1024, 16384, "full_n16384_pad"),
        ]
    };
    for &(pop, n, n_max, label) in population_shapes {
        let mut rng = stream_rng(1, 0);
        let genomes = init_population(&mut rng, pop, n, 0.5, 0.0, 6);
        let c = cfg(pop, n, n_max, hard, Device::Cuda);
        c.validate().unwrap();
        match evaluate_pop(&genomes, &sl, &c) {
            Ok(_) => time_cuda(label, &genomes, &sl, &c, 3),
            Err(e) => println!("{label}: CUDA fail {e}"),
        }
    }

    // CPU single-agent val-like: one genome, 4M ops, longer stream
    let mut rng = stream_rng(2, 0);
    let g = init_population(&mut rng, 1, 1024, 1.0, 0.0, 6);
    // extend stream for val length
    let long = ByteStream::from_str(&"abcdefghij".repeat(2000));
    let long_whole = long.slice(0, long.n_cp());
    let val = long_whole.sub(0, 16384);
    let cpu_cfg = cfg(1, 1024, 16384, hard, Device::Cpu);
    let t0 = Instant::now();
    let s = evaluate_pop_cpu(&g, &val, &cpu_cfg);
    let dt = t0.elapsed();
    println!(
        "CPU_val_like: 1 genome L={} bytes={} hard={} time={:.1} ms bpb={:.4}",
        g[0].len(),
        val.n_bytes(),
        hard,
        dt.as_secs_f64() * 1000.0,
        s[0].bpb
    );

    // Emission width is the dominant throughput term on the raw bit substrate,
    // and it is the *organism's* choice, not a knob: a life takes
    // `ceil(n_bits / m)` steps, so a population that has found byte alignment
    // evaluates ~8x faster than one still emitting a bit at a time. Wall-clock
    // per generation therefore moves with what evolution is doing, which no
    // fixed s/gen estimate can capture. Sweep it so the run planner has both
    // ends of the range.
    println!("\n--- emission width sweep (pop=16384, L=1024, n_max=8192) ---");
    let emission_widths: &[usize] = if focused {
        &[1, 8]
    } else {
        &[1, 2, 4, 8, 16, 168]
    };
    for &m in emission_widths {
        let mut rng = stream_rng(4, 0);
        let mut genomes = init_population(&mut rng, 16384, 1024, 0.5, 0.0, 6);
        for g in genomes.iter_mut() {
            g[bitlearn::config::K_OUT_IDX] =
                bitlearn::config::encode_width(m, bitlearn::config::MOTOR_BITS_MAX);
        }
        let c = cfg(16384, 1024, 8192, hard, Device::Cuda);
        match evaluate_pop(&genomes, &sl, &c) {
            Ok(_) => time_cuda(&format!("emit_{m:>3}b"), &genomes, &sl, &c, 3),
            Err(e) => println!("emit_{m}b: CUDA fail {e}"),
        }
        // `ops_executed` is a *charged* cost, and `BlockMac` is the one op whose
        // charge is nothing like its wall-clock: charged 64 units
        // (k^3/GEMM_EFFICIENCY, a tensor-core assumption), but `exec_block_mac`
        // is a scalar k^3 triple loop over 3 KiB of per-thread tile arrays that
        // spills to local memory. So MAC density has to be ruled in or out
        // before any timing here is read as an ops story. On this random
        // population it reads 0.0 at every width — the m=8/16 excess below is
        // *not* BlockMac.
        let share = bitlearn::chem::ops_per_step(c.ops_per_step, c.hard_ops_budget, sl.n_bits());
        let (mut fires, mut ops) = (0u64, 0u64);
        for g in genomes.iter().take(256) {
            let p = bitlearn::chem::profile_dynamic(g, &sl, share);
            fires += p.block_mac_optimal_fires + p.block_mac_suboptimal_fires;
            ops += p.dynamic_cost.iter().sum::<u64>();
        }
        println!(
            "           mac_fires/agent={:.1} mac_cost_share={:.3} (256-agent CPU probe)",
            fires as f64 / 256.0,
            if ops == 0 {
                0.0
            } else {
                fires as f64 * 64.0 / ops as f64
            }
        );
    }

    // Longer genomes (mean L growth later in run)
    let mut rng = stream_rng(3, 0);
    let mut long_g = init_population(&mut rng, 4096, 2048, 0.3, 0.0, 4);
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

    println!("\n--- constructed cross-byte and ragged-cohort paths ---");
    let low5 = (0..1024)
        .map(|_| cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, 0.12))
        .collect::<Vec<_>>();
    let low5_cfg = cfg(1024, 1024, 16_384, hard, Device::Cuda);
    match evaluate_pop(&low5, &sl, &low5_cfg) {
        Ok(_) => time_cuda("low5_pure_1k", &low5, &sl, &low5_cfg, 2),
        Err(e) => println!("low5 pure: {e}"),
    }

    let mut rng = stream_rng(5, 0);
    let ragged = init_population_with_chain_shares(&mut rng, 4096, 1024, 0.5, 0.5, 0.0, 0.05, 6);
    let ragged_cfg = cfg(4096, 1024, 16_384, hard, Device::Cuda);
    match evaluate_pop(&ragged, &sl, &ragged_cfg) {
        Ok(_) => time_cuda("shipping_ragged_4k", &ragged, &sl, &ragged_cfg, 2),
        Err(e) => println!("shipping ragged: {e}"),
    }

    if !focused {
        let causal_stream = sl.sub(0, 1024);
        let causal_pop = &low5[..512];
        let t0 = Instant::now();
        match evaluate_pop_cross_byte_l1(causal_pop, &causal_stream, &low5_cfg) {
            Ok(l1) => println!(
                "causal_pair_low5: pop={} bytes={} time={:.1} ms mean_l1={:.6}",
                causal_pop.len(),
                causal_stream.n_bytes(),
                t0.elapsed().as_secs_f64() * 1000.0,
                l1.iter().sum::<f64>() / l1.len() as f64,
            ),
            Err(e) => println!("causal pair: {e}"),
        }
    }
}
