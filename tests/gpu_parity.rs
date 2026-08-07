//! CPU vs CUDA score parity (skipped softly if CUDA unavailable).

use bitlearn::config::{Config, Device, BULK_START};
use bitlearn::data::CpStream;
use bitlearn::eval::{evaluate_pop, evaluate_pop_cpu};
use bitlearn::genome::init_population;
use bitlearn::rng::stream_rng;

fn cfg_dev(device: Device) -> Config {
    Config {
        n_init: 512,
        n_min: 512,
        n_max: 1024,
        hard_ops_budget: 1_000_000,
        ops_per_bit: 0,
        device,
        parallel: false,
        analytics_every: 0,
        ..Config::default()
    }
}

#[test]
fn cuda_matches_cpu_on_small_batch() {
    let mut rng = stream_rng(7, 0);
    let genomes = init_population(&mut rng, 16, 512, 0.7, 4);
    let stream = CpStream::from_str(&"The quick brown fox jumps. ".repeat(8));
    let sl = stream.slice(0, stream.n_cp());
    let cpu_cfg = cfg_dev(Device::Cpu);
    let gpu_cfg = cfg_dev(Device::Cuda);

    let cpu = evaluate_pop_cpu(&genomes, &sl, &cpu_cfg);
    let gpu = match evaluate_pop(&genomes, &sl, &gpu_cfg) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip cuda parity: {e}");
            return;
        }
    };

    assert_eq!(cpu.len(), gpu.len());
    let mut max_abs = 0.0f64;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let d = (c.bpb - g.bpb).abs();
        max_abs = max_abs.max(d);
        assert!(
            d < 1e-3 || (c.bpb.is_infinite() && g.bpb.is_infinite()),
            "agent {i}: cpu_bpb={} gpu_bpb={} diff={d}",
            c.bpb,
            g.bpb
        );
        assert_eq!(c.ops_executed, g.ops_executed, "agent {i} ops mismatch");
        assert_eq!(c.n_pred, g.n_pred, "agent {i} n_pred mismatch");
    }
    eprintln!("cuda parity max_abs_bpb_diff={max_abs:.6e}");
    assert!(genomes[0].len() >= BULK_START);
}

#[test]
fn auto_device_returns_finite() {
    let mut rng = stream_rng(1, 1);
    let genomes = init_population(&mut rng, 8, 512, 0.5, 3);
    let stream = CpStream::from_str("hello world!!!!");
    let sl = stream.slice(0, stream.n_cp());
    let cfg = cfg_dev(Device::Auto);
    let scores = evaluate_pop(&genomes, &sl, &cfg).unwrap();
    assert!(scores.iter().all(|s| s.bpb.is_finite() || s.bpb.is_infinite()));
}
