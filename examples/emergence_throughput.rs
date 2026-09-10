//! Production-shape evaluation profiling, not a training experiment.
use anyhow::{ensure, Result};
use bitlearn::{
    config::{Config, Device},
    data::BitSlice,
    emergence::graph::{self, Graph},
    rng::stream_rng,
};
use clap::Parser;
use rand::Rng;
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    substrate: String,
    #[arg(long)]
    train: PathBuf,
    #[arg(long)]
    development: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    batched: bool,
    #[arg(long)]
    raw: bool,
}
fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        matches!(args.substrate.as_str(), "vm" | "graph"),
        "unknown substrate"
    );
    let train = std::fs::read(args.train)?;
    let development = std::fs::read(args.development)?;
    let mut rng = stream_rng(1, 1u64 << 61);
    let offset = rng.gen_range(0..=train.len() - 8192);
    let window = BitSlice {
        bytes: &train[offset..offset + 8192],
    };
    let config = Config {
        thin_io: true,
        device: Device::Cuda,
        n_max: 8192,
        ops_per_step: 128,
        hard_ops_budget: 128 * 65536,
        ..Config::default()
    };
    let graph_genomes = if args.substrate == "graph" {
        let mut r = stream_rng(1, 0);
        (0..16384).map(|_| Graph::random(&mut r, 32)).collect()
    } else {
        Vec::new()
    };
    let vm_genomes = if args.substrate == "vm" {
        bitlearn::genome::seeds::unseeded_population(16384, 1024, 1)
    } else {
        Vec::new()
    };
    println!("{{\"event\":\"begin_train\",\"substrate\":\"{}\",\"population\":16384,\"window_bytes\":8192}}",args.substrate);
    let started = Instant::now();
    let losses: Vec<f64> = if args.substrate == "graph" {
        graph::evaluate_cuda(&graph_genomes, &window, false)?
            .into_iter()
            .map(|s| s.bpb)
            .collect()
    } else if args.raw {
        bitlearn::eval::evaluate_pop_raw_cuda(&vm_genomes, &window, &config, false)?
            .into_iter()
            .map(|s| s.bpb)
            .collect()
    } else {
        bitlearn::eval::evaluate_pop(&vm_genomes, &window, &config)?
            .into_iter()
            .map(|s| s.bpb)
            .collect()
    };
    let train_seconds = started.elapsed().as_secs_f64();
    let best = (0..losses.len())
        .min_by(|&a, &b| losses[a].total_cmp(&losses[b]))
        .unwrap();
    let result = serde_json::json!({"substrate":args.substrate,"train_seconds":train_seconds,"best_index":best,"train_bpb":losses[best]});
    println!("{}", result);
    std::fs::write(&args.output, serde_json::to_vec_pretty(&result)?)?;
    println!(
        "{{\"event\":\"begin_development\",\"bytes\":{},\"lives\":{}}}",
        development.len(),
        development.len().div_ceil(8192)
    );
    let started = Instant::now();
    let development_bpb = if args.batched {
        if args.substrate == "graph" {
            graph::evaluate_windowed_cuda(
                &graph_genomes[best..best + 1],
                &development,
                8192,
                false,
            )?[0]
        } else {
            bitlearn::eval::evaluate_pop_windowed_cuda(
                &vm_genomes[best..best + 1],
                &development,
                8192,
                &config,
                false,
            )?[0]
        }
    } else {
        let mut total = 0.0;
        for bytes in development.chunks(8192) {
            let w = BitSlice { bytes };
            let bpb = if args.substrate == "graph" {
                graph::evaluate_cuda(&graph_genomes[best..best + 1], &w, false)?[0].bpb
            } else {
                let mut cfg = config.clone();
                cfg.hard_ops_budget = 128 * w.n_bits();
                bitlearn::eval::evaluate_pop(&vm_genomes[best..best + 1], &w, &cfg)?[0].bpb
            };
            total += bpb * bytes.len() as f64;
        }
        total / development.len() as f64
    };
    let result = serde_json::json!({"substrate":args.substrate,"batched":args.batched,"train_seconds":train_seconds,"development_seconds":started.elapsed().as_secs_f64(),"best_index":best,"train_bpb":losses[best],"development_bpb":development_bpb,"population":16384,"window_bytes":8192,"development_bytes":development.len()});
    std::fs::write(&args.output, serde_json::to_vec_pretty(&result)?)?;
    println!("{}", result);
    Ok(())
}
