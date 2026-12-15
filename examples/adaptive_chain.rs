//! Measure the corpus-blind adaptive chain seed on the production held-out
//! protocol. This is a constructed algorithmic prior, not an evolve run.
//!
//! Run: `cargo run --release --example adaptive_chain`

use bitlearn::chem::{encode_opcode, Opcode};
use bitlearn::config::Config;
use bitlearn::data::load_corpus;
use bitlearn::fitness::{baseline_report_windowed, score_genome_windowed_full};
use bitlearn::genome::{
    lag8_chain_reference, online_chain_bridge_scaffold, online_chain_scaffold,
    ONLINE_CHAIN_LAG8_BRIDGE,
};
use bitlearn::tb::TbLogger;
use rayon::prelude::*;

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let mean = xs.iter().sum::<f64>() / xs.len().max(1) as f64;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
        / xs.len().saturating_sub(1).max(1) as f64;
    (mean, (var / xs.len().max(1) as f64).sqrt())
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = load_corpus(&cfg.data)?;
    let (pool_end, pool, val) = corpus.train_pool_and_val(cfg.train_bytes, cfg.val_bytes)?;
    let calibration = corpus
        .stream
        .slice_bytes_in_range(0, pool_end, cfg.val_bytes);
    let baseline = baseline_report_windowed(&val, cfg.train_bytes, cfg.eps);
    let tb_dir = std::path::Path::new("runs/adaptive_chain/tb");
    let mut tb = TbLogger::create(tb_dir, 0)?;

    println!(
        "train pool {:.3} MB ({} codepoints), held out {:.3} MB ({} independent lives)",
        pool.n_bytes() as f64 / 1e6,
        pool_end,
        val.n_bytes() as f64 / 1e6,
        val.byte_windows(cfg.train_bytes).count(),
    );
    println!(
        "held-out references: positional {:.4} bpb, byte categorical {:.4} bpb",
        baseline.pos_marginal_bpb, baseline.cat_unigram_bpb,
    );

    for rate in [0.01f32, 0.02, 0.03, 0.04, 0.06, 0.1] {
        let genome = online_chain_scaffold(cfg.n_init, rate);
        let train_score = score_genome_windowed_full(
            &genome,
            &calibration,
            cfg.train_bytes,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            cfg.mem_coeff,
            cfg.efficiency_kappa,
        );
        let score = score_genome_windowed_full(
            &genome,
            &val,
            cfg.train_bytes,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            cfg.mem_coeff,
            cfg.efficiency_kappa,
        );
        println!(
            "rate={rate:.2}: calibration_bpb={:.6} val_bpb={:.6} charged_score={:.6} description={:.6} bpb",
            train_score.bpb, score.bpb, score.score, score.description_bpb,
        );
        tb.add_scalar(
            &format!("reference/adaptive_chain_rate_{rate:.2}_val_bpb"),
            score.bpb,
            0,
        )?;
        tb.add_scalar(
            &format!("reference/adaptive_chain_rate_{rate:.2}_val_score"),
            score.score,
            0,
        )?;
    }
    println!("one-cell activation of the dormant lag-8 residual bridge:");
    for residual_rate in [0.001f32, 0.002, 0.004, 0.008, 0.016] {
        let mut bridge = online_chain_bridge_scaffold(cfg.n_init, 0.04, residual_rate);
        bridge[ONLINE_CHAIN_LAG8_BRIDGE] = encode_opcode(Opcode::Lerp);
        let bridge_calibration = score_genome_windowed_full(
            &bridge,
            &calibration,
            cfg.train_bytes,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            cfg.mem_coeff,
            cfg.efficiency_kappa,
        );
        let bridge_val = score_genome_windowed_full(
            &bridge,
            &val,
            cfg.train_bytes,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            cfg.mem_coeff,
            cfg.efficiency_kappa,
        );
        println!(
            "bridge rate={residual_rate:.3}: calibration_bpb={:.6} val_bpb={:.6} charged_score={:.6} description={:.6} bpb",
            bridge_calibration.bpb, bridge_val.bpb, bridge_val.score, bridge_val.description_bpb,
        );
        tb.add_scalar(
            &format!("reference/adaptive_chain_lag8_bridge_{residual_rate:.3}_val_bpb"),
            bridge_val.bpb,
            0,
        )?;
        tb.add_scalar(
            &format!("reference/adaptive_chain_lag8_bridge_{residual_rate:.3}_val_score"),
            bridge_val.score,
            0,
        )?;
    }
    let base = online_chain_scaffold(cfg.n_init, 0.04);
    let mut bridge = online_chain_bridge_scaffold(cfg.n_init, 0.04, 0.008);
    bridge[ONLINE_CHAIN_LAG8_BRIDGE] = encode_opcode(Opcode::Lerp);
    let paired: Vec<(f64, f64)> = val
        .byte_windows(cfg.train_bytes)
        .collect::<Vec<_>>()
        .par_iter()
        .map(|win| {
            let score = |g: &[f32]| {
                score_genome_windowed_full(
                    g,
                    win,
                    cfg.train_bytes,
                    cfg.ops_per_step,
                    cfg.eps,
                    cfg.hard_ops_budget,
                    cfg.mem_coeff,
                    cfg.efficiency_kappa,
                )
            };
            let (a, b) = (score(&base), score(&bridge));
            (a.bpb - b.bpb, a.score - b.score)
        })
        .collect();
    let raw = paired.iter().map(|x| x.0).collect::<Vec<_>>();
    let charged = paired.iter().map(|x| x.1).collect::<Vec<_>>();
    let (raw_mean, raw_se) = mean_se(&raw);
    let (charged_mean, charged_se) = mean_se(&charged);
    println!(
        "bridge paired lives (base - activated): raw {raw_mean:+.6} ± {raw_se:.6}, wins {}/{}; charged {charged_mean:+.6} ± {charged_se:.6}, wins {}/{}",
        raw.iter().filter(|&&d| d > 0.0).count(),
        raw.len(),
        charged.iter().filter(|&&d| d > 0.0).count(),
        charged.len(),
    );
    println!("cross-byte lag-8 positive control (not a discovery seed):");
    for rate in [0.02f32, 0.03, 0.04, 0.06] {
        let genome = lag8_chain_reference(cfg.n_init, rate);
        let train_score = score_genome_windowed_full(
            &genome,
            &calibration,
            cfg.train_bytes,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            cfg.mem_coeff,
            cfg.efficiency_kappa,
        );
        let score = score_genome_windowed_full(
            &genome,
            &val,
            cfg.train_bytes,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
            cfg.mem_coeff,
            cfg.efficiency_kappa,
        );
        println!(
            "lag8 rate={rate:.2}: calibration_bpb={:.6} val_bpb={:.6} charged_score={:.6} description={:.6} bpb",
            train_score.bpb, score.bpb, score.score, score.description_bpb,
        );
        tb.add_scalar(
            &format!("reference/lag8_chain_rate_{rate:.2}_val_bpb"),
            score.bpb,
            0,
        )?;
        tb.add_scalar(
            &format!("reference/lag8_chain_rate_{rate:.2}_val_score"),
            score.score,
            0,
        )?;
    }
    tb.flush()?;
    println!("tensorboard: tensorboard --logdir runs");
    Ok(())
}
