//! Production-protocol evaluation of the constructed cross-byte learner.
//!
//! This is a corpus-blind architecture probe, not an evolve run. Rates are
//! selected on a train-pool calibration slice; the named validation split is
//! reported only after that choice.
//!
//! Run: `cargo run --release --example cross_byte_chain`

use bitlearn::chem::eval_genome_trace;
use bitlearn::config::Config;
use bitlearn::data::load_corpus;
use bitlearn::fitness::score_genome_windowed_full;
use bitlearn::genome::{cross_byte_chain_scaffold, CROSS_BYTE_CHAIN_MIN_LEN};
use bitlearn::tb::TbLogger;

fn score(
    genome: &[f32],
    data: &bitlearn::data::BitSlice<'_>,
    cfg: &Config,
) -> bitlearn::fitness::score::AgentScore {
    score_genome_windowed_full(
        genome,
        data,
        cfg.train_bytes,
        cfg.ops_per_step,
        cfg.eps,
        cfg.hard_ops_budget,
        cfg.mem_coeff,
        cfg.efficiency_kappa,
    )
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = load_corpus(&cfg.data)?;
    let (pool_end, _, val) = corpus.train_pool_and_val(cfg.train_bytes, cfg.val_bytes)?;
    let calibration = corpus
        .stream
        .slice_bytes_in_range(0, pool_end, cfg.val_bytes);

    let mut candidates = Vec::new();
    for rate in [0.06f32, 0.08, 0.10, 0.12, 0.16] {
        let genome = cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, rate);
        let s = score(&genome, &calibration, &cfg);
        println!(
            "calibration rate={rate:.2}: raw={:.6} score={:.6} desc={:.6} compute_rent={:.6}",
            s.bpb,
            s.score,
            s.description_bpb,
            s.score - s.bpb - s.description_bpb,
        );
        candidates.push((s.score, rate));
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let selected_rate = candidates[0].1;
    let genome = cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, selected_rate);
    let held_out = score(&genome, &val, &cfg);
    let scored_bytes = val
        .byte_windows(cfg.train_bytes)
        .map(|w| w.n_bytes())
        .sum::<usize>();
    println!(
        "held-out selected_rate={selected_rate:.2}: raw={:.6} score={:.6} desc={:.6} compute_rent={:.6} len={} ops/step={} lives={} bytes={}",
        held_out.bpb,
        held_out.score,
        held_out.description_bpb,
        held_out.score - held_out.bpb - held_out.description_bpb,
        held_out.genome_len,
        held_out.ops_executed / held_out.n_steps.max(1),
        val.byte_windows(cfg.train_bytes).count(),
        scored_bytes,
    );
    let tb_dir = std::path::Path::new("runs/cross_byte_chain/tb");
    let mut tb = TbLogger::create(tb_dir, 0)?;
    tb.add_scalar("reference/cross_byte_low5_val_bpb", held_out.bpb, 0)?;
    tb.add_scalar("reference/cross_byte_low5_val_score", held_out.score, 0)?;
    tb.add_scalar(
        "reference/cross_byte_low5_description_bpb",
        held_out.description_bpb,
        0,
    )?;
    tb.flush()?;
    println!("tensorboard: tensorboard --logdir runs");
    if let Some(first_life) = val.byte_windows(cfg.train_bytes).next() {
        let (_, trace) = eval_genome_trace(
            &genome,
            &first_life,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
        );
        let final_byte = trace
            .iter()
            .skip(trace.len().saturating_sub(8))
            .take(8)
            .map(|x| x.p)
            .collect::<Vec<_>>();
        println!("example output p(next_bit=1), final byte of first life: {final_byte:.4?}");
    }
    Ok(())
}
