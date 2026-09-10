//! What is the description charge actually made of?
//!
//! `CellTrace::description_bits` is a two-part code over the read-first cells:
//! a **blank/nonblank flag sequence**, coded by the Krichevsky-Trofimov
//! estimator, then a role-sized payload for the nonblank ones. The payload half
//! is principled by construction — each role is charged `log2(distinct decoded
//! outcomes)`, read off the decoders, so no bits-per-parameter rate is chosen.
//!
//! The flag half used to be a flat one bit per cell. That is the *uniform-prior*
//! code for a binary string, and this substrate's prior is nowhere near uniform:
//! `0.5` is the distinguished blank, `blank8` exists to make blank runs, and any
//! organism that indexes a table sweeps thousands of still-blank cells. This
//! prints the split for organisms that actually compete, against the retired
//! flat code as a counterfactual, so the size of that mismatch — and the fact
//! that KT is *not* a discount for dense tapes — can be read rather than
//! assumed.
//!
//! Sampling follows `examples/description_length.rs`: 64 windows drawn from the
//! train pool, mean +- standard error. How many cells an online table reaches
//! depends on the text it reaches them with, so `m` and `k` are themselves
//! random variables and a single-window split is noise.
//!
//! Run: `cargo run --release --example description_code -- [genome.json ...]`

use bitlearn::chem::{eval_genome_traced, kt_flag_bits};
use bitlearn::config::Config;
use bitlearn::data::{load_corpus, ByteStream};
use bitlearn::genome::{cross_byte_chain_scaffold, CROSS_BYTE_CHAIN_MIN_LEN};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Windows drawn per row. Matches `examples/description_length.rs`.
const WINDOWS: usize = 64;

/// Mean and standard error of the mean.
fn mean_sem(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// One subject's per-window splits.
#[derive(Default)]
struct Row {
    m: Vec<f64>,
    k: Vec<f64>,
    kt: Vec<f64>,
    payload: Vec<f64>,
    kt_bpb: Vec<f64>,
    flat_bpb: Vec<f64>,
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = load_corpus(&cfg.data)?;
    let stream: &ByteStream = &corpus.stream;
    // Codepoint index of the pool's end; `slice_bytes_in_range` speaks
    // codepoints, so a drawn window never begins mid-character.
    let (pool_n_cp, _) = stream.split_val_bytes(cfg.val_bytes);

    let mut arms: Vec<(String, Vec<f32>)> = vec![(
        "constructed cross-byte learner".into(),
        cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, 0.12),
    )];
    for path in std::env::args().skip(1) {
        let g: Vec<f32> = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        arms.push((path, g));
    }

    let bytes = cfg.train_bytes;
    let max_start = stream.max_window_start(pool_n_cp, bytes);
    let mut rng = ChaCha8Rng::seed_from_u64(0xD_E5C + bytes as u64);
    let windows: Vec<usize> = (0..WINDOWS).map(|_| rng.gen_range(0..=max_start)).collect();

    println!("{WINDOWS} windows x {bytes} B from the train pool, mean +- sem\n");
    for (name, g) in &arms {
        let mut row = Row::default();
        for &off in &windows {
            let w = stream.slice_bytes_in_range(off, pool_n_cp, bytes);
            let (s, trace) =
                eval_genome_traced(g, &w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget);
            let m = trace.read_first.iter().filter(|&&x| x).count();
            let k = trace
                .read_first
                .iter()
                .zip(&trace.birth_blank)
                .filter(|(&r, &b)| r && !b)
                .count();
            let shipped = trace.description_bits(s.n_steps);
            // The shipping total is `kt_flag_bits(m, k) + payload`, so
            // recovering the payload means subtracting the *KT* flag cost, not
            // `m`. Both rows below share this payload — the flag code is the
            // only thing that differs between them.
            let kt = kt_flag_bits(m, k);
            let payload = shipped - kt;
            let scored = (s.n_bits / 8).max(1) as f64;
            row.m.push(m as f64);
            row.k.push(k as f64);
            row.kt.push(kt);
            row.payload.push(payload);
            row.kt_bpb.push(shipped / scored);
            row.flat_bpb.push((m as f64 + payload) / scored);
        }

        let (m, m_e) = mean_sem(&row.m);
        let (k, _) = mean_sem(&row.k);
        let (kt, kt_e) = mean_sem(&row.kt);
        let (payload, pay_e) = mean_sem(&row.payload);
        let (kt_bpb, kt_bpb_e) = mean_sem(&row.kt_bpb);
        let (flat_bpb, flat_bpb_e) = mean_sem(&row.flat_bpb);
        // Paired per window, which is the only honest way to quote the
        // difference: `m` moves between windows and would otherwise swamp it.
        let (delta, delta_e) = mean_sem(
            &row.kt_bpb
                .iter()
                .zip(&row.flat_bpb)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        );

        println!("{name}  (len {})", g.len());
        println!(
            "  read-first cells {m:.1}+-{m_e:.1}  of which nonblank {k:.1} ({:.2}%)",
            100.0 * k / m.max(1.0)
        );
        println!(
            "  KT   flag {kt:>8.1}+-{kt_e:<5.1} b   payload {payload:>8.1}+-{pay_e:<5.1} b   \
             {kt_bpb:.4}+-{kt_bpb_e:.4} bpb   <- shipping"
        );
        println!(
            "  flat flag {m:>8.1}+-{m_e:<5.1} b   payload {payload:>8.1}+-{pay_e:<5.1} b   \
             {flat_bpb:.4}+-{flat_bpb_e:.4} bpb   (retired)"
        );
        // Signed deliberately: KT costs a balanced tape its universal
        // redundancy (~0.5*log2(m)) on top of the flat rate, so a dense
        // organism is charged marginally *more*. Only genuinely blank sweeps
        // get cheaper, which is the whole point.
        println!("  KT - flat: {delta:+.4}+-{delta_e:.4} bpb (paired)\n");
    }
    Ok(())
}
