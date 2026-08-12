//! Is the first conditioning rung selectable, and at which window size?
//!
//! Three full runs at the 8 KiB economy collapsed onto the marginal family,
//! and `hill_probe` showed the mechanism in miniature: at 8 KiB a charged-score
//! hill climb from the champion *strips* its context sensitivity (rent makes
//! ctx machinery pure cost), at 64 KiB it keeps it. This closes the loop by
//! scoring the same three tapes under both economies on the same text:
//!
//!   - the evolved champion (marginal family, lean),
//!   - the reference online learner ([`adaptive_learner`] with conditioning),
//!   - its matched idler (same tape, conditioning wired to a constant).
//!
//! The number that decides everything is the charged-score *ordering*. If the
//! learner out-scores the champion at 64 KiB but not at 8 KiB, the collapse
//! was the cost model telling the truth at a window too small for the rung to
//! pay — and window scaling, not a different searcher, is the fix.
//!
//! Also prints each tape's ctx sketch distance over the qd probe pair: the
//! learner/idler pair calibrates the archive's ctx axis (they differ only in
//! conditioning, so any axis that cannot separate them cannot see the thing
//! qd was deployed to find).
//!
//! Run: `cargo run --release --example rung_economics -- [champion.json]`

use bitlearn::config::{Config, Device};
use bitlearn::data::ByteStream;
use bitlearn::eval::evaluate_pop;
use bitlearn::fitness::byte_pos_marginal_bpb;
use bitlearn::genome::reference::{adaptive_learner, LANES};

const QD_PROBE_BYTES: usize = 1024;

fn main() -> anyhow::Result<()> {
    let champ_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "runs/qd1/best_genome.json".to_string());
    let champion: Vec<f32> = serde_json::from_str(&std::fs::read_to_string(&champ_path)?)?;
    // Hyperparameters as tuned on window #0 by `examples/adaptive_organism.rs`.
    let learner = adaptive_learner(Some(LANES - 1), 0.6, 4);
    let idler = adaptive_learner(None, 0.5, 0);
    let tapes = [
        ("champion", &champion),
        ("learner", &learner),
        ("idler", &idler),
    ];

    let base = Config::default();
    let corpus = bitlearn::data::load_corpus(&base.data)?;
    let stream = ByteStream::from_utf8_bytes(&corpus.bytes);

    for train_bytes in [8192usize, 16384, 32768, 65536] {
        // The economy a run at this window would use: budget auto-derived
        // (`--hard-ops-budget 0` ⇒ ops_per_step × 8 × train_bytes) so per-step
        // physics is constant and only the rents move with the window.
        let cfg = Config {
            device: Device::Cpu,
            train_bytes,
            hard_ops_budget: base.ops_per_step * 8 * train_bytes,
            val_bytes: base.val_bytes.max(2 * train_bytes),
            ..base.clone()
        };
        let (val_start, _) = stream.split_val_bytes(cfg.val_bytes);
        let val = stream.slice(val_start, stream.n_cp() - val_start);
        let win = val.byte_windows(train_bytes).next().expect("a val window");
        let floor = byte_pos_marginal_bpb(&win, cfg.eps);
        let (probe_a, probe_b) = {
            let b_start = stream.max_window_start(val_start, QD_PROBE_BYTES);
            let a = stream.slice_bytes_in_range(0, val_start, QD_PROBE_BYTES);
            let b = stream.slice_bytes_in_range(b_start, val_start, QD_PROBE_BYTES);
            let n = a.n_bytes().min(b.n_bytes());
            (a.sub(0, n), b.sub(0, n))
        };

        let genomes: Vec<Vec<f32>> = tapes.iter().map(|(_, g)| (*g).clone()).collect();
        let scores = evaluate_pop(&genomes, &win, &cfg)?;
        let sa = evaluate_pop(&genomes, &probe_a, &cfg)?;
        let sb = evaluate_pop(&genomes, &probe_b, &cfg)?;
        let norm = probe_a.n_bits().max(1) as f64;

        println!(
            "=== {train_bytes} B window (budget {}) · static-marginal floor {floor:.4} bpb ===",
            cfg.hard_ops_budget
        );
        println!(
            "{:>10}  {:>8}  {:>8}  {:>9}  {:>8}  {:>10}",
            "tape", "charged", "bpb", "desc bits", "desc bpb", "ctx"
        );
        let mut ranked: Vec<(&str, f64)> = Vec::new();
        for (i, (name, g)) in tapes.iter().enumerate() {
            let s = &scores[i];
            let ctx = (sa[i].motor_sketch - sb[i].motor_sketch).abs() / norm;
            println!(
                "{name:>10}  {:>8.4}  {:>8.4}  {:>9.0}  {:>8.4}  {ctx:>10.3e}  (L={})",
                s.score,
                s.bpb,
                s.description_bits,
                s.description_bpb,
                g.len(),
            );
            ranked.push((name, s.score));
        }
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
        println!(
            "  charged ordering: {}\n",
            ranked
                .iter()
                .map(|(n, s)| format!("{n} {s:.4}"))
                .collect::<Vec<_>>()
                .join("  <  ")
        );
    }
    Ok(())
}
