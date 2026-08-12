//! Measure the harness birth-mutation load against Eigen's error threshold.
//!
//! Takes a champion genome, produces N children under the real birth path and
//! reports how much of the parent's prediction quality survives one generation.
//! If the master sequence cannot survive its own children, no amount of selection
//! pressure can accumulate structure — the population thrashes at whatever
//! complexity the mutation rate permits, which is exactly the observed
//! constant-motor collapse.
//!
//! Sweeps each channel **separately and together**, over a `(0, 0)` control that
//! is the parent's own replication chemistry and nothing else — without that row
//! the harness channels cannot be read, because the chemistry is not quiet.
//!
//! It used to be that measuring only the content channel was misleading because
//! a length change rescaled every address in the program (`decode_addr` was
//! `floor(cell*n)`), making it by far the more lethal of the two.
//! Position-independent addressing removed that, and the length column then read
//! near zero because the operator was a whole-bulk append that changed nothing
//! the IP ever reached. That is no longer the target to aim at: growth is an
//! in-frame tandem insert, which is *expressed* precisely because it displaces
//! the code after it, and displacement retargets downstream absolute references.
//! The column is the honest price of an operator that does something. What to
//! watch is the **median** — the typical child should be no worse than under the
//! content dose alone — and the gap between `length_p = 0.02` and the control,
//! which is what the shipped physics actually charges.
//!
//! Run: `cargo run --release --example mutation_load -- <genome.json>`

use bitlearn::config::Config;
use bitlearn::data::{BitSlice, ByteStream};
use bitlearn::fitness::score_genome_bpb;
use bitlearn::genome::replicate_with_stats;
use bitlearn::rng::stream_rng;

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "runs/full_cp6/best_genome.json".to_string());
    let text = std::fs::read_to_string(&path)?;
    let parent: Vec<f32> = serde_json::from_str(&text)?;

    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &ByteStream = &corpus.stream;
    let window = stream.slice_bytes_in_range(0, stream.n_cp(), 4096);

    let base = Config {
        n_init: 1024,
        n_min: 1024,
        n_max: 16_384,
        hard_ops_budget: 4_194_304,
        ..Config::default()
    };
    let (eps, budget) = (base.eps, base.hard_ops_budget);
    let p_bpb = score_genome_bpb(&parent, &window, 0, eps, budget);
    println!(
        "parent L={} bpb={:.4}  (window {} bytes / {} bits)",
        parent.len(),
        p_bpb,
        window.n_bytes(),
        window.n_bits()
    );
    // A fraction-of-genome target is a per-cell rate: μ_genome grows with L, so
    // the same knob is far more lethal for a long genome than a short one.
    for len in [parent.len()] {
        let mut p = parent.clone();
        p.resize(len, 0.5);
        println!(
            "\nL={len}  parent bpb={:.4}",
            score_genome_bpb(&p, &window, 0, eps, budget)
        );
        println!(
            "{:>8}  {:>8}  {:>7}  {:>9}  {:>9}  {:>8}  {:>7}   {:>16}",
            "μ_cells",
            "length_p",
            "touched",
            "mean_bpb",
            "median",
            "P(=par)",
            "≥+0.5",
            "| step fired: n / mean / ≥+0.5"
        );
        let base_cells = base.birth_mutation_cells;
        let base_lp = base.birth_length_p;
        let grid = [
            (26.0, 0.0), // old content dose, length off
            (base_cells, 0.0),
            (0.0, 1.0), // length only
            (0.0, base_lp),
            (base_cells, base_lp), // shipped
            // Dose sweep at the shipped length rate. `P(=par)` is the column
            // that matters and it is not `1 - touched/L`: on a genome whose
            // program is ~10 live instructions inside ~1024 cells, most touched
            // cells are dead tape and the child is phenotypically its parent.
            // `1 - P(=par)` is the **expressed** mutation rate, and it is the
            // rate Eigen's argument is actually about. Read the dose off this
            // sweep rather than off `μ_cells`.
            (8.0, base_lp),
            (16.0, base_lp),
            (32.0, base_lp),
            (64.0, base_lp),
            (128.0, base_lp),
            (256.0, base_lp),
        ];
        for (cells, length_p) in grid {
            let cfg = Config {
                n_min: len,
                birth_mutation_cells: cells,
                birth_length_p: length_p,
                ..base.clone()
            };
            let row = sweep(&p, &cfg, &window);
            println!(
                "{:>8.1}  {:>8.2}  {:>7.1}  {:>9.4}  {:>9.4}  {:>7.1}%  {:>6.1}%                    | {:>3} / {:>8.4} / {:>5.1}%",
                cells,
                length_p,
                row.touched,
                row.mean,
                row.median,
                row.p_same,
                row.p_broken,
                row.n_step,
                row.step_mean,
                row.step_broken
            );
        }
    }
    Ok(())
}

struct Row {
    touched: f64,
    mean: f64,
    median: f64,
    p_same: f64,
    p_broken: f64,
    /// Births where the length step **actually fired**. It is gated on the
    /// chemistry having left `L` alone, and on `full_cp6` the chemistry moves
    /// `L` about half the time — so a `length_p = 1.0` row is roughly half
    /// untouched children, and reading its mean or median as the operator's
    /// price understates it by that dilution.
    n_step: usize,
    step_mean: f64,
    step_broken: f64,
}

fn sweep(parent: &[f32], cfg: &Config, window: &BitSlice<'_>) -> Row {
    const N: usize = 256;
    let p_bpb = score_genome_bpb(parent, window, 0, cfg.eps, cfg.hard_ops_budget);
    let mut rng = stream_rng(7, 0);
    let mut bpbs = Vec::with_capacity(N);
    let mut stepped = Vec::new();
    let mut touched = 0usize;
    for _ in 0..N {
        let (child, st) = replicate_with_stats(&mut rng, parent, cfg);
        touched += parent
            .iter()
            .zip(child.iter())
            .filter(|(a, b)| a != b)
            .count();
        let bpb = score_genome_bpb(&child, window, 0, cfg.eps, cfg.hard_ops_budget);
        // Length steps are the rare, violent channel: addresses are
        // position-independent but a step still rewrites the frame, so they are
        // reported separately rather than averaged into the content load.
        if st.length_after != 0.0 {
            stepped.push(bpb);
        }
        bpbs.push(bpb);
    }
    bpbs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let sn = stepped.len().max(1) as f64;
    Row {
        n_step: stepped.len(),
        step_mean: stepped.iter().sum::<f64>() / sn,
        step_broken: 100.0 * stepped.iter().filter(|&&b| b > p_bpb + 0.5).count() as f64 / sn,
        touched: touched as f64 / N as f64,
        mean: bpbs.iter().sum::<f64>() / N as f64,
        median: bpbs[N / 2],
        p_same: 100.0 * bpbs.iter().filter(|&&b| (b - p_bpb).abs() < 1e-9).count() as f64
            / N as f64,
        p_broken: 100.0 * bpbs.iter().filter(|&&b| b > p_bpb + 0.5).count() as f64 / N as f64,
    }
}
