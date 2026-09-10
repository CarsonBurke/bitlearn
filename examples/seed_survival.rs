//! Does a seeded architecture survive its own births?
//!
//! A seed is only worth spending a population slot on if its children are
//! still the thing that was seeded. `runs/low5_rank_s20260812` seeded the
//! constructed cross-byte learner at generation 0 (val bpb 4.2959, description
//! 0.385 bpb) and by generation 1 the best-scoring organism carried only 0.163
//! bpb of description — the 8,160-cell table was no longer in the champion.
//! That is consistent with two very different stories:
//!
//!   1. the learner's children are broken by birth, so the lineage cannot
//!      persist even while it wins every ranking it enters; or
//!   2. the children are fine and a rotating window simply moved.
//!
//! This measures the first directly, under the production birth path
//! (`genome::birth`, the same call `pop::evolve` makes) and the production
//! single-window scorer, and compares the seeded learner against a short
//! conventional seed so fragility can be read against tape length rather than
//! against an absolute number.
//!
//! Run: `cargo run --release --example seed_survival`

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use bitlearn::config::Config;
use bitlearn::data::load_corpus;
use bitlearn::fitness::score_genome_full;
use bitlearn::genome::seeds::seed_predictor_identity_replicator;
use bitlearn::genome::{birth, cross_byte_chain_scaffold, CROSS_BYTE_CHAIN_MIN_LEN};

const N_BIRTHS: usize = 2048;
/// Independent windows each child is scored on, so a verdict is not one draw
/// from the ~0.077 bpb window distribution.
const N_WINDOWS: usize = 4;

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i]
}

struct Verdict {
    name: &'static str,
    len: usize,
    parent_bpb: f64,
    parent_score: f64,
    parent_desc: f64,
    child_bpb: Vec<f64>,
    child_desc: Vec<f64>,
}

impl Verdict {
    fn report(&self) {
        let mut b = self.child_bpb.clone();
        b.sort_by(f64::total_cmp);
        let n = b.len() as f64;
        // "Intact" is deliberately generous: a child anywhere within a tenth of
        // a bit of its parent still has the architecture. Anything that lost
        // the table lands whole bits away, not tenths.
        let intact = b.iter().filter(|&&x| x <= self.parent_bpb + 0.1).count() as f64 / n;
        let improved = b.iter().filter(|&&x| x < self.parent_bpb).count() as f64 / n;
        let dead = b.iter().filter(|&&x| x >= 5.9).count() as f64 / n;
        let mean_desc = self.child_desc.iter().sum::<f64>() / n;

        println!(
            "\n{} (len {}, parent bpb {:.4}, score {:.4}, desc {:.4} bpb)",
            self.name, self.len, self.parent_bpb, self.parent_score, self.parent_desc
        );
        println!(
            "  child bpb   min {:.4}  p10 {:.4}  median {:.4}  p90 {:.4}  max {:.4}",
            b[0],
            quantile(&b, 0.10),
            quantile(&b, 0.50),
            quantile(&b, 0.90),
            b[b.len() - 1]
        );
        println!(
            "  intact (<= parent+0.1) {:.1}%   improved {:.1}%   collapsed to >= 5.9 bpb {:.1}%",
            100.0 * intact,
            100.0 * improved,
            100.0 * dead
        );
        println!(
            "  child description  mean {:.4} bpb  (parent {:.4})",
            mean_desc, self.parent_desc
        );
    }
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = load_corpus(&cfg.data)?;
    let (pool_end, _, _) = corpus.train_pool_and_val(cfg.train_bytes, cfg.val_bytes)?;

    // Fixed windows spread across the train pool, shared by every arm, so the
    // arms are paired on window difficulty.
    let stride = pool_end / (N_WINDOWS + 1);
    let windows: Vec<_> = (0..N_WINDOWS)
        .map(|k| {
            corpus
                .stream
                .slice_bytes_in_range(k * stride, pool_end, cfg.train_bytes)
        })
        .collect();

    let mean_over_windows = |g: &[f32]| -> (f64, f64, f64) {
        let (mut bpb, mut score, mut desc) = (0.0, 0.0, 0.0);
        for w in &windows {
            let s = score_genome_full(
                g,
                w,
                cfg.ops_per_step,
                cfg.eps,
                cfg.hard_ops_budget,
                cfg.mem_coeff,
                cfg.efficiency_kappa,
            );
            bpb += s.bpb;
            score += s.score;
            desc += s.description_bpb;
        }
        let n = windows.len() as f64;
        (bpb / n, score / n, desc / n)
    };

    let arms: Vec<(&'static str, Vec<f32>)> = vec![
        (
            "cross-byte online learner",
            cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, 0.12),
        ),
        (
            "conventional 1024-cell seed",
            seed_predictor_identity_replicator(cfg.n_init),
        ),
    ];

    println!(
        "births/arm {N_BIRTHS}, windows/child {N_WINDOWS} ({} B each), \
         birth_mutation_cells {}, heavy_tail_p {}, length_p {}",
        cfg.train_bytes, cfg.birth_mutation_cells, cfg.birth_heavy_tail_p, cfg.birth_length_p
    );

    for (name, parent) in &arms {
        let (parent_bpb, parent_score, parent_desc) = mean_over_windows(parent);

        let rows: Vec<(f64, f64)> = (0..N_BIRTHS)
            .into_par_iter()
            .map(|i| {
                // Same namespacing shape the evolve loop uses, so this draws
                // from the production birth distribution rather than a
                // differently-correlated one.
                let mut rng = ChaCha8Rng::seed_from_u64((1 << 63) | i as u64);
                let (child, _) = birth(&mut rng, parent, None, &cfg);
                let (b, _, d) = mean_over_windows(&child);
                (b, d)
            })
            .collect();

        Verdict {
            name,
            len: parent.len(),
            parent_bpb,
            parent_score,
            parent_desc,
            child_bpb: rows.iter().map(|r| r.0).collect(),
            child_desc: rows.iter().map(|r| r.1).collect(),
        }
        .report();
    }

    Ok(())
}
