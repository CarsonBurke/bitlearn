//! How far is the jump off the plateau, in births?
//!
//! `first_step` showed there is no single-cell rescue of a marginal-family
//! champion, so the plateau is a jump function and any escape is multi-cell.
//! The heavy-tailed dose and the qd archive were built on that diagnosis, but
//! neither says *how long* the wait is. This measures it: take a plateau
//! champion, push it through the **real** birth operator at forced doses `k`,
//! and count what comes out the other side.
//!
//! Per dose `k` (and once for the shipping dose mixture — base 2 cells with a
//! 10% heavy-tail share), over `N` children each:
//!   - `improve`: charged score beats the parent on the held-out window. Same
//!     window, deterministic eval, so any negative Δ is real *on this window*
//!     — but measured on the first run, roughly half of these flip sign on a
//!     second window, so read the counts as same-window takeover pressure,
//!     not durable gains;
//!   - `lenΔ` / `len-imp`: births whose length changed (the `birth_length_p`
//!     tandem-duplication channel fires on ~2% of births at any forced dose),
//!     and how many of the improvers were such births — at low doses the
//!     length channel, not cell mutation, supplies most of the improvements;
//!   - `bin↑`: the child's ctx bin ([`bitlearn::pop::archive::ctx_bin`], the
//!     archive's own unit of behavioural novelty) is above the parent's;
//!   - `esc`: `bin↑` **and** Δ < −0.05 (one window sd) — a child that moved
//!     toward conditioning and improved by more than window noise. This is
//!     the jump event the heavy tail exists to find.
//!
//! Caveats that bound what this can say: one parent (qd draws parents
//! uniformly over ~300 occupied cells, so this parent receives `pop / cells`
//! ≈ 50 births per generation, not `pop`); one window; and the rule-of-three
//! bound below is over the mixture row only — forced-dose rows are not draws
//! from the birth distribution and must not be pooled into a rate.
//!
//! Run: `cargo run --release --example jump_probe -- runs/qd1/best_genome.json`

use bitlearn::config::{Config, Device};
use bitlearn::eval::evaluate_pop;
use bitlearn::genome::replicate_with_stats;
use bitlearn::pop::archive::ctx_bin;
use bitlearn::rng::stream_rng;

const DOSES: [usize; 12] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
const N_PER_DOSE: usize = 2048;
const N_MIXTURE: usize = 8192;
const QD_PROBE_BYTES: usize = 1024;
/// A jump must clear window noise (sd ~0.077 bpb across 8 KiB windows) to be
/// a jump rather than a refinement; same margin `early_stop_delta` is sized by.
const JUMP_MARGIN: f64 = 0.05;

struct DoseRow {
    label: String,
    n: usize,
    improve: usize,
    len_births: usize,
    len_improve: usize,
    best_delta: f64,
    median_delta: f64,
    bin_up: usize,
    escape: usize,
    best_escape_delta: Option<f64>,
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "runs/qd1/best_genome.json".to_string());
    let parent: Vec<f32> = serde_json::from_str(&std::fs::read_to_string(&path)?)?;

    // CPU on purpose: this workload is a few tens of thousands of evals —
    // rayon-sized, not kernel-sized — and the GPU may be leased to a live run.
    // `pop` is only read for the births-per-generation framing; match the run.
    let cfg = Config {
        device: Device::Cpu,
        pop: 16384,
        ..Config::default()
    };

    let corpus = bitlearn::data::load_corpus(&cfg.data)?;
    let stream = &corpus.stream;
    // Same held-out protocol as `first_step`: one train-length life on the val
    // side, so deltas here are comparable to the run's `val` logs.
    let (pool_end, _, val) = corpus.train_pool_and_val(cfg.train_bytes, cfg.val_bytes)?;
    let win = val
        .byte_windows(cfg.train_bytes)
        .next()
        .expect("a val window");
    // The qd probe pair, built exactly as `evolve` builds it over the train
    // pool, preserving the named train/validation boundary exactly as evolve
    // does rather than deriving it again from the requested validation tail.
    let (probe_a, probe_b) = {
        let b_start = stream.max_window_start(pool_end, QD_PROBE_BYTES);
        let a = stream.slice_bytes_in_range(0, pool_end, QD_PROBE_BYTES);
        let b = stream.slice_bytes_in_range(b_start, pool_end, QD_PROBE_BYTES);
        let n = a.n_bytes().min(b.n_bytes());
        (a.sub(0, n), b.sub(0, n))
    };
    anyhow::ensure!(
        probe_a.bytes != probe_b.bytes,
        "probe windows are identical — corpus too small for a ctx readout"
    );

    let parent_eval = evaluate_pop(std::slice::from_ref(&parent), &win, &cfg)?;
    let base = parent_eval[0].score;
    let ctx_of = |genomes: &[Vec<f32>]| -> anyhow::Result<Vec<f64>> {
        let sa = evaluate_pop(genomes, &probe_a, &cfg)?;
        let sb = evaluate_pop(genomes, &probe_b, &cfg)?;
        let norm = probe_a.n_bits().max(1) as f64;
        Ok(sa
            .iter()
            .zip(&sb)
            .map(|(a, b)| (a.motor_sketch - b.motor_sketch).abs() / norm)
            .collect())
    };
    let parent_ctx = ctx_of(std::slice::from_ref(&parent))?[0];
    let parent_bin = ctx_bin(parent_ctx);
    println!(
        "parent {path}\n  L={}  charged score = {base:.4} (bpb {:.4})  ctx = {:.3e} (bin {parent_bin})\n",
        parent.len(),
        parent_eval[0].bpb,
        parent_ctx,
    );
    println!(
        "window: {}B held-out val · probes: 2×{}B (train pool head/tail) · N per dose: {N_PER_DOSE}",
        cfg.train_bytes, QD_PROBE_BYTES
    );

    let probe_dose =
        |label: String, n: usize, cfg_k: &Config, ns: u64| -> anyhow::Result<DoseRow> {
            let mut len_births = 0usize;
            let mut len_changed = vec![false; n];
            let children: Vec<Vec<f32>> = (0..n)
                .map(|i| {
                    let mut rng = stream_rng(0x1AB2_9067 ^ ns, i as u64);
                    let (child, entropy) = replicate_with_stats(&mut rng, &parent, cfg_k);
                    if entropy.length_step_applied {
                        len_births += 1;
                        len_changed[i] = true;
                    }
                    child
                })
                .collect();
            let scores = evaluate_pop(&children, &win, &cfg)?;
            let ctx = ctx_of(&children)?;
            // Non-finite scores are dead children; the archive filters them too.
            let deltas: Vec<Option<f64>> = scores
                .iter()
                .map(|s| s.score.is_finite().then_some(s.score - base))
                .collect();
            let improve = deltas
                .iter()
                .filter(|d| matches!(d, Some(d) if *d < 0.0))
                .count();
            let len_improve = deltas
                .iter()
                .zip(&len_changed)
                .filter(|(d, l)| **l && matches!(d, Some(d) if *d < 0.0))
                .count();
            let bin_up = ctx.iter().filter(|c| ctx_bin(**c) > parent_bin).count();
            let escapes: Vec<f64> = deltas
                .iter()
                .zip(&ctx)
                .filter_map(|(d, c)| match d {
                    Some(d) if *d < -JUMP_MARGIN && ctx_bin(*c) > parent_bin => Some(*d),
                    _ => None,
                })
                .collect();
            let mut sorted: Vec<f64> = deltas.iter().flatten().copied().collect();
            sorted.sort_by(f64::total_cmp);
            let row = DoseRow {
                label,
                n,
                improve,
                len_births,
                len_improve,
                bin_up,
                escape: escapes.len(),
                best_escape_delta: escapes.iter().copied().min_by(f64::total_cmp),
                best_delta: sorted.first().copied().unwrap_or(0.0),
                median_delta: sorted.get(sorted.len() / 2).copied().unwrap_or(0.0),
            };
            println!(
                "{:>10}  {:>8}  {:>+9.4}  {:>+9.4}  {:>5}  {:>8}  {:>5}  {:>4}{}",
                row.label,
                format!("{}/{}", row.improve, row.n),
                row.best_delta,
                row.median_delta,
                row.len_births,
                format!("{}/{}", row.len_improve, row.improve),
                row.bin_up,
                row.escape,
                row.best_escape_delta
                    .map_or(String::new(), |d| format!("  (best esc Δ{d:+.4})")),
            );
            Ok(row)
        };

    println!(
        "\n{:>10}  {:>8}  {:>9}  {:>9}  {:>5}  {:>8}  {:>5}  {:>4}",
        "dose", "improve", "best Δ", "median Δ", "lenΔ", "len-imp", "bin↑", "esc"
    );
    for (di, &k) in DOSES.iter().enumerate() {
        let cfg_k = Config {
            birth_mutation_cells: k as f64,
            birth_heavy_tail_p: 0.0,
            ..cfg.clone()
        };
        probe_dose(format!("{k}"), N_PER_DOSE, &cfg_k, di as u64)?;
    }
    // The shipping mixture, exactly as the run draws it — the only row whose
    // counts are per-birth rates.
    let mix = probe_dose("mixture".into(), N_MIXTURE, &cfg, 0xFF)?;

    println!(
        "  (Δ = charged score vs parent, same window; esc = bin↑ and Δ < −{JUMP_MARGIN}; \
         len-imp = improvers that took a length step)"
    );

    println!(
        "\n--- mixture row as per-birth rates (this parent only; under qd it receives \
         pop/cells ≈ {} births/gen at ~300 cells, {} under rank) ---",
        cfg.pop / 300,
        cfg.pop
    );
    println!(
        "  improving: {:.4}/birth   bin↑: {:.4}/birth",
        mix.improve as f64 / mix.n as f64,
        mix.bin_up as f64 / mix.n as f64,
    );
    if mix.escape > 0 {
        println!(
            "  escapes (bin↑ & Δ < −{JUMP_MARGIN}): {:.2e}/birth",
            mix.escape as f64 / mix.n as f64
        );
    } else {
        println!(
            "  escapes (bin↑ & Δ < −{JUMP_MARGIN}): 0/{} → rate < {:.1e}/birth (rule of three)",
            mix.n,
            3.0 / mix.n as f64,
        );
    }
    Ok(())
}
