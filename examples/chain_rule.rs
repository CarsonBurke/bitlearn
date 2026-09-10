//! The first content-conditioned rung: what it scores, and what the road to it
//! costs.
//!
//! `genome::reference::chain_rule_unigram` is the order-0 byte categorical as a
//! real tape — a 1-bit emitter that walks the 255-node within-byte context tree
//! through a self-modifying indirect load. The unit tests prove it emits exactly
//! its fitted conditionals. This asks the three questions that decide what the
//! plateau actually is.
//!
//! 1. **What does it score held out?** The project metric is **val** bpb, so
//!    the table is fitted on the head of the train pool and scored on windows
//!    drawn from the val side — never on text the fit saw. A one- or two-window
//!    verdict is noise (the between-window spread of `bpb − floor` is ~0.24), so
//!    this draws [`N_WINDOWS`] of them, which needs a val region bigger than the
//!    legacy `val_bytes = 16384` setting (two windows). See [`VAL_BYTES`].
//!    The train-pool column is reported alongside because that is what the
//!    *train gate* charges on — "would selection keep it" and "what would it
//!    score as a champion" are different questions and deserve separate rows.
//!    The `marginal_emitter` row is the control that turns "the champion is in
//!    the positional family" from inference into measurement.
//!
//! 2. **What does the road cost?** The scaffold is held perfect and the *table*
//!    is degraded past depth `d`: shallower nodes keep their fitted conditional,
//!    deeper ones fall back. Two fallbacks bracket what a real intermediate
//!    would hold — the level's plain byte-position marginal (the best a
//!    positional arrival could carry, so depth 0 is the incumbent model
//!    re-expressed at `m = 1`) and blank `0.5` (what fresh tape holds). This
//!    prices the `m = 1` entry toll separately from the tree, and shows which
//!    tree levels carry the prize.
//!
//! 3. **What is the table worth as description?** Description length charges
//!    cells a life *reads*, so a node no byte in the window reaches is free.
//!    The convention is uniform, but it is differentially generous to a large
//!    lookup table, so the strict count — every node charged at the `Value`
//!    rate — is reported as the conservative bound. Which nodes a window
//!    reaches is itself window-dependent, so this runs over the same
//!    [`N_WINDOWS`] held-out windows as question 1 and the strict-count margin
//!    is directly comparable with the charged one.
//!
//! Run: `cargo run --release --example chain_rule -- [champion.json] [save_chain.json]`
//!
//! The optional second argument saves the chain tape itself, so the landscape
//! probes (`jump_probe`, `hill_probe`) can start from it.
use bitlearn::chem::{eval_genome_traced, kt_flag_bits, CellRole};
use bitlearn::config::{Config, Device};
use bitlearn::data::BitSlice;
use bitlearn::eval::evaluate_pop;
use bitlearn::fitness::byte_pos_marginal_bpb;
use bitlearn::genome::reference::{
    chain_rule_unigram, marginal_emitter, ChainFit, Lag1Fit, CHAIN_NODES,
};

/// Text the table is fitted on: the head of the train pool, which no scoring
/// window below revisits.
const FIT_BYTES: usize = 65536;
/// Windows drawn per side for the held-out question.
const N_WINDOWS: usize = 64;
/// Val region this diagnostic reserves — enough for [`N_WINDOWS`] independent
/// held-out windows, and roughly the size of the corpus's own `val.jsonl`.
///
/// The legacy default was `val_bytes = 16384`: two 8 KiB windows, against a
/// between-window sd of ~0.24 bpb. Production now preserves the named split
/// and validates on 4,000,000 decoded bytes; this diagnostic keeps a nearby
/// power-of-two size for its fixed 64-window report.
const VAL_BYTES: usize = 4_000_000;

fn stats(xs: &[f64]) -> (f64, f64) {
    let n = xs.len().max(1) as f64;
    let m = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (m, var.sqrt())
}

/// Description bits if **every** table node were charged, not only the nodes
/// this window's text visits.
///
/// `CellTrace` charges `read_first` cells, so a node the window never reaches
/// costs nothing. That is the right convention for "what must a receiver be told
/// to reproduce *this life*", and it is applied to every organism equally — but a
/// 255-cell table is the shape it flatters most, so the honest bound adds the
/// unvisited nodes at the same `Value` rate the visited ones pay.
fn strict_description_bits(
    g: &[f32],
    w: &BitSlice<'_>,
    cfg: &Config,
    table: usize,
) -> (f64, usize) {
    let (ev, trace) = eval_genome_traced(g, w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget);
    let charged = trace.description_bits(ev.n_steps);
    let payload = CellRole::Value.bits(g.len(), ev.n_steps);

    // The shipping charge splits into a KT-coded flag sequence over the cells
    // this window read plus a payload per nonblank one. Charging the unvisited
    // nodes too means *extending that flag sequence*, not appending flat bits:
    // the flag code is not additive per cell, so the strict total has to be
    // recomputed from the extended counts.
    let (mut n_flags, mut n_nonblank) = (0usize, 0usize);
    for i in 0..g.len() {
        if trace.read_first[i] {
            n_flags += 1;
            n_nonblank += usize::from(!trace.birth_blank[i]);
        }
    }
    let (mut extra_flags, mut extra_nonblank) = (0usize, 0usize);
    for i in table..table + CHAIN_NODES {
        if trace.read_first[i] {
            continue;
        }
        extra_flags += 1;
        extra_nonblank += usize::from(g[i] != 0.5);
    }
    let visited = CHAIN_NODES - extra_flags;
    let strict = charged - kt_flag_bits(n_flags, n_nonblank)
        + kt_flag_bits(n_flags + extra_flags, n_nonblank + extra_nonblank)
        + extra_nonblank as f64 * payload;
    (strict, visited)
}

/// The chain fit with every node past depth `d` replaced by a fallback:
/// the level's byte-position marginal, or blank `0.5`.
fn degrade(fit: &ChainFit, clock: &ChainFit, d: usize, blank: bool) -> ChainFit {
    let mut f = fit.clone();
    for b in d..8usize {
        for prefix in 0..(1usize << b) {
            let node = (1 << b) - 1 + prefix;
            f.probs[node] = if blank { 0.5 } else { clock.probs[node] };
        }
    }
    f
}

fn main() -> anyhow::Result<()> {
    let champ_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "runs/qd1/best_genome.json".to_string());
    let champion: Vec<f32> = serde_json::from_str(&std::fs::read_to_string(&champ_path)?)?;

    let base = Config::default();
    let corpus = bitlearn::data::load_corpus(&base.data)?;
    let stream = &corpus.stream;
    // Held-out side, widened so the val verdict rests on `N_WINDOWS` draws
    // rather than the shipping two. The fit window stays on the train side.
    let (pool_end, _, _) = corpus.train_pool_and_val(base.train_bytes, VAL_BYTES)?;
    let (val_start, _) = stream.split_val_bytes(VAL_BYTES);
    let (ship_val_start, _) = stream.split_val_bytes(base.val_bytes);

    let fit_win = stream.slice_bytes_in_range(0, stream.n_cp(), FIT_BYTES);
    let fit = ChainFit::from_window(&fit_win);
    let clock = fit.to_clock(&fit_win);
    let chain = chain_rule_unigram(base.n_init, &fit);
    let flat = marginal_emitter(base.n_init, &Lag1Fit::from_window(&fit_win));
    println!(
        "corpus {:.1} MB ({:.1} MB train pool) · fit: first {} B → {CHAIN_NODES} nodes · \
         in-sample {:.4} bpb\n",
        stream.n_bytes() as f64 / 1e6,
        stream.slice(0, pool_end).n_bytes() as f64 / 1e6,
        fit_win.n_bytes(),
        fit.bpb(&fit_win, base.eps),
    );

    // ---- 1. What does it score held out? -----------------------------------
    let cfg = Config {
        device: Device::Cpu,
        ..base.clone()
    };
    let genomes = vec![champion.clone(), chain.clone(), flat.clone()];
    let names = ["champion", "chain", "marginal"];
    println!(
        "val side: {:.1} MB reserved here ({N_WINDOWS} windows sampled); the shipping \
         val_bytes = {} would give {} window(s)\n",
        (stream.n_bytes() - stream.slice(0, val_start).n_bytes()) as f64 / 1e6,
        base.val_bytes,
        (stream.n_bytes() - stream.slice(0, ship_val_start).n_bytes()) / cfg.train_bytes,
    );
    for (side, lo, hi) in [
        ("VAL (held out)", val_start, stream.n_cp()),
        ("train pool", 0, pool_end),
    ] {
        let span = stream.slice(lo, hi.saturating_sub(lo)).n_bytes();
        let stride_cp = ((hi - lo) / N_WINDOWS).max(1);
        let mut vs_floor = [(); 3].map(|_| Vec::with_capacity(N_WINDOWS));
        let mut raw_bpb = [(); 3].map(|_| Vec::with_capacity(N_WINDOWS));
        let (mut margin, mut wins) = (Vec::with_capacity(N_WINDOWS), 0usize);
        for k in 0..N_WINDOWS {
            let win = stream.slice_bytes_in_range(lo + k * stride_cp, hi, cfg.train_bytes);
            let floor = byte_pos_marginal_bpb(&win, cfg.eps);
            let s = evaluate_pop(&genomes, &win, &cfg)?;
            for (i, (v, r)) in vs_floor.iter_mut().zip(raw_bpb.iter_mut()).enumerate() {
                v.push(s[i].bpb - floor);
                r.push(s[i].bpb);
            }
            margin.push(s[0].score - s[1].score);
            wins += usize::from(s[1].score < s[0].score);
        }
        println!(
            "=== {side}: {N_WINDOWS} windows over {:.1} MB, {} B each ===",
            span as f64 / 1e6,
            cfg.train_bytes
        );
        for ((name, v), r) in names.iter().zip(&vs_floor).zip(&raw_bpb) {
            let (m, sd) = stats(v);
            let (rm, rsd) = stats(r);
            println!(
                "  {name:>9}  bpb {rm:.4} ± {rsd:.4}   bpb − floor {m:>+8.4} ± {sd:.4}   \
                 below floor on {:>2}/{N_WINDOWS}",
                v.iter().filter(|x| **x < 0.0).count()
            );
        }
        let (mm, msd) = stats(&margin);
        println!(
            "  charged margin (champion − chain) {mm:+.4} ± {msd:.4}, chain ahead on {wins}/{N_WINDOWS}\n"
        );
    }

    // ---- 2. What does the road cost? ---------------------------------------
    for train_bytes in [8192usize, 65536] {
        let cfg = Config {
            device: Device::Cpu,
            train_bytes,
            hard_ops_budget: base.ops_per_step * 8 * train_bytes,
            val_bytes: base.val_bytes.max(2 * train_bytes),
            ..base.clone()
        };
        let (vs, _) = stream.split_val_bytes(cfg.val_bytes);
        let win = stream.slice_bytes_in_range(vs, stream.n_cp(), train_bytes);
        let floor = byte_pos_marginal_bpb(&win, cfg.eps);
        let champ = evaluate_pop(std::slice::from_ref(&champion), &win, &cfg)?[0].score;
        println!(
            "=== the road: partial constructions at {train_bytes} B \
             (floor {floor:.4}, champion charged {champ:.4}) ==="
        );
        println!(
            "{:>5} {:>6} {:>10} {:>11} {:>8} {:>10} {:>11}",
            "depth", "nodes", "marg chgd", "Δ champ", "bpb", "blank chgd", "Δ champ"
        );
        for d in 0..=8usize {
            let tapes: Vec<Vec<f32>> = [false, true]
                .iter()
                .map(|&blank| chain_rule_unigram(base.n_init, &degrade(&fit, &clock, d, blank)))
                .collect();
            let s = evaluate_pop(&tapes, &win, &cfg)?;
            println!(
                "{d:>5} {:>6} {:>10.4} {:>+11.4} {:>8.4} {:>10.4} {:>+11.4}",
                (1usize << d) - 1,
                s[0].score,
                s[0].score - champ,
                s[0].bpb,
                s[1].score,
                s[1].score - champ,
            );
        }
        println!();
    }

    // ---- 3. What is the table worth as description? ------------------------
    // Over the same held-out windows as section 1, so the strict-count margin is
    // comparable with the charged one rather than a single-window anecdote: the
    // visited-node set is itself window-dependent.
    // Mirrors `chain_rule_unigram`'s layout: 17 words, six scalars, eight ring
    // cells, then the table.
    let table = bitlearn::genome::seeds::predict_entry(base.n_init) + 17 * 4 + 6 + 8;
    let stride_cp = ((stream.n_cp() - val_start) / N_WINDOWS).max(1);
    let mut charged_b = Vec::with_capacity(N_WINDOWS);
    let mut strict_b = Vec::with_capacity(N_WINDOWS);
    let mut visited = Vec::with_capacity(N_WINDOWS);
    let mut win_bytes = Vec::with_capacity(N_WINDOWS);
    let (mut strict_margin, mut strict_wins) = (Vec::with_capacity(N_WINDOWS), 0usize);
    for k in 0..N_WINDOWS {
        let win =
            stream.slice_bytes_in_range(val_start + k * stride_cp, stream.n_cp(), cfg.train_bytes);
        let s = evaluate_pop(&[champion.clone(), chain.clone()], &win, &cfg)?;
        let (strict, n_visited) = strict_description_bits(&chain, &win, &cfg, table);
        charged_b.push(s[1].description_bits);
        strict_b.push(strict);
        visited.push(n_visited as f64);
        // The score's own denominator: `slice_bytes_in_range` seeks to the next
        // codepoint start, so a window can overshoot `train_bytes` by up to 3 B
        // (and the last one can fall short). Reusing `cfg.train_bytes` here
        // would price the swapped-in strict term on a denominator the score
        // never used.
        let bytes = (s[1].n_pred / 8) as f64;
        win_bytes.push(bytes);
        // Only the chain pays the correction — the champion carries no table.
        // Its own read-first slack is real but two orders smaller (+0.002 bpb),
        // and correcting it too would move the margin *up*, so charging it
        // nothing keeps this bound on the conservative side.
        let corrected = s[1].score - s[1].description_bpb + strict / bytes;
        strict_margin.push(s[0].score - corrected);
        strict_wins += usize::from(corrected < s[0].score);
    }
    let ((cb, _), (sb, _)) = (stats(&charged_b), stats(&strict_b));
    let ((vis, _), (sm, smsd)) = (stats(&visited), stats(&strict_margin));
    let bytes = stats(&win_bytes).0;
    // The textbook per-parameter MDL charge, for contrast: a parameter is worth
    // `0.5·log2(n)` bits when `n` observations informed it, so a node the fit
    // window barely reached is not identifiable to the substrate's flat 8 b and
    // should not be charged as if it were. This is the *defensible estimate*;
    // the strict count above is an upper bound. Together they bracket the
    // honest charge, which is a stronger claim than either alone.
    let mdl_b: f64 = fit
        .counts
        .iter()
        .map(|&n| 0.5 * n.max(1.0).log2())
        .sum::<f64>();
    let observed = fit.counts.iter().filter(|&&n| n > 0.0).count();
    println!(
        "=== description accounting, {N_WINDOWS} held-out {} B windows ===\n  \
         charged (nodes the window visits) {cb:>6.0} b = {:.4} bpb   [{vis:.0} of {CHAIN_NODES} \
         nodes reached]\n  \
         strict  (all {CHAIN_NODES} nodes)         {sb:>6.0} b = {:.4} bpb\n  \
         MDL     (0.5·log2 n per node)     {mdl_b:>6.0} b = {:.4} bpb   [{observed} of \
         {CHAIN_NODES} nodes observed by the fit]\n  \
         strict-count margin (champion − chain) {sm:+.4} ± {smsd:.4}, chain ahead on \
         {strict_wins}/{N_WINDOWS}\n  \
         → the honest charge is bracketed: strict is an upper bound, MDL the defensible \
         estimate ({:+.4} margin)",
        cfg.train_bytes,
        cb / bytes,
        sb / bytes,
        mdl_b / bytes,
        sm + (sb - mdl_b) / bytes,
    );

    if let Some(save) = std::env::args().nth(2) {
        if let Some(dir) = std::path::Path::new(&save).parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&save, serde_json::to_string(&chain)?)?;
        println!("\nchain tape saved → {save}");
    }
    Ok(())
}
