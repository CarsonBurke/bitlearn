//! Does the charged landscape become climbable when the window grows?
//!
//! `jump_probe` measured the neighbourhood of a plateau champion at the
//! shipping 8 KiB economy: ~1% of births improve, all by < 0.005, none toward
//! conditioning. The rent arithmetic says why — description rent is
//! `bits / window`, so at 8 KiB the hand-built conditioner loses ~0.2 charged
//! to the lean champion, while at 64 KiB it wins. This asks the operational
//! follow-up: **can a search actually walk there?** A (1+λ) hill climb from
//! the champion, children through the real birth operator (shipping dose
//! mixture), accepting strict charged-score improvement on a fixed held-out
//! window. Run it once per economy:
//!
//!   - 8 KiB (control): expect what three full runs measured — a stall at the
//!     marginal floor, ctx pinned at leakage scale.
//!   - 64 KiB (treatment): if the rung pays *and* is connected, the walk should
//!     drop below its window's static-marginal floor with ctx growing decades.
//!     If it still stalls, the valley is not (only) rent — the road itself is
//!     missing, and no window size fixes that.
//!
//! Deliberately resumable in small slices — pass the previous run's `out.json`
//! as the next run's input; each invocation at the default λ=64 × 50 iters is
//! a few minutes of CPU (≈5 min at 64 KiB, well under a minute at 8 KiB) and
//! zero GPU. Acceptance is on one fixed window, so this measures the
//! landscape's connectivity, not generalization: confirm any climb on the
//! run's val protocol before believing it.
//!
//! Two modes. `greedy` accepts only strict improvement — it measures whether a
//! monotone path exists, and (measured) it extracts ~0.03 charged of
//! refinements from the qd1 champion at 64 KiB and then stalls hard, with a
//! sliver of genuine conditioning (in-sample bpb 0.003 below the marginal
//! floor, ctx still at leakage scale). `neutral` adds the mechanism greedy
//! lacks and populations have: when no child improves, the walker moves to a
//! uniformly random child whose score is *no worse* (96.5 % of single
//! mutations are exactly neutral, so the neutral network is vast) — drift
//! until some neighbourhood offers an improving step. Score never worsens in
//! either mode.
//!
//! Run: `cargo run --release --example hill_probe -- \
//!         <in.json> <out.json> [train_bytes=65536] [iters=50] [lambda=64] [seed=0] [mode=greedy|neutral]`

use bitlearn::config::{Config, Device};
use bitlearn::data::ByteStream;
use bitlearn::eval::evaluate_pop;
use bitlearn::fitness::byte_pos_marginal_bpb;
use bitlearn::genome::replicate;
use bitlearn::rng::stream_rng;

const QD_PROBE_BYTES: usize = 1024;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let in_path = args
        .next()
        .unwrap_or_else(|| "runs/qd1/best_genome.json".into());
    let out_path = args
        .next()
        .unwrap_or_else(|| "runs/hill_probe/walker.json".into());
    let train_bytes: usize = args.next().map_or(Ok(65536), |s| s.parse())?;
    let iters: usize = args.next().map_or(Ok(50), |s| s.parse())?;
    let lambda: usize = args.next().map_or(Ok(64), |s| s.parse())?;
    let seed: u64 = args.next().map_or(Ok(0), |s| s.parse())?;
    let neutral = match args.next().as_deref() {
        None | Some("greedy") => false,
        Some("neutral") => true,
        Some(m) => anyhow::bail!("unknown mode {m:?} (greedy|neutral)"),
    };

    // The candidate economy: window and the budget the run would auto-derive
    // for it (`--hard-ops-budget 0` ⇒ ops_per_step × 8 × train_bytes), so the
    // per-step share — the physics — is identical across economies and only
    // the two rents move. `val_bytes` must hold at least one train-length
    // window since the walk scores on the val side.
    let base = Config::default();
    let cfg = Config {
        device: Device::Cpu,
        train_bytes,
        hard_ops_budget: base.ops_per_step * 8 * train_bytes,
        val_bytes: base.val_bytes.max(2 * train_bytes),
        ..base
    };

    let corpus = bitlearn::data::load_corpus(&cfg.data)?;
    let stream = ByteStream::from_utf8_bytes(&corpus.bytes);
    let (val_start, _) = stream.split_val_bytes(cfg.val_bytes);
    let val = stream.slice(val_start, stream.n_cp() - val_start);
    let win = val
        .byte_windows(cfg.train_bytes)
        .next()
        .expect("a val window");
    let floor = byte_pos_marginal_bpb(&win, cfg.eps);
    let (probe_a, probe_b) = {
        let b_start = stream.max_window_start(val_start, QD_PROBE_BYTES);
        let a = stream.slice_bytes_in_range(0, val_start, QD_PROBE_BYTES);
        let b = stream.slice_bytes_in_range(b_start, val_start, QD_PROBE_BYTES);
        let n = a.n_bytes().min(b.n_bytes());
        (a.sub(0, n), b.sub(0, n))
    };
    let ctx_of = |g: &Vec<f32>| -> anyhow::Result<f64> {
        let sa = evaluate_pop(std::slice::from_ref(g), &probe_a, &cfg)?;
        let sb = evaluate_pop(std::slice::from_ref(g), &probe_b, &cfg)?;
        Ok((sa[0].motor_sketch - sb[0].motor_sketch).abs() / probe_a.n_bits().max(1) as f64)
    };

    let mut walker: Vec<f32> = serde_json::from_str(&std::fs::read_to_string(&in_path)?)?;
    let s = &evaluate_pop(std::slice::from_ref(&walker), &win, &cfg)?[0];
    let (mut score, start_score) = (s.score, s.score);
    println!(
        "hill_probe: {in_path} → {out_path}\n  economy: {}B window, budget {} · λ={lambda} iters={iters} seed={seed} mode={}\n  \
         start: charged={score:.4} bpb={:.4} desc={:.0}b L={} ctx={:.3e}\n  \
         static-marginal floor of this window: {floor:.4} bpb\n",
        cfg.train_bytes,
        cfg.hard_ops_budget,
        if neutral { "neutral" } else { "greedy" },
        s.bpb,
        s.description_bits,
        walker.len(),
        ctx_of(&walker)?,
    );

    let mut accepted = 0usize;
    let mut drifted = 0usize;
    // Separate stream for the neutral tie choice, so mode never perturbs the
    // birth draws.
    let mut drift_rng = stream_rng(0xD21F_7000 ^ seed, 0);
    for it in 0..iters {
        let children: Vec<Vec<f32>> = (0..lambda)
            .map(|i| {
                let mut rng = stream_rng(0x411C_10B5 ^ seed, (it * lambda + i) as u64);
                replicate(&mut rng, &walker, &cfg)
            })
            .collect();
        let scores = evaluate_pop(&children, &win, &cfg)?;
        let best = scores
            .iter()
            .enumerate()
            .filter(|(_, s)| s.score.is_finite())
            .min_by(|a, b| a.1.score.total_cmp(&b.1.score));
        if let Some((bi, bs)) = best {
            if bs.score < score {
                walker = children[bi].clone();
                accepted += 1;
                println!(
                    "  iter {it:>4}: accept  charged={:.4} (Δ{:+.4})  bpb={:.4}  desc={:.0}b  L={}  ctx={:.3e}",
                    bs.score,
                    bs.score - score,
                    bs.bpb,
                    bs.description_bits,
                    walker.len(),
                    ctx_of(&walker)?,
                );
                score = bs.score;
                continue;
            }
        }
        if neutral {
            let ties: Vec<usize> = scores
                .iter()
                .enumerate()
                .filter(|(_, s)| s.score.is_finite() && s.score <= score)
                .map(|(i, _)| i)
                .collect();
            if !ties.is_empty() {
                use rand::Rng;
                let pick = ties[drift_rng.gen_range(0..ties.len())];
                score = scores[pick].score;
                walker = children[pick].clone();
                drifted += 1;
            }
        }
    }

    let s = &evaluate_pop(std::slice::from_ref(&walker), &win, &cfg)?[0];
    println!(
        "\naccepted {accepted}/{iters} steps (drifted {drifted}) · charged {start_score:.4} → {score:.4} (Δ{:+.4})\n  \
         bpb {:.4} vs floor {floor:.4} ({})  ctx={:.3e}",
        score - start_score,
        s.bpb,
        if s.bpb < floor { "BELOW the static-marginal floor" } else { "still above the floor" },
        ctx_of(&walker)?,
    );
    // Acceptance runs on window #0, so window #0 progress alone could be
    // memorization. The walk only counts if it transfers.
    if let Some(w1) = val.byte_windows(cfg.train_bytes).nth(1) {
        let floor1 = byte_pos_marginal_bpb(&w1, cfg.eps);
        let t = &evaluate_pop(std::slice::from_ref(&walker), &w1, &cfg)?[0];
        println!(
            "transfer (window #1, never used for acceptance): charged={:.4} bpb={:.4} vs floor {floor1:.4} ({})",
            t.score,
            t.bpb,
            if t.bpb < floor1 { "BELOW floor" } else { "above floor" },
        );
    }
    if let Some(dir) = std::path::Path::new(&out_path).parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&out_path, serde_json::to_string(&walker)?)?;
    println!("walker saved → {out_path} (pass it back in to continue the climb)");
    Ok(())
}
