//! Reachability probe for the boolean-feedback substrate.
//!
//! The fixed VM line learned its central lesson from probes like this one
//! (`hill_probe`, `jump_probe`): expressibility is cheap to prove and worth
//! almost nothing; what decides a substrate is whether the *real birth
//! operator* can walk from a random founder to the first predictive rungs
//! under fitness noise. This probe measures that for `boolean-feedback-v1`
//! with the CPU reference scorer and the production mutation event
//! (`substrate::apply_mutation_event`):
//!
//! 1. Analytic ladder on the scored bytes: coin, best single constant,
//!    best per-bit-position constant (the "clock" rung), and a fitted
//!    order-0 within-byte chain-rule tree. Harness numbers, not organisms.
//! 2. A constructed constant genome (prediction routed to ZERO/ONE wires)
//!    scored through the real machine -- the first rung as a real circuit.
//! 3. Random-founder bpb distribution at the shipped layout.
//! 4. Mutant neighbourhoods (dose 1 and the shipped dose 8) around a random
//!    founder, the constant genome, and an evolved champion if given:
//!    expressed / improving fractions and the best/median step. This is the
//!    local geometry selection actually climbs.
//! 5. A greedy (1+lambda) hill climb from the best founder on one fixed
//!    window -- a maximal-overfit stress test of the operator at that
//!    evidence size, *not* a model of rotating-window population selection.
//! 6. For a champion: honest-window bpb, byte-shuffled control (rules out
//!    cross-byte-order conditioning only), byte-permuted control (the
//!    decisive static-vs-adaptive test: a fitted static predictor collapses
//!    under relabeling, an online one re-acquires), and informative vs
//!    neutral vs opposite prefix suffix losses over multiple windows.
//!
//! Everything is scored on bytes the probe reads directly; slices are taken
//! from fixed offsets so neighbourhood comparisons are paired, and final
//! confirmations use a disjoint tail slice.
//!
//! Run (from the worktree root):
//! `cargo run --release --example boolean_reach -- \
//!   runs/substrate_seed1/sources/train.bin \
//!   [../../runs/boolean-feedback-v1/best.json]`

use bitlearn::rng::stream_rng;
use bitlearn::substrate::{
    apply_mutation_event, byte_permutation, probability, relabel_bytes, sample_genome,
    score_reference, Gate, Genome, Layout, ScoreRequest,
};
use rand::seq::SliceRandom;
use rayon::prelude::*;
use std::time::Instant;

const SEED: u64 = 20260913;
/// Paired comparison window for neighbourhoods (probe-cheap, honestly noisy).
const PROBE_BYTES: usize = 1024;
/// Window for founder distribution and hill-climb acceptance.
const CLIMB_BYTES: usize = 2048;
/// Disjoint confirmation window.
const CONFIRM_BYTES: usize = 32_768;
const FOUNDERS: usize = 128;
const NEIGHBOURS: usize = 256;
const CLIMB_ROUNDS: usize = 120;
const CLIMB_LAMBDA: usize = 32;

fn bpb(layout: &Layout, genome: &Genome, bytes: &[u8]) -> f64 {
    let request = ScoreRequest {
        neutral_prefix_bits: 0,
        score_start_bit: 0,
        score_end_bit: bytes.len() * 8,
        capture_terminal: false,
    };
    let (loss, _) = score_reference(layout, genome, bytes, bytes, &request).unwrap();
    loss / bytes.len() as f64
}

fn suffix_bpb(layout: &Layout, genome: &Genome, bytes: &[u8], neutral_prefix: bool) -> f64 {
    let half_bits = bytes.len() * 4;
    let request = ScoreRequest {
        neutral_prefix_bits: if neutral_prefix { half_bits } else { 0 },
        score_start_bit: half_bits,
        score_end_bit: bytes.len() * 8,
        capture_terminal: false,
    };
    let (loss, _) = score_reference(layout, genome, bytes, bytes, &request).unwrap();
    loss / (bytes.len() / 2) as f64
}

fn bits_of(bytes: &[u8]) -> impl Iterator<Item = (usize, u32)> + '_ {
    bytes.iter().enumerate().flat_map(|(i, &b)| {
        (0..8).map(move |j| (i * 8 + j, ((b >> (7 - j)) & 1) as u32))
    })
}

fn analytic_ladder(train: &[u8], test: &[u8]) -> (f64, f64, f64) {
    // Best single constant and per-position constants fitted on train.
    let mut pos = [(0u64, 0u64); 8];
    let mut tot = (0u64, 0u64);
    for (i, bit) in bits_of(train) {
        pos[i % 8].0 += bit as u64;
        pos[i % 8].1 += 1;
        tot.0 += bit as u64;
        tot.1 += 1;
    }
    let p_all = (tot.0 as f64 + 0.5) / (tot.1 as f64 + 1.0);
    let p_pos: Vec<f64> = pos
        .iter()
        .map(|&(o, n)| (o as f64 + 0.5) / (n as f64 + 1.0))
        .collect();
    // Order-0 within-byte chain-rule tree: node = (depth, prefix), KT counts.
    let mut ones = [0u64; 512];
    let mut total = [0u64; 512];
    for &b in train {
        let mut node = 1usize;
        for j in 0..8 {
            let bit = ((b >> (7 - j)) & 1) as usize;
            total[node] += 1;
            ones[node] += bit as u64;
            node = 2 * node + bit;
        }
    }
    let (mut l_const, mut l_pos, mut l_tree) = (0.0, 0.0, 0.0);
    for &b in test {
        let mut node = 1usize;
        for j in 0..8 {
            let bit = ((b >> (7 - j)) & 1) as f64;
            let p_tree = (ones[node] as f64 + 0.5) / (total[node] as f64 + 1.0);
            for (loss, p) in [
                (&mut l_const, p_all),
                (&mut l_pos, p_pos[j]),
                (&mut l_tree, p_tree),
            ] {
                *loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
            }
            node = 2 * node + bit as usize;
        }
    }
    let n = test.len() as f64;
    (l_const / n, l_pos / n, l_tree / n)
}

/// Prediction bits routed to the constant ZERO/ONE wires; memory retained.
/// This is the first rung as an actual genome in this representation.
fn constant_genome(layout: &Layout, q: u32) -> Genome {
    let zero = layout.state_bits as u32;
    let one = zero + 1;
    Genome {
        gates: (0..layout.gates)
            .map(|_| Gate {
                sources: [zero, zero, zero],
                table: 0,
            })
            .collect(),
        initial_state: vec![0; layout.state_bits],
        next_state: (0..layout.state_bits as u32).collect(),
        outputs: (0..layout.prediction_bits)
            .map(|k| if (q >> k) & 1 == 1 { one } else { zero })
            .collect(),
        initial_prediction: q,
    }
}

fn neighbourhood(
    label: &str,
    layout: &Layout,
    parent: &Genome,
    bytes: &[u8],
    dose: usize,
    stream: u64,
) {
    let parent_bpb = bpb(layout, parent, bytes);
    let deltas: Vec<f64> = (0..NEIGHBOURS)
        .into_par_iter()
        .map(|i| {
            let mut rng = stream_rng(SEED ^ stream, i as u64);
            let mut child = parent.clone();
            for _ in 0..dose {
                apply_mutation_event(layout, &mut child, &mut rng);
            }
            bpb(layout, &child, bytes) - parent_bpb
        })
        .collect();
    let mut sorted = deltas.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let expressed = deltas.iter().filter(|d| d.abs() > 1e-9).count() as f64 / NEIGHBOURS as f64;
    let improving = deltas.iter().filter(|&&d| d < -1e-9).count() as f64 / NEIGHBOURS as f64;
    println!(
        "  {label} dose {dose}: parent {parent_bpb:.4} | expressed {expressed:.3} \
         improving {improving:.3} | best {:+.4} p25 {:+.4} median {:+.4}",
        sorted[0],
        sorted[NEIGHBOURS / 4],
        sorted[NEIGHBOURS / 2],
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("runs/substrate_seed1/sources/train.bin");
    let data = std::fs::read(data_path).expect("read data file");
    assert!(data.len() > 1_000_000, "probe expects a large text file");

    let layout = Layout {
        gates: 256,
        state_bits: 128,
        prediction_bits: 16,
    };
    // Fixed slices: fit window, paired probe window, climb window, and a
    // disjoint confirmation tail far from everything else.
    let fit = &data[0..65_536];
    let probe = &data[100_000..100_000 + PROBE_BYTES];
    let climb = &data[200_000..200_000 + CLIMB_BYTES];
    let confirm = &data[data.len() - CONFIRM_BYTES..];

    let t0 = Instant::now();
    println!("== analytic ladder (fit 64KiB -> confirm {CONFIRM_BYTES}B) ==");
    let (c, p, t) = analytic_ladder(fit, confirm);
    println!("  coin 8.0000 | best constant {c:.4} | per-position constant {p:.4} | order-0 byte tree {t:.4}");

    // Best constant as a prediction code on the shipped grid.
    let ones: u32 = bits_of(fit).map(|(_, b)| b).sum();
    let p_hat = ones as f64 / (fit.len() * 8) as f64;
    let q = (0..=layout.prediction_mask())
        .min_by(|&a, &b| {
            (probability(&layout, a) - p_hat)
                .abs()
                .total_cmp(&(probability(&layout, b) - p_hat).abs())
        })
        .unwrap();
    let konst = constant_genome(&layout, q);
    println!(
        "  constructed constant genome (q={q}, p={:.4}): probe {:.4} confirm {:.4}",
        probability(&layout, q),
        bpb(&layout, &konst, probe),
        bpb(&layout, &konst, confirm),
    );

    println!("== random founders (n={FOUNDERS}, climb window) ==");
    let founders: Vec<Genome> = (0..FOUNDERS)
        .map(|i| {
            let mut rng = stream_rng(SEED, 10_000 + i as u64);
            sample_genome(&layout, &mut rng)
        })
        .collect();
    let mut scores: Vec<(f64, usize)> = founders
        .par_iter()
        .enumerate()
        .map(|(i, g)| (bpb(&layout, g, climb), i))
        .collect();
    scores.sort_by(|a, b| a.0.total_cmp(&b.0));
    let median = scores[FOUNDERS / 2].0;
    let mean = scores.iter().map(|s| s.0).sum::<f64>() / FOUNDERS as f64;
    println!(
        "  best {:.4} median {median:.4} mean {mean:.4} worst {:.4}",
        scores[0].0,
        scores[FOUNDERS - 1].0
    );
    let best_founder = founders[scores[0].1].clone();
    let median_founder = founders[scores[FOUNDERS / 2].1].clone();

    println!("== mutant neighbourhoods (n={NEIGHBOURS}, probe window, paired) ==");
    neighbourhood("median founder", &layout, &median_founder, probe, 1, 1);
    neighbourhood("median founder", &layout, &median_founder, probe, 8, 2);
    neighbourhood("best founder  ", &layout, &best_founder, probe, 1, 3);
    neighbourhood("best founder  ", &layout, &best_founder, probe, 8, 4);
    neighbourhood("constant genome", &layout, &konst, probe, 1, 5);
    neighbourhood("constant genome", &layout, &konst, probe, 8, 6);

    println!("== greedy hill climb from best founder (1+{CLIMB_LAMBDA}, dose 1) ==");
    let mut current = best_founder.clone();
    let mut current_bpb = bpb(&layout, &current, climb);
    println!("  round 0: {current_bpb:.4}");
    for round in 1..=CLIMB_ROUNDS {
        let children: Vec<(f64, Genome)> = (0..CLIMB_LAMBDA)
            .into_par_iter()
            .map(|i| {
                let mut rng = stream_rng(SEED ^ 0xC11B, (round * CLIMB_LAMBDA + i) as u64);
                let mut child = current.clone();
                apply_mutation_event(&layout, &mut child, &mut rng);
                (bpb(&layout, &child, climb), child)
            })
            .collect();
        let (best_child_bpb, best_child) = children
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        if best_child_bpb < current_bpb - 1e-9 {
            current = best_child;
            current_bpb = best_child_bpb;
        }
        if round % 20 == 0 || round == CLIMB_ROUNDS {
            println!("  round {round}: {current_bpb:.4}");
        }
    }
    println!(
        "  climbed genome on disjoint confirm window: {:.4} (constant rung {c:.4})",
        bpb(&layout, &current, confirm)
    );

    if let Some(champion_path) = args.get(2) {
        println!("== champion: {champion_path} ==");
        // Diagnosis only: parse the frozen champion straight out of the
        // snapshot JSON. `load_champion` rightly refuses when the
        // implementation digest differs from the recording binary (any
        // later source edit trips it), but a *read-only diagnosis* of an
        // old champion must not require resurrecting that binary; the CPU
        // reference scorer defines the semantics being measured.
        let raw: serde_json::Value = serde_json::from_slice(
            &std::fs::read(champion_path).expect("read champion snapshot"),
        )
        .expect("parse champion snapshot");
        let clayout: Layout =
            serde_json::from_value(raw["layout"].clone()).expect("champion layout");
        let champion: Genome = serde_json::from_value(raw["best"]["individual"]["genome"].clone())
            .expect("champion genome");
        assert_eq!(clayout, layout, "champion layout differs from probe layout");
        let real = bpb(&layout, &champion, confirm);
        let mut shuffled = confirm.to_vec();
        shuffled.shuffle(&mut stream_rng(SEED, 777));
        let shuf = bpb(&layout, &champion, &shuffled);
        // Permuted control: 4 KiB lives, fresh permutation per life.
        let permuted: f64 = confirm
            .chunks(4096)
            .enumerate()
            .map(|(i, chunk)| {
                let perm = byte_permutation(&mut stream_rng(SEED ^ 0x9E37, i as u64));
                bpb(&layout, &champion, &relabel_bytes(chunk, &perm)) * chunk.len() as f64
            })
            .sum::<f64>()
            / confirm.len() as f64;
        println!("  confirm bpb {real:.4} | byte-shuffled {shuf:.4} (gap {:+.4}) | byte-permuted lives {permuted:.4}", shuf - real);
        // Prefix conditions over 8 disjoint 4 KiB windows: suffix loss after
        // informative, neutral (ports zeroed), and opposite (complemented
        // input bytes) prefixes. Report mean paired gaps.
        let (mut g_neutral, mut g_opposite) = (0.0, 0.0);
        for chunk in confirm.chunks(4096) {
            let informative = suffix_bpb(&layout, &champion, chunk, false);
            g_neutral += suffix_bpb(&layout, &champion, chunk, true) - informative;
            let mut opposite = chunk.to_vec();
            for b in &mut opposite[..chunk.len() / 2] {
                *b = !*b;
            }
            let request = ScoreRequest {
                neutral_prefix_bits: 0,
                score_start_bit: chunk.len() * 4,
                score_end_bit: chunk.len() * 8,
                capture_terminal: false,
            };
            let (loss, _) =
                score_reference(&layout, &champion, &opposite, &opposite, &request).unwrap();
            g_opposite += loss / (chunk.len() / 2) as f64 - informative;
        }
        let nw = confirm.chunks(4096).count() as f64;
        println!(
            "  suffix gaps vs informative prefix ({nw:.0} windows): neutral {:+.4} | opposite {:+.4}",
            g_neutral / nw,
            g_opposite / nw,
        );
        neighbourhood("champion      ", &layout, &champion, probe, 1, 7);
        neighbourhood("champion      ", &layout, &champion, probe, 8, 8);
    }

    relabel_signal(fit, confirm);

    println!("elapsed {:.1}s", t0.elapsed().as_secs_f64());
}

/// Does the relabeled environment carry a rung-1 gradient? Compare, on
/// relabeled lives, (a) the static per-position predictor fitted on plain
/// text -- the clock family's best static member -- against (b) an online
/// per-position KT estimator reset at each life, which knows nothing across
/// lives. Both are harness arithmetic, not organisms: the question is only
/// whether within-life acquisition of the *simplest* statistic already pays
/// at a given life length, and whether the static solution stops paying.
fn relabel_signal(fit: &[u8], confirm: &[u8]) {
    println!("== relabeled-environment signal (analytic, confirm windows) ==");
    let mut pos = [(0u64, 0u64); 8];
    for (i, bit) in bits_of(fit) {
        pos[i % 8].0 += bit as u64;
        pos[i % 8].1 += 1;
    }
    let p_static: Vec<f64> = pos
        .iter()
        .map(|&(o, n)| (o as f64 + 0.5) / (n as f64 + 1.0))
        .collect();
    for life in [256usize, 1024, 4096] {
        let (mut l_static, mut l_online, mut l_tree, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for (index, chunk) in confirm.chunks(life).enumerate() {
            let perm = byte_permutation(&mut stream_rng(SEED ^ 0x1ABE, index as u64));
            let bytes = relabel_bytes(chunk, &perm);
            let mut ones = [0u64; 8];
            let mut total = [0u64; 8];
            // Online order-0 within-byte tree, also reset every life: the
            // attainable prize, since relabeling preserves byte statistics.
            let mut t_ones = [0u64; 512];
            let mut t_total = [0u64; 512];
            for &b in &bytes {
                let mut node = 1usize;
                for j in 0..8 {
                    let bit = ((b >> (7 - j)) & 1) as f64;
                    let p_on = (ones[j] as f64 + 0.5) / (total[j] as f64 + 1.0);
                    let p_tree = (t_ones[node] as f64 + 0.5) / (t_total[node] as f64 + 1.0);
                    for (loss, p) in [
                        (&mut l_static, p_static[j]),
                        (&mut l_online, p_on),
                        (&mut l_tree, p_tree),
                    ] {
                        *loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                    }
                    ones[j] += bit as u64;
                    total[j] += 1;
                    t_total[node] += 1;
                    t_ones[node] += bit as u64;
                    node = 2 * node + bit as usize;
                }
            }
            n += chunk.len();
        }
        println!(
            "  life {life}B: static per-position {:.4} | online per-position KT {:.4} | online byte-tree KT {:.4}",
            l_static / n as f64,
            l_online / n as f64,
            l_tree / n as f64,
        );
    }
}
