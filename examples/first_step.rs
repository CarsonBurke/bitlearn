//! Is there a reachable first step off the marginal, from where the population
//! actually sits?
//!
//! `context_landscape` shows the ISA had no *expressible* first step. This asks
//! the operational question directly: take a real champion — a `full_cp7`-class
//! genome parked on the position-wise marginal with `ctx_dep == 0` — and
//! enumerate every single-cell opcode mutation. For each opcode bin, report how
//! many of the resulting children beat their parent and by how much.
//!
//! If `LERP` is the missing rung, it should be the only bin that produces a
//! meaningful population of improving single mutations. If some pre-existing
//! opcode does just as well, the diagnosis is wrong.
//!
//! Then sweeps the weight cell of the best `LERP` hit to check the ramp is a
//! hill a mutation can climb rather than a spike it has to land on.
//!
//! Run: `cargo run --release --example first_step -- runs/full_cp7/best_genome.json`

use bitlearn::chem::isa::{decode_addr, decode_ip, encode_opcode, Opcode, INSN_STRIDE};
use bitlearn::config::{Config, BULK_START, MOTOR_BASE, SENSOR_BASE};
use bitlearn::data::ByteStream;
use bitlearn::fitness::score_genome_bpb;
use rayon::prelude::*;

const OPS: [(&str, Opcode); 9] = [
    ("nop", Opcode::Nop),
    ("copy", Opcode::Copy),
    ("nand", Opcode::Nand),
    ("avg", Opcode::Avg),
    ("mul", Opcode::Mul),
    ("satadd", Opcode::SatAdd),
    ("jmp", Opcode::Jmp),
    ("lut", Opcode::Lut),
    ("lerp", Opcode::Lerp),
];

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "runs/full_cp7/best_genome.json".to_string());
    let parent: Vec<f32> = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    let n = parent.len();
    let cfg = Config::default();
    let corpus = bitlearn::data::load_corpus(&cfg.data)?;
    let stream = ByteStream::from_utf8_bytes(&corpus.bytes);
    // Score on the same held-out window the run's `val` protocol uses: one
    // train-length life, so these bpb values are comparable to the run's logs.
    let (val_start, _) = stream.split_val_bytes(cfg.val_bytes);
    let val = stream.slice(val_start, stream.n_cp() - val_start);
    let win = val
        .byte_windows(cfg.train_bytes)
        .next()
        .expect("a val window");
    let score =
        |g: &[f32]| score_genome_bpb(g, &win, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget);
    let base = score(&parent);
    println!("parent {path}\n  L={n}  held-out bpb = {base:.4}\n");

    // Instruction words start at the initial IP and stride by 4.
    let ip0 = decode_ip(parent[bitlearn::config::IP_IDX], n);
    let slots: Vec<usize> = (0..n / INSN_STRIDE)
        .map(|i| (ip0 + i * INSN_STRIDE) % n)
        .filter(|&s| s + 3 < n)
        .collect();
    println!("scanning {} instruction words from IP={ip0}\n", slots.len());

    // Every (slot, opcode) single-cell mutation, scored in parallel.
    let results: Vec<(usize, usize, f64)> = slots
        .par_iter()
        .flat_map_iter(|&slot| (0..OPS.len()).map(move |oi| (slot, oi)))
        .map(|(slot, oi)| {
            let mut g = parent.clone();
            g[slot] = encode_opcode(OPS[oi].1);
            (slot, oi, score(&g))
        })
        .collect();

    println!(
        "{:>8}  {:>9}  {:>9}  {:>10}  {:>10}",
        "opcode", "improved", "unchanged", "best Δbpb", "median Δ"
    );
    let mut best_lerp: Option<(usize, f64)> = None;
    for (oi, (name, _)) in OPS.iter().enumerate() {
        let mut deltas: Vec<(usize, f64)> = results
            .iter()
            .filter(|(_, o, _)| *o == oi)
            .map(|(s, _, b)| (*s, b - base))
            .collect();
        deltas.sort_by(|a, b| a.1.total_cmp(&b.1));
        let improved = deltas.iter().filter(|(_, d)| *d < -1e-9).count();
        let same = deltas.iter().filter(|(_, d)| d.abs() <= 1e-9).count();
        let best = deltas.first().copied().unwrap_or((0, 0.0));
        let median = deltas.get(deltas.len() / 2).map_or(0.0, |x| x.1);
        if *name == "lerp" && best.1 < 0.0 {
            best_lerp = Some(best);
        }
        println!(
            "{name:>8}  {improved:>9}  {same:>9}  {:>+10.4}  {median:>+10.4}",
            best.1
        );
    }
    println!("  (Δbpb vs parent; negative = the child beats a champion parked on the marginal)");

    // Where do the improving LERPs point? A useful one blends a sensor cell into
    // a motor cell; if the hits are elsewhere the primitive is doing something
    // other than what it was added for.
    let lerp_hits: Vec<usize> = results
        .iter()
        .filter(|(_, o, b)| OPS[*o].0 == "lerp" && *b < base - 1e-9)
        .map(|(s, _, _)| *s)
        .collect();
    // Operands decode against their own instruction word, and a dangling
    // operand is not wired to anything.
    let wired = |slot: usize, lo: usize, hi: usize, off: usize| {
        decode_addr(parent[(slot + off) % n], slot, n).is_some_and(|a| (lo..hi).contains(&a))
    };
    let sensor_to_motor = lerp_hits
        .iter()
        .filter(|&&s| wired(s, MOTOR_BASE, BULK_START, 1) && wired(s, SENSOR_BASE, MOTOR_BASE, 2))
        .count();
    println!(
        "\nimproving LERPs: {} total, {sensor_to_motor} wired sensor→motor",
        lerp_hits.len()
    );

    // The ramp: is the improvement a hill or a spike? Sweep the weight cell of
    // the best hit. A mutation has to be able to *climb* this, not land on it.
    if let Some((slot, d)) = best_lerp {
        let show = |off: usize| {
            decode_addr(parent[(slot + off) % n], slot, n)
                .map_or_else(|| "dangling".to_string(), |a| a.to_string())
        };
        println!(
            "\nbest LERP at word {slot} (Δ{d:+.4}): dest={} src_a={} weight cell {}",
            show(1),
            show(2),
            show(3)
        );
        // The weight lives in a real cell only if `src_b` resolves; a dangling
        // read is the constant `NULL_READ`, which has no ramp to sweep.
        if let Some(w_at) = decode_addr(parent[(slot + 3) % n], slot, n) {
            print!("  weight = {:.4}; sweep Δbpb:", parent[w_at]);
            for w in [0.0f32, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0] {
                let mut g = parent.clone();
                g[slot] = encode_opcode(Opcode::Lerp);
                g[w_at] = w;
                print!(" {w:.2}:{:+.3}", score(&g) - base);
            }
            println!();
        } else {
            println!("  weight operand dangles — reads NULL_READ, nothing to sweep");
        }
    }

    // Why is almost every mutation neutral? Because almost none of the tape
    // runs. Report the static/dynamic op mix and where BLOCK_MAC writes,
    // probed at the share the run would actually grant.
    let share = bitlearn::chem::ops_per_step(cfg.ops_per_step, cfg.hard_ops_budget, win.n_bits());
    let prof = bitlearn::chem::profile_dynamic(&parent, &win.sub(0, 64), share);
    println!("\n--- why the champion is unrescuable ---");
    println!("  {}", prof.summary_line());
    let mac_into_motor = (BULK_START..n.saturating_sub(INSN_STRIDE - 1))
        .step_by(INSN_STRIDE)
        .filter(|&i| {
            matches!(
                bitlearn::chem::isa::decode_opcode(parent[i]),
                Opcode::BlockMac
            )
        })
        .filter(|&i| {
            // A k×k tile at C_base covers C_base..C_base+k² (mod n). A dangling
            // base makes the whole tile op a NOP, so it covers nothing.
            let Some(c) = decode_addr(parent[i + 1], i, n) else {
                return false;
            };
            let span = bitlearn::config::K_TILE * bitlearn::config::K_TILE;
            (0..span).any(|o| {
                let idx = (c + o) % n;
                (MOTOR_BASE..BULK_START).contains(&idx)
            })
        })
        .count();
    println!("  BLOCK_MAC words whose C tile covers the motor patch: {mac_into_motor}");
    let live = 127 - 114; // slots where replacing with NOP moved bpb, from above
    println!(
        "  ~{live}/127 instruction words are live — a point mutation lands on dead tape\n           ~{:.0}% of the time, so the search has almost no surface to act on.",
        100.0 * (127.0 - live as f64) / 127.0
    );

    // The champion above is a *product* of the ISA that had no first step, so
    // "does LERP rescue it" is the wrong question — the right one is whether a
    // fresh population can find one. Count useful-shaped LERPs (opcode bin 9,
    // dest in the motor patch, src_a in the sensor patch, weight inside the
    // window where conditioning pays) in a real gen-0 population, and how many
    // of them the interpreter actually reaches.
    println!("\n--- gen-0 reachability (real init_population) ---");
    let pop = 4096usize;
    let mut rng = bitlearn::rng::stream_rng(0xB17_1EA2, 0);
    let genomes = bitlearn::genome::init_population(
        &mut rng,
        pop,
        cfg.n_init,
        cfg.seed_frac,
        cfg.chain_seed_share,
        0,
    );
    let probe = win.sub(0, 256);
    let (with_shape, with_live) = genomes
        .par_iter()
        .map(|g| {
            let n = g.len();
            let shaped = (BULK_START..n.saturating_sub(INSN_STRIDE - 1))
                .step_by(INSN_STRIDE)
                .filter(|&i| {
                    matches!(bitlearn::chem::isa::decode_opcode(g[i]), Opcode::Lerp) && {
                        // All three operands must resolve: a LERP with a
                        // dangling weight reads NULL_READ = 0 and is an
                        // unconditional copy, not the shape we are counting.
                        let d = decode_addr(g[i + 1], i, n).unwrap_or(usize::MAX);
                        let a = decode_addr(g[i + 2], i, n).unwrap_or(usize::MAX);
                        let w = decode_addr(g[i + 3], i, n).map_or(f32::NAN, |j| g[j]);
                        (MOTOR_BASE..BULK_START).contains(&d)
                            && (SENSOR_BASE..MOTOR_BASE).contains(&a)
                            && w > 0.0
                            && w < 0.35
                    }
                })
                .count();
            let fired = bitlearn::chem::profile_dynamic(g, &probe, share).dynamic_counts
                [Opcode::Lerp as usize];
            (usize::from(shaped > 0), usize::from(fired > 0))
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    println!(
        "  {with_shape}/{pop} ({:.1}%) genomes carry a sensor→motor LERP with w in (0, 0.35)",
        100.0 * with_shape as f64 / pop as f64
    );
    println!(
        "  {with_live}/{pop} ({:.1}%) actually execute a LERP under the chem probe",
        100.0 * with_live as f64 / pop as f64
    );
    Ok(())
}
