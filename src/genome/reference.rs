//! Hand-built reference organisms: the yardsticks diagnostics measure against.
//!
//! These are not seeds and evolution never sees them. They exist so a diagnostic
//! can ask "what is the *best* thing this substrate can express, and how far is
//! the population from it" with a concrete tape rather than an analytic bound
//! that no genome could actually realise.
//!
//! Two organisms, one ladder between them:
//!
//! * [`marginal_emitter`] — the degenerate winner. Motor cells hold the
//!   byte-position marginals, nothing writes them, and the tape's only
//!   instruction is the `Halt` that ends the step. Not literally programless —
//!   that `Halt` word is 4 of its charged parameters — but it computes nothing.
//!   It is exactly the do-nothing line
//!   [`crate::fitness::baseline::byte_pos_marginals`] reports analytically, in
//!   tape form.
//! * [`lag1_lerp`] — one two-instruction island per wired lane, at the rates
//!   that hit the lag-1 oracle: bit `b` of this byte conditioned on bit `b` of
//!   the previous one.
//!
//! [`lag1_lerp`] takes an explicit lane list, so the two are endpoints of a
//! ladder: wiring lanes one at a time gives the *increments* selection actually
//! has to resolve, which is a different and more decision-relevant quantity than
//! the endpoint gap.
//!
//! **Neither is a ceiling.** Both emit eight bits at once and so assert
//! independence within the byte, which the substrate does not require: an
//! organism that emits one bit at a time gets the chain rule for free (its
//! sensor already holds the current byte's revealed prefix) and can reach the
//! order-0 byte categorical, ~1.04 bpb below the emitter. These two are the
//! rungs a population actually stands on, not the top of the ladder.
//!
//! **Fit and evaluation are separated.** [`Lag1Fit::from_window`] reads rates off
//! one window; the organism it builds is then scored on whatever window you like.
//! Refitting per evaluation window measures description length; fitting once and
//! rotating measures generalisation. Conflating them measures neither.

use crate::chem::isa::{encode_addr_at, encode_opcode, Opcode, INSN_STRIDE};
use crate::config::{BULK_START, MOTOR_BASE, SENSOR_BASE};
use crate::data::BitSlice;
use crate::genome::seeds::{blank_genome, predict_entry, SEED_PORT_BITS};

/// Lanes these organisms wire: the eight bit positions of a byte.
///
/// The reference organisms run at [`SEED_PORT_BITS`] in and out, so sensor cell
/// `b` holds bit `b` of the previous byte and motor cell `b` emits bit `b` of
/// the next — the lag-1 structure is a straight wire from one to the other.
pub const LANES: usize = SEED_PORT_BITS;

/// Lag-1 statistics read off a window, per bit position within a byte.
///
/// Laplace-smoothed throughout: a lane that never varies in a short window would
/// otherwise contribute an infinite surprise the moment it does.
#[derive(Debug, Clone)]
pub struct Lag1Fit {
    /// `P(bit at byte-position b = 1)`.
    pub marginals: [f64; LANES],
    /// `P(bit_b = 1 | bit b of the previous byte = prev)`.
    pub conditionals: [[f64; 2]; LANES],
    /// Lanes that are neither all-zero nor all-one in the fit window. A constant
    /// lane has no conditional structure to wire, and wiring it would spend
    /// instructions to reproduce a marginal the motor patch already holds.
    pub live: Vec<usize>,
}

impl Lag1Fit {
    pub fn from_window(w: &BitSlice<'_>) -> Self {
        let n_bytes = w.n_bytes();
        let mut ones = [0.0f64; LANES];
        let mut cnt = [[[0.0f64; 2]; 2]; LANES];
        for i in 0..n_bytes {
            for b in 0..LANES {
                let cur = w.bit(i * LANES + b);
                ones[b] += cur as f64;
                if i > 0 {
                    let prev = w.bit((i - 1) * LANES + b);
                    cnt[b][prev as usize][cur as usize] += 1.0;
                }
            }
        }
        let mut marginals = [0.5f64; LANES];
        let mut conditionals = [[0.5f64; 2]; LANES];
        let mut live = Vec::new();
        for b in 0..LANES {
            marginals[b] = (ones[b] + 1.0) / (n_bytes as f64 + 2.0);
            for prev in 0..2 {
                let (n0, n1) = (cnt[b][prev][0], cnt[b][prev][1]);
                conditionals[b][prev] = (n1 + 1.0) / (n0 + n1 + 2.0);
            }
            if ones[b] > 0.0 && ones[b] < n_bytes as f64 {
                live.push(b);
            }
        }
        Self {
            marginals,
            conditionals,
            live,
        }
    }

    /// Signed lag-1 rate for lane `b`: `P(1|1) - P(1|0)`. Negative on
    /// anti-correlated lanes, which is why [`lag1_lerp`] needs both `Lerp` and
    /// `NLerp` — see [`lane_program`].
    pub fn rate(&self, b: usize) -> f64 {
        self.conditionals[b][1] - self.conditionals[b][0]
    }
}

/// One past the last instruction word, when every lane is wired: where the
/// state block starts.
///
/// `LANES` lanes at two words each, plus the trailing `Halt`, all measured from
/// [`predict_entry`]. Fixed rather than sized to the actual lane count so that
/// wiring one more lane never moves a constant — the ladder in
/// `examples/selection_snr.rs` compares organisms that differ *only* by which
/// lanes are wired.
const STATE_BASE: usize = BULK_START + (LANES * 2 + 1) * INSN_STRIDE;

/// Where a wired lane keeps its two constants.
///
/// **Absolute addresses, deliberately independent of `n`.** These used to live
/// at the tape's tail (`n-128`, `n-64`), which is reachable only while the tail
/// happens to fall inside [`crate::chem::isa::ADDR_ABS_WINDOW`]. Past `n = 1072`
/// it does not, and `encode_addr_at` must express the distance as a *relative*
/// offset — which is quantised as `ADDR_FINE_REACH + d²` beyond the fine band,
/// so it lands on an encodable value essentially never and panics. The
/// yardstick was silently a one-`n` function with an `n` parameter.
///
/// Parking the state just past the instruction island instead keeps every
/// reference inside the absolute window at any tape length. Bounds, for
/// `LANES = 8`: instructions occupy `340..408`, rates `408..416`, stores
/// `440..448` — disjoint from each other, from the ports and patches (`0..340`),
/// and comfortably under `ADDR_ABS_WINDOW = 1024`.
fn rate_cell(k: usize) -> usize {
    STATE_BASE + k
}
fn store_cell(k: usize) -> usize {
    STATE_BASE + 32 + k
}

/// Smallest tape these organisms fit on. Below it the state block would run off
/// the end; `config::Config::n_min` is `ADDR_ABS_WINDOW = 1024`, well clear.
///
/// [`marginal_emitter`] would in fact fit on a shorter tape — it has no state
/// block — but it exists only as the baseline [`lag1_lerp`] is measured against,
/// and a baseline that builds where its subject does not is a trap. One bound,
/// both organisms.
pub const MIN_N: usize = STATE_BASE + 32 + LANES;

/// Plant a `Halt` at `at` that resumes the next step at `resume`.
///
/// Two jobs, and both are load-bearing. It ends the step: with a blank bulk the
/// IP would otherwise walk past the last wired lane into the sensor patch, where
/// a hard 1-bit decodes as `BlockMac` and the emitted distribution stops being
/// the one we fitted. And `Halt` takes its resume point from `src_a`, so it is
/// also the loop back-edge — pointing it at itself parks the tape on the halt
/// forever, and every lane program runs exactly once, at step 0. The organism
/// still emits (motor cells persist), so it looks alive and scores like a
/// constant emitter carrying the wrong constants.
fn plant_halt(g: &mut [f32], at: usize, resume: usize) {
    g[at] = encode_opcode(Opcode::Halt);
    for s in 1..INSN_STRIDE {
        g[at + s] = encode_addr_at(resume, at);
    }
}

/// The degenerate winner: motor cells carry `fit`'s marginals and nothing else
/// happens. Every emitted cell is read before it is written, so all `LANES` of
/// them are parameters — this is the organism a description-length term is
/// supposed to penalise, and it is also the one a population collapses onto.
///
/// Scores the do-nothing line, 6.0846 bpb on the tokenizer corpus. Anything an
/// evolved champion does that is worth calling prediction shows up as a number
/// below this one.
pub fn marginal_emitter(n: usize, fit: &Lag1Fit) -> Vec<f32> {
    assert!(n >= MIN_N, "reference organisms need n >= {MIN_N}, got {n}");
    let mut g = blank_genome(n);
    for (b, &p) in fit.marginals.iter().enumerate() {
        g[MOTOR_BASE + b] = p as f32;
    }
    let entry = predict_entry(n);
    plant_halt(&mut g, entry, entry);
    g
}

/// Two instructions that make lane `b` emit its lag-1 conditional, to f32.
///
/// The emitted cell is `motor[b]`, which persists across steps, so each step
/// first restores it to a stored constant and then leans it toward this step's
/// sensor bit:
///
/// ```text
/// Copy  motor[b] <- store        ; d = c
/// Lerp  motor[b], sensor[b], r   ; d = d + (s - d)*r  =  c(1-r) + s*r
/// ```
///
/// Matching `c(1-r) + s·r` against the target `q0 + (q1-q0)·s` gives `r = q1-q0`
/// and `c = q0/(1-r)`.
///
/// **A rate is a cell, so it lives in `[0,1]`** — a plain `Lerp` can only pull
/// `dest` *toward* `src_a`, and anti-correlated lanes (`q1 < q0`) are common in
/// this corpus.
///
/// The subtlety is *where* the constraint is enforced. `Machine::from_owned`
/// does not clamp the tape, so a hand-built genome carrying `r = q1-q0 < 0`
/// evaluates fine and hits the oracle — but birth clamps every cell
/// (`genome::replicate`), so no evolved organism can ever hold that cell, and a
/// yardstick built that way reports a ceiling outside the search space. `NLerp`
/// leans toward the complement instead, reaching the same conditionals from
/// inside `[0,1]`:
///
/// ```text
/// NLerp motor[b], sensor[b], r   ; d = d + ((1-s) - d)*r  =  c(1-r) + (1-s)*r
/// ```
///
/// so the `s` coefficient is `-r`; take `r = q0-q1 > 0` and `c = (q0-r)/(1-r)`.
///
/// Both constants land in `[0,1]` whenever `r < 1`; `c` is `0/0` at the two
/// corners `(q0,q1) = (0,1)` and `(1,0)`, where the lane is a deterministic
/// function of the sensor and no rate below 1 expresses it. [`Lag1Fit`]'s
/// Laplace smoothing keeps every fitted `q` strictly inside `(0,1)`, so the
/// corner is unreachable from [`Lag1Fit::from_window`] — but the fields are
/// public, so `r` is clamped rather than trusted.
fn lane_program(g: &mut [f32], fit: &Lag1Fit, b: usize, k: usize, at: usize) {
    /// Nearest rate to 1 that keeps `c` finite. A cell *can* hold exactly 1.0
    /// (birth clamps to a closed interval), so this is a real 1e-6 of slack, not
    /// a rounding artifact — at the corners the exactly-right rate is 1 and the
    /// clamp costs that much on an emitted probability.
    const MAX_RATE: f64 = 1.0 - 1e-6;

    let (q0, q1) = (fit.conditionals[b][0], fit.conditionals[b][1]);
    let signed = q1 - q0;
    let (op, r) = if signed >= 0.0 {
        (Opcode::Lerp, signed.min(MAX_RATE))
    } else {
        (Opcode::NLerp, (-signed).min(MAX_RATE))
    };
    // `Lerp` restores toward `q0` at `s = 0`; `NLerp` reaches the same target
    // from the complement, which shifts the constant by the rate.
    let c = if op == Opcode::Lerp {
        q0 / (1.0 - r)
    } else {
        (q0 - r) / (1.0 - r)
    };
    g[rate_cell(k)] = r as f32;
    g[store_cell(k)] = c as f32;

    g[at] = encode_opcode(Opcode::Copy);
    g[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
    g[at + 2] = encode_addr_at(store_cell(k), at);
    g[at + 3] = encode_addr_at(store_cell(k), at);

    let at = at + INSN_STRIDE;
    g[at] = encode_opcode(op);
    g[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
    g[at + 2] = encode_addr_at(SENSOR_BASE + b, at);
    g[at + 3] = encode_addr_at(rate_cell(k), at);
}

/// The byte-position lag-1 oracle in tape form: a [`marginal_emitter`] plus one
/// [`lane_program`] per lane in `lanes`.
///
/// Unwired lanes keep their marginal, so `lanes = &[]` reproduces
/// [`marginal_emitter`] cell for cell and `lanes = &fit.live` is the full
/// lag-1 oracle. Lanes outside `fit.live` are ignored: their conditionals are
/// pure smoothing prior, and wiring one would cost instructions to emit noise.
/// Repeats are ignored too — wiring a lane twice would spend a second state
/// slot on a program the first one already runs.
///
/// # Panics
///
/// If `n < MIN_N`. The state block sits at a fixed absolute address (see
/// [`rate_cell`]) and a shorter tape cannot hold it.
pub fn lag1_lerp(n: usize, fit: &Lag1Fit, lanes: &[usize]) -> Vec<f32> {
    let mut g = marginal_emitter(n, fit);
    let entry = predict_entry(n);
    let mut wired: Vec<usize> = Vec::with_capacity(lanes.len());
    for &b in lanes {
        if fit.live.contains(&b) && !wired.contains(&b) {
            wired.push(b);
        }
    }
    for (k, &b) in wired.iter().enumerate() {
        lane_program(&mut g, fit, b, k, entry + k * 2 * INSN_STRIDE);
    }
    plant_halt(&mut g, entry + wired.len() * 2 * INSN_STRIDE, entry);
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::{context_dependence, eval_genome, eval_genome_trace};
    use crate::config::Config;
    use crate::data::ByteStream;

    fn window(text: &str) -> ByteStream {
        ByteStream::from_str(text)
    }

    /// Wiring no lanes must be the degenerate emitter exactly — the ladder's
    /// bottom rung has to be the thing it is compared against, or every
    /// increment measured along it is offset by an unrelated constant.
    #[test]
    fn the_empty_lane_set_is_the_marginal_emitter() {
        let s = window("the quick brown fox jumps over the lazy dog, répétitivement");
        let w = s.slice(0, s.n_cp());
        let fit = Lag1Fit::from_window(&w);
        assert_eq!(lag1_lerp(1024, &fit, &[]), marginal_emitter(1024, &fit));
    }

    /// The degenerate emitter must reproduce the analytic do-nothing line to
    /// f32 precision.
    ///
    /// Two independent implementations of the same number: this one runs a real
    /// tape through the machine, `byte_pos_marginals` counts. If they disagree,
    /// either the reference organism is not emitting what it stores or the
    /// harness is not scoring what it emits — and every "did the champion beat
    /// doing nothing" verdict in the project rests on them agreeing.
    #[test]
    fn the_emitter_reproduces_the_analytic_do_nothing_line() {
        let cfg = Config::default();
        let s = window(&"the quick brown fox jumps over the lazy dog. ".repeat(120));
        let w = s.slice(0, s.n_cp());
        let fit = Lag1Fit::from_window(&w);
        let got = eval_genome(
            &marginal_emitter(cfg.n_init, &fit),
            &w,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
        )
        .bpb();
        let want = crate::fitness::baseline::byte_pos_marginal_bpb(&w, cfg.eps);
        assert!(
            (got - want).abs() < 1e-4,
            "tape scored {got:.6}, analytic line {want:.6}"
        );
    }

    /// The construction is only a yardstick if it actually predicts better than
    /// the emitter it extends. This is the guard that would have caught the
    /// clamped-negative-rate bug: with `Lerp` alone, anti-correlated lanes made
    /// the "learner" *worse* than the emitter on some windows.
    #[test]
    fn wiring_every_live_lane_beats_the_marginal_emitter() {
        let cfg = Config::default();
        let s = window(&"abracadabra, une phrase répétée. ".repeat(200));
        let w = s.slice(0, s.n_cp());
        let fit = Lag1Fit::from_window(&w);
        let ev =
            |g: &[f32]| eval_genome(g, &w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget).bpb();
        let flat = ev(&marginal_emitter(cfg.n_init, &fit));
        let full = ev(&lag1_lerp(cfg.n_init, &fit, &fit.live));
        assert!(
            full < flat,
            "lag1 organism {full:.4} must beat the marginal emitter {flat:.4}"
        );
    }

    /// A yardstick is only a yardstick if evolution could in principle reach it.
    /// Birth clamps every cell to `[0,1]` (`genome::replicate`), so a genome with
    /// a cell outside that range is *not in the search space* — and the machine
    /// does not clamp on load, so such a tape runs anyway and quietly scores
    /// better than anything reachable.
    ///
    /// That is exactly how the anti-correlated lanes used to be handled: writing
    /// the signed rate `q1-q0 < 0` straight into the rate cell makes `Lerp` do
    /// the right arithmetic, and reports a ceiling no organism can attain.
    /// [`lane_program`]'s `NLerp` branch reaches the same conditionals from
    /// inside the cube, which is why this assertion and that branch are one fix.
    #[test]
    fn every_reference_cell_is_inside_the_unit_cube_evolution_lives_in() {
        let s = window(&"abracadabra, une phrase répétée. AbAbAbBBaa 0123".repeat(80));
        let w = s.slice(0, s.n_cp());
        let fit = Lag1Fit::from_window(&w);
        assert!(
            fit.live.iter().any(|&b| fit.rate(b) < 0.0),
            "test corpus must exercise the anti-correlated case"
        );
        for (name, g) in [
            ("marginal_emitter", marginal_emitter(1024, &fit)),
            ("lag1_lerp", lag1_lerp(1024, &fit, &fit.live)),
        ] {
            for (i, &c) in g.iter().enumerate() {
                assert!(
                    (0.0..=1.0).contains(&c),
                    "{name}: cell {i} = {c} is outside [0,1]"
                );
            }
        }
    }

    /// The `Halt` is the loop back-edge, and a parked one is invisible in the
    /// genome: the tape still emits, so only a *cross-step* statistic sees it.
    /// [`context_dependence`] is that statistic — it is what tells a predictor
    /// from a constant, and a wired organism must be strictly above zero on it.
    #[test]
    fn the_halt_resumes_the_next_step_at_the_entry() {
        let cfg = Config::default();
        // Two *different* passages of equal length: `context_dependence` compares
        // them position by position, so identical halves would read as
        // independence for any organism at all.
        let head = "abracadabra, une phrase répétée. ".repeat(60);
        let tail = "ZZZZ 0123456789 the quick brown fox!!".repeat(60);
        let s = window(&format!("{head}{tail}"));
        let (na, nb) = (head.chars().count(), tail.chars().count());
        let (a, b) = (s.slice(0, na), s.slice(na, nb));
        let fit = Lag1Fit::from_window(&s.slice(0, s.n_cp()));
        let dep = |g: &[f32]| {
            context_dependence(g, &a, &b, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget)
        };
        assert_eq!(
            dep(&marginal_emitter(cfg.n_init, &fit)),
            0.0,
            "the emitter has no program; its motor cannot move"
        );
        assert!(
            dep(&lag1_lerp(cfg.n_init, &fit, &fit.live)) > 0.0,
            "wired lanes must track the sensor on every step, not just step 0"
        );
    }

    /// A corpus whose live lanes cover **both** branches of [`lane_program`].
    /// Runs of accented and CJK text keep the high bits of a byte correlated
    /// across bytes (a multibyte character's continuation bytes all lead with
    /// `10`), while the low bits of ordinary text are anti-correlated.
    fn mixed_sign_corpus() -> ByteStream {
        window(&"le café 日本 abracadabra, une phrase répétée 0123 ".repeat(120))
    }

    /// Every wired lane must emit its lag-1 conditional, on **both** branches.
    ///
    /// Checked by running the machine and reading the probabilities it actually
    /// emitted, not by replaying the arithmetic in Rust: a replay passes even if
    /// `src_a`/`src_b` are swapped or `dest` points at the wrong motor lane,
    /// because it never consults the planted operands at all.
    #[test]
    fn a_wired_lane_emits_its_conditional_on_both_branches() {
        let cfg = Config::default();
        let s = mixed_sign_corpus();
        let w = s.slice(0, s.n_cp());
        let fit = Lag1Fit::from_window(&w);
        let (pos, neg) = (
            fit.live.iter().filter(|&&b| fit.rate(b) >= 0.0).count(),
            fit.live.iter().filter(|&&b| fit.rate(b) < 0.0).count(),
        );
        assert!(
            pos > 0 && neg > 0,
            "corpus must exercise Lerp ({pos} lanes) and NLerp ({neg} lanes)"
        );

        // One lane at a time, then every lane at once. The second pass is the
        // configuration the yardstick actually ships in, and the only one where
        // a lane can be handed a neighbour's state slot.
        let single = fit.live.iter().map(|&b| (vec![b], vec![b]));
        let together = std::iter::once((fit.live.clone(), fit.live.clone()));
        for (wired, check) in single.chain(together) {
            let g = lag1_lerp(cfg.n_init, &fit, &wired);
            let (_, trace) =
                eval_genome_trace(&g, &w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget);
            // The first byte sees an absent sensor rather than a real previous
            // byte, so it is the one step whose target is undefined.
            for rec in trace.iter().skip(LANES) {
                assert_eq!(rec.m_bits, LANES, "reference organism must emit a byte");
                if !check.contains(&rec.slot) {
                    continue;
                }
                let prev = w.bit(rec.pos - LANES) as usize;
                let want = fit.conditionals[rec.slot][prev];
                assert!(
                    (rec.p - want).abs() < 1e-6,
                    "{} lanes wired, lane {} at bit {} (prev bit {prev}): \
                     emitted {:.6}, want {want:.6}",
                    wired.len(),
                    rec.slot,
                    rec.pos,
                    rec.p
                );
            }
        }
    }

    /// The organisms must build at every tape length `n_min..=n_max`, not just
    /// at `n_init`.
    ///
    /// They did not: with the state block at the tape's tail, `encode_addr_at`
    /// had to express the distance as a relative offset, which is quantised as
    /// `ADDR_FINE_REACH + d²` beyond the fine band and so is almost never
    /// encodable — `lag1_lerp` panicked at 15 312 of the 15 361 legal lengths,
    /// while `marginal_emitter` (whose only reference is the absolute entry)
    /// worked at all of them. A yardstick that aborts the process on the second
    /// value anyone sweeps is not a yardstick.
    #[test]
    fn both_organisms_build_at_every_legal_tape_length() {
        let cfg = Config::default();
        let s = mixed_sign_corpus();
        let fit = Lag1Fit::from_window(&s.slice(0, s.n_cp()));
        // Ends and edges, plus a stride that is coprime with INSN_STRIDE so the
        // sweep does not sit on one alignment class.
        let lengths = [cfg.n_min, cfg.n_min + 1, MIN_N, 1073, 2048, 4095, cfg.n_max]
            .into_iter()
            .chain((cfg.n_min..cfg.n_max).step_by(997));
        for n in lengths {
            let flat = marginal_emitter(n, &fit);
            let full = lag1_lerp(n, &fit, &fit.live);
            assert_eq!(flat.len(), n);
            assert_eq!(full.len(), n);
        }
    }

    /// Wiring a lane twice must not consume a second state slot: the ladder in
    /// `examples/selection_snr.rs` indexes a sorted lane list, and a duplicate
    /// would shift every later lane's constants onto the wrong cells.
    #[test]
    fn repeated_lanes_are_wired_once() {
        let s = mixed_sign_corpus();
        let fit = Lag1Fit::from_window(&s.slice(0, s.n_cp()));
        let b = fit.live[0];
        assert_eq!(
            lag1_lerp(1024, &fit, &[b, b, b]),
            lag1_lerp(1024, &fit, &[b])
        );
    }
}
