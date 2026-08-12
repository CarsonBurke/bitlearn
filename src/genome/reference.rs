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

use crate::chem::isa::{
    encode_addr_at, encode_ip, encode_opcode, Opcode, ADDR_ABS_WINDOW, ADDR_UNITS, INSN_STRIDE,
};
use crate::config::{
    encode_width, BULK_START, IP_IDX, K_IN_IDX, K_OUT_IDX, MOTOR_BASE, MOTOR_BITS_MAX, SENSOR_BASE,
    SENSOR_BITS_MAX,
};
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
    /// `NLerp` — see `lane_program`.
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
/// `lane_program` per lane in `lanes`.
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
/// `rate_cell`) and a shorter tape cannot hold it.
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

/// The online learner: a whole-byte emitter that runs a context-gated EMA per
/// lane — the reference organism for "can this substrate learn during its own
/// life", moved here from `examples/adaptive_organism.rs` (which documents the
/// construction and measures it) so economy diagnostics can score the *same*
/// tape under different window/rent settings.
///
/// `ctx` selects which bit-position of the previous byte is the shared context
/// bit. Sharing one context across all [`LANES`] output lanes is a different
/// and stronger model than conditioning each lane on *its own* previous bit,
/// which is what `prediction_barrier`'s `lag1-cond` column measures.
///
/// `ctx = None` wires both context reads to a constant-0 cell, which collapses
/// the multiplexer onto its `A` branch and switches all learning into `A`.
/// That is the *same organism, same instruction count, conditioning removed* —
/// the control that separates "the EMA is a weak estimator" from "the
/// conditioning is pointed at the wrong thing".
pub fn adaptive_learner(ctx: Option<usize>, rho0: f32, doublings: usize) -> Vec<f32> {
    const PER_LANE: usize = 6;
    let n_insn = 9 + doublings + PER_LANE * LANES + 1;
    let prog = BULK_START;
    let data = prog + n_insn * 4;
    let (zero, rho_a, rho_b, rho_m) = (data, data + 1, data + 2, data + 3);
    let (g_a, g_b, s_at) = (data + 4, data + 5, data + 6);
    let a_base = data + 7;
    let b_base = a_base + LANES;
    let m_base = b_base + LANES;
    let n = m_base + LANES;

    let mut g = vec![0.5f32; n];
    g[IP_IDX] = encode_ip(prog);
    g[K_IN_IDX] = encode_width(2 * LANES, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(LANES, MOTOR_BITS_MAX);
    g[zero] = 0.0;
    for r in [rho_a, rho_b, rho_m] {
        g[r] = rho0;
    }

    // The sensor reach is two bytes and the emission one, so the patch is
    // exactly the two bytes before the one about to be emitted: the lower half
    // is byte pos−2 (the context that selected last step) and the upper half is
    // byte pos−1 (this step's context *and* last step's truth).
    let prev_c = ctx.map_or(zero, |c| SENSOR_BASE + c);
    let cur_c = ctx.map_or(zero, |c| SENSOR_BASE + LANES + c);

    let mut at = prog;
    let mut emit = |g: &mut Vec<f32>, op: Opcode, d: usize, a: usize, b: usize| {
        g[at] = encode_opcode(op);
        g[at + 1] = encode_addr_at(d, at);
        g[at + 2] = encode_addr_at(a, at);
        g[at + 3] = encode_addr_at(b, at);
        at += 4;
    };

    // Gate each bucket's rate by last step's context, so only the estimate that
    // actually spoke is corrected — and only its counter advances.
    emit(&mut g, Opcode::Copy, g_a, rho_a, zero); //  gA = ρA
    emit(&mut g, Opcode::Lerp, g_a, zero, prev_c); // gA = ρA·(1−prev)
    emit(&mut g, Opcode::Copy, g_b, zero, zero); //   gB = 0
    emit(&mut g, Opcode::Lerp, g_b, rho_b, prev_c); //gB = ρB·prev
                                                    // `Lerp r, zero, g` → r(1 − g). With `g = r` that is r ← r(1−r): a
                                                    // Robbins–Monro schedule, i.e. a running mean. Gated by `g`, each bucket's
                                                    // rate advances only on the steps it saw. See `examples/online_prize.rs`.
    emit(&mut g, Opcode::Lerp, rho_a, zero, g_a);
    emit(&mut g, Opcode::Lerp, rho_b, zero, g_b);
    emit(&mut g, Opcode::Lerp, rho_m, zero, rho_m); // ungated: every step

    // Backoff strength for the bucket about to speak: s = min(1, 2^d·ρ) via
    // `SatAdd s,s,s` doublings — α as an evolvable instruction count.
    emit(&mut g, Opcode::Copy, s_at, rho_a, zero);
    emit(&mut g, Opcode::Lerp, s_at, rho_b, cur_c); // s = ρ of the speaking bucket
    for _ in 0..doublings {
        emit(&mut g, Opcode::SatAdd, s_at, s_at, s_at);
    }

    for j in 0..LANES {
        let truth = SENSOR_BASE + LANES + j;
        let (a_j, b_j, m_j) = (a_base + j, b_base + j, m_base + j);
        // Learn: pull the selected estimate, and the unconditional one, toward
        // the bit just revealed.
        emit(&mut g, Opcode::Lerp, a_j, truth, g_a);
        emit(&mut g, Opcode::Lerp, b_j, truth, g_b);
        emit(&mut g, Opcode::Lerp, m_j, truth, rho_m);
        // Speak: multiplex the two estimates on this step's context bit.
        emit(&mut g, Opcode::Copy, MOTOR_BASE + j, a_j, zero);
        emit(&mut g, Opcode::Lerp, MOTOR_BASE + j, b_j, cur_c);
        // Back off toward the running *marginal*, not toward ½.
        emit(&mut g, Opcode::Lerp, MOTOR_BASE + j, m_j, s_at);
    }
    // End the step here and resume at `prog`. With `Jmp` the body would repeat
    // `share / length` times and every rate would be a config setting.
    emit(&mut g, Opcode::Halt, zero, prog, zero);
    g
}

/// Nodes of the depth-8 within-byte binary context tree, heap-indexed
/// `2^b − 1 + prefix` for bit position `b` (MSB first) and `prefix` the integer
/// value of the byte's `b` already-revealed bits. 255 free probabilities — the
/// same parameter count as a byte categorical, because it *is* one: the chain
/// rule over the eight bits of a byte factors `P(byte)` exactly.
pub const CHAIN_NODES: usize = 255;

/// The within-byte chain-rule fit: one Laplace-smoothed
/// `P(bit_b = 1 | revealed prefix)` per tree node.
///
/// This is the order-0 byte categorical in the coordinates an `m = 1` emitter
/// natively works in. Fit and evaluation are separated for the same reason as
/// [`Lag1Fit`]: fitting on the scoring window measures description length,
/// fitting elsewhere measures generalisation.
#[derive(Debug, Clone)]
pub struct ChainFit {
    /// `probs[2^b − 1 + prefix] = P(bit_b = 1 | prefix)`.
    pub probs: [f64; CHAIN_NODES],
    /// Visits per node in the fit window — how much evidence each conditional
    /// rests on, and the natural order to refine them in.
    pub counts: [f64; CHAIN_NODES],
}

impl ChainFit {
    pub fn from_window(w: &BitSlice<'_>) -> Self {
        let mut ones = [0.0f64; CHAIN_NODES];
        let mut counts = [0.0f64; CHAIN_NODES];
        for i in 0..w.n_bytes() {
            let mut prefix = 0usize;
            for b in 0..8 {
                let bit = w.bit(i * 8 + b);
                let node = (1usize << b) - 1 + prefix;
                counts[node] += 1.0;
                ones[node] += bit as f64;
                prefix = (prefix << 1) | bit as usize;
            }
        }
        let mut probs = [0.5f64; CHAIN_NODES];
        for (p, (o, c)) in probs.iter_mut().zip(ones.iter().zip(counts.iter())) {
            *p = (o + 1.0) / (c + 2.0);
        }
        Self { probs, counts }
    }

    /// The clock embedded in this family: every node at level `b` replaced by
    /// the plain phase-`b` marginal of `w`, so the tree conditions on nothing.
    ///
    /// [`chain_rule_unigram`] over this table emits the byte-position marginal
    /// at every bit — the same distribution as [`marginal_emitter`] and the
    /// analytic do-nothing line, reached from inside the chain scaffold. That
    /// is the ladder statement: the scaffold with a degenerate table *is* the
    /// clock, and every single table cell moved toward its conditional is one
    /// paying mutation. The road from the plateau to the byte categorical is
    /// smooth everywhere except the scaffold itself.
    pub fn to_clock(&self, w: &BitSlice<'_>) -> Self {
        let n_bytes = w.n_bytes();
        let mut ones = [0.0f64; 8];
        for i in 0..n_bytes {
            for (b, o) in ones.iter_mut().enumerate() {
                *o += w.bit(i * 8 + b) as f64;
            }
        }
        let mut out = self.clone();
        for (b, &o) in ones.iter().enumerate() {
            let m = (o + 1.0) / (n_bytes as f64 + 2.0);
            for prefix in 0..(1usize << b) {
                out.probs[(1 << b) - 1 + prefix] = m;
            }
        }
        out
    }

    /// Analytic bpb of this fit on `w`, under the machine's own scoring
    /// convention (`f32` cell precision, `eps` clamp) — the number
    /// [`chain_rule_unigram`] must reproduce through the tape.
    pub fn bpb(&self, w: &BitSlice<'_>, eps: f64) -> f64 {
        let mut nll = 0.0;
        for i in 0..w.n_bytes() {
            let mut prefix = 0usize;
            for b in 0..8 {
                let bit = w.bit(i * 8 + b);
                let node = (1usize << b) - 1 + prefix;
                let p = (self.probs[node] as f32 as f64).clamp(eps, 1.0 - eps);
                nll += crate::chem::binary_nll_bits(bit, p);
                prefix = (prefix << 1) | bit as usize;
            }
        }
        nll / w.n_bytes().max(1) as f64
    }
}

/// The byte categorical as a real tape: a 1-bit emitter that walks the
/// within-byte context tree and emits `P(next bit | revealed prefix)` — the
/// organism the whole `m = 1` design argument says must be expressible, built.
///
/// Nothing on the ladder between the marginal emitter (6.08 on the ladder
/// window) and this (the byte unigram, 5.04) conditions on *content*; every
/// evolved champion to date is in the positional family. This is the first
/// reference organism past that line, and it rests on one capability the ISA
/// docs undersell: **operand cells are ordinary writable tape**, so a program
/// can *compute* an address and store it into the operand slot of a later
/// instruction — a von Neumann indirect load. `decode_addr` reads the operand
/// cell at execution time, and absolute slots decode as `floor(c · 2048)`, so
/// cell-value arithmetic *is* address arithmetic.
///
/// Per step (one emitted bit), 17 instructions, every one cost 1:
///
/// ```text
/// 9×Copy   rotate an 8-cell one-hot ring; ring[0] is 0 exactly at byte phase 0
/// SatAdd   idx ← 2·idx                     ; heap descent: node ← 2·node …
/// Mul      scr ← sensor · (1/2048)         ; the bit revealed last step
/// SatAdd   idx ← idx + scr                 ;   … + bit …
/// SatAdd   idx ← idx + 1/2048              ;   … + 1
/// Mul      idx ← idx · ring[0]             ; byte boundary: restart at the root
/// SatAdd   poke ← idx + enc(table)         ; operand value naming table[node]
/// Copy     motor ← ⟨poked address⟩         ; indirect load: emit P(1 | prefix)
/// Halt     resume at entry
/// ```
///
/// `idx` holds `node/2048`, so the poked value is `(node + table + 0.5)/2048`
/// and decodes to exactly `table + node`. Every quantity in that chain is a
/// multiple of `1/4096` below 1 — exact in f32, since [`ADDR_UNITS`] is a power
/// of two — so the indirect load never lands off by a cell. The recurrence
/// `node ← 2·node + 1 + bit` *is* the heap index `2^b − 1 + prefix`; the ring
/// gate zeroes it each phase 0, which also discards the one sensor read whose
/// content (bit 7 of the previous byte, or the absent-sensor 0.5 at the window
/// start) must not enter the descent.
///
/// The whole organism — code, state, and all [`CHAIN_NODES`] table cells — sits
/// inside [`ADDR_ABS_WINDOW`], so every reference is absolute and the build is
/// independent of `n`.
///
/// Two preconditions hold structurally on this substrate but are worth naming,
/// because the ring is the part a reader cannot re-derive and both are cheap to
/// break by hand:
///
/// * **The scored window begins at byte phase 0.** `BitSlice::n_bits()` is
///   `8 · n_bytes` and every window is a byte slice, so this is automatic — but
///   the ring's parked zero encodes that assumption, and a one-cell phase shift
///   costs ~9.7 bpb (measured).
/// * **Emission stays at `m = 1` for the whole life.** `emit_bits()` re-reads
///   `K_OUT` every step and this program never writes it. Mutating that one cell
///   costs 3.2–4.5 bpb: the chain rule *is* the one-bit factorisation, so a
///   wider emission does not degrade the model, it invalidates it.
///
/// # Panics
///
/// If `n < ADDR_ABS_WINDOW`: the table must be absolutely addressable, and
/// `Config::n_min` guarantees at least that much tape.
pub fn chain_rule_unigram(n: usize, fit: &ChainFit) -> Vec<f32> {
    assert!(
        n >= ADDR_ABS_WINDOW,
        "chain_rule_unigram needs n >= {ADDR_ABS_WINDOW}, got {n}"
    );
    const N_INSN: usize = 17;
    let entry = predict_entry(n);
    let data = entry + N_INSN * INSN_STRIDE;
    let (zero, c_unit, c_base, idx, scr, tmp) =
        (data, data + 1, data + 2, data + 3, data + 4, data + 5);
    let ring = data + 6; // 8 cells
    let table = ring + 8;
    assert!(
        table + CHAIN_NODES <= ADDR_ABS_WINDOW,
        "table {table}..{} must stay absolutely addressable",
        table + CHAIN_NODES
    );

    let mut g = blank_genome(n);
    g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
    g[zero] = 0.0;
    g[c_unit] = 1.0 / ADDR_UNITS as f32;
    // `idx + c_base` must decode to `table + node`: the encoder's bin center
    // `(table + 0.5)/2048` is exactly that offset.
    g[c_base] = encode_addr_at(table, entry);
    g[idx] = 0.0;
    g[scr] = 0.0;
    g[tmp] = 0.0;
    // After the rotation that opens every step, the 0 parked at ring[7] lands
    // on ring[0] at step 0 — the window starts on a byte boundary.
    for k in 0..8 {
        g[ring + k] = if k == 7 { 0.0 } else { 1.0 };
    }
    for (k, &p) in fit.probs.iter().enumerate() {
        g[table + k] = p as f32;
    }

    let mut at = entry;
    let mut emit = |g: &mut Vec<f32>, op: Opcode, d: usize, a: usize, b: usize| {
        g[at] = encode_opcode(op);
        g[at + 1] = encode_addr_at(d, at);
        g[at + 2] = encode_addr_at(a, at);
        g[at + 3] = encode_addr_at(b, at);
        at += INSN_STRIDE;
    };

    // Rotate: ring[k] → ring[k+1], ring[7] wraps to ring[0].
    emit(&mut g, Opcode::Copy, tmp, ring + 7, zero);
    for k in (0..7).rev() {
        emit(&mut g, Opcode::Copy, ring + k + 1, ring + k, zero);
    }
    emit(&mut g, Opcode::Copy, ring, tmp, zero);
    // Descend: idx ← (2·idx + (1 + bit)/2048) · gate.
    emit(&mut g, Opcode::SatAdd, idx, idx, idx);
    emit(&mut g, Opcode::Mul, scr, SENSOR_BASE, c_unit);
    emit(&mut g, Opcode::SatAdd, idx, idx, scr);
    emit(&mut g, Opcode::SatAdd, idx, idx, c_unit);
    emit(&mut g, Opcode::Mul, idx, idx, ring);
    // The indirect load: name table[node] in the *next* instruction's src_a.
    // That instruction is number 15 of the fixed sequence, so its operand cell
    // sits at a layout constant rather than at a cursor value.
    let load_at = entry + 15 * INSN_STRIDE;
    emit(&mut g, Opcode::SatAdd, load_at + 2, idx, c_base);
    emit(&mut g, Opcode::Copy, MOTOR_BASE, table, zero);
    plant_halt(&mut g, at, entry);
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

    /// Every emitted probability must be the fitted conditional of the node the
    /// revealed prefix names — checked from a real trace, not by replaying the
    /// arithmetic. This is the whole construction at once: the ring's phase, the
    /// heap descent, the f32-exactness of the address arithmetic, and the
    /// self-modifying indirect load. One cell off anywhere and some prefix
    /// emits a neighbouring node's probability.
    #[test]
    fn the_chain_tape_emits_its_fitted_conditional_at_every_bit() {
        let cfg = Config::default();
        let s = mixed_sign_corpus();
        let w = s.slice(0, s.n_cp());
        let fit = ChainFit::from_window(&w);
        let g = chain_rule_unigram(cfg.n_init, &fit);
        let (_, trace) = eval_genome_trace(&g, &w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget);
        assert_eq!(trace.len(), w.n_bits(), "one emission per stream bit");
        for rec in &trace {
            assert_eq!(rec.m_bits, 1, "the chain organism must emit one bit");
            let (byte, b) = (rec.pos / 8, rec.pos % 8);
            let mut prefix = 0usize;
            for k in 0..b {
                prefix = (prefix << 1) | w.bit(byte * 8 + k) as usize;
            }
            let node = (1usize << b) - 1 + prefix;
            let want = fit.probs[node] as f32 as f64;
            assert!(
                (rec.p - want).abs() < 1e-6,
                "bit {} (byte {byte}, phase {b}, prefix {prefix:#b}): \
                 emitted {:.6}, want {want:.6} (node {node})",
                rec.pos,
                rec.p
            );
        }
    }

    /// Two implementations of the same number: [`ChainFit::bpb`] computes the
    /// chain-rule NLL by counting, the tape computes it by running. Agreement
    /// here is what licenses using the analytic fit as a stand-in for the
    /// organism in economy sweeps.
    #[test]
    fn the_chain_tape_reproduces_the_analytic_chain_rule_bpb() {
        let cfg = Config::default();
        let s = mixed_sign_corpus();
        let w = s.slice(0, s.n_cp());
        let fit = ChainFit::from_window(&w);
        let got = eval_genome(
            &chain_rule_unigram(cfg.n_init, &fit),
            &w,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
        )
        .bpb();
        let want = fit.bpb(&w, cfg.eps);
        assert!(
            (got - want).abs() < 1e-4,
            "tape scored {got:.6}, analytic chain rule {want:.6}"
        );
    }

    /// The point of the organism: content conditioning must beat every
    /// positional model. In-sample, the chain rule equals the byte categorical,
    /// which is strictly below the byte-position marginal on any window with
    /// within-byte structure — and on natural text the gap is large.
    #[test]
    fn the_chain_tape_beats_the_marginal_emitter() {
        let cfg = Config::default();
        let s = mixed_sign_corpus();
        let w = s.slice(0, s.n_cp());
        let fit = ChainFit::from_window(&w);
        let ev =
            |g: &[f32]| eval_genome(g, &w, cfg.ops_per_step, cfg.eps, cfg.hard_ops_budget).bpb();
        let flat = ev(&marginal_emitter(cfg.n_init, &Lag1Fit::from_window(&w)));
        let chain = ev(&chain_rule_unigram(cfg.n_init, &fit));
        assert!(
            chain < flat - 0.3,
            "chain rule {chain:.4} must clear the marginal emitter {flat:.4} decisively"
        );
    }

    /// The ladder statement, on the machine: the chain scaffold over the
    /// degenerate table ([`ChainFit::to_clock`]) must emit the byte-position
    /// marginal exactly — the same do-nothing line as [`marginal_emitter`] and
    /// the analytic baseline. The clock the plateau collapsed onto is *inside*
    /// the chain family, at the point where every table cell still ignores its
    /// prefix; from there each cell moved toward its conditional is one paying
    /// mutation, and only the scaffold itself has no partial version.
    #[test]
    fn the_degenerate_table_reduces_the_chain_tape_to_the_clock() {
        let cfg = Config::default();
        let s = window(&"the quick brown fox jumps over the lazy dog. ".repeat(120));
        let w = s.slice(0, s.n_cp());
        let clock = ChainFit::from_window(&w).to_clock(&w);
        let got = eval_genome(
            &chain_rule_unigram(cfg.n_init, &clock),
            &w,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
        )
        .bpb();
        let want = crate::fitness::baseline::byte_pos_marginal_bpb(&w, cfg.eps);
        assert!(
            (got - want).abs() < 1e-4,
            "degenerate chain tape scored {got:.6}, positional marginal {want:.6}"
        );
    }

    /// Same guard as the lag-1 organisms: every cell inside the unit cube
    /// evolution lives in, at more than one tape length.
    #[test]
    fn the_chain_tape_is_inside_the_unit_cube_at_every_length() {
        let s = mixed_sign_corpus();
        let fit = ChainFit::from_window(&s.slice(0, s.n_cp()));
        for n in [1024usize, 1073, 4096, 16384] {
            let g = chain_rule_unigram(n, &fit);
            assert_eq!(g.len(), n);
            for (i, &c) in g.iter().enumerate() {
                assert!(
                    (0.0..=1.0).contains(&c),
                    "n={n}: cell {i} = {c} is outside [0,1]"
                );
            }
        }
    }

    /// A fitted table is static, but what it emits depends on the *content* of
    /// the passage — the statistic that separates it from every clock. This is
    /// the axis the whole plateau diagnosis turns on, so the reference organism
    /// on the far side of it must actually register there.
    #[test]
    fn the_chain_tape_is_context_dependent() {
        let cfg = Config::default();
        let head = "abracadabra, une phrase répétée. ".repeat(60);
        let tail = "ZZZZ 0123456789 the quick brown fox!!".repeat(60);
        let s = window(&format!("{head}{tail}"));
        let (na, nb) = (head.chars().count(), tail.chars().count());
        let (a, b) = (s.slice(0, na), s.slice(na, nb));
        let fit = ChainFit::from_window(&s.slice(0, s.n_cp()));
        let dep = context_dependence(
            &chain_rule_unigram(cfg.n_init, &fit),
            &a,
            &b,
            cfg.ops_per_step,
            cfg.eps,
            cfg.hard_ops_budget,
        );
        assert!(
            dep > 0.0,
            "the chain organism reads the stream; its motor must move ({dep})"
        );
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
