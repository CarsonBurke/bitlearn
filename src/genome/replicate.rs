//! Birth: free string from chemistry, plus a small ungameable mutation background.
//!
//! After replication:
//! - **Content**: [`Config::birth_mutation_cells`] cells are mutated
//!   **unconditionally** — an absolute count, not a fraction of `L`.
//! - **Length**: if the chemistry left `L` alone, one step — **tandem-duplicate
//!   a word-aligned segment, or delete one** — fires with probability
//!   [`Config::birth_length_p`]. Framed against the bulk, never against
//!   `--n-max`: a search bound is not a property of the organism.
//!
//! ## Why the dose is a count and not a fraction
//!
//! A fraction of the genome is a **per-cell** mutation rate `p`. Under Eigen's
//! error threshold a master sequence of `F` functional cells is maintained only
//! while `s·(1−p)^F > 1` for selective advantage `s`, i.e.
//! `F ≲ ln(s) / −ln(1−p)`. Mutations land only on heritable cells, so with an
//! absolute dose `μ` the rate is `p = μ/H` where `H = L − 170` for native I/O
//! and `H = L − 2` for thin I/O (see [`is_heritable`]), giving `F ≲ ln(s)·H/μ`.
//! The following figures use native I/O:
//!
//! | dose | `p` | ceiling at `s = e` | at a realistic `s = 1.5` |
//! |------|-----|--------------------|--------------------------|
//! | `0.05·L` (old) | 0.0500 | 20 cells = 5 insns | 8 cells = **2 insns** |
//! | 2 cells, `L=512`  | 0.0058 | 170 cells = 42 insns | 69 cells = 17 insns |
//! | 2 cells, `L=4096` | 0.0005 | 1962 cells = 490 insns | 795 cells = 198 insns |
//!
//! A constant-motor emitter (store a constant into the motor patch, loop) fits
//! under the old ceiling. A context-dependent predictor does not — so the
//! population was not stuck in a local optimum, it was sitting at the most
//! complex thing its own mutation rate could hold. Measured on the `full_cp6`
//! champion, 256 children each: at `0.05·L`, **0** reproduced the parent's bpb
//! and 66% were ≥0.5 bpb worse (`cargo run --release --example mutation_load`).
//!
//! Note what a fixed fraction does *not* do: since `p = f` is independent of `L`,
//! the ceiling `F ≲ ln(s)/f` is **constant** in length — it is the maintainable
//! *fraction* `F/L` that collapses as genomes grow, so a long genome can only
//! ever be a short program in a sea of junk. An absolute dose gives `p = μ/H`,
//! so the ceiling itself grows with length. That is the scaling open-ended
//! complexity growth requires.
//!
//! ## Why steps are log-uniform
//!
//! The old operator was `child[i] = U(0,1)`: every mutation discarded the cell's
//! value, so a motor cell tuned to `0.71` could never be nudged to `0.73`, only
//! replaced — hill-climbing erased from a landscape built to support it. But a
//! fixed-scale replacement (a Gaussian σ) is no better, because **no single scale
//! fits this substrate**. An address operand resolves at `1/2048` per cell,
//! while a motor cell is a probability where `1e-3` matters — and with
//! `INSN_STRIDE = 4`, three of every four code cells are address operands, so a
//! σ tuned for probabilities is a uniform jump across most of the genome and a σ
//! tuned for addresses can never nudge one. See [`mutate_cell`] for the
//! log-uniform operator that spans all of it.
//!
//! ## Length changes are neutral on arrival, and that is the point
//!
//! Under the old `floor(cell·n)` addressing a length change rescaled every
//! address at once: on the `full_cp6` champion, growing `L` 512 → 520 cost
//! +0.93 bpb and 512 → 528 gave **40.9** (worse than the constant-0.5 baseline
//! of 21) with no content mutation at all. Growth was lethal on arrival, so the
//! length channel was a random walk between two cliffs and no complexity
//! ratchet was possible — which is the actual reason populations collapsed onto
//! constant emitters.
//!
//! With position-independent addressing appending cells is *exactly* neutral
//! (`chem::isa::decode_addr` uses `n` only in its liveness test; see the
//! `appending_cells_*` tests in `tests/chemistry.rs`). That makes the operator
//! safe, but safe is not the same as useful: blank tape decodes to `Nop`, so a
//! neutral-minus-rent append gives selection nothing to act on, and neither does
//! a *duplicated* bulk appended past the end — measured inert, which is what
//! [`length_step`] documents at length. It therefore grows by **in-frame tandem
//! duplication** — a word-aligned segment copied and inserted directly after
//! itself, so the copy is in the instruction stream and runs — and shrinks by
//! the exact inverse, so the channel is a symmetric walk in log length whose
//! cost is rent plus the frameshift the insertion imposes downstream.
//!
//! ## The background is unconditional, and that is deliberate
//!
//! It used to be a *floor*, applied only to make up a deficit against what the
//! parent's chemistry had already changed — the design's "dumb last resort", so
//! that an organism generating its own variation could suppress it and choose
//! **where** the variation lands. That intent is good and the escape is still
//! open in the sense that matters: an organism can add and aim variation on top.
//! But a *detector* of "did the chemistry vary?" is gameable, and the winning
//! move is degenerate. See [`apply_residual_entropy`].

use std::borrow::Cow;

use rand::Rng;

use crate::chem::block_mac_cost_max;
use crate::chem::isa::encode_ip;
use crate::chem::Machine;
use crate::config::{
    Config, ABSOLUTE_N_MAX, BULK_START, INSN_STRIDE, IP_IDX, K_IN_IDX, K_OUT_IDX, LEN_IDX,
    MOTOR_BASE, SENSOR_IDX,
};
use crate::genome::seeds::{predict_entry, replicate_entry};

/// Decode the `LEN_IDX` cell into a proposed genome length.
///
/// Framed against the fixed [`ABSOLUTE_N_MAX`], **not** against
/// `[n_min, n_max]`. It used to be the latter, which is the same
/// fractional-coordinate disease as the old `decode_addr` on a third axis:
/// changing `--n-min` or `--n-max` silently rewrote the proposed length of
/// every archived genome, because the cell encoded a *position in the allowed
/// band* rather than a length. `n_min`/`n_max` now only clamp.
///
/// The cell holds `len − 1`, so the 16384 bins cover `[1, ABSOLUTE_N_MAX]`
/// **inclusive**. Holding `len` directly cost the top of the range: 16384 bins
/// starting at 0 stop at 16383, so a genome sitting exactly at the shipped
/// `n_max = 16384` — the last rung of the doubling ladder, and the one a
/// successful lineage climbs to — could not encode its own length and had it
/// silently restored by the `n_max` clamp instead. That worked only because
/// `n_max` happened to equal `ABSOLUTE_N_MAX`; with any smaller `--n-max` the
/// top rung read back one cell short.
#[inline]
pub fn decode_length(cell: f32, n_min: usize, n_max: usize) -> usize {
    let c = cell.clamp(0.0, 1.0);
    let bin = ((c * ABSOLUTE_N_MAX as f32).floor() as usize).min(ABSOLUTE_N_MAX - 1);
    (bin + 1).clamp(n_min.max(1), n_max.max(n_min).max(1))
}

/// Encode a genome length into the `LEN_IDX` cell (bin center).
///
/// Exact inverse of [`decode_length`] for every `len` in
/// `[1, ABSOLUTE_N_MAX]` that the current `[n_min, n_max]` admits. Takes no
/// bounds: the encoding does not depend on them.
#[inline]
pub fn encode_length(len: usize) -> f32 {
    let bin = len.clamp(1, ABSOLUTE_N_MAX) - 1;
    (bin as f32 + 0.5) / ABSOLUTE_N_MAX as f32
}

/// Signed length change in **rungs**: `log2(child_len / parent_len)`.
///
/// The natural unit for a channel that moves multiplicatively: rent is roughly
/// linear in `L` over the working band, so equal ratios cost about the same
/// wherever the lineage sits, and a fixed `ΔL` does not. (When [`length_step`]
/// grew by doubling the bulk, one step was exactly ±1 rung *of the bulk* —
/// +0.738 rungs of `L` at 1024 and +0.970 at 16384, since `L = bulk + 340`. It
/// now draws a log-uniform ratio, so a step is a fraction of a rung.) It
/// used to be `|ΔL| / (n_max − n_min)`, which had the same defect as the old
/// fractional addressing: the reading depended on `--n-max`, a search bound the
/// organism cannot see, so the same duplication logged 0.07 under one flag and
/// 0.5 under another, and the sign — which direction the population is drifting
/// — was thrown away.
pub fn length_log2_ratio(parent_len: usize, child_len: usize) -> f64 {
    if parent_len == 0 || child_len == 0 {
        return 0.0;
    }
    (child_len as f64 / parent_len as f64).log2()
}

/// One pass: content (min-len mean |Δ|) + overall (max-len, missing=1).
#[derive(Debug, Clone, Copy)]
pub struct PairDistance {
    pub content: f64,
    pub overall: f64,
    /// Shared cells that actually differ. This — not `content` — is what the
    /// error threshold is a function of: one randomized cell and thirty tiny
    /// nudges can share a `content` value while differing wildly in how much
    /// program structure they destroy.
    pub changed_cells: usize,
    /// Of those, cells that survive [`finalize_zygote`] into the next
    /// generation. See `is_heritable`.
    pub heritable_changed: usize,
}

/// Can cell `i` carry information into the next generation?
///
/// Native birth clears the sensor patch and rewrites `IP` and `LEN`; its
/// heritable cells are the `K` ports, motor patch, and bulk. Thin birth owns
/// only execution-control `IP` and the single input cell: every other cell
/// can carry organism-written information into the next generation.
#[inline]
pub fn is_heritable(i: usize, thin_io: bool) -> bool {
    if thin_io {
        return i != IP_IDX && i != SENSOR_IDX;
    }
    matches!(i, K_IN_IDX | K_OUT_IDX) || i >= MOTOR_BASE
}

/// Number of heritable cells in a genome of length `n`.
#[inline]
fn heritable_count(n: usize, thin_io: bool) -> usize {
    if thin_io {
        return n - usize::from(n > IP_IDX) - usize::from(n > SENSOR_IDX);
    }
    // {K_IN, K_OUT} ∪ [MOTOR_BASE, n)
    (K_OUT_IDX + 1).min(n).saturating_sub(K_IN_IDX) + n.saturating_sub(MOTOR_BASE)
}

/// `j`-th heritable cell index in a genome of length `n`.
#[inline]
fn heritable_index(j: usize, n: usize, thin_io: bool) -> usize {
    if thin_io {
        let i = j + 1; // Skip IP.
        return i + usize::from(i >= SENSOR_IDX);
    }
    let ports = (K_OUT_IDX + 1).min(n).saturating_sub(K_IN_IDX);
    if j < ports {
        K_IN_IDX + j
    } else {
        MOTOR_BASE + (j - ports)
    }
}

/// Fused parent↔child distance (replaces separate content/overall scans).
pub fn pair_distance(parent: &[f32], child: &[f32], thin_io: bool) -> PairDistance {
    let n_min = parent.len().min(child.len());
    let n_max = parent.len().max(child.len());
    if n_max == 0 {
        return PairDistance {
            content: 0.0,
            overall: 0.0,
            changed_cells: 0,
            heritable_changed: 0,
        };
    }
    let mut content_sum = 0.0f64;
    let mut overall_sum = 0.0f64;
    let mut changed_cells = 0usize;
    let mut heritable_changed = 0usize;
    for i in 0..n_min {
        let d = (parent[i] as f64 - child[i] as f64).abs().min(1.0);
        if d > 0.0 {
            changed_cells += 1;
            heritable_changed += usize::from(is_heritable(i, thin_io));
        }
        content_sum += d;
        overall_sum += d;
    }
    overall_sum += (n_max - n_min) as f64; // missing cells count as 1
    let content = if n_min == 0 {
        if parent.len() != child.len() {
            1.0
        } else {
            0.0
        }
    } else {
        content_sum / n_min as f64
    };
    PairDistance {
        content,
        overall: overall_sum / n_max as f64,
        changed_cells,
        heritable_changed,
    }
}

/// Content-only change in `[0, 1]`: mean |Δ| on shared indices (min length).
pub fn content_change_fraction(parent: &[f32], child: &[f32]) -> f64 {
    pair_distance(parent, child, false).content
}

/// Combined length-agnostic change (legacy / overall): max-len mean with missing=1.
pub fn change_fraction(parent: &[f32], child: &[f32]) -> f64 {
    pair_distance(parent, child, false).overall
}

/// Bring a copied child into a runnable state. Thin birth resets only `IP`
/// and its single input; all other cells remain untouched. Native birth clears
/// the sensor patch, clamps motor/`K` ports, resets `IP`, and restamps `LEN`.
///
/// Takes no `n_min`/`n_max`. It used to, because `encode_length` framed the
/// proposal against the *configured* bounds — so the same genome meant a
/// different length under a different `--n-min`, and archived genomes silently
/// changed meaning when the flags moved. `LEN` is now framed against the fixed
/// [`crate::config::ABSOLUTE_N_MAX`] and the run's bounds are applied as a
/// clamp at the point of growth, where they belong.
pub fn finalize_zygote(child: &mut [f32], thin_io: bool) {
    use crate::config::{MOTOR_CELLS, SENSOR_BASE, SENSOR_CELLS};

    let n = child.len();
    if n == 0 {
        return;
    }
    if thin_io {
        child[IP_IDX] = encode_ip(predict_entry(n));
        if n > SENSOR_BASE {
            child[SENSOR_BASE] = 0.5;
        }
        return;
    }
    // Clear full sensor patch (prediction will re-inject each step).
    let sens_end = (SENSOR_BASE + SENSOR_CELLS).min(n);
    for i in SENSOR_BASE..sens_end {
        child[i] = 0.0;
    }
    if n > IP_IDX {
        child[IP_IDX] = encode_ip(predict_entry(n));
    }
    // Clamp full motor patch.
    let mot_end = (MOTOR_BASE + MOTOR_CELLS).min(n);
    for i in MOTOR_BASE..mot_end {
        child[i] = child[i].clamp(0.0, 1.0);
    }
    if n > LEN_IDX {
        child[LEN_IDX] = encode_length(n);
    }
    // Keep K ports in range (do not force k=1 — program may have adapted).
    if n > K_IN_IDX {
        child[K_IN_IDX] = child[K_IN_IDX].clamp(0.0, 1.0);
    }
    if n > K_OUT_IDX {
        child[K_OUT_IDX] = child[K_OUT_IDX].clamp(0.0, 1.0);
    }
    let _ = SENSOR_IDX;
}

/// One length step: **tandem-duplicate a segment, or delete one.**
///
/// ## Why segmental and not whole-bulk
///
/// This used to duplicate the entire bulk and append it at `L`, on Ohno's
/// argument that the copy must be born functional and redundant, and that the
/// harness cannot know where an organism's genes begin and end so it should
/// duplicate everything. The argument is right about redundancy and wrong about
/// placement, and `examples/duplication_expression.rs` measures the cost.
///
/// Ohno's mechanism needs the duplicate to be *expressed* — a duplicated gene
/// brings its own promoter, so it is transcribed the moment it exists. Here the
/// only promoter is the IP arriving, and a copy appended past the end of the
/// tape is downstream of a body that ends in `Jmp` back to its own entry. For
/// the shipped seeds, which are exactly that, four bulk-doubling rungs are
/// **bit-identical**: effective length 22, unique IPs 22, active cells 26 and
/// bpb 56.3106 at every rung. Duplication buys rent and nothing else.
///
/// Widening the address space does not help and was tried: after
/// [`crate::chem::isa::rel_offset`] made every appended cell nameable, the
/// append ladder measured *exactly* as inert as before. Addressability is
/// necessary and not sufficient.
///
/// Evolved genomes are not always inert under it, and the operator is no better
/// for that. Their IP does run off the end of the body, so it lands in the copy
/// — but by *falling out* of the original rather than alongside it, which is not
/// redundancy, it is a tail graft. The measured ladders swing wildly and mostly
/// down: `full_cp5` reads 59.00 → 70.99 → 42.45 → 42.45 bpb, `full_cp6` 58.76 →
/// 87.28 → 26.33 → 26.33. Nothing there is a gene being copied and then free to
/// diverge.
///
/// A **tandem** duplicate is expressed. Copying `[at, at+len)` and inserting the
/// copy at `at + len` puts it in the instruction stream directly after the
/// original, so as long as the insertion point is upstream of the body's
/// terminating jump the IP runs the copy on the very first step of the child's
/// life. That is the actual analogue of a duplicated gene arriving with its
/// promoter, and it is also the common case in biology: tandem arrays are what
/// unequal crossing-over produces. Measured on the same genomes, a single step
/// moves the expressed program on **98–99%** of draws and moves bpb in both
/// directions — which is what a variation channel selection can act on looks
/// like, and is not a claim of benefit:
///
/// | genome | moved `eff_len` | worse bpb | better bpb | mean Δbpb |
/// |---|---|---|---|---|
/// | seeds (L = 1024) | 30/512 (5.9%) | 0 | 0 | +0.0000 |
/// | `full_cp5` (L = 1340) | 506/512 (98.8%) | 261 | 251 | +9.06 |
/// | `full_cp6` (L = 512) | 507/512 (99.0%) | 356 | 134 | +24.88 |
/// | `full_cp7` (L = 515) | 504/512 (98.4%) | 202 | 310 | −4.75 |
///
/// Net-harmful on one of the three, net-helpful on another, balanced on the
/// third. Against the append operator, whose column reads 0/512 for the seeds,
/// that is the difference between a channel with two tails and no channel.
///
/// The rate is set by the organism, not by a knob. A copy inserted *after*
/// everything the IP reaches changes nothing; one inserted at or before the end
/// of the executed region either runs or displaces what does. So the rate is the
/// share of the bulk the running program spans, and it saturates fast: a
/// 22-instruction seed in a 1024-cell tape is missed 94% of the time, while the
/// evolved genomes above — bulks of 172 to 1000 cells — are hit on essentially
/// every draw. A gen-0 population therefore gets very little from this operator
/// and gets more as its tapes earn their length. That is the right direction for
/// the pressure to point, and it does mean the channel is nearly silent at the
/// start of a run.
///
/// ## What it costs
///
/// `examples/mutation_load` on `full_cp6` (L = 512), forcing a length step every
/// birth (`length_p = 1.0`, content dose off), against a control that is the
/// parent's own chemistry and nothing else:
///
/// | row | fired | mean bpb | P(≥ +0.5 bpb) |
/// |---|---|---|---|
/// | control (chemistry only, no length channel) | — | 62.79 | 25.0% |
/// | whole-bulk append | 134/256 | 84.94 | 44.0% |
/// | **in-frame tandem** | 134/256 | **120.26** | **85.8%** |
/// | *(content dose `cells = 2`, no length step)* | — | 77.73 | 44.5% |
///
/// The `fired` column matters. The channel is gated on the chemistry having left
/// `L` alone, and on `full_cp6` the chemistry moves `L` about half the time, so
/// even at `length_p = 1.0` only 52% of births take a step. The unconditional
/// reading of that row — 90.04 mean, 44.9% broken — is the operator diluted by
/// the untouched half and understates it; the table is conditioned on firing.
///
/// So the tandem step is roughly **twice as damaging as the shipped content
/// dose**, and twice as damaging as the append it replaced. That is the bill for
/// expression and should be read as one: the append is cheap on this genome
/// because it lands past the end and mostly does nothing, and free on the seeds
/// because it does nothing at all. There is no version of this operator that
/// runs the copy without disturbing what follows it.
///
/// It is charged at `birth_length_p = 0.02`, so ~1% of births take a step once
/// the chemistry gate is accounted for. The append row is the one number here
/// that cannot be reproduced from HEAD: it needed `length_step` reverted to the
/// retired operator.
///
/// ## In frame
///
/// `len` is a multiple of [`INSN_STRIDE`]. An insertion whose length is not
/// re-frames every downstream instruction word — the opcode cell of each becomes
/// an operand of the last — which is a frameshift in the strict sense and is
/// very nearly always lethal. Biology has both, and in-frame indels are the ones
/// that survive to be seen. Out-of-frame steps are left to `mutate_cell`, which
/// can already reach any single cell.
///
/// Downstream *absolute* references still break: cells after the insertion point
/// have moved, and `u < ADDR_ABS_WINDOW` names a position, not content. That is
/// the honest cost, it is bounded to the downstream side exactly as a DNA
/// frameshift is, and it is the price of the copy being expressed at all.
///
/// *Relative* references inside the copied segment are measured from their own
/// instruction word, so they carry their displacement and point into the copy:
/// the duplicate is internally self-consistent for exactly the addressing mode
/// position-independence was built for, which is the half of Ohno's model that
/// matters. Absolute references inside the copy still name the original cells.
///
/// Two of the displaced absolutes are the **harness's**, not the organism's:
/// `seeds::predict_entry` (= `BULK_START`) and `seeds::replicate_entry` (= 976)
/// are restamped on every child, so a step landing below them leaves the germline
/// program somewhere other than where the harness will jump. Measured over real
/// draws, `replicate_entry` is displaced on 6.2% of steps at `n_min`, 6.6% at
/// 1200, 1.8% at 4096 and 0.6% at 16000. The child still predicts; what it loses
/// is its own replication chemistry, falling back on the harness background —
/// a duplicate that broke its promoter, which is also how biology's duplicates
/// usually fail.
///
/// This is not a separable cost that could be engineered away by forbidding low
/// insertion points. An insert is expressed *because* it lands in running code,
/// and displacing what follows is the same event seen from the other side. The
/// only way to have neither is the append operator, which has neither.
///
/// ## The ladder is no longer a ladder
///
/// Whole-bulk duplication moved the bulk by exactly ±1 rung, so the length
/// channel was a random walk on a doubling ladder. Segment lengths are now
/// log-uniform, so the bulk moves by an arbitrary in-frame ratio — but still by
/// a *ratio*: the deletion undoes a duplication of the same `f`, not one of the
/// same cell count, which is what keeps the walk unbiased in log length (see
/// the argument at the draw itself). A step that will not fit the band is
/// refused, exactly as before, so the edges reflect rather than absorb. Rent
/// (`fitness::score`) stays the only systematic force on `L`.
pub fn length_step<R: Rng + ?Sized>(
    rng: &mut R,
    child: &mut Vec<f32>,
    n_min: usize,
    n_max: usize,
) -> Option<LengthEdit> {
    let cur = child.len();
    let bulk = cur.checked_sub(BULK_START)?;
    let max_words = bulk / INSN_STRIDE;
    if max_words == 0 {
        return None;
    }

    // Log-uniform in words, for the reason `mutate_cell` is log-uniform in cell
    // units: no single scale serves a substrate where the useful unit is one
    // instruction at one end and a whole program at the other. One draw covers
    // a single instruction through a doubling of the bulk.
    let hi = (max_words as f64).ln();
    let grow_words = ((rng.gen_range(0.0..=1.0) * hi).exp().round() as usize).clamp(1, max_words);

    // Deletion is the inverse **in ratio**, not in cells, and this is the whole
    // reason it is not simply `grow_words`.
    //
    // With the same cell count in both directions the walk is unbiased in `L`
    // and biased *down* in `log L`, because `log(1+x) + log(1−x) < 0`. Measured
    // on the real operator over 200k draws per length: `E[Δlog2 L]` was −0.051
    // at 4096 and −0.060 at 8192, and 200-step unselected walks — no rent, no
    // selection, nothing but this operator — pulled a lineage started at 8192
    // down to a median of 1760. The whole complexity-ratchet argument needs `L`
    // to be able to hold a gain, so an operator that walks it to the floor on
    // its own is worse than the inert one it replaced.
    //
    // Growing the bulk by a factor `1 + f` and shrinking it by `1/(1 + f)` are
    // exact inverses, so `E[Δlog2] = 0` by construction. With `f = w/W` that is
    // `W·f/(1+f) = w·W/(W+w)` words removed. Re-measured: +0.0030 at 4096 and
    // +0.0010 at 8192 (the residue is `L = bulk + 340`; the symmetry is exact in
    // the bulk, which is what the operator acts on), and the same walks now sit
    // at a median of ~4200 from every starting length — the geometric centre of
    // `[n_min, n_max]`, which is what an unbiased walk under a reflecting band
    // looks like.
    let shrink_words = (grow_words * max_words / (max_words + grow_words)).max(1);

    // Direction is chosen among the directions this draw *fits*, not before the
    // draw. A step that fits neither is refused; one that fits only one way goes
    // that way. This is what makes the band reflect rather than stick: choosing
    // the direction first and refusing an infeasible one turned half the length
    // budget into no-ops at the edges (at `L = n_min` the operator fired on 24%
    // of births at `length_p = 1.0` instead of ~50%), which quietly halves the
    // channel exactly where a lineage most needs to move off the floor.
    //
    // Shortening the drawn segment to fit — the other obvious option — is worse
    // than either: the shrink draw's range is wider than `L − n_min` at every
    // length, so a fixed share of shrinks land exactly on the floor (29.8% of
    // them at `L = 1200`), which is an absorbing pile, not a boundary.
    let can_grow = cur + grow_words * INSN_STRIDE <= n_max;
    let can_shrink = cur >= n_min + shrink_words * INSN_STRIDE;
    let grow = match (can_grow, can_shrink) {
        (true, true) => rng.gen_bool(0.5),
        (true, false) => true,
        (false, true) => false,
        (false, false) => return None,
    };
    let words = if grow { grow_words } else { shrink_words };
    let len = words * INSN_STRIDE;

    // Word-aligned against `BULK_START`, leaving room for the segment itself.
    let at = BULK_START + rng.gen_range(0..max_words - words + 1) * INSN_STRIDE;
    let edit = LengthEdit { at, len, grow };
    edit.apply(child);
    Some(edit)
}

/// The structural edit a [`length_step`] made, so the birth readouts can tell a
/// displacement from a mutation.
///
/// A tandem insertion shifts every cell downstream of it, and
/// [`pair_distance`] compares parent and child index by index. Without this,
/// one length step reads as a mutation storm over half the tape — the exact
/// defect the max-length scan used to have, moved to a new operator. The
/// readouts it would corrupt are the ones Eigen's error threshold is judged
/// against, so the length channel has to stay separable from the content
/// channel. See [`realign_parent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LengthEdit {
    /// Word-aligned start of the segment, an index into the pre-edit tape.
    pub at: usize,
    /// Segment length in cells; a multiple of [`INSN_STRIDE`].
    pub len: usize,
    /// `true`: a copy was inserted at `at + len`. `false`: `[at, at+len)` was
    /// removed.
    pub grow: bool,
}

impl LengthEdit {
    /// Replay the edit onto another tape of the same pre-edit length.
    pub fn apply(self, g: &mut Vec<f32>) {
        if self.grow {
            duplicate_segment(g, self.at, self.len);
        } else {
            delete_segment(g, self.at, self.len);
        }
    }
}

/// The parent, re-cut so its indices line up with a child that took `edit`.
///
/// Borrows when there is nothing to realign, so the common birth — 98% of them
/// at the shipping `birth_length_p` — pays nothing.
pub fn realign_parent(parent: &[f32], edit: Option<LengthEdit>) -> Cow<'_, [f32]> {
    match edit {
        Some(e) => {
            let mut aligned = parent.to_vec();
            e.apply(&mut aligned);
            Cow::Owned(aligned)
        }
        None => Cow::Borrowed(parent),
    }
}

/// Insert a copy of `[at, at+len)` immediately after itself.
///
/// The copy is byte-exact and lands in the instruction stream, so it is
/// *expressed* — see [`length_step`] for why that is the whole point.
pub fn duplicate_segment(child: &mut Vec<f32>, at: usize, len: usize) {
    let cur = child.len();
    if len == 0 || at >= cur || at + len > cur {
        return;
    }
    let seg: Vec<f32> = child[at..at + len].to_vec();
    child.splice(at + len..at + len, seg);
}

/// Remove `[at, at+len)`. Exact inverse of [`duplicate_segment`].
pub fn delete_segment(child: &mut Vec<f32>, at: usize, len: usize) {
    let cur = child.len();
    if len == 0 || at >= cur {
        return;
    }
    let end = (at + len).min(cur);
    child.drain(at..end);
}

/// Pad the tape out to `new_len` by tiling the bulk cyclically at the end.
///
/// Only for the path where **the organism itself** asked to be longer, by
/// writing `LEN_IDX`. Deliberately an append, and deliberately *not*
/// [`duplicate_segment`]: the request was for tape, and the program that made
/// it computed its absolute addresses against the layout it was standing in. A
/// tandem insert would shift cells out from under a program mid-birth, in
/// response to a request that program had no way to know would be granted at
/// that offset. So this preserves every existing offset and the new cells go
/// past the end, where the organism can reach them (`isa::rel_offset` makes the
/// whole tape nameable) and where nothing it already wrote moves.
///
/// The consequence is the one [`length_step`] documents: appended cells are not
/// on the instruction path until something jumps to them. Here that is correct
/// — an organism that asked for scratch got scratch.
///
/// Filled with the organism's own bulk rather than blank tape, so the new cells
/// carry the parent's statistics instead of a uniform 0.5 that decodes to the
/// reserved opcode bin.
fn extend_by_cyclic_copy(child: &mut Vec<f32>, new_len: usize) {
    let cur = child.len();
    let bulk = cur.saturating_sub(BULK_START);
    if bulk == 0 || new_len <= cur {
        return;
    }
    child.reserve(new_len - cur);
    for i in cur..new_len {
        child.push(child[BULK_START + (i - cur) % bulk]);
    }
}

/// Hard cap on a heavy-tailed dose draw, matching the `birth_mutation_cells`
/// bound in [`crate::config::Config::validate`]: past a few tens of cells a
/// birth is a re-randomization, not a variant.
pub const HEAVY_DOSE_MAX: usize = 64;

/// One heavy-tailed dose draw: `min(⌊u⁻²⌋, 64)` for uniform `u`, i.e. a
/// discretized Pareto with tail `P(K ≥ k) ≈ k^(−1/2)` — density exponent
/// `β = 1.5`, squarely in the `β ∈ (1, 2)` band the fast-GA analysis
/// (Doerr, Le, Makhmara, Nguyen 2017) proves out on jump functions.
///
/// Why this exists: the measured barrier out of the byte-position marginal is
/// jump-shaped. The clock→conditioning step needs several *coordinated* cell
/// changes (a sensor read, an address, the combine), and its intermediates are
/// neutral or worse — `examples/first_step.rs` found no single-cell rescue of
/// the `full_cp7` champion at all. A near-constant dose of 2 can never write
/// that construction in one birth; a heavy tail makes an 8–30-cell birth a
/// rare but recurring event while `P(K = 1) ≈ 0.29` keeps most heavy draws
/// mild. Mean of the capped draw ≈ 14.6 cells.
fn heavy_dose<R: Rng + ?Sized>(rng: &mut R) -> usize {
    // gen::<f64>() is in [0, 1); guard the 0 endpoint, where u⁻² is +inf.
    let u = rng.gen::<f64>().max(1e-9);
    let k = (u * u).recip().floor();
    (k as usize).clamp(1, HEAVY_DOSE_MAX)
}

/// Knobs for the harness's background mutation. See the module docs for why
/// the dose is a **cell count** and why steps are log-uniform.
#[derive(Debug, Clone, Copy)]
pub struct MutationPhysics {
    /// Thin I/O makes every cell except `IP` and the single input heritable.
    pub thin_io: bool,
    /// Expected cells mutated per birth, applied **unconditionally**. Absolute,
    /// not a fraction of `L`: this is the quantity the error threshold bounds,
    /// and holding it constant lets the maintainable-complexity ceiling grow
    /// with genome length rather than shrink.
    pub cells: f64,
    /// Probability that a birth draws its content dose from `heavy_dose`'s
    /// power law instead of `cells`. The error-threshold arithmetic above is
    /// about how often a working program's copies are *faithful*, and a
    /// `1 − heavy_p` share of births still carries the base dose, so the
    /// maintainable-complexity ceiling survives; what the tail buys is the
    /// occasional coordinated multi-cell write that a constant dose can never
    /// produce. `0` restores the pure base-dose physics exactly.
    pub heavy_p: f64,
    /// Share of mutation events that fully re-randomize a cell (a clean uniform
    /// draw, useful to escape a saturated cell). The rest take a log-uniform
    /// signed step of at least `min_step`.
    pub jump_p: f64,
    /// Smallest step magnitude, in cell units (cells live in `[0, 1]`). Sets how
    /// many decades the log-uniform magnitude spans.
    pub min_step: f64,
    /// Probability of one length step (an in-frame tandem duplication, or its
    /// inverse deletion) when the chemistry left `L` alone. See [`length_step`].
    pub length_p: f64,
}

/// One structure-blind mutation event at a uniformly chosen **heritable** cell.
///
/// The step magnitude is **log-uniform** over `[min_step, 1]` with a random sign,
/// not Gaussian. No single scale can serve this substrate: a motor cell is a
/// probability where `1e-3` is a meaningful nudge, while an address operand
/// encodes `1/L` per cell — so at `σ = 0.1` a "small" step left the decoded
/// address unchanged 1% of the time and displaced it by 38 cells on average at
/// `L = 512`. With `INSN_STRIDE = 4`, three of every four code cells are address
/// operands, so a fixed σ tuned for probabilities is a uniform jump for most of
/// the genome. A log-uniform magnitude spends equal probability on each decade,
/// so one structure-blind operator delivers address-preserving fine tuning,
/// mid-scale moves, and structural jumps without knowing which cell it hit.
///
/// Out-of-range steps **reflect** rather than clamp: clamping wastes half the
/// dose at a saturated cell (0.0 or 1.0) and, worse, turns those events into
/// no-ops or sub-epsilon phantoms.
fn mutate_cell<R: Rng + ?Sized>(
    rng: &mut R,
    child: &mut [f32],
    jump_p: f64,
    min_step: f64,
    thin_io: bool,
) {
    let n = heritable_count(child.len(), thin_io);
    if n == 0 {
        return;
    }
    let i = heritable_index(rng.gen_range(0..n), child.len(), thin_io);
    if min_step <= 0.0 || min_step >= 1.0 || rng.gen_bool(jump_p.clamp(0.0, 1.0)) {
        child[i] = rng.gen_range(0.0f32..1.0);
        return;
    }
    let decades = -min_step.log10();
    let mag = 10f64.powf(-decades * rng.gen_range(0.0..1.0));
    let step = if rng.gen_bool(0.5) { mag } else { -mag };
    let mut v = child[i] as f64 + step;
    // Reflect into [0,1]; |step| ≤ 1 so one bounce always suffices.
    if v < 0.0 {
        v = -v;
    } else if v > 1.0 {
        v = 2.0 - v;
    }
    child[i] = v.clamp(0.0, 1.0) as f32;
}

/// Apply the harness's background mutation, plus a rare length step if the
/// chemistry left `L` alone. `before` is the chemistry-only distance.
///
/// The content dose is **unconditional**. It used to be a floor — applied only
/// to make up a deficit against what the parent's chemistry had already changed
/// — but any such detector is gameable, and the winning move is degenerate:
/// `pair_distance` counts a cell as changed on `|Δ| > 0`, so a program that
/// writes two heritable cells with a **1-ULP** perturbation (|Δ| = 6e-8, no
/// functional effect whatsoever) suppressed the floor completely. Measured at
/// `cells = 2`: an identical child triggers the floor 1000/1000 times, a child
/// with two 1-ULP writes 0/1000. A lineage that found those two instructions
/// would replicate *perfectly*, make copies of a champion, dominate the gate
/// with no elites to slow it, and evolution would stop. An unconditional
/// background is ungameable and, at `cells ≈ 2`, costs nothing: it is well under
/// the error threshold, so organisms can still add and *aim* their own variation
/// on top — they just cannot switch physics off.
pub fn apply_residual_entropy<R: Rng + ?Sized>(
    rng: &mut R,
    child: &mut Vec<f32>,
    parent: &[f32],
    phys: MutationPhysics,
    n_min: usize,
    n_max: usize,
    before: PairDistance,
) -> BirthEntropy {
    let parent_len = parent.len();
    let content_before = before.content;
    let length_before = length_log2_ratio(parent_len, child.len());

    // Content dose first, drawn unconditionally, so its stream positions can
    // never depend on what the chemistry did. The old order gated a
    // `gen_bool` on `child.len() == parent_len` *before* the dose — a
    // chemistry outcome decided whether a draw was consumed, so it silently
    // reshuffled every content mutation downstream and coupled two channels
    // that are supposed to be independent. A mutated cell that lands in a
    // segment the length step below then duplicates is simply copied with it.
    let dose = phys.cells.max(0.0);
    // The heavy roll is drawn first, every birth — including at `heavy_p = 0`
    // — so the base-dose draws that follow sit at the same stream offsets for
    // every value of `heavy_p` and the ablation compares doses, not shuffled
    // streams. (Replay against builds that predate the roll is *not*
    // preserved: they never consumed this draw.)
    let heavy = rng.gen_bool(phys.heavy_p.clamp(0.0, 1.0));
    let events = if heavy {
        heavy_dose(rng)
    } else {
        dose.floor() as usize + usize::from(rng.gen_bool(dose.fract().min(1.0)))
    };
    for _ in 0..events {
        mutate_cell(rng, child, phys.jump_p, phys.min_step, phys.thin_io);
    }

    // Length: the chemistry either moved L or it did not. No target to chase —
    // the old fraction-of-(n_max−n_min) target was unreachable by the ±words
    // stepper, so it fired every birth and made L a forced random walk whose
    // magnitude scaled with `--n-max`, a search bound the organism cannot see.
    // The roll is drawn every birth (fixed stream position); only the step is
    // conditional, and nothing draws after it.
    let length_roll = rng.gen_bool(phys.length_p.clamp(0.0, 1.0));
    let edit = (child.len() == parent_len && length_roll)
        .then(|| length_step(rng, child, n_min, n_max))
        .flatten();

    // Against a parent re-cut by the same structural step, so a tandem
    // insertion's displacement lands in `length_after` (rungs) instead of
    // reading as a mutation storm in `cells_after`. See [`LengthEdit`].
    let after = pair_distance(&realign_parent(parent, edit), child, phys.thin_io);
    BirthEntropy {
        change_before_topup: before.overall,
        change_after_topup: after.overall,
        content_before,
        content_after: after.content,
        cells_before: before.heritable_changed,
        cells_after: after.heritable_changed,
        length_before,
        length_after: length_log2_ratio(parent_len, child.len()),
        mutation_events: events,
        length_step_applied: edit.is_some(),
        length_edit: edit,
        // Filled by the caller, which is the half of a birth that ran the
        // chemistry. `apply_residual_entropy` only sees the tape it produced.
        chem: ChemistryStats::default(),
    }
}

fn run_replication_chemistry<R: Rng + ?Sized>(
    rng: &mut R,
    parent: &[f32],
    cfg: &Config,
) -> (Vec<f32>, ChemistryStats) {
    let n_max = cfg.n_max;
    let n_min = cfg.n_min;

    // Parent address space (not n_max pad). Single ownership into Machine.
    let parent_n = parent.len().clamp(n_min, n_max);
    let mut tape = parent[..parent_n.min(parent.len())].to_vec();
    if tape.len() < parent_n {
        tape.resize(parent_n, 0.5);
    }
    if !cfg.thin_io && tape.len() > LEN_IDX {
        tape[LEN_IDX] = encode_length(parent_n);
    }

    // Chemistry is opt-in (`replication_ops = 0` by default): the child starts
    // as a faithful copy and the harness dose downstream is the entire birth
    // mutation load. With zero noise bits the walk would execute nothing, so
    // skip the machine outright.
    if cfg.replication_ops == 0 {
        return (tape, ChemistryStats::default());
    }

    // Units, not instructions — one instruction per injected bit, but an
    // expensive one costs many units, so a program that reaches for tile ops
    // gets fewer of them. The same rent life pays.
    //
    // The floor is what makes the phase terminate honestly rather than abort.
    // `run_ops` parks (IP unchanged) on a word priced above the remaining
    // tank — the driver below offers each word its exact price, so the tank is
    // the only ceiling here — and any budget below `block_mac_cost_max()` has
    // words it can *never* afford:
    // at `replication_ops = 128` the old `×8` gave 1024 against a worst case of
    // 2160, and one such word at the entry killed the phase at instruction 0
    // with the whole tank unspent. That is not rare at the length floor —
    // 8.4% of live tile ops cost over 1024 units at `n = 1024` (0.5% of all
    // words, so a ~49% chance somewhere in a 128-instruction walk), falling to
    // 0.08% at `n_max`. With the floor, a refusal can only follow real
    // spending.
    //
    // Note what the floor does to the `×8`: every `replication_ops` this repo
    // configures is ≤ 128, and `8·128 = 1024 < 2160`, so the budget is the
    // floor in practice and the scaling term is currently inert. The default
    // replication phase therefore has 2.1× the units it had before — the
    // instruction *count* is still capped at `replication_ops`, so this only
    // widens which expensive words a replicator can afford.
    let rep_budget = cfg
        .replication_ops
        .saturating_mul(8)
        .max(block_mac_cost_max());
    let mut m = Machine::from_owned(tape, rep_budget);
    let re = replicate_entry(parent_n);
    m.c[IP_IDX] = encode_ip(re);

    let mut insns = 0usize;
    let mut exhausted = false;
    for _ in 0..cfg.replication_ops {
        let bit = if rng.gen_bool(0.5) { 1u8 } else { 0u8 };
        // Before pricing, not after: the injected bit lands on `SENSOR_IDX`,
        // which an IP in `1..=4` has inside its own instruction word. Priced
        // afterwards, `pending_cost` could read a word `run_ops` no longer
        // sees, under-charge, and abort the phase on a full tank.
        m.inject_sensor(bit);
        // One instruction per injected bit, priced at what that instruction
        // actually costs. A hardcoded share of 1 cannot pay for a `BlockMac`,
        // and `run_ops` treats a word priced above its whole offer as a
        // charged one-unit stall — so an under-priced share would silently
        // *skip* every tile op instead of executing it, which breaks this
        // driver's one-executed-word-per-bit contract just as surely as the
        // old park-forever semantics jammed it. Bin 15 is 1 word in 16 of an
        // unstructured tape, so a fixed share goes wrong ~16 instructions in.
        //
        // `Halt` is not honoured here, and that is deliberate: it means "end
        // this step", and the replication phase has no steps — it is one walk
        // whose length is the noise budget. The analytics probe does break on
        // it, because it is simulating a prediction step. The two drivers
        // disagree about the opcode because they are modelling different things.
        //
        // The share must be the *exact* price, not an upper bound: `run_ops`
        // keeps executing while `spent < ops`, so an over-estimate would run a
        // whole run of extra instructions on one bit. And no fixed guess works
        // anyway — a live tile op's cost depends on operand alignment and
        // contiguity (a misaligned base already costs 96, not the optimal 64).
        let cost = m.pending_cost().max(1);
        if m.run_ops(cost) == 0 {
            exhausted = true;
            // Cannot afford the pending word out of what is left. The budget
            // floor above guarantees this follows real spending — no single
            // word is unaffordable from a full tank — so it is exhaustion, not
            // a jam, and injecting more bits cannot change it.
            break;
        }
        insns += 1;
    }

    for x in m.c.iter_mut() {
        if !x.is_finite() {
            *x = 0.5;
        }
        *x = x.clamp(0.0, 1.0);
    }

    let stats = ChemistryStats {
        insns,
        requested: cfg.replication_ops,
        exhausted,
    };

    // LEN is ordinary writable state in thin mode, not a resize request.
    let l = if cfg.thin_io {
        m.c.len()
    } else {
        decode_length(m.c[LEN_IDX], n_min, n_max)
    };
    let child = if l == m.c.len() {
        m.c
    } else if l < m.c.len() {
        m.c.truncate(l);
        m.c
    } else {
        let mut child = m.c;
        extend_by_cyclic_copy(&mut child, l);
        child
    };
    (child, stats)
}

/// What the parent's own replication program actually managed to do.
///
/// Exists because "the chemistry changed nothing" and "the chemistry stopped
/// early" are different facts that produced an identical reading. A phase that
/// runs its whole walk and copies faithfully, and one that spends its budget on
/// a single 2160-unit tile op at the entry, both report
/// `birth/cells_before ≈ 0`. Under the old driver the second case was a jam and
/// this distinction was the missing diagnostic; with the budget floor it is
/// honest exhaustion, but it is still invisible without a counter.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChemistryStats {
    /// Instructions the phase executed.
    pub insns: usize,
    /// Instructions it was offered — one per injected noise bit.
    pub requested: usize,
    /// Whether it stopped because it could not afford the next word, rather
    /// than because it ran out of bits.
    pub exhausted: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BirthEntropy {
    /// Overall change (max-len) before top-up — filled in replicate_with_stats.
    pub change_before_topup: f64,
    pub change_after_topup: f64,
    pub content_before: f64,
    pub content_after: f64,
    /// Heritable cells the **genome-level operators** changed: the parent's own
    /// replication program, plus crossover when it fired. This is the quantity
    /// the error threshold bounds; the harness background adds to it.
    pub cells_before: usize,
    /// Heritable cells changed after the harness background.
    pub cells_after: usize,
    /// Length change the genome-level operators made, in rungs
    /// (`log2(child/parent)`). See [`length_log2_ratio`].
    pub length_before: f64,
    /// The same after the harness length channel had its roll.
    pub length_after: f64,
    /// Harness background mutation events applied to this birth.
    pub mutation_events: usize,
    /// Whether a harness length step fired.
    pub length_step_applied: bool,
    /// The structural step, if one landed — so the caller's own parent↔child
    /// readouts can realign before comparing. See [`realign_parent`].
    pub length_edit: Option<LengthEdit>,
    /// What the parent's replication program managed before the harness ran.
    pub chem: ChemistryStats,
}

/// The organism's own half of a birth: run the parent's replication program and
/// return the tape it wrote, with **no** harness entropy and no finalization.
///
/// Split out so the two-parent path can splice between the two halves — see
/// [`apply_residual_entropy`], which must run exactly once per birth and after
/// crossover, not before it.
pub fn replicate_chemistry<R: Rng + ?Sized>(
    rng: &mut R,
    parent: &[f32],
    cfg: &Config,
) -> (Vec<f32>, ChemistryStats) {
    run_replication_chemistry(rng, parent, cfg)
}

/// One complete birth, exactly as the evolution loop runs it: chemistry →
/// optional crossover → harness residual entropy → length clamps → finalize.
///
/// This is the **only** implementation of the birth sequence — the loop calls
/// it and so do the heritability tests, so what they measure is by construction
/// the path production children are born through. (It used to exist twice, and
/// the test copy had no crossover and no clamps.)
///
/// `partner` is the second parent for crossover; the roll happens in here
/// (`cfg.crossover_p`, drawn from `rng` only when a partner is supplied, so a
/// crossover-off run consumes an identical stream to one with no partner
/// wired). Crossover splices **between** the organism's chemistry and the
/// harness background, so every birth gets exactly one dose of each channel;
/// a dose applied before the transplant would be partly overwritten by it.
///
/// The clamps sit *before* [`finalize_zygote`]: native mode stamps `LEN_IDX`
/// from `child.len()`, so trimming afterwards would leave that cell describing
/// a length the tape no longer has. Both are belt-and-braces — native chemistry clamps
/// through `decode_length`, crossover keeps the first parent's length, and
/// `length_step` refuses steps outside the band — so neither is expected to
/// fire.
pub fn birth<R: Rng + ?Sized>(
    rng: &mut R,
    parent: &[f32],
    partner: Option<&[f32]>,
    cfg: &Config,
) -> (Vec<f32>, BirthEntropy) {
    let (mut child, chem) = replicate_chemistry(rng, parent, cfg);
    if let Some(pb) = partner {
        if cfg.crossover_p > 0.0 && rng.gen_bool(cfg.crossover_p) {
            child = crate::genome::crossover(rng, &child, pb, 1.0);
        }
    }
    let before = pair_distance(parent, &child, cfg.thin_io);
    let stats = apply_residual_entropy(
        rng,
        &mut child,
        parent,
        cfg.mutation_physics(),
        cfg.n_min,
        cfg.n_max,
        before,
    );
    if child.len() > cfg.n_max {
        child.truncate(cfg.n_max);
    }
    while child.len() < cfg.n_min {
        child.push(0.5);
    }
    finalize_zygote(&mut child, cfg.thin_io);
    (child, BirthEntropy { chem, ..stats })
}

/// [`birth`] without a crossover partner — the asexual default.
pub fn replicate_with_stats<R: Rng + ?Sized>(
    rng: &mut R,
    parent: &[f32],
    cfg: &Config,
) -> (Vec<f32>, BirthEntropy) {
    birth(rng, parent, None, cfg)
}

pub fn replicate<R: Rng + ?Sized>(rng: &mut R, parent: &[f32], cfg: &Config) -> Vec<f32> {
    birth(rng, parent, None, cfg).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::seeds::seed_predictor_identity_replicator;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    /// The codec must be exact across the **whole** representable band,
    /// endpoints included — `ABSOLUTE_N_MAX` is a length a lineage reaches.
    #[test]
    fn length_roundtrip() {
        for l in [64usize, 100, 256] {
            assert_eq!(decode_length(encode_length(l), 64, 256), l);
        }
        for l in [
            1usize,
            2,
            1023,
            1024,
            4096,
            12288,
            ABSOLUTE_N_MAX - 1,
            ABSOLUTE_N_MAX,
        ] {
            assert_eq!(
                decode_length(encode_length(l), 1, ABSOLUTE_N_MAX),
                l,
                "len={l}"
            );
        }
    }

    /// Growth that does not fit under `n_max` is refused rather than clamped to
    /// a partial append, and halving is its exact inverse — so the ladder a
    /// lineage climbs is the ladder it can climb back down.
    /// The length channel must stay inside `[n_min, n_max]`, move **in frame**,
    /// and be reversible in the interior — the three properties that keep it a
    /// symmetric walk in log length instead of a ratchet.
    ///
    /// It used to also assert every step was exactly a doubling or a halving of
    /// the bulk. That is gone with the operator: segment lengths are log-uniform
    /// in words, so `L` moves by arbitrary in-frame amounts. What survives is
    /// what actually mattered — closure at both edges, and that both directions
    /// stay open wherever an in-frame step fits, so no length is one-way.
    #[test]
    fn the_length_band_is_closed_and_in_frame() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let (n_min, n_max) = (1024usize, 16384usize);
        let step = |rng: &mut ChaCha8Rng, start: usize| {
            let mut g = vec![0.5f32; start];
            length_step(rng, &mut g, n_min, n_max);
            let len = g.len();
            assert!(
                (n_min..=n_max).contains(&len),
                "{start} -> {len} left the band"
            );
            assert!(
                len.abs_diff(start).is_multiple_of(INSN_STRIDE),
                "{start} -> {len} is a frameshift"
            );
            len
        };
        for start in [1024usize, 1708, 2048, 4096, 8192, 12288, 16384] {
            let (mut grew, mut shrank) = (false, false);
            for _ in 0..512 {
                let len = step(&mut rng, start);
                grew |= len > start;
                shrank |= len < start;
            }
            // Interior lengths must move both ways; the edges only inward.
            assert_eq!(grew, start < n_max, "grow feasibility wrong at {start}");
            assert_eq!(shrank, start > n_min, "shrink feasibility wrong at {start}");
        }
    }

    #[test]
    fn quiet_rep_gets_the_harness_floor() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let parent = seed_predictor_identity_replicator(1024);
        let cfg = Config {
            n_init: 1024,
            n_min: 1024,
            n_max: 2048,
            replication_ops: 4,
            birth_mutation_cells: 2.0,
            // Base physics only: a heavy draw can legitimately be a single
            // event, and this test pins the *base* floor of 2.
            birth_heavy_tail_p: 0.0,
            ..Config::default()
        };
        // No lineage may freeze: every birth gets the background, whatever the
        // parent's chemistry did.
        for _ in 0..64 {
            let (child, st) = replicate_with_stats(&mut rng, &parent, &cfg);
            assert!(child.len() >= 1024 && child.len() <= 2048);
            assert!(st.mutation_events >= 2, "events={}", st.mutation_events);
        }
    }

    /// The background must not be suppressible. It used to be a floor against
    /// what the chemistry changed, and `pair_distance` counts `|Δ| > 0` — so a
    /// program writing two *1-ULP* perturbations (no functional effect at all)
    /// switched mutation off entirely and froze its lineage.
    #[test]
    fn sub_epsilon_writes_cannot_suppress_the_background() {
        let phys = MutationPhysics {
            thin_io: false,
            cells: 2.0,
            heavy_p: 0.0,
            jump_p: 0.25,
            min_step: 1e-4,
            length_p: 0.0,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let parent = vec![0.5f32; 512];
        for _ in 0..500 {
            let mut child = parent.clone();
            // Two functionally-null writes: |Δ| = 1 ULP ≈ 6e-8.
            for i in [MOTOR_BASE, MOTOR_BASE + 1] {
                child[i] = f32::from_bits(child[i].to_bits() + 1);
            }
            let before = pair_distance(&parent, &child, phys.thin_io);
            assert_eq!(before.heritable_changed, 2, "setup: writes must register");
            let st = apply_residual_entropy(&mut rng, &mut child, &parent, phys, 512, 512, before);
            assert!(
                st.mutation_events >= 2,
                "background suppressed by 1-ULP writes"
            );
        }
    }

    /// The dose is **per genome**, not per cell: doubling `L` must not double
    /// the mutation load. A fraction-of-genome target does exactly that, which
    /// pushes long genomes past the error threshold — `PLAN.md` forbids it.
    #[test]
    fn mutation_load_is_independent_of_genome_length() {
        let phys = MutationPhysics {
            thin_io: false,
            cells: 2.0,
            heavy_p: 0.0,
            jump_p: 0.25,
            min_step: 1e-4,
            length_p: 0.0,
        };
        let mean_changed = |len: usize| {
            let mut rng = ChaCha8Rng::seed_from_u64(9);
            let parent = vec![0.5f32; len];
            let mut total = 0usize;
            for _ in 0..200 {
                let mut child = parent.clone();
                let before = pair_distance(&parent, &child, phys.thin_io);
                let st =
                    apply_residual_entropy(&mut rng, &mut child, &parent, phys, len, len, before);
                total += st.cells_after;
            }
            total as f64 / 200.0
        };
        let (small, large) = (mean_changed(512), mean_changed(8192));
        assert!((small - 2.0).abs() < 0.4, "L=512 changed {small}");
        assert!(
            (large - small).abs() < 0.4,
            "load scales with length: L=512 → {small}, L=8192 → {large}"
        );
    }

    /// `heavy_p = 0` must be the base physics *exactly* — same events, same
    /// child — so the tail can be ablated without touching anything else.
    #[test]
    fn zero_heavy_p_is_the_base_dose_exactly() {
        let base = MutationPhysics {
            thin_io: false,
            cells: 2.0,
            heavy_p: 0.0,
            jump_p: 0.25,
            min_step: 1e-4,
            length_p: 0.0,
        };
        let parent = vec![0.5f32; 512];
        for seed in 0..32 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut child = parent.clone();
            let before = pair_distance(&parent, &child, base.thin_io);
            let st = apply_residual_entropy(&mut rng, &mut child, &parent, base, 512, 512, before);
            assert_eq!(st.mutation_events, 2, "seed {seed}");
        }
    }

    /// The tail must be the documented power law: `P(K = 1) ≈ 0.29`, a real
    /// share of draws in the 8..=31 coordinated-write band, the 64 cap never
    /// exceeded, and the capped mean ≈ 14.6. Every one of those four is what
    /// makes the operator a fast-GA tail rather than a second constant dose.
    #[test]
    fn heavy_dose_is_the_documented_power_law() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        const N: usize = 100_000;
        let (mut ones, mut mid, mut sum, mut max) = (0usize, 0usize, 0usize, 0usize);
        for _ in 0..N {
            let k = heavy_dose(&mut rng);
            assert!((1..=HEAVY_DOSE_MAX).contains(&k));
            ones += usize::from(k == 1);
            mid += usize::from((8..32).contains(&k));
            sum += k;
            max = max.max(k);
        }
        let f1 = ones as f64 / N as f64;
        // P(K=1) = P(u > 1/sqrt(2)) = 1 - 0.7071.
        assert!((f1 - 0.2929).abs() < 0.01, "P(K=1) = {f1}");
        // P(8 <= K < 32) = 8^-0.5 - 32^-0.5 ≈ 0.177.
        let fm = mid as f64 / N as f64;
        assert!((fm - 0.177).abs() < 0.01, "P(8<=K<32) = {fm}");
        assert_eq!(max, HEAVY_DOSE_MAX, "the cap must be reachable");
        let mean = sum as f64 / N as f64;
        // E[min(floor(u^-2), 64)] = sum_{k=1..64} k^-1/2 ≈ 14.6.
        let expect: f64 = (1..=HEAVY_DOSE_MAX)
            .map(|k| (k as f64).sqrt().recip())
            .sum();
        assert!((mean - expect).abs() < 0.15, "mean {mean} vs {expect:.2}");
    }

    /// Under the tail no birth is ever event-free — the no-freeze guarantee
    /// weakens from "at least the base dose" to "at least one event", never to
    /// zero — and the birth stream stays deterministic per (seed, stream id).
    #[test]
    fn heavy_births_still_mutate_and_replay_deterministically() {
        let phys = MutationPhysics {
            thin_io: false,
            cells: 2.0,
            heavy_p: 1.0,
            jump_p: 0.25,
            min_step: 1e-4,
            length_p: 0.0,
        };
        let parent = vec![0.5f32; 512];
        for seed in 0..64 {
            let run = |seed: u64| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mut child = parent.clone();
                let before = pair_distance(&parent, &child, phys.thin_io);
                let st =
                    apply_residual_entropy(&mut rng, &mut child, &parent, phys, 512, 512, before);
                (child, st.mutation_events)
            };
            let (child_a, events_a) = run(seed);
            let (child_b, events_b) = run(seed);
            assert!(events_a >= 1);
            assert_eq!(events_a, events_b);
            assert_eq!(child_a, child_b, "seed {seed}: heavy birth not replayable");
        }
    }

    /// Step magnitudes must span decades, not cluster at one scale: an address
    /// operand resolves at `1/L` while a motor cell is a probability. A fixed
    /// scale serves one and randomizes the other.
    #[test]
    fn step_magnitude_spans_decades() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        const N: usize = 20_000;
        let mut buckets = [0usize; 4]; // <1e-3, <1e-2, <1e-1, ≥1e-1
        for _ in 0..N {
            let mut g = vec![0.5f32; 512];
            mutate_cell(&mut rng, &mut g, 0.0, 1e-4, false);
            let d = (g.iter().find(|&&v| v != 0.5).copied().unwrap() - 0.5).abs() as f64;
            buckets[match d {
                d if d < 1e-3 => 0,
                d if d < 1e-2 => 1,
                d if d < 1e-1 => 2,
                _ => 3,
            }] += 1;
        }
        // Log-uniform over four decades ⇒ ~25% per decade.
        for (i, &c) in buckets.iter().enumerate() {
            let f = c as f64 / N as f64;
            assert!(
                (f - 0.25).abs() < 0.05,
                "decade {i} got {f:.3}: {buckets:?}"
            );
        }
        // Finer than 1/512 address resolution ⇒ address-preserving tuning exists.
        assert!(
            buckets[0] > N / 8,
            "no sub-address-resolution steps: {buckets:?}"
        );
    }

    /// A step must never land outside [0,1], and must not waste half the dose at
    /// a saturated cell — reflection, not clamping.
    #[test]
    fn saturated_cells_reflect_instead_of_clamping() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for v in [0.0f32, 1.0] {
            let mut moved = 0usize;
            for _ in 0..2000 {
                let mut g = vec![v; 512];
                mutate_cell(&mut rng, &mut g, 0.0, 1e-4, false);
                let hit = g.iter().find(|&&x| x != v);
                if let Some(&x) = hit {
                    assert!((0.0..=1.0).contains(&x), "out of range at v={v}: {x}");
                    assert!(x.is_sign_positive(), "negative zero at v={v}");
                    moved += 1;
                }
            }
            assert!(moved > 1900, "v={v}: only {moved}/2000 events moved a cell");
        }
    }

    /// A mutation event must change exactly one cell, actually move it (a step
    /// that rounds back to the same `f32` would let the floor silently
    /// under-deliver), and land somewhere the child will inherit.
    #[test]
    fn every_mutation_event_moves_one_heritable_cell() {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        // Saturated values are where a Gaussian step is most likely to clamp
        // back onto itself.
        for &(v, jump_p) in &[(0.0f32, 0.0), (1.0, 0.0), (0.5, 0.0), (0.5, 1.0)] {
            for _ in 0..500 {
                let mut g = vec![v; 512];
                mutate_cell(&mut rng, &mut g, jump_p, 0.1, false);
                let moved: Vec<usize> = (0..g.len()).filter(|&i| g[i] != v).collect();
                assert_eq!(moved.len(), 1, "v={v} jump_p={jump_p} moved={moved:?}");
                assert!(
                    is_heritable(moved[0], false),
                    "mutated cell {} is erased at birth",
                    moved[0]
                );
                assert!(
                    (0.0..=1.0).contains(&g[moved[0]]),
                    "out of range: {}",
                    g[moved[0]]
                );
            }
        }
    }

    /// `heritable_index` must enumerate exactly the set `is_heritable` accepts,
    /// with no gaps and no repeats — a mismatch would silently bias the dose.
    #[test]
    fn heritable_index_enumerates_the_heritable_set() {
        for thin_io in [false, true] {
            for n in [0usize, 1, 3, 4, 5, MOTOR_BASE, MOTOR_BASE + 1, 512, 4096] {
                let expect: Vec<usize> = (0..n).filter(|&i| is_heritable(i, thin_io)).collect();
                let got: Vec<usize> = (0..heritable_count(n, thin_io))
                    .map(|j| heritable_index(j, n, thin_io))
                    .collect();
                assert_eq!(got, expect, "n={n} thin_io={thin_io}");
            }
        }
    }

    /// Growth is an **in-frame tandem duplication**, not an append.
    ///
    /// The whole reason the operator changed: a copy appended past the end is
    /// downstream of a body that ends in `Jmp`, so the IP never enters it and
    /// `examples/duplication_expression.rs` measured four bulk-doubling rungs as
    /// bit-identical. A tandem copy sits in the instruction stream immediately
    /// after its original, so it runs. This pins the structure — the copy is
    /// adjacent to its source, the cells before the insertion are untouched, and
    /// removing the inserted words recovers the parent exactly — and pins that
    /// insertion points are actually spread over the bulk rather than always
    /// landing at the end.
    #[test]
    fn growth_inserts_an_expressed_tandem_copy() {
        let n = 1024usize;
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let parent: Vec<f32> = (0..n).map(|i| ((i * 37 % 251) as f32) / 251.0).collect();
        let (mut interior, mut steps) = (0usize, 0usize);
        for _ in 0..512 {
            let mut child = parent.clone();
            // At `n_min` every shrink is refused, so half the draws are no-ops.
            if length_step(&mut rng, &mut child, n, ABSOLUTE_N_MAX).is_none() {
                continue;
            }
            let d = child.len() - n;
            assert!(
                d > 0 && d.is_multiple_of(INSN_STRIDE),
                "out-of-frame growth by {d}"
            );
            assert_eq!(&child[..BULK_START], &parent[..BULK_START], "harness moved");

            // Find the tandem: a word-aligned `at` whose copy lives in
            // `[at+d, at+2d)`, with the parent recovered by dropping the copy.
            let found = (BULK_START..=n - d)
                .step_by(INSN_STRIDE)
                .find(|&at| {
                    child[at..at + d] == child[at + d..at + 2 * d] && {
                        let mut undo = child.clone();
                        delete_segment(&mut undo, at + d, d);
                        undo == parent
                    }
                })
                .unwrap_or_else(|| panic!("no tandem copy of {d} cells in a {} tape", child.len()));
            interior += usize::from(found + d < n);
            steps += 1;
        }
        // Insertion points are uniform over the bulk's word slots, so landing on
        // the very last one — the position the old append operator was pinned to
        // — must be the rare case rather than the rule.
        assert!(steps > 128, "only {steps}/512 draws grew");
        assert!(
            interior * 20 > steps * 19,
            "only {interior}/{steps} inserts landed upstream of the tail"
        );
    }

    /// ...and deletion is the exact inverse, drawn from the same distribution,
    /// so the length channel is a symmetric walk rather than a one-way ratchet.
    #[test]
    fn deletion_undoes_a_tandem_duplication() {
        let n = 1024usize;
        let parent: Vec<f32> = (0..n).map(|i| ((i * 37 % 251) as f32) / 251.0).collect();
        for (at, len) in [
            (BULK_START, INSN_STRIDE),
            (BULK_START + 4 * INSN_STRIDE, 16 * INSN_STRIDE),
            (BULK_START, n - BULK_START),
            (n - INSN_STRIDE, INSN_STRIDE),
        ] {
            let mut g = parent.clone();
            duplicate_segment(&mut g, at, len);
            assert_eq!(g.len(), n + len);
            assert_eq!(&g[at..at + len], &g[at + len..at + 2 * len]);
            delete_segment(&mut g, at + len, len);
            assert_eq!(g, parent, "at={at} len={len} did not round-trip");
        }
    }

    /// Both operators must be total: out-of-range arguments are refused, not
    /// panicked on and not silently truncated into a frameshift.
    #[test]
    fn segment_operators_refuse_impossible_arguments() {
        let base = vec![0.25f32; BULK_START + 64];
        for (at, len) in [(0usize, 0usize), (base.len(), 4), (base.len() - 2, 8)] {
            let mut g = base.clone();
            duplicate_segment(&mut g, at, len);
            assert_eq!(g, base, "duplicate({at}, {len}) was not a no-op");
        }
        let mut g = base.clone();
        delete_segment(&mut g, base.len(), 4);
        assert_eq!(g, base);
        // A deletion running off the end takes what is there, and no more.
        let mut g = base.clone();
        delete_segment(&mut g, base.len() - 2, 8);
        assert_eq!(g.len(), base.len() - 2);
    }

    #[test]
    fn content_identical_zero() {
        let a = vec![0.5f32; 32];
        assert!(content_change_fraction(&a, &a).abs() < 1e-12);
    }
    /// A tile op in the replication path must not park the phase.
    ///
    /// The driver runs one instruction per injected noise bit, and a share of 1
    /// cannot pay for a `BlockMac` — `run_ops` refuses an unaffordable
    /// instruction *without advancing the IP*, so a hardcoded share of 1 made
    /// every later iteration re-read the same word. Bin 15 is 1 word in 16 of
    /// an unstructured tape, so the chemistry died ~16 instructions in and
    /// reported itself as quiet rather than jammed.
    ///
    /// The planted tile op deliberately costs **more than the optimal 64**, so
    /// the test also rejects the first attempt at a fix — escalating to
    /// `block_mac_cost_optimal()` on refusal, which a misaligned or overlapping
    /// base still cannot pay for. The assertion below pins that property, since
    /// tidying the operand addresses would otherwise silently weaken the test.
    #[test]
    fn a_tile_op_does_not_park_the_replication_phase() {
        use crate::chem::gemm::{block_mac_cost, block_mac_cost_optimal};
        use crate::chem::isa::{encode_addr_at, encode_opcode, Opcode, INSN_STRIDE};
        use crate::genome::seeds::{blank_genome, replicate_entry};

        let n = 1024usize;
        let re = replicate_entry(n);
        let mut parent = blank_genome(n);
        parent[BULK_START..n].fill(0.5);
        // Entry is a tile op — unaffordable under a share of 1 — followed by a
        // Copy that leaves a fingerprint we can look for.
        let mark = 700usize;
        let (c_base, a_base, b_base) = (512usize, 768usize, BULK_START);
        assert!(
            block_mac_cost(n, a_base, b_base, c_base) > block_mac_cost_optimal(),
            "the planted tile op must be one a fixed escalation to 64 cannot pay for"
        );
        parent[re] = encode_opcode(Opcode::BlockMac);
        parent[re + 1] = encode_addr_at(c_base, re);
        parent[re + 2] = encode_addr_at(a_base, re);
        parent[re + 3] = encode_addr_at(b_base, re);
        let next = re + INSN_STRIDE;
        parent[next] = encode_opcode(Opcode::Copy);
        parent[next + 1] = encode_addr_at(mark, next);
        parent[next + 2] = encode_addr_at(SENSOR_IDX, next);
        parent[next + 3] = encode_addr_at(0, next);
        parent[mark] = 0.5;

        let cfg = Config {
            n_init: n,
            n_min: n,
            n_max: 2048,
            replication_ops: 64,
            ..Config::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for birth in 0..32 {
            let (child, chem) = run_replication_chemistry(&mut rng, &parent, &cfg);
            // The thermal bit is 0 or 1, never 0.5: if the second instruction
            // ever ran, the mark cell left the blank value.
            assert!(
                (child[mark] - 0.5).abs() > 1e-6,
                "birth {birth}: the phase never got past the tile op"
            );
            assert!(
                !chem.exhausted && chem.insns == chem.requested,
                "birth {birth}: phase stopped early ({} of {})",
                chem.insns,
                chem.requested
            );
        }
    }

    /// A step that does not fit the band is **refused**, never shortened and
    /// never clamped, so the band edges reflect instead of absorbing.
    ///
    /// Off-band-aligned lengths are a first-class path — an organism proposes
    /// its own `L` through `LEN_IDX` — and the original operator halved the bulk
    /// and then clamped, so `L = 1500` at `n_min = 1024` halved to 920, clamped
    /// to 1024, and truncated 476 cells out of the middle of a working bulk with
    /// no way back. Shortening the drawn segment to fit is the same disease in a
    /// milder form: the shrink draw's range is wider than `L − n_min` at every
    /// length, so a fixed share of shrinks land exactly on the floor.
    #[test]
    fn a_step_that_does_not_fit_is_refused() {
        let mut rng = ChaCha8Rng::seed_from_u64(13);
        let (n_min, n_max) = (1024usize, 16384usize);
        for cur in [1025usize, 1028, 1200, 1500, 1707, 2000, 3000, 16380] {
            let (mut grew, mut shrank, mut floor, mut ceiling) = (0usize, 0usize, 0usize, 0usize);
            for _ in 0..512 {
                let mut g = vec![0.5f32; cur];
                length_step(&mut rng, &mut g, n_min, n_max);
                let len = g.len();
                assert!(
                    (n_min..=n_max).contains(&len),
                    "{cur} -> {len} left the band"
                );
                assert!(
                    len.abs_diff(cur).is_multiple_of(INSN_STRIDE),
                    "{cur} -> {len}"
                );
                grew += usize::from(len > cur);
                shrank += usize::from(len < cur);
                floor += usize::from(len == n_min && cur != n_min);
                ceiling += usize::from(len == n_max && cur != n_max);
            }
            // Feasibility is exactly "does the smallest in-frame step fit" —
            // `1025` at `n_min = 1024` genuinely cannot shrink at all.
            assert_eq!(grew > 0, cur + INSN_STRIDE <= n_max, "{cur}: grew={grew}");
            assert_eq!(
                shrank > 0,
                cur >= n_min + INSN_STRIDE,
                "{cur}: shrank={shrank}"
            );
            // And nothing piles on an edge. Landing there exactly is fine —
            // from 1028 it is the *only* legal shrink — so this only applies
            // where the edge is one of many reachable outcomes. A clamping
            // operator puts double-digit percentages here; the old
            // shorten-to-fit version put 29.8% on the floor at `L = 1200`.
            if cur - n_min >= 16 * INSN_STRIDE {
                assert!(floor * 20 < 512, "{cur}: {floor}/512 landed on n_min");
            }
            if n_max - cur >= 16 * INSN_STRIDE {
                assert!(ceiling * 20 < 512, "{cur}: {ceiling}/512 landed on n_max");
            }
        }
    }

    /// The length channel must not drift on its own.
    ///
    /// Rent (`fitness::score`) is meant to be the *only* restoring force on `L`.
    /// Drawing the deletion with the same **cell** count as the duplication
    /// looks symmetric and is not — `log(1+x) + log(1−x) < 0` — and the measured
    /// bias was large: `E[Δlog2 L]` of −0.051 at 4096 and −0.060 at 8192, enough
    /// that 200 unselected steps pulled a lineage from 8192 down to a median of
    /// 1760 with no selection acting at all. That is fatal to a complexity
    /// ratchet, because a lineage cannot hold a length it has earned.
    ///
    /// Growing the bulk by `1 + f` and shrinking it by `1/(1 + f)` are exact
    /// inverses, so the interior drift is zero by construction. This pins it.
    #[test]
    fn the_length_walk_does_not_drift() {
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let (n_min, n_max) = (1024usize, 16384usize);
        for cur in [2048usize, 4096, 8192] {
            let (mut sum, mut n) = (0.0f64, 0usize);
            for _ in 0..20_000 {
                let mut g = vec![0.5f32; cur];
                length_step(&mut rng, &mut g, n_min, n_max);
                if g.len() != cur {
                    sum += length_log2_ratio(cur, g.len());
                    n += 1;
                }
            }
            let drift = sum / n as f64;
            assert!(
                drift.abs() < 0.02,
                "L={cur}: E[dlog2] = {drift:+.4} over {n} moves — the length \
                 channel is walking on its own"
            );
        }
    }
}
