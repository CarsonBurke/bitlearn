//! Instruction decode — fixed, not evolved.

use super::gemm::{block_mac_cost, block_mac_cost_optimal};
use crate::config::{K_TILE, NUM_OPCODES};

/// Soft-bits per instruction word.
pub const INSN_STRIDE: usize = crate::config::INSN_STRIDE;

/// Tile edge for [`Opcode::BlockMac`] (re-export of config lock).
pub const BLOCK_K: usize = K_TILE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    Nop = 0,
    Copy = 1,
    Nand = 2,
    Avg = 3,
    Mul = 4,
    SatAdd = 5,
    Jmp = 6,
    Lut = 7,
    /// `dest = dest + (src_a − dest)·src_b` — blend `src_a` into `dest` at
    /// strength `src_b`.
    ///
    /// **Bin 9.** Two shapes an online learner needs, in one instruction:
    ///
    /// * **multiplexer.** With a hard context bit in `src_b`, this emits `dest`
    ///   or `src_a` exactly — i.e. it selects which of two stored estimates to
    ///   speak. It is the only *single-instruction* way to index state by the
    ///   input: `decode_addr` reads the instruction word, not a register — but
    ///   the instruction word is ordinary writable tape, so a program that
    ///   computes an operand value and stores it into a later instruction's
    ///   operand cell gets a genuine indirect load (absolute slots decode as
    ///   `floor(c · 2048)`, making cell arithmetic address arithmetic).
    ///   `genome::reference::chain_rule_unigram` indexes a 255-cell table that
    ///   way in three instructions. No pre-existing opcode is a multiplexer;
    ///   the cheapest opcode-level equivalent is four (`Nand`, `Mul`, `Mul`,
    ///   `SatAdd`) plus three scratch cells.
    /// * **rate-controlled update.** `Lerp est, observed, rate` is an EMA step,
    ///   the learning half of the same loop.
    /// * **a 1/t clock**, from the same instruction with `src_b` aliased to
    ///   `dest`: `Lerp r, zero, r` writes `r(1 − r)`, which decays as `1/t`.
    ///   That turns the EMA above into a running **mean** — a Robbins–Monro
    ///   schedule — with no counter and no division. It matters more than the
    ///   multiplexer does: a fixed rate costs 0.11 bpb against a decaying one,
    ///   and under a fixed rate conditioning on one context bit *loses* 0.054
    ///   bpb where under a decaying one it gains 0.035 (`online_prize.rs`).
    ///   Gate it — `Lerp r, zero, g` with `g = r·(1−ctx)` — and each branch of a
    ///   multiplexer keeps its own sample count implicitly, which is the
    ///   ingredient Laplace smoothing needs and an exponential window discards.
    ///
    /// As a *conditional emitter* it is a convenience, not new expressive power
    /// — be careful with this claim. With `dest = m` and `src_a = s ∈ {0,1}` it
    /// emits `{m(1−w), m(1−w)+w}`, so the conditional gap is exactly `src_b`;
    /// but `Mul scratch,s,w` then `SatAdd dest,scratch,base` emits `{base,
    /// base+w}` — the same two-parameter family in two instructions. What `Lerp`
    /// buys there is mutational distance (one word, no scratch cell) and
    /// automatic recentring: `m` is the motor's own value rather than a separate
    /// constant that must be re-tuned in lockstep with `w`.
    ///
    /// Among *single scalar* opcodes it is the only one that can condition at
    /// all. The sensor holds hard bits, so every other one emits a pair that is
    /// anchored at a certainty (`Copy → {0,1}`, `Mul → {0,c}`, `SatAdd → {c,1}`,
    /// `Nand → {1,1−c}`) or has a gap fixed at ½ (`Avg`), and under BNLL with
    /// the `eps` clamp a certainty claim costs ~20 bits when wrong.
    /// `BlockMac` is the exception — it is additive and centered, so it *can*
    /// nudge a probability by a small unanchored amount — but it costs 64 units
    /// against 1, needs three tile bases placed at once, and its 256-cell
    /// 16-aligned tiles do not fit the 168-cell unaligned I/O ports. See
    /// `PLAN.md` *Open extensions*.
    ///
    /// Both branches are interior for `w < 1` **provided `m ∈ (0,1)`**; at
    /// `m = 0` the `s = 0` branch is 0 regardless of `w`.
    ///
    /// `w = 0` is an exact no-op, so a freshly mutated one is neutral rather
    /// than lethal. `w = 1` is `Copy`. `w = ½` equals `Avg dest, src_a, dest`
    /// — `Avg` with `src_b` **aliased to dest**, not the `Avg d,a,b` a reader
    /// would assume, so the two are not interchangeable unless `b == d`.
    /// Blank tape (all 0.5) is a fixed point, as bin 8 and `BlockMac` require.
    ///
    /// Measurements: `examples/context_landscape.rs` (what is expressible),
    /// `examples/online_prize.rs` (what the prize is worth),
    /// `examples/adaptive_organism.rs` (a working online learner built from
    /// `Copy`/`Lerp`/`SatAdd`/`Halt` alone).
    Lerp = 9,
    /// `dest = dest + ((1 − src_a) − dest)·src_b` — [`Opcode::Lerp`] toward the
    /// **complement** of `src_a`. Cost 1.
    ///
    /// **Bin 11**, one of the reserved-NOP bins, so this costs nothing that was
    /// previously expressible.
    ///
    /// `Lerp`'s rate operand is a cell, hence `clamp01`, hence non-negative, so
    /// a single `Lerp` can only move `dest` *toward* `src_a`. Every
    /// anti-correlated relationship therefore needed two instructions
    /// (`Nand t, s, s` to complement a hard bit, then `Lerp d, t, w`) plus a
    /// scratch cell — an asymmetry with nothing behind it, since the data has no
    /// preference for the sign of a correlation. Measured on a 4096-byte window,
    /// five of the ten varying codepoint lanes have a *negative* lag-1
    /// correlation (lanes 16–20, gaps −0.014 to −0.115) against five positive
    /// (lanes 7, 12–15, +0.14 to +0.44), so the missing sign covered half the
    /// first rung of the ladder at double the mutational distance.
    ///
    /// ## Why a new opcode and not a signed rate
    ///
    /// The obvious alternative — remap `src_b` from `[0,1]` to `[−1,1]` — breaks
    /// the property that makes `Lerp` reachable at all. A freshly mutated `Lerp`
    /// has an operand cell holding blank `0.5`, which [`decode_addr`] resolves to
    /// `ip − 512`, i.e. **dangling** for any `ip` below `ADDR_REL_REACH`; a
    /// dangling read is [`NULL_READ`] `= 0.0`, so the rate is 0 and the new
    /// instruction is an exact no-op. That is why one can drift into a genome for
    /// free and tune up afterwards (measured: Δ = +0.0000). Under `w = 2c − 1`
    /// the same dangling operand would mean `w = −1`, a full anti-blend, and
    /// every newly arisen `Lerp` would be maximally destructive on arrival.
    /// Any affine remap sends exactly one cell value to `w = 0`, and it cannot be
    /// both `NULL_READ` and the midpoint. Splitting sign and magnitude
    /// piecewise puts a discontinuity at whichever value it folds around.
    ///
    /// Keeping two opcodes preserves `w = 0 ⇒ no-op` on both, which is worth more
    /// than the one saved bin. They are two bins apart (9 and 11), so one operand
    /// cell change of 0.125 converts either into the other, and the sign of a
    /// correlation is exactly the kind of thing that should be one mutation away.
    NLerp = 11,
    /// End this step's op share; set IP to `src_a`. Cost 1.
    ///
    /// **Bin 10.** Without it the machine has no way to stop, and that makes a
    /// program's *meaning* a function of the config rather than the genome. The
    /// IP persists across steps and a looping body ends in `Jmp`, so a body of
    /// `B` instructions under a per-step share `S = hard_ops_budget / n_preds`
    /// runs `S/B` times. Nothing idempotent under repetition survives: an EMA at
    /// rate `lr` applied `R` times is an EMA at rate `1 − (1−lr)^R`. The
    /// hand-built learner in `examples/adaptive_organism.rs` scores 6.14 bpb at
    /// `--hard-ops-budget 4194304` (now the default) and 14.87 at the old
    /// `128e6` default — same genome, same data. Evolution cannot tune a body
    /// whose semantics move under it.
    ///
    /// The only pre-existing early exit was to spin on a self-`Jmp`, which burns
    /// the rest of the share *and every later step*, since the IP is state and
    /// never resets.
    ///
    /// `Halt` is exactly `Jmp` plus "stop here", so it is **one cell** from the
    /// tail jump every looping organism already has: mutating that one opcode
    /// cell converts an implicit `S/B`-times loop into a once-per-step body with
    /// no other change. `src_a` is the entry to resume from, so the genome — not
    /// the budget schedule — fixes where a step begins and ends.
    ///
    /// Two things this deliberately does *not* do. It does not end the **life**:
    /// scoring continues and the next step resumes at `src_a`. And it earns no
    /// fitness rebate for the ops it skips — see `fitness::score`, where rent is
    /// charged on the budget an organism is *granted*, not the part it retires.
    /// Charging retired ops would have paid ≈0.06 bpb at `L = 512` for halting
    /// at instruction 0 and emitting the genome's own motor cells forever, which
    /// is more than the first rung of the learning ladder is worth (0.049) — a
    /// bribe to be inert, sitting exactly where length pressure pushes.
    ///
    /// Halting is *not* saving. The allowance is a fixed per-step quantity
    /// ([`crate::chem::ops_per_step`]), so a step that ends early forfeits the
    /// rest of its share rather than pooling it for later — an organism cannot
    /// idle to bank compute. What halting buys is control over *behaviour*: the
    /// body runs once instead of `S/B` times.
    ///
    /// Not bin 8: that is where blank `0.5` lands, and a tape that halts on its
    /// first unstructured cell executes ~3 instructions per step.
    Halt = 10,
    /// Load through a fixed-frame non-negative index:
    /// `dest = tape[src_a + index(tape[src_b])]`. Cost 1.
    ///
    /// `src_a` is an ordinary resolved base **address**, while `src_b` names a
    /// cell whose value decodes as `floor(clamp01(v) * ABSOLUTE_N_MAX)`. The
    /// final sum does not wrap; an out-of-range target is a dangling read and
    /// therefore yields [`NULL_READ`]. This is generic indirect addressing,
    /// not a table-specific primitive. Because the base follows the normal
    /// absolute/relative operand law and the index frame is the fixed 16K tape
    /// ceiling, appending cells never retargets it.
    IndexedLoad = 12,
    /// Store through the same fixed-frame index as [`Opcode::IndexedLoad`]:
    /// `tape[dest + index(tape[src_b])] = tape[src_a]`. Cost 1.
    ///
    /// `dest` is a base address rather than the direct write target. The final
    /// sum does not wrap and an out-of-range target drops the write. Together
    /// with `IndexedLoad`, ordinary scalar ops can implement mutable online
    /// tables anywhere on the tape without extending the absolute window.
    IndexedStore = 13,
    /// k×k tile GEMM-accumulate: `C_tile += (A'_tile @ B'_tile)/k` on centered
    /// cells `x' = 2x−1` (see `chem/gemm.rs`).
    /// Cost = efficiency-weighted [`crate::chem::block_mac_cost`] (optimal 64).
    /// Bases: dest→C, src_a→A, src_b→B. A dangling base makes it compute
    /// nothing and still costs the optimal 64 — see [`crate::chem::Machine`].
    ///
    /// **Bin 15, not bin 8.** `decode_opcode` bins on `floor(c·16)`, so the
    /// blank/random cell value `0.5` lands in bin 8. Parking the 64-unit tile op
    /// there made an unstructured tape execute the most expensive instruction in
    /// the ISA by default — `runs/full_cp5` champions spent 100% of a 4.19M-op
    /// budget on it. Bin 8 is now NOP; a blank tape idles instead of flooding.
    BlockMac = 15,
}

impl Opcode {
    /// `v` must already be in `0..NUM_OPCODES` (caller clamps).
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Nop,
            1 => Self::Copy,
            2 => Self::Nand,
            3 => Self::Avg,
            4 => Self::Mul,
            5 => Self::SatAdd,
            6 => Self::Jmp,
            7 => Self::Lut,
            9 => Self::Lerp,
            10 => Self::Halt,
            11 => Self::NLerp,
            12 => Self::IndexedLoad,
            13 => Self::IndexedStore,
            15 => Self::BlockMac,
            // Reserved bins 8 and 14 decode as NOP (8 is where blank 0.5 lands).
            _ => Self::Nop,
        }
    }
}

/// Decode a program-visible non-negative tape index in the fixed 16K frame.
///
/// This deliberately does not depend on the live genome length. Length enters
/// indexed operations only through their final liveness check, exactly as it
/// does for ordinary operand addressing.
#[inline]
pub fn decode_index(cell: f32) -> usize {
    let c = clamp01(cell);
    ((c * crate::config::ABSOLUTE_N_MAX as f32).floor() as usize)
        .min(crate::config::ABSOLUTE_N_MAX - 1)
}

/// Bin-centre inverse of [`decode_index`].
#[inline]
pub fn encode_index(index: usize) -> f32 {
    let i = index.min(crate::config::ABSOLUTE_N_MAX - 1);
    (i as f32 + 0.5) / crate::config::ABSOLUTE_N_MAX as f32
}

/// Budget units charged for one decoded instruction.
///
/// A tile op needs all three bases; with any of them dangling it computes
/// nothing. It is still charged the **optimal** 64, not 1.
///
/// Cost is a property of the instruction, not of its data — the same rule that
/// makes a dangling *read* cost 1 rather than 0. Charging 1 here put a 64×
/// compute cliff exactly where growth acts: a loop of dangling tile ops runs 64
/// iterations per unit, and the moment duplication brings its bases into range
/// the same loop runs 64× fewer times per step. That is a semantic
/// discontinuity under growth, which is the one thing this addressing scheme
/// exists to remove.
///
/// The residual `n`-dependence is the contiguity term inside `gemm_waste_milli`
/// (a tile that runs off the end wraps and pays 2×). Growth can only *satisfy*
/// that test, so a live tile op's cost is non-increasing in `n` — a cliff in
/// the direction that cannot trap a lineage. **Shrink is not symmetric**: a
/// halving step can push a base past `n − K_TILE²` and multiply the same
/// instruction's cost by up to 8×, so a lineage that halves buys itself fewer
/// instructions per budget. That is a real cost of shrinking and is left
/// visible rather than smoothed away — the ratchet this design protects runs
/// the other way.
#[inline]
pub fn insn_cost(
    opcode: Opcode,
    n: usize,
    d: Option<usize>,
    a: Option<usize>,
    b: Option<usize>,
) -> usize {
    match opcode {
        Opcode::BlockMac => match (d, a, b) {
            (Some(dd), Some(aa), Some(bb)) => block_mac_cost(n, aa, bb, dd),
            _ => block_mac_cost_optimal(),
        },
        _ => 1,
    }
}

#[inline]
pub fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

/// Value a **dangling** source operand reads as.
///
/// `0.0`, so a null reference degrades toward *no signal* rather than toward a
/// certainty: `Lerp d, a, null` has rate 0 and is an exact no-op, `Mul` yields
/// 0, `SatAdd d, a, null` is the identity on `a`. Reading `0.5` instead would
/// make a null operand a confident-ish claim, and under BNLL with the `eps`
/// clamp a wrong certainty costs ~20 bits.
///
/// The companion rule is that a dangling *destination* drops the write. Both
/// together are why an instruction with a dangling operand still executes
/// instead of being skipped: skipping it would make **execution itself**
/// data-dependent, since operand cells are ordinary writable cells. That is a
/// conditional-execution primitive at cost 1 — strictly stronger than the
/// conditional *emission* [`Opcode::Lerp`] is justified by — and it would have
/// entered the ISA as a side effect of an addressing change rather than as a
/// decision. What remains is conditional *write suppression*, which is weaker
/// and unavoidable once references can dangle at all.
pub const NULL_READ: f32 = 0.0;

/// Decode the raw opcode **bin** in `0..NUM_OPCODES` from a soft cell.
///
/// Distinct from [`decode_opcode`], which folds every reserved bin onto
/// [`Opcode::Nop`] (discriminant 0). Diagnostics must count by bin: bin 8 is
/// where the blank/random cell value 0.5 lands and is ~30% of a fresh tape,
/// while bin 0 is genuine evolved NOP at ~1%. Folding them together hides the
/// bin-8 flood that `runs/full_cp5` died of — the exact thing the chemistry
/// census exists to detect.
#[inline]
pub fn decode_bin(cell: f32) -> usize {
    let c = clamp01(cell);
    ((c * NUM_OPCODES as f32).floor() as usize).min(NUM_OPCODES - 1)
}

/// Decode opcode from a soft cell in `[0, 1]`.
///
/// `floor(c * NUM_OPCODES)` clamped to `0..NUM_OPCODES-1`. Reserved bins fold
/// onto `Nop`; use [`decode_bin`] when you need to tell them apart.
#[inline]
pub fn decode_opcode(cell: f32) -> Opcode {
    Opcode::from_u8(decode_bin(cell) as u8)
}

/// Cell-space quantization for operand addresses.
///
/// A **power of two** on purpose: `floor(c · 2048)` is exact in f32, so the CPU
/// interpreter, the profiler and the CUDA kernel agree bit-for-bit with no
/// division anywhere in the decode. The earlier sketch of this scheme remapped
/// a sub-range (`(c − 0.25)/0.75`), which needs a divide and puts three-way
/// parity at the mercy of `nvcc`'s rounding.
pub const ADDR_UNITS: usize = 2048;

/// Slots `0..ADDR_ABS_WINDOW` decode as **absolute** addresses.
///
/// Must be `<= n_min`, or an absolute reference could dangle on a short tape;
/// [`crate::config::Config::validate`] enforces it. Set equal to `n_min` so at
/// the minimum genome length every cell is absolutely addressable.
pub const ADDR_ABS_WINDOW: usize = 1024;

/// Slots `ADDR_ABS_WINDOW..ADDR_UNITS` decode as **signed IP-relative** offsets,
/// indexed by `t = (u − ADDR_ABS_WINDOW) − ADDR_REL_REACH ∈ [−512, 511]`.
///
/// This is the index half-width, **not** the reach in cells — see
/// [`ADDR_FINE_REACH`] and [`rel_offset`].
pub const ADDR_REL_REACH: usize = 512;

const _: () = assert!(ADDR_UNITS - ADDR_ABS_WINDOW == 2 * ADDR_REL_REACH);

/// Relative indices with `|t| < ADDR_FINE_REACH` mean **exactly `t` cells**.
///
/// Beyond it the map goes quadratic, so the reachable span covers the whole
/// tape at any length while local edits keep one-cell resolution. See
/// [`rel_offset`].
pub const ADDR_FINE_REACH: usize = 384;

/// Cells spanned by the largest representable relative offset.
///
/// `384 + (512 − 384)^2 = 16768 > ABSOLUTE_N_MAX`, so the relative map's
/// *span* covers the whole tape at any genome length. Span is not density:
/// beyond [`ADDR_FINE_REACH`] only the quadratic rungs `384 + j^2` are
/// representable, so a far cell is nameable to within the local rung spacing
/// (which grows to 255 cells at the extreme), not exactly. Exact addressing of
/// an arbitrary cell needs the absolute window or an instruction within fine
/// reach of it.
pub const ADDR_MAX_REACH: usize =
    ADDR_FINE_REACH + (ADDR_REL_REACH - ADDR_FINE_REACH) * (ADDR_REL_REACH - ADDR_FINE_REACH);

const _: () = assert!(ADDR_MAX_REACH > crate::config::ABSOLUTE_N_MAX);

/// Magnitude in cells of relative index magnitude `k`.
///
/// ```text
/// k <  384  ->  k                       (unit resolution)
/// k >= 384  ->  384 + (k − 384)^2       (quadratic, out to 16768)
/// ```
///
/// ## Why not a reach that scales with `L`
///
/// The original complaint this answers was that a head-resident program can name
/// only 1024 of 16384 cells, so an appended duplicate is outside every address
/// it can form — and the obvious repair is to make the reach a function of `L`.
/// That repair is **unsound**, and provably so: the one property this whole
/// addressing scheme exists to provide is that appending cells retargets no live
/// reference, and that holds precisely *because* `n` appears nowhere in the
/// offset. Any reach that depends on `n` — scaled, quantised, or stepped —
/// re-derives every relative address from genome length, which is the
/// fraction-of-`L` disease [`decode_addr`] documents as costing **+34.7 bpb** for
/// a 512 → 528 growth with no content mutation. There is no version of "reach
/// grows with the genome" that is compatible with position independence.
///
/// The soluble half of the complaint is that the reach was a *small* constant,
/// not that it was a constant. A constant map with non-uniform resolution keeps
/// position independence exactly — `n` still appears only in the liveness test —
/// while spanning the whole address space. Near reach stays one cell per index
/// because that is where mutation needs to make small moves; far reach gets
/// coarse because naming a distant island only needs to *hit* it, and the code
/// there is then addressed locally.
///
/// This is also what the biological analogy actually says. Enhancer reach is not
/// a fraction of chromosome length; it is a distribution with most contacts
/// local and a thin tail of long-range ones, and it does not rescale when the
/// genome doubles.
///
/// ## The cost, honestly
///
/// The live fraction falls at **every** length, not just short ones — measured
/// 0.815 / 0.861 / 0.893 / 0.951 at `n =` 1024 / 2048 / 4096 / 16384, against
/// `0.5 + 0.5·(1 − 512/2n)` = 0.875 / 0.938 / 0.969 / 0.992 under the old linear
/// map. Offsets that used to top out at ±512 now run to ±16768, and a far offset
/// is off-tape more often than a near one, so the far quarter of the relative
/// slots is mostly dangling everywhere. Growth also activates *fewer* references
/// than it used to (4.4% of slots per duplication rung against 6.2%), for the
/// same reason.
///
/// What is bought is not density but **coverage**: the reachable *set* now
/// contains every cell of the tape from every instruction, at every length,
/// which the linear map could not do at any length above `n_min`. Dangling is
/// neutral (reads 0, writes dropped), so the price is lost mutational surface
/// rather than damage, and it is paid to remove a hard structural ceiling.
///
/// Local reach also narrows from ±512 to ±383. Nothing in `genome::seeds` uses a
/// relative reference at all — every seed address is inside
/// [`ADDR_ABS_WINDOW`] — so no built program is affected.
#[inline]
pub fn rel_offset(k: usize) -> usize {
    if k < ADDR_FINE_REACH {
        k
    } else {
        let d = k - ADDR_FINE_REACH;
        ADDR_FINE_REACH + d * d
    }
}

/// Inverse of [`rel_offset`]: the index naming exactly `mag` cells, if any.
///
/// `None` for a magnitude the quadratic region skips over — the same
/// "unreachable target" outcome [`encode_addr`] already has, just further out.
#[inline]
pub fn rel_index(mag: usize) -> Option<usize> {
    if mag < ADDR_FINE_REACH {
        return Some(mag);
    }
    let r = mag - ADDR_FINE_REACH;
    let d = r.isqrt();
    (d * d == r).then_some(ADDR_FINE_REACH + d)
}

/// Decode an operand cell into a tape address, or `None` if it **dangles**.
///
/// ```text
/// u = floor(c · 2048)                       (clamped to 2047)
/// u <  1024  ->  absolute:  addr = u
/// u >= 1024  ->  relative:  t = (u − 1024) − 512             index t ∈ [−512, 511]
///                           addr = ip + sign(t) · rel_offset(|t|)
///                           |t| <  384 -> |t| cells; beyond -> quadratic, to ±16768
/// live iff 0 <= addr < n, else None
/// ```
///
/// ## Why this is not `floor(cell · n)`
///
/// It was, and that made every address a *fraction of the whole genome*, i.e.
/// the genome's own length was its coordinate system. Changing `n` by one cell
/// rescaled every reference in the program at once, in both directions, in
/// proportion to how far each one pointed. Growing the `full_cp6` champion
/// 512 → 528 cost **+34.7 bpb** with no content mutation at all. A frameshift
/// in DNA is the worst an indel can do and it only corrupts *downstream* of the
/// insertion; this corrupted everything, everywhere. So growth was lethal on
/// arrival, the length channel was a random walk between two cliffs, and no
/// complexity ratchet was possible — which is the actual reason populations
/// collapsed onto constant emitters.
///
/// Real genomes have no coordinates at all: a transcription factor finds its
/// site by *binding a motif*, so inserting a megabase shifts nothing because
/// nothing was ever numbered. Content addressing is a search per operand — O(n)
/// per instruction, dead on a GPU at `pop = 16384` — so this is the pragmatic
/// substitute, and it is also what biology does at the local scale: promoters
/// act on the gene immediately downstream, operons are contiguous, enhancer
/// reach is bounded. The unbiological part was the global fraction.
///
/// The absolute window exists because the I/O ports are pinned at 0..340 and
/// are the one genuinely global resource; a program at cell 900 must be able to
/// reach the motor patch. That is the 6502 zero page, not an ad-hoc carve-out.
///
/// ## What this buys, measured
///
/// Appending cells leaves the resolved target of **every** reference that
/// resolves exactly unchanged — `n` appears only in the liveness test. Over all
/// 2,097,152 `(ip, cell)` pairs at 1024 → 1040 (1,835,008 of them live): zero
/// retargets, zero live→dangling. Truncation is the mirror image. Address
/// resolution is `1/2048` per cell everywhere, so it no longer drifts with
/// genome length either (it used to be `1/L`, making a fixed mutation step mean
/// 0.05 addresses at `L = 512` and 1.6 at `L = 16384`).
///
/// Extension is *neutral*, not *inert*: it never moves or kills a live
/// reference, but it does bring dangling ones into range, and that is a real
/// semantic change to any instruction the program actually executes. Appending
/// 16 cells activates 0.38% of all pairs (3.07% of the previously-dangling
/// ones); a whole-bulk copy at the first rung, 1024 → 1708, activates **6.2% of
/// operand slots**, so 17.6% of instruction words have at least one operand that
/// means something new.
///
/// This is the guarantee for extension *at the end*, which is what
/// `genome::replicate::extend_by_cyclic_copy` does when an organism asks for
/// more tape. [`crate::genome::length_step`] is a different operator and makes
/// no such claim: an in-frame tandem insert shifts every cell downstream of it,
/// so absolute references across the insertion point are retargeted by
/// construction. That is a frameshift, it is intended, and the reason is that a
/// copy which cannot be reached by the IP is worth nothing — see `length_step`
/// for the measurement.
///
/// ## The cost, honestly
///
/// Not every cell value resolves. The live fraction is
/// **81.50% at `n_min`**, rising to 86.1% at 2048, 89.3% at 4096 and 95.1% at
/// `n_max`, never reaching 1. (The old linear ±512 map gave the closed form
/// `0.5 + 0.5·(1 − reach/(2n))` = 87.5% / 93.8% / 96.9% / 99.2%. There is no
/// closed form for the quadratic map, so `tests/chemistry.rs::/// live_address_fraction_rises_with_length` pins the measured values instead —
/// the quadratic reach costs live fraction at *every* length and buys coverage
/// with it.) A dangling reference is *neutral* (see
/// [`decode_addr`] callers: reads yield 0, writes are dropped) rather than
/// *destructive*, which is what the old scheme gave for 100% of values, so this
/// trades garbage targets for neutral ones. But it is not "no dead space".
///
/// Neutral is also not free: a dangling instruction still executes and is still
/// charged (a `BlockMac` with a dangling base pays its full optimal 64), so a
/// body of dangling words burns the whole op share doing nothing. That is what
/// [`crate::chem::Machine::null_ops`] and `dangling_ops` are for.
#[inline]
pub fn decode_addr(cell: f32, ip: usize, n: usize) -> Option<usize> {
    debug_assert!(n > 0);
    let c = clamp01(cell);
    let u = ((c * ADDR_UNITS as f32).floor() as usize).min(ADDR_UNITS - 1);
    let a = if u < ADDR_ABS_WINDOW {
        u as isize
    } else {
        let t = (u - ADDR_ABS_WINDOW) as isize - ADDR_REL_REACH as isize;
        let mag = rel_offset(t.unsigned_abs()) as isize;
        ip as isize + if t < 0 { -mag } else { mag }
    };
    if a >= 0 && (a as usize) < n {
        Some(a as usize)
    } else {
        None
    }
}

/// Decode the instruction pointer from cell [`crate::config::IP_IDX`].
///
/// **Framed against [`crate::config::ABSOLUTE_N_MAX`], not against `n`** —
/// `u = floor(cell·16384)`, clamped into the tape. It used to be
/// `floor(cell·n)`, which made cell 0 a fraction of genome length, and that was
/// wrong for a reason the first version of this doc missed: the cell is not
/// write-only. A program can name address 0 like any other (`u == 0` decodes to
/// it, absolutely, from anywhere) and **read** it, so `Copy motor_lane, IP`
/// made an emitted probability a function of `L`, and `Lerp IP, x, y` — one
/// opcode-cell mutation away from the `Jmp` every seed plants — made a computed
/// jump move when the tape grew. Measured: `Copy IP, IP` at `ip = 340` lands on
/// 681 at `n = 1024` and 680 at `n = 1025`. Framed against a constant, the same
/// program lands on 340 at every length.
///
/// **Deliberately still not [`decode_addr`].** The two live in different
/// frames on purpose: an operand is a *reference* written by one instruction
/// and read by that same instruction, so it can be relative to it; the IP is a
/// *position* read at the start of a step with no instruction to be relative
/// to. Both are now position-independent, which is all that was ever required
/// of them. `n` enters here only as the final clamp, which is unreachable in
/// practice: every position the machine encodes is already `< n`
/// (`Machine::set_ip` takes `ip % n`, and both jump paths resolve through
/// [`decode_addr`], which cannot return `>= n`), `finalize_zygote` restamps
/// cell 0 at every birth, and `is_heritable(0)` is false so mutation never
/// lands there. On that domain [`encode_ip`] is an exact inverse. Off it —
/// a value written by a `BlockMac` tile that covers cell 0, say — the clamp
/// makes `decode_ip(encode_ip(i), n) = min(i, n − 1)`, identically in all four
/// interpreters, which is the only property parity needs.
///
/// Program-visible control flow goes through [`decode_addr`] in both places:
/// `Jmp`/`Halt` take their target from `src_a`, and a **computed jump** — any
/// opcode whose `dest` resolves to `IP_IDX` — is decoded in the operand frame
/// of the instruction that wrote it and immediately canonicalised back into
/// this encoding.
///
/// These two functions were one function until the addressing change; keeping
/// them separate is what stops an IP write from silently picking up the operand
/// frame in one interpreter and not the others.
#[inline]
pub fn decode_ip(cell: f32, n: usize) -> usize {
    debug_assert!(n > 0);
    let c = clamp01(cell);
    let a = ((c * crate::config::ABSOLUTE_N_MAX as f32).floor() as usize)
        .min(crate::config::ABSOLUTE_N_MAX - 1);
    a.min(n.saturating_sub(1))
}

/// Encode an IP position into cell [`crate::config::IP_IDX`] (bin center).
///
/// Exact inverse of [`decode_ip`] for every `idx < ABSOLUTE_N_MAX`, and
/// **independent of `n`** — see there for why that matters. `16384` is a power
/// of two, so `(i + 0.5)/16384` and `floor(c·16384)` are both exact in f32 and
/// agree bit-for-bit between the CPU and CUDA interpreters.
#[inline]
pub fn encode_ip(idx: usize) -> f32 {
    let i = idx.min(crate::config::ABSOLUTE_N_MAX - 1);
    (i as f32 + 0.5) / crate::config::ABSOLUTE_N_MAX as f32
}

/// Encode a reference to `target` from the instruction at `ip` (bin center).
///
/// Exact inverse of [`decode_addr`]. Prefers the **absolute** form whenever the
/// target is inside [`ADDR_ABS_WINDOW`], because an absolute reference survives
/// relocation of the referring code and a relative one does not.
///
/// Returns `None` when the target is unreachable: outside the absolute window
/// *and* more than [`ADDR_REL_REACH`] away from `ip`. That failure mode is new
/// — the old encoder could name any cell from anywhere — and it is the price of
/// position independence. Callers that build programs (`genome::seeds`,
/// `examples/adaptive_organism`) must lay state out within reach of the code
/// that uses it, which is the same discipline that makes the code relocatable.
///
/// Note there is no `n`: an encoded reference does not depend on genome length.
/// That is the entire point.
#[inline]
pub fn encode_addr(target: usize, ip: usize) -> Option<f32> {
    let u = if target < ADDR_ABS_WINDOW {
        target
    } else {
        let off = target as isize - ip as isize;
        let k = rel_index(off.unsigned_abs())?;
        // `t` runs [−512, 511], so the negative side reaches one index further.
        let t = if off < 0 {
            if k > ADDR_REL_REACH {
                return None;
            }
            -(k as isize)
        } else {
            if k >= ADDR_REL_REACH {
                return None;
            }
            k as isize
        };
        (ADDR_ABS_WINDOW as isize + t + ADDR_REL_REACH as isize) as usize
    };
    Some((u as f32 + 0.5) / ADDR_UNITS as f32)
}

/// [`encode_addr`], panicking on an unreachable target.
///
/// For seed and test construction, where an unreachable reference is a bug in
/// the layout rather than a condition to handle.
#[inline]
pub fn encode_addr_at(target: usize, ip: usize) -> f32 {
    encode_addr(target, ip).unwrap_or_else(|| {
        panic!(
            "unreachable reference: target {target} from ip {ip} is outside the \
             absolute window ({ADDR_ABS_WINDOW}) and beyond reach ({ADDR_REL_REACH})"
        )
    })
}

/// Encode opcode into a soft cell (bin center).
#[inline]
pub fn encode_opcode(op: Opcode) -> f32 {
    let code = op as u8 as f32;
    (code + 0.5) / NUM_OPCODES as f32
}

/// Row-major k×k index with wrap: `base + i*k + j` mod n.
#[inline]
pub fn tile_index(base: usize, i: usize, j: usize, n: usize) -> usize {
    debug_assert!(n > 0);
    (base + i * BLOCK_K + j) % n
}
