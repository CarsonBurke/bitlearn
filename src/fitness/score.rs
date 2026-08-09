//! Scalar selection score: compression quality under compute.
//!
//! ## Model (lower is better for ranking)
//!
//! 1. **Hard ops budget** `B`: prediction life may execute at most `B` ISA ops.
//!    Past that, the machine is frozen (no more updates); scoring continues.
//!
//! 2. **Compute granted** (dimensionless “work units”):
//!    ```text
//!    compute = ops_per_step * n_steps + mem_coeff * genome_len * n_pred
//!    ```
//!    Both terms price *capacity*, not consumption: the ops an organism is
//!    allotted and the tape it carries through every scored step, whether or not
//!    it uses either. The memory term is the analogue of “parameters × time” for
//!    a net, without requiring a separate parameter count.
//!
//!    ### Why the ops term counts steps
//!
//!    The allowance is per **step**, not per life
//!    ([`crate::chem::ops_per_step`]), so an organism that commits `m` bits at a
//!    time runs `1/m` as many steps over the same window and is granted `1/m` of
//!    the compute. That is the whole price of emission length, and it is the
//!    only place in the objective where `K_OUT` appears. Before this, the budget
//!    was ceil-split over the steps a life happened to take, every organism was
//!    granted exactly `hard_ops_budget`, and emission length was free — nothing
//!    in the score could tell a one-bit emitter from a 168-bit one, so `K_OUT`
//!    drifted.
//!
//!    At `L = 1024`, `train_bytes = 4096` and the shipping constants the rent is
//!    0.1785 bpb at `m = 1`, 0.0386 at `m = 8` and 0.0117 at `m = 168`, so the
//!    whole emission-length span is ~0.17 bpb. The counter-pressure is `bpb`:
//!    an `m`-bit emission asserts those bits are independent given the context
//!    that ended `m` bits ago, worth ~1.14 bpb at `m = 8` with a byte of context
//!    (`examples/representation_tax.rs`). So the trade is real but decisively
//!    won by accuracy *once context is being used* — which is the intent. Early
//!    on, before any context is used, a constant emitter gains 1.97 bpb by
//!    moving from `m = 1` to `m = 8` (byte-phase parameters), so the pressure
//!    points at byte alignment first and back down only as prediction develops.
//!    Making `m` a function of position is how an organism gets both, and
//!    [`crate::chem::Machine::emit_bits`] re-reads it every step precisely so
//!    that is expressible.
//!
//!    Wall clock is bounded, not raised: total ops are `share · n_steps ≤
//!    hard_ops_budget`, with equality only at `m = 1`.
//!
//!    Length pressure does not weaken — it *strengthens*. Both terms sit inside
//!    one `ln`, so shrinking the ops term makes the mem term a larger share of
//!    the argument: the `n_min → n_max` gradient at `L = 1024 → 16384` was
//!    0.067 bpb when every life was granted the whole budget and is 0.108 bpb
//!    at `m = 8`. The same sign flip that made a small `mem_coeff` worsen the
//!    retired-ops bribe below is at work here, pointing the useful way for once.
//!
//!    ### Why granted and not retired
//!
//!    It used to be `ops_executed`. That was harmless only because nothing could
//!    stop early — with `Opcode::Halt` it becomes a bribe to be inert. The
//!    cheapest way to collect it is to emit the genome's own motor cells forever
//!    and run no program at all: a dead tape with nothing for selection to act
//!    on. At `train_bytes = 4096` and `B = 4.19e6` the discount was
//!
//!    | `mem_coeff` | `L = 512` | `L = 16384` |
//!    |-------------|-----------|-------------|
//!    | 0.25        | 0.061     | 0.003       |
//!    | **0.002** (shipped) | **0.171** | **0.117** |
//!
//!    against **0.049** for the entire first rung of the learning ladder
//!    (`examples/online_prize.rs`, one context bit) — and only **0.035** for the
//!    rung an organism can actually *express*, since the fixed-rate EMA form
//!    loses 0.054. So at the shipped `mem_coeff` the bribe was ~3.5–4.9× the
//!    first rung, not 1.24×. (Those two numbers are from the codepoint-head era
//!    and the rungs are larger on the raw bit stream — but the *bribe* is a
//!    property of the rent formula alone, so the argument that killed
//!    retired-ops pricing is unaffected.)
//!
//!    Note the sign flip in how it scales. Both terms of the rent are inside one
//!    `ln`, so the discount is large where `mem/B` is *small*: at `mem_coeff =
//!    0.25` it decayed with length (0.061 → 0.003) and sat at the short-genome
//!    end that length pressure pushes toward, but at 0.002 the mem term barely
//!    moves the log and the bribe is ~uniform in `L` (0.171 → 0.117). Lowering
//!    `mem_coeff` to make structure affordable therefore made the retired-ops
//!    form *worse*, everywhere, which is why these two changes had to land
//!    together.
//!
//!    So the ops term is now a function of `n_steps` and nothing else the
//!    organism does with its allowance. Two organisms that emit at the same
//!    width are charged identically however much of their share they retire, so
//!    halting early still buys nothing; what an organism *can* change is how
//!    many steps it takes, which is exactly the quantity that has a real cost.
//!    The hard budget still binds, as a *constraint*: past `B` the machine
//!    freezes. What is gone is any pressure to be thrifty *within* a step, which
//!    was only ever worth ~0.06 bpb, and that kind of thrift is selected for
//!    where it actually matters, through behaviour: a body that repeats `S/B`
//!    times per step computes something different from one that runs once.
//!    `ops_executed` is still measured and logged (`gen/mean_ops`,
//!    `gen/best_ops`) — it is the readout for whether the population learns to
//!    halt.
//!
//! 3. **Additive compute rent** (log):
//!    ```text
//!    score = bpb + κ * ln(1 + compute / B_ref)
//!    ```
//!    Priced in bpb, so the trade is legible: κ·ln2 ≈ 0.17 bpb to spend the
//!    whole budget. Monotone in compute at every bpb.
//!
//! ### Why not `quality × efficiency`
//!
//! The previous form ranked `(bpb − bpb_pos_marginal) × ln(e+κC)/ln(e+κB_ref)`.
//! Two independent failures, both observed in `runs/full_cp5`:
//!
//! - `bpb_pos_marginal` is a **per-window constant**, identical for every agent
//!   in a generation, so it never altered a ranking — it only rescaled the
//!   objective to ≈0 at the static-marginal optimum. Gate scores collapsed to
//!   |score| ~ 1e-2 and selection became numerical noise.
//! - Multiplying a *signed* quality by a compute factor **reverses the sign of
//!   compute pressure** at the zero crossing: with `bpb < marginal`, burning
//!   more ops and carrying a longer genome made the score more negative, i.e.
//!   better. Mem rent put the factor at 1.245 (> 1), so the reversal was live.
//!
//! Raw organism `bpb` is what ranking is built on; `bpb_marg` stays as a logged
//! reference line for "did this organism find structure at all".

use crate::chem::EvalStats;

/// Default κ: bits-per-byte charged per e-fold of compute above `ref_compute`.
///
/// With the shipping `mem_coeff`, `train_bytes = 4096` (`n_pred = 32768`, one
/// scored soft-bit per stream bit) and `hard_ops_budget = 4.19e6`, the realised
/// rent at κ=0.25 for a **one-bit emitter** — the narrowest emission, hence the
/// most steps and the largest ops term — is
///
/// | genome `L` | compute / ref | rent (bpb) |
/// |-----------|---------------|------------|
/// | 512       | ≈ 1.02        | ≈ 0.176    |
/// | 16384     | ≈ 1.67        | ≈ 0.246    |
///
/// so the whole `n_min → n_max` length gradient is ~0.07 bpb there, rising to
/// ~0.11 at an eight-bit emission where the ops term is 8× smaller (see the
/// module docs). It was ~0.79 at
/// the old `mem_coeff = 0.25`, which is 9× the margin by which a *working*
/// online learner beats a do-nothing tape — see [`crate::config::Config`] for
/// the measurement that forced the change, and note that `mem_coeff` acts only
/// through `mem / hard_ops_budget`, so both numbers must be quoted together.
///
/// The property that matters is unchanged: compute must never be the dominant
/// term, or an organism can never afford the structure that would find
/// compression. The failure mode is now the *opposite* one — too weak a rent
/// lets neutral tape accumulate — bounded by the hard budget and by the fact
/// that address decoding is relative, so length changes rescale every address
/// at once (see `genome::replicate`). Also note that at `n = 512` only bases
/// `0..256` satisfy `tile_contiguous`, so length pressure pushes toward sizes
/// where BLOCK_MAC is structurally expensive.
pub const DEFAULT_KAPPA: f64 = 0.25;

/// Work units for a life: the compute an organism is **granted**, not the part
/// it retires. See the module docs — pricing retired ops pays an organism to
/// `Halt` at instruction 0.
///
/// `ops_granted` is [`crate::chem::ops_granted`]: the per-step allowance times
/// the steps the life took. Passing the raw `hard_ops_budget` here prices every
/// organism as a one-bit emitter and makes emission length free.
#[inline]
pub fn compute_granted(
    ops_granted: usize,
    genome_len: usize,
    n_pred: usize,
    mem_coeff: f64,
) -> f64 {
    let ops = ops_granted as f64;
    let mem = mem_coeff * (genome_len as f64) * (n_pred as f64);
    ops + mem
}

/// Compute rent in bpb units: `κ · ln(1 + compute / ref_compute)`.
///
/// Additive and monotone in compute for *every* bpb, unlike a multiplicative
/// factor, which reverses sign the moment the multiplicand goes negative.
#[inline]
pub fn compute_rent(compute: f64, ref_compute: f64, kappa: f64) -> f64 {
    let ref_c = ref_compute.max(1.0);
    kappa.max(0.0) * (1.0 + compute.max(0.0) / ref_c).ln()
}

/// The organism's own description cost in bpb: `description_bits / n_bytes`.
///
/// Added to `bpb` this is a two-part code, `L(model)/bytes + L(data|model)/bytes`
/// — the only total that is honestly a compression figure. `bpb` alone charges
/// nothing for a motor patch of hand-tuned constants that a receiver would have
/// to be handed.
///
/// `description_bits` comes from [`crate::chem::CellTrace::description_bits`],
/// which charges each parameter at the resolution the physics decodes it at:
/// 4 bits for an opcode cell, 11 for an address cell, `log2(n)` for the IP,
/// 3 for a soft port width, and `0.5*log2(steps)` for a fitted magnitude. **No
/// single bits-per-parameter rate is chosen anywhere**, which matters: a plain
/// instruction word is one 4-bit cell and three 11-bit cells, so any uniform
/// rate both over- and under-charges, and the ranking below flips depending on
/// which uniform rate you pick.
///
/// # Why this is not in [`selection_score`]
///
/// It was measured before it was believed —
/// `cargo run --release --example description_length`, every subject refitted on
/// the window it is scored on, **64 windows averaged per row**. Two-part totals,
/// degenerate constant emitter minus the best organism this substrate can
/// express (lag-1 `Lerp`/`NLerp`); positive means the learner wins:
///
/// | train window | static − learner | verdict |
/// |--------------|------------------|---------|
/// | 4096 B  | −0.0114 ± 0.0102 | unresolved at this sample |
/// | 8192 B  | +0.0584 ± 0.0124 | learner wins |
/// | 16384 B | +0.0827 ± 0.0080 | learner wins |
/// | 65536 B | +0.0367 ± 0.0066 | learner wins, but *starved* — see below |
///
/// So the term is not wrong — it is **window-dependent**, and the shipping
/// `train_bytes = 4096` is the one setting that buys nothing by charging it.
///
/// The 65536 row is the one that moved (from +0.1200) when emission length
/// started being charged, and it moved for a reason worth reading: the
/// allowance is `hard_ops_budget / n_bits` per step, so at a 16x window and a
/// fixed budget the learner gets 8 units a step and cannot finish its own
/// 17-instruction body. That is not the description-length term failing, it is
/// the run being under-budgeted — which is exactly the coupling the paragraph
/// below is about.
/// (Measured on the raw bit substrate. The codepoint-head numbers had 4096 as
/// an outright loss for the learner rather than a tie; the migration moved
/// every row up by ~0.03 bpb and left the crossover where it was.) (Window-*specific*
/// memorisation is already priced: the train window rotates every generation
/// over a ~1.9e8-codepoint pool, so no genome sees a window twice.)
///
/// **This table previously read off one window per row and put the crossover
/// between 16384 and 65536.** It is not there. The margins are hundredths of a
/// bpb while single-window totals swing by tenths, so a single draw per row was
/// four decimal places of noise. Anything quoted from that version — including
/// "raise `train_bytes` to 65536 first" — is superseded by the ± columns here.
///
/// **To turn it on, raise `train_bytes` to at least 8192.** The two changes have
/// to land together, like `mem_coeff` and the retired-ops switch above. Raise
/// `hard_ops_budget` by the same factor at the same time: the per-step allowance
/// is `hard_ops_budget / n_bits`, so a longer window at a fixed budget shrinks
/// every step's share proportionally. At `train_bytes = 65536` it falls to 8
/// units, which does not finish the reference learner's body and is an eighth of
/// one perfectly aligned `BlockMac` (`gemm::block_mac_cost_optimal`). Scaling
/// both together leaves this module's compute rent exactly invariant; see
/// `scaling_the_window_and_the_ops_budget_together_leaves_rent_untouched`.
///
/// The shipping pair gives 128 units a step — two aligned `BlockMac`s, or the
/// reference learner's body seven times over. Read `hard_ops_budget` as the
/// total for a **one-bit** emitter; a byte-aligned one takes an eighth as many
/// steps and is granted an eighth as much, by design.
///
/// Note how much bigger the prize is than the term. Under the old codepoint
/// head every predictor was a product of 21 independent Bernoullis over a
/// codepoint's bit expansion, the whole ladder inside it was worth ~0.11 bpb,
/// and description length could only ever be a tiebreaker. On the raw bit
/// stream the emission length is the organism's own choice, so the chain rule
/// is available and the ladder runs 8.00 → 6.08 (byte alignment) → 5.04
/// (byte unigram, i.e. the chain within the byte) → 3.98 (order-1 over bytes),
/// measured end to end on one 65536-byte window by `examples/bit_ladder.rs`.
/// These hundredths of a bpb are a tiebreaker on
/// a prize measured in whole bits, which is an argument for landing the term
/// carefully rather than for treating it as decisive.
#[inline]
pub fn description_rent(description_bits: f64, n_bytes: usize) -> f64 {
    if n_bytes == 0 || !description_bits.is_finite() {
        return 0.0;
    }
    description_bits.max(0.0) / n_bytes as f64
}

/// Selection score (lower better): `bpb + compute rent`.
#[inline]
pub fn selection_score(bpb: f64, compute: f64, ref_compute: f64, kappa: f64) -> f64 {
    if !bpb.is_finite() {
        return f64::INFINITY;
    }
    bpb + compute_rent(compute, ref_compute, kappa)
}

/// What one life cost, as the score sees it.
///
/// A struct rather than a parameter list because six of the eight inputs to a
/// score are `usize`-or-`f64` scalars in the same units-free space, and two of
/// them — ops *executed* and ops *granted* — differ only by which one the rent
/// is allowed to see. Swapping those silently reintroduces the bribe the
/// module docs exist to explain, and positional arguments give no way to catch
/// it.
#[derive(Debug, Clone, Copy, Default)]
pub struct LifeCost {
    /// Raw organism bits-per-byte.
    pub bpb: f64,
    /// Position-wise bit-marginal oracle on the same window. Diagnostic only.
    pub bpb_marg: f64,
    /// Ops actually retired. Logged, never ranked.
    pub ops_executed: usize,
    /// Ops **granted**: per-step allowance × steps taken. What rent is charged
    /// on, and the only channel through which emission length has a price.
    pub ops_granted: usize,
    pub genome_len: usize,
    /// Stream bits scored.
    pub n_pred: usize,
}

impl LifeCost {
    /// From one life's [`EvalStats`] plus that window's reference line.
    pub fn from_eval(s: &EvalStats, bpb_marg: f64) -> Self {
        Self {
            bpb: s.bpb(),
            bpb_marg,
            ops_executed: s.ops_executed,
            ops_granted: s.ops_granted,
            genome_len: s.genome_len,
            n_pred: s.n_bits,
        }
    }
}

/// How the train window is cut into lexicase cases.
///
/// The choice is consequential and was measured, not assumed — see
/// `examples/lexicase_cases.rs`. Lexicase only separates organisms to the extent
/// its cases separate them, so cases that rank the population the same way make
/// it behave like plain argmax on the aggregate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum CasePartition {
    /// Case `c` is the contiguous chunk `[ceil(c·N/C), ceil((c+1)·N/C))` —
    /// "different stretches of the text", the GP-style reading of a test case.
    Contiguous,
    /// Case `c` is every bit with `p ≡ c (mod C)`. At `C = 8` these are exactly
    /// the eight bit-lanes of a UTF-8 byte, which is the axis this substrate's
    /// ladder actually runs along: the 8.0 → 6.08 rung *is* learning the per-lane
    /// marginals, and the rungs above it are per-lane conditional structure
    /// (`examples/online_prize`). A lane is also where an improvement can be
    /// large in relative terms while being invisible in the aggregate.
    #[default]
    Lane,
}

impl CasePartition {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "contiguous" | "chunk" => Ok(Self::Contiguous),
            "lane" | "stride" => Ok(Self::Lane),
            other => Err(format!(
                "unknown lexicase case mode {other:?}; use contiguous|lane"
            )),
        }
    }
}

/// Which lexicase case a stream bit falls in.
#[inline]
pub fn case_of_bit(p: usize, n_cases: usize, n_bits: usize, mode: CasePartition) -> usize {
    if n_cases == 0 || n_bits == 0 {
        return 0;
    }
    match mode {
        CasePartition::Contiguous => (p * n_cases / n_bits).min(n_cases - 1),
        CasePartition::Lane => p % n_cases,
    }
}

/// How many of the first `n_scored` stream bits belong to `case`.
///
/// The eval backends bucket by [`case_of_bit`]; this is the matching
/// denominator, and the two are checked against each other exhaustively in
/// `case_counts_match_the_bucket_function`. Scoring runs strictly forward from
/// bit 0, so `n_scored` is all the host needs to reconstruct it.
#[inline]
pub fn case_bit_count(
    case: usize,
    n_cases: usize,
    n_bits: usize,
    n_scored: usize,
    mode: CasePartition,
) -> usize {
    if n_cases == 0 || case >= n_cases {
        return 0;
    }
    match mode {
        CasePartition::Contiguous => {
            let start = |c: usize| (c * n_bits).div_ceil(n_cases);
            let (lo, hi) = (start(case), start(case + 1));
            n_scored.min(hi).saturating_sub(lo)
        }
        // p = case, case + C, case + 2C, ... while p < n_scored.
        CasePartition::Lane => {
            if case >= n_scored {
                0
            } else {
                (n_scored - case).div_ceil(n_cases)
            }
        }
    }
}

/// One generation's per-case errors, case-major: `err[case * pop + agent]`.
///
/// Errors are on the `bpb` scale (bits per byte over the case's own chunk) with
/// the organism's compute rent added, so a case error is directly comparable to
/// the scalar `score` and the rent still discriminates where `bpb` ties.
///
/// A case with no scored bits is `INFINITY`. In a normal run there are none:
/// halting freezes the machine but scoring continues over its frozen motor
/// cells, so every organism codes the whole window and every case has the same
/// denominator for every agent. The guard covers the degenerate configurations —
/// more cases than stream bits, an empty window — rather than a behaviour.
#[derive(Debug, Clone, Default)]
pub struct CaseErrors {
    pub n_cases: usize,
    pub pop: usize,
    pub err: Vec<f64>,
}

impl CaseErrors {
    /// Assemble from raw per-case NLL bits (case-major, as the backends produce
    /// it) plus the matching scalar scores.
    ///
    /// `scores[i].n_pred` is the number of stream bits agent `i` actually
    /// scored; because scoring runs strictly forward from bit 0, that alone
    /// determines how much of each case it covered.
    pub fn from_case_nll(
        n_cases: usize,
        n_bits: usize,
        mode: CasePartition,
        nll: &[f64],
        scores: &[AgentScore],
    ) -> Self {
        let pop = scores.len();
        if n_cases == 0 || pop == 0 {
            return Self::default();
        }
        debug_assert_eq!(nll.len(), n_cases * pop);
        let mut err = vec![f64::INFINITY; n_cases * pop];
        for c in 0..n_cases {
            for (a, s) in scores.iter().enumerate() {
                let scored = case_bit_count(c, n_cases, n_bits, s.n_pred, mode);
                if scored == 0 {
                    continue;
                }
                let rent = s.score - s.bpb;
                let v = 8.0 * nll[c * pop + a] / scored as f64 + rent;
                err[c * pop + a] = if v.is_nan() { f64::INFINITY } else { v };
            }
        }
        Self { n_cases, pop, err }
    }
}

/// Bundle returned for each agent after eval.
#[derive(Debug, Clone, Copy)]
pub struct AgentScore {
    /// Raw organism bits-per-byte (logs / reporting).
    pub bpb: f64,
    /// Position-wise bit-marginal oracle bpb on the scored window.
    ///
    /// **Diagnostic only.** It is a per-window constant shared by every agent,
    /// so it cannot change a within-generation ranking; feeding it into `score`
    /// only made the objective vanish at the exact optimum it was meant to escape.
    pub bpb_marg: f64,
    /// `bpb - bpb_marg` (negative ⇒ beats the free static prior). Reported, not ranked.
    pub gap_marg: f64,
    pub ops_executed: usize,
    /// Ops granted (see [`LifeCost::ops_granted`]) — reported so a run can be
    /// read as "how wide did the population learn to emit".
    pub ops_granted: usize,
    pub genome_len: usize,
    pub n_pred: usize,
    /// Granted work units (see [`compute_granted`]) — what rent is charged on.
    /// Constant in `ops_executed` by construction, so it ranks on length and on
    /// the number of steps the life took, never on thrift within a step.
    pub compute: f64,
    /// Scalar used for ranking (lower better): `bpb + compute rent`.
    pub score: f64,
}

impl AgentScore {
    pub fn from_life(life: LifeCost, mem_coeff: f64, hard_ops_budget: usize, kappa: f64) -> Self {
        let LifeCost {
            bpb,
            bpb_marg,
            ops_executed,
            ops_granted,
            genome_len,
            n_pred,
        } = life;
        let compute = compute_granted(ops_granted, genome_len, n_pred, mem_coeff);
        let ref_compute = hard_ops_budget.max(1) as f64;
        let bpb_marg = if bpb_marg.is_finite() { bpb_marg } else { 0.0 };
        let gap_marg = if bpb.is_finite() {
            bpb - bpb_marg
        } else {
            f64::INFINITY
        };
        let score = selection_score(bpb, compute, ref_compute, kappa);
        Self {
            bpb,
            bpb_marg,
            gap_marg,
            ops_executed,
            ops_granted,
            genome_len,
            n_pred,
            compute,
            score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rates are read off the decoders, not chosen. Every one of them has
    /// to be a resolution the substrate can actually express, or the two-part
    /// code is charging for bits no cell can carry.
    #[test]
    fn every_parameter_rate_is_a_resolution_the_substrate_decodes_at() {
        use crate::chem::CellRole;
        let (n, steps) = (1024usize, 4088usize);
        assert_eq!(CellRole::Opcode.bits(n, steps), 4.0);
        assert_eq!(
            CellRole::Address.bits(n, steps),
            (crate::chem::isa::ADDR_UNITS as f64).log2()
        );
        assert_eq!(CellRole::Ip.bits(n, steps), 10.0);
        assert_eq!(
            CellRole::PortWidth.bits(n, steps),
            (crate::config::MOTOR_BITS_MAX as f64).log2()
        );
        // A fitted magnitude resolves to 1/sqrt(steps) — one observation per
        // prediction step, *not* one per scored stream bit. At an eight-bit
        // emission, charging the bit count here would inflate every fitted cell
        // by 0.5*log2(8) = 1.5 bits.
        let v = CellRole::Value.bits(n, steps);
        assert!((v - 6.0).abs() < 0.01, "{v}");
        assert!(
            (v - CellRole::Value.bits(n, steps * 8)).abs() > 1.0,
            "the sample-size choice must be consequential, or the test is vacuous"
        );
    }

    /// The kernels bucket bits with [`case_of_bit`]; the host derives each
    /// case's denominator with [`case_bit_count`]. If those two ever disagree, a
    /// case's numerator stops matching its denominator and every lexicase
    /// comparison silently shifts. Check them against each other exhaustively,
    /// in both partitions, including partial windows.
    #[test]
    fn case_counts_match_the_bucket_function() {
        for mode in [CasePartition::Contiguous, CasePartition::Lane] {
            for &n_bits in &[1usize, 7, 8, 64, 100, 128, 1024] {
                for &n_cases in &[1usize, 2, 3, 8, 16, 17, 64, 4096] {
                    for &n_scored in &[0usize, 1, n_bits / 3, n_bits] {
                        let mut tally = vec![0usize; n_cases];
                        for p in 0..n_scored {
                            let c = case_of_bit(p, n_cases, n_bits, mode);
                            assert!(c < n_cases, "{mode:?} p={p} -> {c} of {n_cases}");
                            tally[c] += 1;
                        }
                        for (c, &want) in tally.iter().enumerate() {
                            assert_eq!(
                                case_bit_count(c, n_cases, n_bits, n_scored, mode),
                                want,
                                "{mode:?} n_bits={n_bits} n_cases={n_cases} \
                                 n_scored={n_scored} case={c}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// At eight cases the lane partition is exactly the eight bit-lanes of a
    /// UTF-8 byte — the axis the measured ladder runs along. That is the reason
    /// it is the default, so pin it.
    #[test]
    fn eight_lanes_are_the_bit_lanes_of_a_byte() {
        for p in 0..64usize {
            assert_eq!(
                case_of_bit(p, 8, 64, CasePartition::Lane),
                p % 8,
                "bit {p} should be lane {} of its byte",
                p % 8
            );
        }
        // ...and every lane gets an equal share of a whole number of bytes.
        for c in 0..8 {
            assert_eq!(case_bit_count(c, 8, 64, 64, CasePartition::Lane), 8);
        }
    }

    /// A case an organism never reached is worse than any code length, and a
    /// case it did reach carries its own rent — so rent still discriminates
    /// between organisms whose `bpb` ties exactly.
    #[test]
    fn case_errors_mark_unreached_chunks_and_carry_rent() {
        let mk = |bpb: f64, score: f64, n_pred: usize| AgentScore {
            bpb,
            bpb_marg: 0.0,
            gap_marg: 0.0,
            ops_executed: 0,
            ops_granted: 0,
            genome_len: 0,
            n_pred,
            compute: 0.0,
            score,
        };
        // 32 bits, 4 cases of 8. Agent 0 runs the whole window, agent 1 halts
        // after 16 bits, so its last two cases are unreachable.
        let scores = vec![mk(4.0, 4.25, 32), mk(4.0, 4.10, 16)];
        let nll = vec![
            /* case 0 */ 8.0, 4.0, /* case 1 */ 8.0, 4.0, /* case 2 */ 8.0, 0.0,
            /* case 3 */ 8.0, 0.0,
        ];
        let ce = CaseErrors::from_case_nll(4, 32, CasePartition::Contiguous, &nll, &scores);
        // 8 nll bits over 8 stream bits = 8.0 bits per byte, plus rent 0.25.
        assert!((ce.err[0] - 8.25).abs() < 1e-12, "{}", ce.err[0]);
        // Agent 1: 4 nll bits over 8 = 4.0, plus rent 0.10.
        assert!((ce.err[1] - 4.10).abs() < 1e-12, "{}", ce.err[1]);
        assert!(
            ce.err[2 * 2 + 1].is_infinite(),
            "unreached case must be INF"
        );
        assert!(
            ce.err[3 * 2 + 1].is_infinite(),
            "unreached case must be INF"
        );
        assert!(ce.err[2 * 2].is_finite());
    }

    #[test]
    fn description_rent_is_free_when_nothing_is_charged_or_scored() {
        assert_eq!(description_rent(1000.0, 0), 0.0);
        assert_eq!(description_rent(0.0, 4096), 0.0);
        assert_eq!(description_rent(f64::NAN, 4096), 0.0);
        assert!((description_rent(8192.0, 4096) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn more_compute_worsens_score_at_fixed_bpb() {
        let a = selection_score(8.0, 1e3, 1e6, DEFAULT_KAPPA);
        let b = selection_score(8.0, 1e6, 1e6, DEFAULT_KAPPA);
        assert!(b > a, "a={a} b={b}");
    }

    /// Compute pressure must point the same way at *every* bpb, including below
    /// the static-marginal reference. The old multiplicative form flipped here.
    #[test]
    fn compute_pressure_never_reverses_sign() {
        for bpb in [-4.0, -1.0, 0.0, 1.0, 5.8, 21.0] {
            let cheap = selection_score(bpb, 1e3, 1e6, DEFAULT_KAPPA);
            let dear = selection_score(bpb, 1e8, 1e6, DEFAULT_KAPPA);
            assert!(dear > cheap, "bpb={bpb}: cheap={cheap} dear={dear}");
        }
    }

    /// Prediction quality must dominate compute: a 0.5 bpb win has to survive
    /// spending the entire budget, or nothing that needs ops can ever be found.
    #[test]
    fn real_bpb_gain_outweighs_full_budget_rent() {
        let b = 4_194_304.0;
        let idle_but_worse = selection_score(5.8, 0.0, b, DEFAULT_KAPPA);
        let busy_but_better = selection_score(5.3, b, b, DEFAULT_KAPPA);
        assert!(
            busy_but_better < idle_but_worse,
            "idle={idle_but_worse} busy={busy_but_better}"
        );
    }

    #[test]
    fn better_bpb_can_beat_heavier_compute() {
        let light_bad = selection_score(8.0, 1e3, 1e6, DEFAULT_KAPPA);
        let heavy_good = selection_score(4.0, 1e6, 1e6, DEFAULT_KAPPA);
        assert!(
            heavy_good < light_bad,
            "light_bad={light_bad} heavy_good={heavy_good}"
        );
    }

    /// An organism that stops early must not be *paid* for the ops it skipped.
    /// With retired-ops rent, halting at instruction 0 was worth 0.171 bpb at
    /// `L = 512` under the shipped `mem_coeff` — ~3.5× the whole first rung of
    /// the learning ladder (0.049) — so the cheapest way to climb was to run no
    /// program at all. Pinned at **both** `mem_coeff` values because the bribe
    /// is larger at the smaller one; see the module docs for the sign flip.
    #[test]
    fn halting_earns_no_rent_discount() {
        // `train_bytes = 4096` at 8 stream bits per byte.
        let (b, n_pred) = (4_194_304usize, 32_768usize);
        for mem_coeff in [0.25, crate::config::Config::DEFAULT_MEM_COEFF] {
            for l in [512usize, 16_384] {
                let mk = |ops| {
                    AgentScore::from_life(
                        LifeCost {
                            bpb: 5.9,
                            bpb_marg: 5.8,
                            ops_executed: ops,
                            ops_granted: b,
                            genome_len: l,
                            n_pred,
                        },
                        mem_coeff,
                        b,
                        DEFAULT_KAPPA,
                    )
                };
                let (idle, busy) = (mk(1), mk(b));
                assert_eq!(
                    idle.score,
                    busy.score,
                    "mem_coeff={mem_coeff} L={l}: idleness bought {} bpb",
                    busy.score - idle.score
                );
                // ...and both still report what they actually ran.
                assert_eq!(idle.ops_executed, 1);
                assert_eq!(busy.ops_executed, b);
            }
        }
    }

    /// Emission length must have a price, and it must be the size the module
    /// docs claim. Pinned rather than merely signed, because the whole design
    /// question is whether the rent is *small enough* to lose to accuracy: the
    /// tax an eight-bit emission pays in `bpb` is ~1.14 with a byte of context
    /// (`examples/representation_tax.rs`), so a rent of the same order would
    /// pin `K_OUT` at 1 regardless of what the organism could predict.
    #[test]
    fn a_wider_emission_costs_less_rent_by_the_documented_amount() {
        // `train_bytes = 4096` at 8 stream bits per byte.
        let (b, n_pred) = (4_194_304usize, 32_768usize);
        let share = crate::chem::ops_per_step(0, b, n_pred);
        let rent = |m: usize| {
            AgentScore::from_life(
                LifeCost {
                    ops_granted: crate::chem::ops_granted(share, n_pred.div_ceil(m), b),
                    genome_len: 1024,
                    n_pred,
                    ..Default::default()
                },
                crate::config::Config::DEFAULT_MEM_COEFF,
                b,
                DEFAULT_KAPPA,
            )
            .score // bpb is 0, so the score *is* the rent
        };
        let near = |a: f64, want: f64| assert!((a - want).abs() < 5e-4, "{a} != {want}");
        near(rent(1), 0.1785);
        near(rent(8), 0.0386);
        near(rent(crate::config::MOTOR_BITS_MAX), 0.0117);
        // Strictly monotone, and far cheaper than the accuracy it trades against.
        for (lo, hi) in [(1usize, 2usize), (2, 4), (4, 8), (8, 16)] {
            assert!(rent(hi) < rent(lo), "m={lo} -> {hi} did not get cheaper");
        }
        assert!(
            rent(1) - rent(8) < 0.5 * 1.14,
            "emission rent rivals the representation tax: {}",
            rent(1) - rent(8)
        );
    }

    /// Length pressure must survive the smaller ops term — it in fact grows,
    /// because both terms sit inside one `ln`. Pinned at both ends so a change
    /// to either coefficient has to face the module docs.
    #[test]
    fn length_pressure_grows_as_the_ops_term_shrinks() {
        let (b, n_pred) = (4_194_304usize, 32_768usize);
        let share = crate::chem::ops_per_step(0, b, n_pred);
        let gradient = |m: usize| {
            let rent = |l: usize| {
                AgentScore::from_life(
                    LifeCost {
                        ops_granted: crate::chem::ops_granted(share, n_pred.div_ceil(m), b),
                        genome_len: l,
                        n_pred,
                        ..Default::default()
                    },
                    crate::config::Config::DEFAULT_MEM_COEFF,
                    b,
                    DEFAULT_KAPPA,
                )
                .score
            };
            rent(16_384) - rent(1_024)
        };
        assert!((gradient(1) - 0.067).abs() < 5e-4, "{}", gradient(1));
        assert!((gradient(8) - 0.108).abs() < 5e-4, "{}", gradient(8));
        assert!(gradient(8) > gradient(1));
    }

    /// The bribe the change removed, recomputed from the retired-ops formula so
    /// the numbers in the module docs cannot drift away from the code. Guards
    /// the *non-obvious* half: lowering `mem_coeff` makes the bribe **bigger**,
    /// because both terms sit inside one `ln`.
    #[test]
    fn the_removed_bribe_grows_as_mem_coeff_shrinks() {
        let (b, n_pred) = (4_194_304.0f64, 86_016.0f64);
        // What retired-ops rent would have paid for halting at instruction 0.
        let bribe = |mem_coeff: f64, l: f64| {
            let mem = mem_coeff * l * n_pred;
            compute_rent(b + mem, b, DEFAULT_KAPPA) - compute_rent(mem, b, DEFAULT_KAPPA)
        };
        let near = |a: f64, want: f64| assert!((a - want).abs() < 5e-4, "{a} != {want}");
        near(bribe(0.25, 512.0), 0.061);
        near(bribe(0.25, 16_384.0), 0.003);
        near(bribe(0.002, 512.0), 0.171);
        near(bribe(0.002, 16_384.0), 0.117);
        // The first rung an organism can actually express is 0.035 bpb.
        assert!(bribe(0.002, 512.0) > 3.5 * 0.035);
    }

    /// Length rent must not price *structure* out of existence. The measured
    /// case: the online predictor in `examples/adaptive_organism.rs` is 446
    /// cells longer than a do-nothing tape at `n_min` and beats it by 0.009 bpb
    /// on its worst held-out window. At `mem_coeff = 0.25` that cost 0.10 bpb of
    /// rent and lost the ranking by 0.091 — the objective rejecting a working
    /// learner, which is a far better explanation of the static-marginal
    /// collapse than anything about the ISA.
    ///
    /// Pinned at an explicit budget rather than reading it from the config:
    /// rent enters only as `mem/B`, so this property is 30× weaker at the old
    /// 128e6 default and would have passed vacuously there. `Config::default()`
    /// now *is* 4194304, and the literal below stays so that a future change to
    /// the default cannot silently defuse the test.
    ///
    /// `n_pred` is the **shipping** count — `8 · train_bytes` stream bits, not
    /// the codepoint head's `21 · 4091`. The old figure was 2.6× too large,
    /// which inflated the mem term and made the bloat assertion below pass with
    /// a 2.9× margin instead of its real 1.34×: conservative, but it stopped
    /// measuring the configuration that ships.
    #[test]
    fn a_working_learner_outranks_a_shorter_idler() {
        let cfg = crate::config::Config::default();
        let (b, n_pred) = (4_194_304usize, 8 * 4096usize);
        let sc = |bpb, l| {
            AgentScore::from_life(
                LifeCost {
                    bpb,
                    ops_granted: b,
                    genome_len: l,
                    n_pred,
                    ..Default::default()
                },
                cfg.mem_coeff,
                b,
                cfg.efficiency_kappa,
            )
            .score
        };
        let (learner, idler) = (sc(5.9739, 954), sc(5.9829, cfg.n_min));
        assert!(
            learner < idler,
            "mem_coeff={} rejects a working learner: {learner} vs {idler}",
            cfg.mem_coeff
        );
        // ...and bloat is still priced: same bpb, 32× the tape, must rank worse.
        assert!(sc(5.9739, cfg.n_max) > sc(5.9739, cfg.n_min) + 0.05);
    }

    /// What a doubling of the tape costs, pinned.
    ///
    /// The length operator's docs quote this ladder as the reason no *extra*
    /// length penalty is needed: because `mem ≪ B` keeps the `ln` nearly linear,
    /// each doubling costs about twice the last, so the restoring force grows
    /// with length on its own. That argument is about rent versus `L` and is
    /// independent of how `L` moves, so it survived the switch from whole-bulk
    /// duplication to in-frame tandem steps. If `mem_coeff`, `kappa` or the
    /// shipping budget move, this test fails and the growth operator's docs need
    /// re-deriving — not the other way round.
    #[test]
    fn a_doubling_costs_what_the_docs_say() {
        let cfg = crate::config::Config::default();
        // `train_bytes = 4096` at 8 stream bits per byte.
        let (b, n_pred) = (4_194_304usize, 32_768usize);
        let rent = |l: usize| {
            AgentScore::from_life(
                LifeCost {
                    ops_granted: b,
                    genome_len: l,
                    n_pred,
                    ..Default::default()
                },
                cfg.mem_coeff,
                b,
                cfg.efficiency_kappa,
            )
            .score
        };
        let want = [
            (1024, 2048, 0.0051),
            (2048, 4096, 0.0099),
            (4096, 8192, 0.0187),
            (8192, 16384, 0.0336),
        ];
        let mut prev = 0.0f64;
        for (lo, hi, expect) in want {
            let got = rent(hi) - rent(lo);
            assert!((got - expect).abs() < 5e-4, "{lo}->{hi}: {got} vs {expect}");
            if prev > 0.0 {
                // "about twice the last" — the claim the operator's docs lean on.
                let ratio = got / prev;
                assert!((1.7..2.1).contains(&ratio), "{lo}->{hi}: ratio {ratio}");
            }
            prev = got;
        }
        // And the first doubling stays cheap against the first rung of the
        // learning ladder (0.049 bpb), or growth is unexplorable.
        assert!(rent(2048) - rent(1024) < 0.049 / 5.0);
    }

    /// Removing ops from the rent must not remove *length* pressure — that term
    /// is the one doing real work.
    ///
    /// Measured at a deliberately steep coefficient, 125x shipping, so the
    /// assertion is about the term being *present and monotone* rather than
    /// about its shipped size (which `a_doubling_costs_what_the_docs_say` pins).
    #[test]
    fn length_pressure_survives() {
        // `train_bytes = 4096` at 8 stream bits per byte.
        let (b, n_pred) = (4_194_304usize, 32_768usize);
        let mem = 125.0 * crate::config::Config::DEFAULT_MEM_COEFF;
        let mk = |l| {
            AgentScore::from_life(
                LifeCost {
                    bpb: 5.9,
                    bpb_marg: 5.8,
                    ops_granted: b,
                    genome_len: l,
                    n_pred,
                    ..Default::default()
                },
                mem,
                b,
                DEFAULT_KAPPA,
            )
            .score
        };
        let (short, long) = (mk(512), mk(16_384));
        assert!(long > short, "short={short} long={long}");
        assert!(
            long - short > 0.7,
            "length gradient collapsed to {}",
            long - short
        );
    }

    /// `bpb_marg` is a per-window constant: it may be reported, never ranked.
    #[test]
    fn marginal_oracle_does_not_move_ranking() {
        let mk = |bpb, marg| {
            AgentScore::from_life(
                LifeCost {
                    bpb,
                    bpb_marg: marg,
                    ops_executed: 1000,
                    ops_granted: 1_000_000,
                    genome_len: 512,
                    n_pred: 1000,
                },
                0.25,
                1_000_000,
                DEFAULT_KAPPA,
            )
        };
        let (a0, b0) = (mk(6.0, 5.8), mk(5.5, 5.8));
        let (a1, b1) = (mk(6.0, 99.0), mk(5.5, 99.0));
        assert!(b0.score < a0.score);
        assert!(
            (a0.score - a1.score).abs() < 1e-12,
            "oracle leaked into score"
        );
        assert!(
            (b0.score - b1.score).abs() < 1e-12,
            "oracle leaked into score"
        );
        // Still reported.
        assert!((a0.gap_marg - 0.2).abs() < 1e-12);
    }

    /// Scaling the train window and the ops budget by the *same* factor leaves
    /// the compute rent exactly unchanged.
    ///
    /// This is the property that makes a bigger train window safe to adopt.
    /// `hard_ops_budget` is a **per-life total**, so a 16× window silently cuts
    /// each step's share 16× — at `train_bytes = 65536` the share falls to ~64
    /// units, which is one *perfectly aligned* `BlockMac`
    /// (`gemm::block_mac_cost_optimal`) and nothing else. Restoring per-step
    /// compute means scaling the budget too, and the worry would be that doing
    /// so re-tunes the objective underneath the experiment. It does not:
    /// `compute/ref = 1 + mem_coeff·L·n_pred / ops_budget`, and `n_pred` and
    /// `ops_budget` scale together, so the ratio — and therefore the rent — is
    /// invariant. Window size and objective are separable knobs.
    #[test]
    fn scaling_the_window_and_the_ops_budget_together_leaves_rent_untouched() {
        let (l, mem, kappa) = (
            2048usize,
            crate::config::Config::DEFAULT_MEM_COEFF,
            DEFAULT_KAPPA,
        );
        // `n_pred` is **stream bits**, not bytes: `fitness::bpb` passes
        // `EvalStats::n_bits`. Using the byte count here would understate the
        // mem term 8x, and with it the size of the trap this test exists to
        // demonstrate.
        let n_pred = |bytes: usize| (bytes - bytes / 512) * 8;
        let rent = |budget: usize, n_pred: usize| {
            compute_rent(
                compute_granted(budget, l, n_pred, mem),
                budget as f64,
                kappa,
            )
        };
        let base = rent(4_194_304, n_pred(4_096));
        for f in [2usize, 4, 16] {
            let scaled = rent(4_194_304 * f, n_pred(4_096) * f);
            assert!(
                (scaled - base).abs() < 1e-12,
                "x{f}: rent moved {base:.12} -> {scaled:.12}"
            );
        }
        // Scaling the window *alone* does move it, and by enough to matter: the
        // term gets more expensive at the same time each step gets less compute.
        // For scale, the whole `n_min`-to-`n_max` length gradient is ~0.07 bpb.
        let window_only = rent(4_194_304, n_pred(4_096) * 16);
        assert!(
            window_only - base > 0.1,
            "raising the window alone must visibly move rent: {base:.4} -> {window_only:.4}"
        );
    }
}
