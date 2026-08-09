//! Scalar selection score: compression quality under compute.
//!
//! ## Model (lower is better for ranking)
//!
//! 1. **Hard ops budget** `B`: prediction life may execute at most `B` ISA ops.
//!    Past that, the machine is frozen (no more updates); scoring continues.
//!
//! 2. **Compute granted** (dimensionless “work units”):
//!    ```text
//!    compute = hard_ops_budget + mem_coeff * genome_len * n_pred
//!    ```
//!    Both terms price *capacity*, not consumption: the ops an organism is
//!    allotted and the tape it carries through every scored step, whether or not
//!    it uses either. The memory term is the analogue of “parameters × time” for
//!    a net, without requiring a separate parameter count.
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
//!    first rung, not 1.24×.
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
//!    So the ops term is now a per-generation constant and cannot move a
//!    within-generation ranking — by the same argument that removed `bpb_marg`
//!    below. It is kept in the sum so `score` stays comparable across configs.
//!    The hard budget still binds, as a *constraint*: past `B` the machine
//!    freezes. What is gone is any pressure to be thrifty with ops, which was
//!    only ever worth ~0.06 bpb, and
//!    thrift is now selected for where it actually matters, through behaviour:
//!    a body that repeats `S/B` times per step computes something different
//!    from one that runs once. `ops_executed` is still measured and logged
//!    (`gen/mean_ops`, `gen/best_ops`) — it is the readout for whether the
//!    population learns to halt.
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

/// Default κ: bits-per-byte charged per e-fold of compute above `ref_compute`.
///
/// With `mem_coeff = 0.002`, `train_bytes = 4096` (`n_pred ≈ 86016`) and the
/// shipping `hard_ops_budget = 4.19e6`, the realised rent at κ=0.25 is
///
/// | genome `L` | compute / ref | rent (bpb) |
/// |-----------|---------------|------------|
/// | 512       | ≈ 1.02        | ≈ 0.176    |
/// | 16384     | ≈ 1.67        | ≈ 0.246    |
///
/// so the whole `n_min → n_max` length gradient is ~0.07 bpb. It was ~0.79 at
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
#[inline]
pub fn compute_granted(ops_budget: usize, genome_len: usize, n_pred: usize, mem_coeff: f64) -> f64 {
    let ops = ops_budget as f64;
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
/// | 4096 B  | −0.0413 ± 0.0095 | static emitter wins |
/// | 8192 B  | +0.0255 ± 0.0117 | learner wins |
/// | 16384 B | +0.0580 ± 0.0077 | learner wins |
/// | 65536 B | +0.0936 ± 0.0066 | learner wins |
///
/// So the term is not wrong — it is **window-dependent**, and the shipping
/// `train_bytes = 4096` is the one setting on the wrong side of the crossover.
/// Charging it there would rank the constant emitter above every organism worth
/// having, which is the collapse it was added to prevent. (Window-*specific*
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
/// `hard_ops_budget` by the same factor at the same time: it is a per-life
/// total, so a longer life at a fixed budget shrinks each step's share
/// proportionally, and at 65536 the share falls to ~64 units — one perfectly
/// aligned `BlockMac` and nothing else. Scaling both together leaves this
/// module's compute rent exactly invariant; see
/// `scaling_the_window_and_the_ops_budget_together_leaves_rent_untouched`.
///
/// Note what caps the prize either way. Every predictor here is a product of 21
/// independent Bernoullis over a codepoint's bit expansion, and the whole ladder
/// inside that head is worth ~0.11 bpb, near-flat in window size — see
/// [`crate::fitness::baseline::categorical_bpb`]. Description length can only
/// ever be a tiebreaker on a prize that small.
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
    pub genome_len: usize,
    pub n_pred: usize,
    /// Granted work units (see [`compute_granted`]) — what rent is charged on.
    /// Constant in `ops_executed` by construction, so it ranks only on length.
    pub compute: f64,
    /// Scalar used for ranking (lower better): `bpb + compute rent`.
    pub score: f64,
}

impl AgentScore {
    pub fn from_parts(
        bpb: f64,
        ops_executed: usize,
        genome_len: usize,
        n_pred: usize,
        mem_coeff: f64,
        hard_ops_budget: usize,
        kappa: f64,
        bpb_marg: f64,
    ) -> Self {
        let compute = compute_granted(hard_ops_budget, genome_len, n_pred, mem_coeff);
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
        assert_eq!(CellRole::PortWidth.bits(n, steps), 3.0);
        // A fitted magnitude resolves to 1/sqrt(steps) — one observation per
        // prediction step, *not* one per scored soft-bit. Charging `n_cp*21`
        // here would inflate every fitted cell by 0.5*log2(21) = 2.2 bits.
        let v = CellRole::Value.bits(n, steps);
        assert!((v - 6.0).abs() < 0.01, "{v}");
        assert!(
            (v - CellRole::Value.bits(n, steps * crate::config::CP_BITS)).abs() > 2.0,
            "the sample-size choice must be consequential, or the test is vacuous"
        );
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
        let (b, n_pred) = (4_194_304usize, 86_016usize);
        for mem_coeff in [0.25, crate::config::Config::DEFAULT_MEM_COEFF] {
            for l in [512usize, 16_384] {
                let mk = |ops| {
                    AgentScore::from_parts(5.9, ops, l, n_pred, mem_coeff, b, DEFAULT_KAPPA, 5.8)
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
    #[test]
    fn a_working_learner_outranks_a_shorter_idler() {
        let cfg = crate::config::Config::default();
        let (b, n_pred) = (4_194_304usize, 85_911usize);
        let sc = |bpb, l| {
            AgentScore::from_parts(
                bpb,
                0,
                l,
                n_pred,
                cfg.mem_coeff,
                b,
                cfg.efficiency_kappa,
                0.0,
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
        let (b, n_pred) = (4_194_304usize, 86_016usize);
        let rent = |l: usize| {
            AgentScore::from_parts(
                0.0,
                0,
                l,
                n_pred,
                cfg.mem_coeff,
                b,
                cfg.efficiency_kappa,
                0.0,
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
    /// is the one doing real work (~0.79 bpb across the `n_min..n_max` band).
    #[test]
    fn length_pressure_survives() {
        let (b, n_pred) = (4_194_304usize, 86_016usize);
        let mk = |l| AgentScore::from_parts(5.9, 0, l, n_pred, 0.25, b, DEFAULT_KAPPA, 5.8).score;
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
            AgentScore::from_parts(bpb, 1000, 512, 1000, 0.25, 1_000_000, DEFAULT_KAPPA, marg)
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
        let (l, mem, kappa) = (2048usize, 0.002f64, DEFAULT_KAPPA);
        // `n_pred` is **soft-bits**, not codepoints: `fitness::bpb` passes
        // `n_cp * CP_BITS`. Using the codepoint count here would understate the
        // mem term 21×, and with it the size of the trap this test exists to
        // demonstrate.
        let n_pred = |bytes: usize| (bytes - bytes / 512) * crate::config::CP_BITS;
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
