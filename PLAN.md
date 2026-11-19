c# bitlearn — Plan

Evolutionary discovery of **novel learning systems** that acquire useful predictive
knowledge from experience. Raw-text compression is the experimental environment,
not the whole scientific objective. Successful inherited mechanisms should be
recoverable, studied causally, and eventually tested for transfer into conventional
optimizers and neural networks. The long-term capability target is 1 bpb; no
current result establishes that this target is attainable.

## Governing research objective

This section supersedes substrate locks below for **discovery experiments**.
Historical VM measurements retain their original semantics and labels.

The organism must discover its own learning computation through mutation and
selection. We do not install a gradient optimizer, pretrained weights, a recurrent
neural architecture, a context estimator, or a task-solving seed and then credit
evolution for inventing it. The initial outer mutation/selection process may be
supplied; evolving that process is a later question, not another simultaneous
bootstrap requirement.

The scalar instruction tape, instruction set, representation and resource
allocation are **hypotheses, not scientific requirements**. General arithmetic,
state persistence, conditional interaction and reproduction are permissible
physics. A synchronous state update is an explicit substrate prior, not evidence
that an organism invented recurrence; a useful learned update procedure must still
be constructed and demonstrated. Alternatives must disclose their priors rather
than claim to be architecture-free.

Success requires three distinct forms of evidence:

1. **Acquisition:** observations change internal state in a way that improves
   subsequent prediction beyond a fixed innate response. Compare matched query
   continuations after informative versus uninformative experience, and test
   whether the benefit survives removing immediate-input shortcuts.
2. **Generality:** freeze the inherited mechanism and test it on new data or
   conditions. Development guides research; a genuinely untouched final source
   is reserved for a frozen claim. Synthetic diagnostics are not text bpb.
3. **Cumulative invention:** real descendants preserve useful computation and
   improve or extend it. Ancestry, more activity, larger genomes, sensitivity to
   history and lower aggregate loss are not sufficient by themselves.

Before substantial search, identify an accessible first foothold, plausible
heritable intermediate constructions, ways to reuse/extend existing computation,
and enough evolutionary throughput to test the hypothesis. Universality or a
hand-built competent organism does not establish discoverability. More freedom
alone does not make useful invention probable.

The motivation is that human-designed learners restrict the search space; it is
**not** an established claim that evolution will outperform them. A useful
discovery must eventually survive mechanistic ablation and transfer experiments.
Report predictive bpb separately from inherited-model coding cost and compute.
Do not label a fixed predictor's small improvement as learning-algorithm discovery.

Keep current bounded-job limits unless explicitly changed. A short failed run is
not an impossibility result, and a promising run merits an evidence-backed request
for more evolutionary depth rather than automatic culling or unbounded scaling.

### Discovery-to-transfer gates

1. **Find an evolvable computational medium.** Measure signal propagation,
   affordable stateful construction and inherited changes under actual search.
   Compare one causal substrate choice at a time using matched fresh populations.
   Do not confuse a richer initial predictor with faster cumulative invention.
2. **Establish acquired competence.** Freeze an evolved mechanism; compare the
   same query after useful and irrelevant experience. Separate immediate context,
   persistent acquired state and within-query adaptation. A null long-prefix
   effect does not rule out a fast learner. Replicate useful behavior on new
   conditions before increasing the experiment's claim.
3. **Extract the mechanism.** Trace its state transitions, find the state carrying
   acquired knowledge, and ablate or replace the suspected update computation.
   Determine what evolution invented versus what the substrate supplied.
   Rediscovering a known estimator is a foothold, not a novel optimizer result.
4. **Test cumulative extension.** Descendants must retain the acquired capability
   while extending its useful range, efficiency or composition. Raise scale or
   evolutionary depth in response to measured progress, not ancestry alone.
5. **Attempt transfer to human-designed learners.** Only after identifying an
   actual learning mechanism, test its update rule or architectural principle in
   conventional neural systems against appropriate matched baselines. Supplying
   those systems at this downstream stage is a transfer experiment, not a
   substitute for the discovery process. Compression progress and optimizer
   novelty remain separate claims.

## Soft universal computer (current emergent core)

`src/softcpu/` is the current core and supersedes substrate work below as
the active direction. One system: a population of programs on a
differentiable (soft) universal computer — registers, RAM, generic ALU
ops, computed/indirect addressing, soft control flow, I/O ports — living
next-bit-prediction lives on a raw byte stream, selected
**per segment** (`segment_parent_weights`: every segment ranks the
population and spends an equal share of the reproductive budget, so a
specialist scalar fitness would erase survives; pinned by test). No
layers, gradients, optimizer, estimator, curriculum, or seed organism is
supplied; neural networks and optimizers are things a program here can
*be*, not components. Computed addressing + loops make symmetric
computation (one instruction block indexed over RAM = weight sharing)
expressible without imposing symmetry; the machine's physics is
permutation-symmetric in registers/cells and genomes break it.
Constructive witnesses (`tests/softcpu.rs`, diagnostics only) pin
counting/integration, jump loops, one-instruction-any-cell addressing,
and lag-1 prediction. The CUDA kernel (`kernels/softcpu.cu`,
`src/softcpu/cuda.rs`) runs one warp per genome with the decoded program
and full machine state resident in shared memory for the whole life;
it implements the identical machine, nothing more. Parity
(`tests/softcpu_cuda.rs`, mlq job 15373): crisp constructed programs
agree with the CPU reference to 1e-6 over 1024-byte lives; random soft
programs agree tightly on 2-byte lives and diverge up to 2.2% on
256-byte lives, traced to predictions crossing zero at the clamped
log-loss cliff (f32 chaos, not semantics). Throughput: **1.41 s/gen at
pop 8192** (4×256 B segments), about 100× the CPU reference per genome
(2.2 s/gen at pop 128). First scaled run (600 gens, pop 8192, σ=0.05 on
every parameter; artifacts `runs/softcpu_v2_s600_*` in the worktree):
mean bpb 8.64 → 7.49 around gen 67, then **degraded to 9.83 by gen 599**
while best stayed ~7.7–7.9 — mutational load at the shipped σ outruns
selection at this scale. The saved final best reads life bpb 7.857 with
byte-shuffled 7.863 and informative-vs-neutral/opposite prefix suffix
gaps of +0.009/+0.000 — no conditioning and no in-life acquisition yet.
The measured next knob is mutation dose (σ and/or per-birth sparsity),
not new mechanism.

**Ablation ladder (cumulative, mlq job 15447, pop 8192; TensorBoard in
the main repo `runs/abl_a*/tb`, live via a per-generation observer):**
inspection of the soft-PC champion showed a fully diffused PC (top
weight 0.07 ≈ uniform), so the ladder was hard-PC → sparse mutation →
microsteps → life length. **A1 hard-PC alone: diagnosed best 7.857 →
6.443 bpb** and 0.72 s/gen (inactive slots skip work). Its trace
(`runs/abl_a1/report.md` in the main repo) shows PC mass exactly 1/16
per slot — a fallthrough round-robin whose phase against bit position
*is* the byte clock (mean prediction by position 0.13/0.74/0.87/0.38…
vs actual 0.04/0.78/0.94/0.28…; prediction sd 0.25 vs the soft-PC
champion's 0.06). Discrete fetch made the first rung reachable; it is
still a clock (prefix gaps ~0). A2 sparse mutation (rate 0.01, σ 0.3)
reached 6.667 at equal generations — slower search, no stability win
visible at 300 gens. A3 (16 microsteps, 100 gens) 7.850 and A4 (4 KiB
lives, 30 gens) 7.905 are generation-starved, not comparable endpoints.
Hard-PC also exposed an addressing-kernel underflow (far addresses →
0/0); the kernel is now nearest-cell stabilized in both backends
(identical distribution), with hard-mode parity pinned by a crisp
jumping-program test. Next in sequence: variable program length
(duplication/deletion) on the hard-PC machine, longer A1-class runs.

**V2 (implemented and run, mlq job 15539):** variable program length
(capacity 256, founders 16) with *relative* soft jump offsets
(position-independent under duplication), tandem dup/del operators,
sparse mutation calibrated by `examples/softcpu_dose.rs` (σ 0.1 @ rate
0.05 chosen; rate 1.0 was the destructive outlier), finite-support
addressing, and a thread-per-genome CUDA kernel with a register-resident
hard-fetch fast path (warp-per-genome measured slower, 104 vs 88 s/gen,
kept for parity only). Run config: pop 2048, 200 gens, 16 microsteps,
16×1 KiB-segment lives, 5.38 s/gen. **Result: diagnosed best 7.835 —
worse than A1's 6.443 — with no clock** (flat prediction by bit
position) and no growth (mean program length 16.0 → 15.97, max 16.09).
Leading hypothesis, from the trace: 16 microsteps against a 16-slot
founder program phase-locks fallthrough to the same slot every bit,
removing the free position clock A1 exploited (4 microsteps, phase
period 4 bits); sparser mutation, smaller population, and fewer
generations confound the comparison. The clean next experiment is the
A1 configuration with only the v2 heredity added (4 microsteps,
pop 8192), isolating variable length; artifacts and live TensorBoard in
the main repo `runs/softcpu_v2/`.

**V3 arms (mlq 15606/15607, all pop 8192, hard PC, 4 microsteps):**
reproduce-A1 on v2 semantics 6.564 (relative jumps/windowed addressing
near-neutral vs A1's 6.443); +growth 6.688 with length refused (~16.0);
fetch-restart+growth 7.940 (champion *shrank* to 4 slots). Long arms
(3000 gens): **L1 rate-1: 5.500**, **L2 sparse: 5.484**, L3 restart:
7.552. L2 trails until ~gen 2000 then catches up. **Red-team +
decisive checkpoint experiment** (`examples/softcpu_checkpoint_eval.rs`,
TensorBoard text/scalars in main-repo `runs/checkpoint_eval/tb`):
on genuinely unexposed windows (offsets ≥20 MB; the old diagnosis
window at 1 MB was inside the training cursor) the champions are
**tied** (L1 6.025 vs L2 6.028) — the 0.016 diagnosed edge was
snapshot/window noise. Block-shuffle controls: L2's shuffle gap
(0.82) mostly survives 1024-byte blocks and is mostly destroyed at
8-byte blocks (residual 0.117) — local (<8 B) cross-byte dependence,
growing over checkpoints (0.02→0.82), where L1 has ~none. But L2's
champion is catastrophically fragile (median mutant child +10 bpb at
dense dose; L1's +0.011), so "sparse preserves assemblies" is at best
half the story: sparse also lets brittle configurations persist.
Corrections adopted: independent **trials** per candidate (state reset
per life; CPU/CUDA parity incl. trials) to isolate selection SNR from
life length; heritability logging (Spearman parent–offspring rank
correlation + same-window parent rescore expressed fraction, in
TensorBoard); microstep arm uses 6 (byte-aligned phase) not 8.
V4 arms (evidence-trials×4, microsteps-6; L2 recipe, 3000 gens) are
queued as mlq job 15660 at the time of writing.

**V4 outcome (cut short at user direction; matched-generation reads,
one seed).** The first submissions were killed by a 15 m mlq limit that
replaced the submitted limit while queued (evidence gen 920, micro6
gen 2440). Population checkpoint/resume was implemented in response
(`PopulationCheckpoint`, exact-replay pinned in `tests/softcpu.rs`
incl. cursor wrap, JSON round-trip, dup/del, chained resume, and
config-drift rejection; red-team fixes: TB restart step, embedded
config validation, fsynced writes, and an `expressed_frac` denominator
bug off by exactly `trials`). Resubmitted arms (mlq 15704/15705,
parity gate 15703 passed) were **cancelled at gen 2400/3000 (evidence)
and before start (micro6 rerun)** because the run had gone on too
long; the micro6 numbers below are from the original killed attempt's
checkpoints. Unexposed-window checkpoint evaluation (8×8 KiB @20 MB+,
`runs/checkpoint_eval_ev2`, `runs/checkpoint_eval_m6partial`,
`runs/checkpoint_eval_matched2000`):

| checkpoint | real bpb | shuffle gap |
|---|---|---|
| evidence×4 g1000 | 6.547 | +0.031 |
| evidence×4 g2000 | 6.143 | +0.020 |
| evidence×4 g2250 | 6.194 | +0.031 |
| L2 g1000 | 6.753 | +0.144 |
| L2 g2000 | 6.134 | +0.166 |
| L2 final | 6.028 | +0.821 |
| micro6 g1000 | 6.123 | +0.938 |
| micro6 g2000 | 5.880 | +0.035 |
| L1 g2000 | 6.072 | +0.009 |

Reads: **evidence×4 is a negative** — tied with L2 at gen 2000 on real
bpb with almost no cross-byte dependence (gap 0.02 vs L2's 0.17), so
selection-window SNR was not the binding constraint at this horizon.
Evidence-arm heritability (tail-200 means): rank corr 0.406, expressed
1.000 (4-window scoring resolves every sampled birth), median
offspring delta +0.0099 bpb. **Microsteps-6 is the live direction**:
ahead of L2 at both matched checkpoints and below L2's final by
gen 2000 (5.880 vs 6.028), though its gen-2000 per-gen champion is
locally clock-like on prefix controls (all diagnose gaps 0.0000; the
strong dependence sits at gen 1000). No organism yet shows useful
in-life acquisition (informative−neutral prefix gap 0.0000 for both
champions). Next, if resumed: micro6 duration extension via the new
population checkpoints — now cheap to stop/restart — and multi-seed
confirmation before any heredity claim. Transcripts:
`runs/v4_transcripts/tb` (`ev2_g2250`, `m6_g2000`).

**V5/V6 follow-ups (same stationary world, still no acquisition).**
V5 resumed the micro6 lineage to gen ~2250 (`runs/v5_m6_*`); V6 tested
fetch-restart + duplication at pop 1024 (`runs/v6_online_*`, best
diagnosed 6.1011, prefix gaps +0.0098/+0.1441 — still a static
predictor). Root cause, stated once: on stationary text, fitness
rewards *being* a good predictor, not *learning*; a fitted clock is
always the shorter path, so more generations of the same world only
polish it.

**V7: per-life byte relabeling (implemented and run; acquisition
still not found).** Each
independent life in `softcpu::evolve` is relabeled by a fresh byte
permutation (`--life-relabel`; `relabeled_window`/`life_permutation`,
host-side so CPU/CUDA parity needs no kernel change; the permutation
is a deterministic function of (seed, generation, trial), embedded in
population checkpoints and asserted on resume). Relabeling preserves
sequence structure up to isomorphism while destroying byte identity:
fitted predictors cannot transfer across lives, only state acquired
within the life pays. This is the boolean arm's disclosed environment
prior (`substrate::byte_permutation`) applied to the soft computer —
no architecture, estimator, or seed is supplied. Decisive probe
(`examples/softcpu_relabel_probe.rs`, 8 windows @20 MB+, current
semantics): the v6 fitted champion reads 6.398 plain vs **12.176
relabeled** at its native 1 KiB life (worse than the 8.000 constant —
fitted predictions anti-transfer), while a constructed 5-bit context
learner (witness only) reads 7.714 plain vs **7.647 relabeled** —
the ranking flips by ~4.5 bpb. Caveat recorded: the v4/v5 champion
files no longer reproduce their logged bpb under current decode
semantics (46.1 plain in the same probe), so stale checkpoints are
not used as controls; v6 (newer) reproduces. Recipe A/Bs against V5
(microsteps 6, pop 8192, σ 0.1 @ rate 0.05) with relabel as the only
change. Success is the prefix gap leaving 0.0000 (informative ≺
neutral suffix), not headline bpb; plain-text bpb remains the
transfer readout.

Outcome (job 18094, 3000 gens, 0.29 s/gen; parity gate job 18093
5/5 after fixing two CUDA drift bugs — a dead warp-kernel load and
a missing RAM-scratch launch argument in `src/softcpu/cuda.rs`):
the environment flip worked mechanically — the final champion is
permutation-invariant (probe plain 7.883 vs relabeled 7.929 at
1 KiB lives, vs the stationary champion's 6.398 → 12.176 collapse),
so the fitted clock is gone. But it is a near-constant predictor:
final diagnose 7.8119 bpb, shuffle gap +0.009, prefix gap
**+0.0094** (gen-250 transiently +0.0532, gen-1000 back to
+0.0001), and on unexposed windows it still trails the constructed
context learner (7.929 vs 7.647 relabeled). Training best never
converged (7.5–7.9 lottery, final 7.7318; mean 8.49). Read: removing
the static attractor installed a constant attractor; the 4-instruction
context learner's ~0.28 bpb foothold was not assembled at this dose
in 3000 generations. Next lever is reachability of the learner
assembly (heritability/dose around constructed-learner neighbourhoods
as diagnostics, program-length/microstep alignment), not more
generations of the same run.

**V8 outcome (job 18109, dense dose A/B, 3000 gens, 0.28 s/gen):**
negative. The final champion reads diagnose 7.7237 bpb with
shuffle gap +0.010 and prefix gap **+0.0000**; on unexposed windows
it is *worse* relabeled than plain (8.6142 vs 7.8040 at 1 KiB
lives), so it did not even retain v7's permutation invariance,
and it trails the constructed learner (7.6472 relabeled) by
~0.97 bpb. Dense dose improved only the population mean (final
8.1701 vs v7's 8.4932) without assembling the learner. Together
with the reachability diagnosis — no partial assembly pays,
founders pinned at 8.0000, life length flat — the binding
constraint is the simultaneous-assembly valley itself: four
coordinated discrete choices (store/shift/append/load with shut
jump gates) must coincide before any of them is rewarded, and
neither sparse rerouting nor dense drift crossed it in 3000
generations at pop 8192. Do not rerun this recipe family hoping
for more time; the next change must alter the assembly problem
(neutral scaffolding that carries silent components, or a
selection signal that credits suffix adaptation separately),
and it needs its own justification before another run.

**Learner-reachability diagnosis (`examples/softcpu_learner_reach.rs`,
relabeled unexposed windows, current semantics).** Partial assemblies
pay *nothing*: constant 8.0000, unigram 8.3627, and every single-op
ablation of the constructed context learner (store/shift/append/load
removed) reads 8.0000–8.3419, while the full learner reads 7.6472
(rate 0.5) and 7.4279 (rate 0.1). Founders sit on the constant plateau
(median exactly 8.0000, best of 128 founders 7.9998). The learner
advantage does *not* grow with life length (gap vs constant: 0.3528
at 1 KiB, 0.3067 at 8 KiB), so longer lives are not the lever. Dose
neighbourhoods (128 children): the shipping sparse dose
(σ 0.1 @ rate 0.05) breaks the assembly — median Δ +0.1998, q90
+5.1245, expressed 0.539 (sparse `mutated` ignores the rate value;
only σ and the discrete event count matter). Dense small steps
(σ 0.05 @ rate 1.0) preserve it — median Δ −0.0038, q90 +0.0538,
expressed 1.000 — because the constructed learner's ±20 logit
margins are far beyond dense reach, while evolved margins are
~0.5–2 and drift across argmax boundaries gradually. Weight
sensitivity (+1.0 per scalar): routing logits are inert at crisp
margins; load-bearing scalars are store `imm` (+0.89) and
`jump_coef` of the shift/append slots (+11.1/+7.2 — gates must stay
shut for fallthrough order). Follow-up A/B (V8): v7 recipe with
dense dose σ 0.05 @ rate 1.0 as the only change.

## Boolean feedback substrate

This is the current `substrate` model, **`boolean-feedback-v1`**. It replaces
particle fields with an evolvable digital program and writable bit memory.
The governing objective above is unchanged: evolution must invent useful
learning computation, not tune a supplied learner. This cutover launches
**no evolution experiment** and makes no evolved-learning claim.

### Representation and disclosed priors

`Layout { gates, state_bits, prediction_bits }` fixes a run's resource budget.
Defaults are 256 gates, 128 writable memory bits and 16 prediction bits.
There must be at least one gate and memory bit; prediction precision `B` is
**1 through 31**. Addressing must fit `u32`. The inherited `Genome` contains:

- Exactly `gates` three-input truth-table gates, each with three source-wire
  indices and an eight-bit table.
- Exactly `state_bits` binary birth-memory values and next-state source routes.
- `B` prediction source routes, LSB first, and the initial prediction code.

Wire numbering is old memory first, then `2*B+6` feedback ports, then gates.
Gate `i` can read only wires strictly before itself: old memory, ports or
earlier gates. For input bits `a,b,c`, the gate output is table bit
`a | (b << 1) | (c << 2)`. Repeated source wires and arbitrary truth tables
are allowed. Memory writes and prediction routes may read any wire.

The harness supplies digital bits, NAND-capable truth tables, directed
connections, topological execution, synchronous writable memory, the prediction
encoding, causal feedback ports, finite resource budgets, fresh-life resets,
random founders, mutation and outer selection. These are substantive
**digital-program priors**, not an architecture-free physical substrate.
It supplies no neural layers, optimizer, gradients, context estimator, fitted
readout, task-solving seed or built-in rule that turns residual into learning.

Random founders use valid corpus-blind source selection, random truth tables,
binary initial memory, output/memory routing and initial prediction. The
constructed diagnostic circuits below never enter founder initialization.
Each birth applies `--mutation-events` events (default 8): uniformly choose
connection rerouting, a truth-table-bit flip, birth-memory-bit flip,
memory-route rerouting, output rerouting or initial-prediction-bit flip.
Eligible positions and sources are uniform; a reroute may select its existing
source. Acquired terminal memory is not inherited.

### Exact causal timing and port encoding

A state is writable bits plus an unsigned code `q`, decoded as
`p = (q + 0.5) / 2^B`. Midpoint encoding gives finite support without an
extra clipping rule. An initial code is inherited directly, before any reveal.
Raw-byte processing is MSB first. Every bit performs precisely:

1. Score the current prediction against the score target.
2. Reveal the **input**, with feedback derived from the very same prediction.
3. Evaluate the entire gate DAG using old memory plus those ports.
4. Gather all next-memory bits and next prediction; commit simultaneously.

No gate can observe partially written memory. Gate depth is program-dependent
combinational work, not a user-chosen number of microticks. Every score call is
a fresh life from `Genome::initial`; captured terminal state is **after the
final reveal**, even when only a suffix contributes to loss.

Port offsets are relative to `state_bits`; ranges below are half-open:

| Offset | Meaning |
|---|---|
| 0 | ZERO |
| 1 | ONE |
| 2 | VALID |
| 3 | Revealed INPUT / OUTCOME |
| `4..4+B` | Current prediction code, LSB first |
| `4+B..2*B+6` | Signed residual numerator, B+2 bits, LSB first |

For valid feedback the residual numerator is exactly
`r = input * 2^(B+1) - (2*q+1)`, in B+2-bit two's complement.
Thus `r / 2^(B+1) = input - p`; at B=31 the residual needs **33 bits**,
even though the prediction itself fits `u32`. Encoding is exact, not a
floating-point residual approximation. With invalid/neutral feedback every
port is zero except ONE: no input, validity, prediction or error information
is exposed. Retained memory can still carry earlier information.

The score target never enters ports. Replacing targets with independently
chosen bytes changes loss but not the trajectory. Causal comparisons may
replace input while retaining fixed targets; residual must then use the
replacement input and each condition's own current prediction, not the target
or another condition's prediction.

### Constructive expressivity, not evolutionary discovery

Table `0x77` is NAND of the first two sources, independent of the third.
NAND compositions construct NOT, AND, OR and XOR; every finite Boolean
function can be represented by a finite circuit (for example a disjunction of
minterms). Consequently, as gate count and depth scale, the representation
can realize arbitrary finite maps from encoded memory/feedback to encoded
next memory/prediction. Multiple output bits are just multiple routes;
writable memory provides finite-state transitions. This statement is about
the **family**, not every fixed-size layout, practical circuit size, or a
probable evolutionary path to those circuits.

For a continuous function on a compact domain, uniform continuity allows
sufficiently fine finite input quantization, followed by a finite lookup map
and output quantization. A scalable Boolean circuit family can implement that
map. Input encoding resolution, memory, gate count, depth and output precision
may all need to grow; naive lookup constructions can be exponentially large.
The shipped probability decoder has only 1..31 bits and a midpoint grid with
spacing `2^-B`: a **fixed configuration and fixed maximum precision cannot
promise arbitrary accuracy**, endpoints exactly zero/one, or arbitrary real
computation. The online scalar prediction ports do not magically provide
arbitrary multivariate inputs; those must be encoded into available memory
and revealed-bit history with adequate latency and resources.

`proof_report` checks explicit NAND/NOT/AND/OR/XOR truth tables, retained and
simultaneously updated memory, exact signed feedback at precision boundaries,
and a **constructed four-gate error-driven counter**. The counter increments
or decrements a two-bit stored prediction in the residual-sign direction,
saturates at endpoints, retains acquired state when VALID is zero, and moves
only one step after a contrary reveal. Its improved matched-query prediction
and persistence demonstrate a representable acquisition procedure, **not**
that evolution invented it. A runtime residual is supplied feedback; the
counter's gates and update algorithm are supplied only inside this diagnostic.

Core fixtures also construct all 65,536 four-input Boolean functions using
Shannon decomposition into three gates. CUDA diagnostics independently execute
the logic witnesses and the counter through `Engine::transition`, exporting
their actual before/after states. No construction is used as a founder,
mutation template, default predictor, optimization rule or production fallback.

### CUDA execution, accounting and evidence

Production inference is CUDA-only; CPU reference execution is the correctness
oracle and finite-construction checker. Gate dependency levels preserve the
topological semantics while allowing independent gates to execute together.
Every gate remains part of the computational budget, even when a route ignores
its result. `gate_evaluations = bytes * 8 * layout.gates` per genome.
Feedback construction, memory/output routing, transfers, graph scheduling,
reproduction and persistence are additional work. Gate evaluations are not
FLOPs, lattice site updates or a complete cost model.

The default population 128, eight 256-byte training lives and a 2048-byte
calibration life imply **1,073,741,824 gate evaluations per generation**.
This arithmetic does not establish wall throughput, evolutionary accessibility
or equivalence to any retired model with the same numeric work counter.
No old lattice benchmark is carried forward as a Boolean benchmark.

**Implementation verification (exclusive mlq job 6833, max-parallel-runs 1):**
`cargo test --release` passed 322 tests with 52 intentionally ignored; explicitly
running the substrate CUDA/CLI fixtures passed another 10. Shared/global device
states and prediction codes matched the CPU oracle exactly, including 31-bit
predictions/33-bit residuals, arbitrary truth tables, deep DAGs, simultaneous
memory commits, target isolation, cache invalidation and deterministic replay.
Real CUDA diagnostics execute both logic constructions and the persistent
error-driven counter. Browser validation exercised playback, final-gate
inspection, prefix/suffix conditions and exact 33-bit feedback at desktop and
narrow widths, with no page errors or external requests.

`examples/substrate_bench.rs` measured **55.39 ms median** over five complete
training-evaluation workloads on the RTX 5090 (53.55–56.90 ms): 128 random
programs, 256 gates, 128 memory bits, 16 prediction bits, eight fresh 256-byte
lives, **536,870,912 gate evaluations**. Timing includes schedule construction,
program uploads, fused lives and loss downloads; excludes random founder
generation, CUDA initialization, development evaluation, births and persistence.
Each repetition uses a different unselected population. This is throughput for
that random-program workload, not a generation-time or learning benchmark;
program-dependent depth also affects runtime. Evidence, 16/31-bit HTML viewers
and screenshots live in `runs/boolean_feedback_verification/`.

Every candidate receives equal complete training windows (`--trials`) before
reproduction. Rank selection is tie-averaged linear rank plus 5% uniform
exploration, without elites. Development evaluates the entire explicitly
supplied file and selects the export champion; it is calibration, not an
untouched test set. Without development the export is the current training
cohort winner; historical minima across rotating cohorts are incomparable.
Sources, checkpoint replay and ancestry remain isolated and auditable.

Predictive bpb is total Bernoulli log loss divided by scored **bytes**; a fair
coin is 8 bpb. It excludes inherited-description coding cost and compute rent.
Keep text-corpus bpb, synthetic diagnostic bpb and historical native-VM
accounting separate. Do not merge them into one performance/learning axis.

### Measured reachability and the relabeled-life environment

`examples/boolean_reach.rs` (CPU reference scorer, production mutation
event via `substrate::apply_mutation_event`) measures the first evolved
champion and the local geometry around it. Run `boolean-feedback-v1`
(pop 128, 8×256 B trials, dose 8, 3042 gens) exported dev bpb 6.4208 on a
2048 B development file. On a disjoint 32 KiB confirm window the champion
reads **6.4560** — it generalizes as a predictor — but byte-shuffled text
reads 6.4513, byte-*permuted* 4 KiB lives read **12.3660**, and suffix loss
after an opposite (complemented-input) prefix differs from an informative
prefix by **exactly 0.0000** over 8 windows (neutral +0.0091). The champion
never reads its input: it is the byte-position clock family again
(analytic per-position constant 5.9830, single constant 7.9459, fitted
order-0 byte tree 4.9928 on the same confirm window), rediscovered in a
third substrate. Local geometry is not the VM's flat desert — dose-1
neighbours of the champion are 56.6% expressed, 28.5% improving, median
Δ 0 — but the shipped **dose 8 is destructive around fit genomes**
(median Δ **+1.5135**, 100% expressed), while helping around random
founders. A greedy (1+32) climb on one fixed 2 KiB window reaches 7.3127
in-window and **10.0893** on the disjoint confirm window: at shipped
evidence sizes, confident (16-bit) predictions make window-chasing
anti-generalizing, which rotating paired windows only partly tame.

The environment arm that follows from this is **`--life-relabel`**
(`substrate::byte_permutation` / `relabel_bytes`, wired in
`runner::life_bytes`): every life's byte alphabet is permuted by a fresh
uniform permutation, identical for all candidates in a trial,
deterministic in (seed, train cursor) for training and (seed, chunk
index) for development so resumes replay and champion comparisons stay
paired. Frozen `substrate-eval` never relabels — it is the plain-text
transfer readout (identity is just another permutation). Relabeling
preserves all byte-sequence statistics up to isomorphism, so it is an
environment prior disclosed as such: it destroys every *fitted* static
solution while leaving the learnable structure intact. Analytic signal
(same confirm windows, harness arithmetic): static per-position reads
**13.20–13.32** under relabeling at 256 B–4 KiB lives, online per-position
KT 7.68–7.76, and an online order-0 byte-tree KT reset per life
**5.41 @256 B / 4.86 @4 KiB** — the attainable prize is large at shipped
life lengths. Pre-registered caveats (independent red-team, checked):
(i) the full byte tree needs 255 node estimators and does not fit the
default 128 writable state bits — the reachable rung at the shipped
layout is an *adaptive clock* near 7.7, and finishing there is the clock
plateau one level up, not general acquisition; state capacity, not window
length, is the binding constraint. (ii) Coin (8.0) is a deep safe optimum
under relabeling; coin-lock is a likely failure mode and is
indistinguishable from substrate incapacity without the controls in the
probe. (iii) Dose and environment are confounded at shipped defaults: a
partial tracker worth +0.03–0.1 bpb cannot survive dose-8 births with
median cost 1.51. (iv) Champion quality in relabel arms must be reported
on fresh-seed permutations over ≥64 KiB, never the fixed 2 KiB development
lives used for selection. Experiment order: **(1)** dose 1 vs 8 A/B on the
plain arm; **(2)** a constructed positional-tracker genome (diagnostic
only, like the 4-gate counter) scored under relabeling plus its mutant
neighbourhood — if the constructed tracker is not heritable at dose 1, no
environment finds it; **(3)** the relabel arm factorially with dose, with
an unscored acquisition prefix (`ScoreRequest::score_start_bit` exists;
the runner currently scores from bit 0) as the next environment variable
if coin-lock appears. No relabel evolution result exists yet; the wiring
is verified by unit/CLI tests only.

### Frozen causal diagnostics and standalone trace

`substrate-diagnose` accepts an integrity-checked champion or independently
samples a random founder. `--data` supplies raw diagnostic bytes; without it,
the report clearly labels a deterministic synthetic pattern. For each fresh
window, three copies of the same frozen genome and inherited state receive:

- Informative prefix: actual revealed input and self-consistent feedback.
- Neutral prefix: only ONE, all other ports zero.
- Opposite prefix: complemented input and self-consistent feedback.

All then receive identical suffix inputs, targets and transition counts.
Only suffix losses are compared. Complete terminal states and paired deltas
expose useful history dependence, but sensitivity or a positive delta alone
does not establish acquisition, generalization or a discovered update algorithm.
Trace capture covers every transition through `--trace-bits` of the first
window (default 512, matching the default 64-byte window); metric rows cover
all requested windows (default 8). Smaller windows need smaller trace limits.

**Trace schema 5** contains complete layout, genome, gate sources/truth tables,
birth state, per-condition before/after memory and prediction codes, input,
validity, exact feedback, loss and gate inspection values. CUDA produces
all main trajectories and the separate construction trajectories. Host
combinational inspection reconstructs gate values from recorded old memory
and ports and checks routed results against CUDA; it is not a CPU production
inference fallback. The standalone HTML displays a gate dependency graph,
selectable inputs/truth tables, writable memory/routing, feedback bits and a
prediction/outcome/error/state-change timeline. It performs no transitions,
loads no external resources and blocks network requests with a content policy.
Existing output files are never overwritten.

```bash
mlq submit --name substrate-boolean-diagnostic --max-parallel-runs 1 \
  --time-limit 5m --cwd "$PWD" -- \
  target/release/bitlearn substrate-diagnose \
  --gates 256 --state-bits 128 --prediction-bits 16 --seed 1 \
  --window-bytes 64 --windows 8 --trace-bits 512 \
  --report /tmp/boolean-trace.json --html /tmp/boolean-viewer.html

mlq submit --name substrate-champion-diagnostic --max-parallel-runs 1 \
  --time-limit 5m --cwd "$PWD" -- \
  target/release/bitlearn substrate-diagnose \
  --checkpoint runs/substrate/best.json --data /absolute/path/probe.utf8 \
  --window-bytes 64 --windows 8 --trace-bits 512 \
  --report /tmp/champion-trace.json --html /tmp/champion-viewer.html
```

These diagnostics do not reproduce or mutate. Evolution/resume/evaluation
examples are in README; all GPU work, including verification, uses exclusive
`mlq --max-parallel-runs 1`. No benchmark, test pass or actual browser
verification is asserted here before integration validation.

Boolean checkpoints use **schema 4**, incompatible with particle/checkpoint
schemas. They retain genomes, layout, ancestry, source identities, immutable
configuration, implementation/PTX digest and journal commit offset/digest.
`latest.json` is authoritative and `best.json` is derived. Resume requires the
original implementation and isolated source copies. TensorBoard projects the
committed journal; gate work and birth-bit variance replace retired site-work
and occupancy metrics. Old checkpoints require old binaries, not aliases.

### Retired lattice results

The soft-sphere model (`soft-sphere-lattice-gas-v5`, checkpoint schema 3,
trace schema 4), packed dimensional extension, scalar fields and BBM models
are **retired**. Their physical laws, probabilities, timing, mutations and work
units are not the Boolean program contract. Historical exports remain usable
with their own embedded viewers; historical checkpoints require their frozen
binaries. No lattice dimensions, particle channels, spatial-copy options or
microtick aliases remain in the current API.

For archival provenance only: gas jobs 6554–6557, 6560 and 6571 recorded
physical correctness, 70–89 ms generation-equivalent scoring and repeatable
geometry-sensitive mutation effects, not discovered learning. Packed jobs
6779/6780 extended the old model and measured layout/transport optimizations,
not Boolean-program performance. Their artifacts remain under
`runs/substrate_gas_probe/` and `runs/substrate_packed_verification/`.
The cancelled quartic run is not restarted. The sections below retain older
research history, not current design requirements or transferable bpb claims.

## Historical scalar field: design and implementation plan

**Retired historical record:** references to the “latest” design in this section
describe that experiment's time, not the current Boolean feedback model.

The latest design objective is **simple, uniform, chemistry-like interactions**,
not a catalogue of computational structures. No encoded gates, wires, routing
cases, cell types, threshold decoders or fitted prediction circuit. The BBM
universality construction below is historical evidence, not a requirement that
justifies keeping its hand-selected collision table.

### Abstract choice

The useful objective is retained, locally editable information and nonlinear
interaction per unit of evolutionary compute. Universality, conservation and
activity alone do not establish this. Averaging contracts distinctions;
restoration amplifies disturbances. A nontrivial polynomial map also cannot be
exactly the identity on an open neighborhood of local states, so insisting on
both globally polynomial dynamics and robust open-set inactivity is not a
neutral design constraint.

The first candidate used one complex scalar, onsite intensity-dependent
rotation and unitary neighbor exchange. A bounded GPU probe rejected it:
an isolated amplitude-4 pulse retained 93.96% of its norm within radius one
after 1024 ticks, but random Gaussian founders were chaotic, and mutation
effect signs transferred between independent text halves only 53.1% of the
time versus a 50.4% permutation null. A constructed capability did not make
useful, heritable material accessible to random founders.

Three simpler relaxing laws were compared on the same random fields and
64 fresh 256-byte training windows. A damped quartic double-well wave collapsed
to spatially uniform states. Competing short-range forces retained structure
with or without momentum. Removing momentum left **one real scalar per site**
and improved mutation-effect sign agreement to 95.3% versus a 49.7% null.
This selected the scalar law, not a computational architecture.

### Selected discrete physics

Let `Δ` be the nearest-neighbor periodic lattice Laplacian. Every site carries
one finite signed `f32` value `q`; no cells have different types or roles.
For dimension `d`, set `h = 1/(16d²)`. One synchronous step is:

1. `q ← R(q,h)` at every site, where `R(q,h)=q/√(1+hq²)`.
2. `lap ← Δq`.
3. `q ← R(q + h(−Δlap − 2lap),h)`.

`R` is the exact half-flow of cubic relaxation `q̇=−q³`. Large magnitudes use
the algebraically identical reciprocal expression to avoid overflow, not a
clamp, normalization or different interaction. The competing spatial forces
come from the bounded-below energy
`U = Σ[½(q+Δq)² + ¼q⁴ − ½q²]`.
The implementation is a **first-order discrete law**, not an exact PDE solver,
a second-order Strang scheme, or a guarantee of monotone energy at every step.
Its stiffest linear Euler multiplier is positive, `1/(2d)`, avoiding an
alternating checkerboard instability; stiff modes remain more damped than
in the continuous flow. Vacuum is fixed and the rule is odd under sign reversal.
Neither energy nor mass is conserved. Geometry, cubic relaxation, force
coefficients and numerical time scale are explicit physical priors.

Default `2d²` steps per bit give a reference duration `1/8` (32 steps in 4D).
There are no hand-selected collision tables, gates, wires, memory cells,
threshold decoders or task-specific update rules. No global optimum,
computational universality, or evolved learning is claimed.

### Boundary and inheritance

For the unweighted mean `m` at the fixed observation patch,
`p(bit=1)=ε+(1−2ε)·(1+m/√(1+m²))/2`, with `ε=1/65536`.
Prediction precedes input overwrite with `−1` or `+1`; neutral writes zero.
The symbols have equal squared amplitude, but neutral input changes forcing
power. Rotated-prefix controls preserve the source symbols and are stronger
than neutralization for attributing useful history dependence.

Founders are independent standard-normal scalars. Local mutations are 25%
standard-normal resets and 75% additive Gaussian perturbations; spatial copies
remain external inheritance operations. Nothing is fitted or seeded with an
algorithm. The state distribution and decoder changed alongside the law, so
old text results are not a law-only matched intervention.

### Execution and acceptance

1. Completed bounded GPU physical probes: jobs 6466 and 6479, each exclusive
   (`max-parallel-runs=1`, five-minute limit). Raw artifacts and probe sources
   are in `runs/substrate_field_probe` and `runs/substrate_relaxation_probe`.
   The selected scalar retained spatial variance 0.5823 after 1024 ticks.
   Its random-founder mean was 8.7448 bpb: stable material is not prediction.
   Sampled energy fell; no general discrete descent theorem follows.
2. Integrate a supported candidate into CPU correctness oracle and CUDA shared/
   global paths, then migrate checkpoint schema, diagnostics, viewer and work
   accounting. Remove the old model law rather than retain parallel semantics.
3. Run bounded evolution with live main TensorBoard logging. Attribute any gain
   against initial, shuffled and mean-field controls and altered experience.
4. Verify exact operation-order parity where feasible, numerical invariants,
   actual CLI/recovery behavior and the visible viewer. Report failures and
   scientific limits; do not call waves, stable patterns or lower bpb learning.

No global optimum or computational-universality claim is made for this field.
The choice minimizes explicitly supplied computational structure while exposing
testable physical ingredients; whether evolution can use them is experimental.

## Historical Boolean and soft BBM substrate (v1–v3)

**Retired historical record:** this earlier particle/graded-field experiment
shares neither the current Boolean-program API nor its performance accounting.

The independent `substrate` experiment removes supplied graph nodes, edge
weights, instruction decoders and learning rules. Its inherited object is an
initial scalar field. The boundary task and outer selection remain supplied.
This changes the hypothesis under study, not the accounting or interpretation
of historical native/collective runs.

### Fixed physics and universality argument

Let a 2×2 block have corner bits `[00,10,01,11]`, numbered least-significant bit
first. Its Boolean update is
`B = [0,8,4,3,2,5,9,7,1,6,10,11,12,13,14,15]`:
single particles move to the opposite corner, diagonally opposed pairs switch
diagonal, and all other blocks remain unchanged. This is precisely the BBM in
[Durand-Lose, “Back to the Universality of the Billiard Ball Model”,
§3 and Theorem 9](https://www.univ-orleans.fr/lifo/Members/Jerome.Durand-Lose/Recherche/Publications/2001_MVL-BBM.pdf).
The cited construction embeds two-counter automata, not merely one Boolean gate.

For soft blocks, v3 used the unique multiaffine extension `P` of `B`, with
update **`F(x) = P(x)`** and physics identity
`conservative-multiaffine-bbm-all-planes-v3`. There is no restoration or `restore()`
API. This is fixed polynomial physics on the real unit cube. CPU and CUDA use
the same ordered, unfused `f32` operations; no post-update normalization or
clipping changes the law.

Because every Boolean collision preserves particle count, multiaffine
interpolation gives `Σ Pᵢ(x) = Σ xᵢ` exactly in real arithmetic. Corner symmetry
also gives `P(q,q,q,q) = (q,q,q,q)` for every `q ∈ [0,1]`: the uniform mode is
neutral, not amplified. Autonomous partition updates therefore preserve total
mass; input overwrites do not. Finite-precision execution has rounding drift,
not an exact floating-point conservation guarantee.

The periodic lattice has even axis lengths and 2, 3 or 4 dimensions. Each
lexicographically ordered coordinate pair receives an even/even and then
odd/odd partition; all other coordinates index independent slices. A full
cycle therefore has 2, 6 or 12 partition phases.

To embed a Boolean xy BBM computation, copy its configuration identically along
every extra coordinate. A block involving one extra axis then contains
`[a,b,a,b]` or `[a,a,b,b]`. For Boolean `a,b`, it is empty, full, or an adjacent
pair, hence fixed. Blocks involving two extra axes are likewise fixed. The xy
phases perform the original BBM transition identically in every layer. Induction
gives exactly one 2D BBM cycle per higher-dimensional cycle. General fields that
are not replicated still interact along every axis. This proof does not require
a permanently disabled axis or a program-specific schedule.

Universality is the standard **unbounded-space** statement. A finite torus on
a finite-precision GPU has finite capacity; sufficiently large finite regions
can reproduce finite computations before wraparound matters. Replicated Boolean
layers are invariant; arbitrary replicated **soft** layers need not be.

### Stability, costs and unresolved accessibility

The removed double restoration `h(h(x))`, where `h(x) = 3x² − 2x³`, had
derivative `9/4` at `x = 1/2`. Because `P` fixes uniform inputs, this amplified
the neutral uniform mode by `9/4` per phase instead of preserving it. Restoration
drove graded values toward Boolean endpoints and destroyed otherwise available
analog storage. For example, `P(a,1,1,1) = (a,1,1,1)` for any graded `a`, whereas
the old law replaced it with `h(h(a))`. A mixed Boolean/graded lattice fixture
can retain independent analog values across complete all-plane cycles. It is a
conditional capability construction, never an evolutionary seed or proof of
discoverability.

The tradeoff is important: bare `P` does not provide analog-error contraction
around Boolean computation, and generic random soft fields homogenize rather
than preserving arbitrary spatial information. Conservation preserves a global
quantity, not automatically useful local memories. The h2 plateau is consistent
with restoration converting rich analog dynamics into approximately Boolean
gas-like activity whose forecast fluctuations add noise. The measured Boolean
readout moments below support this interpretation, but neither prove statistical
independence nor identify every microscopic cause of the plateau.

### Paired conservative-law evidence (training only)

Queued GPU job **6440**, recorded in
`runs/substrate_conservation_probe/results.json`, compared the old h2 law with
`P(x)` on the same 64 corpus-blind founders and their single-site uniform-reset
mutants (4D, side 8, seed 1, explicit **two phases per bit**). It used the first
16,384 training bytes as 64 fresh 256-byte lives, not development or an untouched
test. The candidate CUDA trajectory matched an independent scalar oracle exactly
after 19 phases.

| Paired measurement | Historical `P(h(h(x)))` | Conservative `P(x)` |
|---|---:|---:|
| Founder mean bpb ± SE, 64 founders | 8.33122 ± 0.02245 | 7.97488 ± 0.00115 |
| Mean autonomous mass drift, 96 phases | −661.048 | −0.00002850 |
| Mean autonomous spatial variance, 96 phases | 0.221047 | `1.4782e-8` |
| Mean autonomous spatial variance, 768 phases | 0.221136 | `3.9346e-16` |
| Mean terminal per-site parent/mutant L1, 768 phases | 0.445835 | 0.00008215 |
| Mutant-minus-parent bpb, first 32 lives, mean ± SE | −0.04370 ± 0.03389 | 0.00002733 ± 0.00002849 |
| Mutant-minus-parent bpb, second 32 lives, mean ± SE | −0.00967 ± 0.02017 | 0.00002464 ± 0.00002562 |
| Mutation-effect sign agreement between halves | 78.125% | 100% |
| Rotated-prefix minus true-prefix bpb, mean ± SE | −0.14707 ± 0.12447 | −0.00003774 ± 0.00014332 |

Dynamics averages include all 128 parent/mutant worlds. At 768 phases,
conservative total-mass drift ranged from −0.003503 to 0.003249 scalar units,
consistent with a real-arithmetic invariant subject to `f32` rounding. Prefix
comparisons score the second 128 bytes after rotating the first 128 bytes by
61 positions, averaging eight founders in each of 32 matched windows.
Neither law demonstrates a useful prefix benefit here. The conservative
mutation effects are much smaller despite their consistent signs; neither sign
agreement nor persistence of a global mass difference proves an accessible
learning mechanism. The near-uniform untrained loss is a smoothing benefit,
not evolved predictive efficacy or acquisition, and the spatial-variance collapse
is a serious memory/localization tradeoff. This paired result isolates the law
at two phases per bit; it does not measure the new full-cycle timing default.

### Conservative-law evolution and remaining construction barrier

Runs **6446** (`substrate_v3_p2_seed1`) and **6445**
(`substrate_v3_p12_seed1`) used the same seed, 128 random founders, eight
256-byte training lives, calibration source, mutation and selection settings
as h2. Each had a native 660-second budget and a 15-minute queue limit.
Both were submitted with `max-parallel-runs=1`; no decoder, fitted initializer
or supplied learning computation was added.

| Law / phases per bit | Generations | Initial calibration | Best calibration | Initial audit | Best audit |
|---|---:|---:|---:|---:|---:|
| Historical h2 / 2 | 3029 | 8.1396 | 8.0655 | 8.1631 | 8.1185 |
| Conservative / 2 | 2890 | 7.9660 | 7.9401 | 7.9616 | 7.9330 |
| Conservative / 12 | 845 | 7.9635 | 7.9395 | 7.9582 | **7.9320** |

These audit scores cover the same previously inspected 65,536 bytes in 256
fresh lives; they are not an untouched-test claim. Evolution contributed
**0.02855 ± 0.00160** audit bpb at two phases and
**0.02615 ± 0.00145** at twelve (paired SE across windows).
The twelve-phase run's best was generation 836; the two-phase run improved at
its terminal generation 2890. They stopped on the declared budget, not a
demonstrated plateau. At the matched generation 845, calibration was 7.94110
versus 7.93954. This is a narrow difference, not evidence that six times the
per-bit work buys a large predictive gain.

**Benchmark contamination disclosed:** a default release-test invocation
inadvertently ran native GPU parity tests outside the queue during job 6445.
Its elapsed throughput is therefore not a clean exclusive benchmark and is
not used to claim a speedup. Frozen-state scores and generation-matched
comparisons remain interpretable. The incident is recorded in
`runs/substrate_v3_experiment/verification_overlap.json`; subsequent GPU
verification was queued explicitly.

Frozen causal attribution jobs **6451/6452** separate the repaired noise floor
from learning. At twelve phases, on the same 32-window forecast-decomposition
slice as h2, dispersion cost fell from **0.18632 to 0.00293 bpb**.
Alignment gain was **0.00485 ± 0.00046**, but the stronger mechanism control
shows why that is not discovered learning:

- Replacing the entire evolved initial field with its single mean value gives
  **7.93500 audit bpb**, only **0.00296** worse than the real 7.93205.
  Shuffling its sites across 32 permutations costs **0.00310**.
- In the second half of lives, true-input bpb is **7.93689780** for the
  evolved field and **7.93689784** for the mean-only control. Their neutral-
  prefix benefits are **0.00438406** and **0.00438161**; their rotated-prefix
  effects are likewise effectively identical. The physical averaging
  response explains the useful history effect without an evolved update rule.
- The evolved autonomous field has **zero spatial variance after 768 phases**.
  Its inherited mean is 0.44959. Most search gain is density calibration;
  the measurable spatial advantage is transient, not demonstrated persistent
  acquired knowledge. Mean-only and shuffled fields were post-hoc ablations,
  never founders or parents.

The two-phase control reaches the same conclusion: mean-only costs 0.00238
bpb, shuffling costs 0.00244, and the second-half history effects match.
All captured forecast sequences reproduce real CUDA scoring within `1e-8`
bits and terminal state exactly. Source, executable, journals, per-window
attribution and commands live in `runs/substrate_v3_experiment/`.
Main TensorBoard exposes both `substrate_v3_p2_seed1/tb` and
`substrate_v3_p12_seed1/tb`.

A further training-only material probe (**6453**) tested whether merely
starting with correlated stable material solves the remaining problem.
Unbiased random Boolean slabs along a randomly chosen axis are exactly
stationary before input, and retain mean spatial variance 0.1910 after eight
local mutation events versus 0.2228 before mutation. But the 16 founders
selected on 32 training windows score **8.0043** on 32 disjoint training
windows, and their children lose **0.1726 ± 0.0697 bpb** on average.
Independent soft founders selected the same way score 7.9582. The slab
initializer is therefore **not integrated**: it supplies a spatial prior,
not a predictor, but its stable structure did not provide a better predictive
foothold in this measurement. This is not an impossibility proof.

**Resolved:** restoration-induced loss of graded storage, excessive Boolean
readout noise, and the default geometry's next-bit causal barrier.
**Not resolved:** evolutionary construction of persistent, useful local
computation. Generic soft mixing versus stable-but-unhelpful Boolean material
is now the measured barrier. Neither a longer run nor a supplied circuit is
presented as its solution; acquisition and cumulative-invention gates remain
unmet.

Verification: the new conservation/storage and causal-boundary regressions
failed before correction and passed afterwards. The final release suite passed
**323 tests** (51 ignored); the no-default-features build passed. Queued
**6456**, with `BITLEARN_REQUIRE_CUDA=1`, passed all **7 substrate CLI** and
**3 CUDA parity** tests, including shared/global execution, neutral input
interventions and checkpoint recovery. The first queued verification, 6450,
failed its explicit opt-in guard because that environment variable was omitted;
it was corrected rather than bypassed. An independent read-only review found
no actionable production defects. Both completed TensorBoard curves were
visually verified in the main server; temporary probes were archived under
ignored run artifacts, not installed as production features.

### Historical restoration-law evidence (h1/h2, two phases per bit)

The following measurements retain their original laws and timing:
`restored-multiaffine-bbm-all-planes-v1` was `P(h(x))` (h1);
`double-restored-multiaffine-bbm-all-planes-v2` was `P(h(h(x)))` (h2).
They are not evidence from the current conservative law. Historically, h2 gave
the local real-arithmetic bound `e_next ≤ 108e⁴ + ν`, with radius `1/8`
invariant for cube-bounded additive disturbance `ν ≤ 1/16`. That restoration
guarantee does **not** apply to `P(x)`; even for h2 it did not cover symbol flips,
arbitrary asynchrony or external forcing through computational state.

The second restoration pass was a measured physics choice, not an evolved
mechanism or a proof of optimality. In a matched, training-only probe with
128 random founders (4D, side 8, seed 1), the original `P(h(x))` retained
1.024% mean occupancy after 96 autonomous phases; `P(h(h(x)))` retained
34.296%. Mean loss over eight fresh 256-byte lives changed from 19.6672 to
8.2614 bpb, and over one continuous 2048-byte life from 9.8619 to 8.1035.
Single-site uniform resets remained expressed in 97.7% versus 98.4% of founders.
These are untrained geometry/estimation measurements, not acquired learning.
The original 11-minute evolutionary run reached 10.1633 calibration bpb and
10.4301 on a disjoint 64 KiB audit, still worse than a uniform predictor.
Its checkpoint physics identity remains distinct from the double-restoration
law; old journals can be plotted without pretending they used the new physics.

The matched 660-second double-restoration run completed 3029 generations
(original: 2599), with identical seed, population, evidence and mutation settings.
Calibration improved from 8.1396 to **8.0655**, reaching its best at generation
483. On the same disjoint 64 KiB audit, it improved from 8.1631 to **8.1185**,
versus the original law's 10.4301. This audit is already inspected development
material, not a pristine test. Integrated throughput rose from 33.836 to
39.424 billion block updates/s (**16.5%**), including exact Boolean-corner and
power-of-two indexing specializations. Most predictive improvement came from
the physics change: evolution added only **0.0446 audit bpb**.

This is **not a discovered learner**: it still loses to uniform 8.0 bpb.
The rotated-prefix minus true-prefix effect was 0.0126 ± 0.0247 bpb standard
error over 16 windows, so useful history dependence is unresolved. Training
stopped after the bounded comparison rather than extending a plateau.
The original and revised runs are `substrate_seed1` and `substrate_h2_seed1`;
both event streams are exposed under the main checkout's `runs/` directory.
Their committed journals, frozen binaries, source manifests, audit scores and
diagnostics remain in the worktree's ignored run artifacts.

A post-hoc forecast decomposition on 32 × 256-byte audit windows identifies
the remaining penalty. Every captured forecast sequence reproduces the real
CUDA scorer within `1e-8` bits and its terminal field exactly. Averaging all
within-window forecast permutations analytically gives the identity
`actual = constant-at-window-mean + dispersion penalty − alignment gain`:
**8.1148 = 7.9299 + 0.1863 − 0.0014 bpb**. Alignment gain is
0.0014 ± 0.0071 bpb standard error, again unresolved. Mean prediction 0.4489
is close to target-one frequency 0.4463, but forecast variance 0.00761 adds
loss without demonstrated useful timing. The window-mean constant is a
post-hoc diagnostic, not a deployable oracle or an evolved mechanism; changing
the supplied decoder to remove that variance would not establish acquisition.
Queued probe 6422 and `forecast_decomposition.json` preserve this evidence.

Training-only GPU probe **6443** (`substrate_conservation_probe/boundary_results.json`)
measured the frozen h2 champion over 3,072 predictions after a 1,024-bit warmup.
Its observed output sites were **100% exactly Boolean**. Forecast variance was
0.00744784, compared with 0.00770887 from the sum of individual site variances
divided by `32²`; covariance contributed only −0.00026103. This supports a
nearly independent Boolean-gas readout account of the fluctuations, not a
useful predictor or a proof that all underlying dynamics are independent.

Training-only mutation probe **6444** (`substrate_bottleneck_probe/results.json`)
also used frozen h2 physics and explicit two-phase timing. Parent/child fitness
correlation across matched uniform founders on independent window set B was
0.02078 at mutation dose 8, versus 0.15565 at dose 1. At dose 8, champion
children averaged **+0.04355 ± 0.01270 SE bpb** relative to the parent on B
(SE across 32 children). The child selected as best on set A improved there by
0.00964 bpb but was 0.000076 bpb worse on B. At dose 1, the A-selected child
was 0.01875 bpb worse on B. A and B are disjoint sampled windows of already-used
training data, not pristine holdouts. This supports weak heritable fitness and
selection noise as additional bottlenecks; it does not show that simply reducing
mutation dose resolves the plateau. Initialization, mutation and selection remain
unchanged by the conservative-law correction.

### Current search priors and timing costs

Births continue to use local nearest-neighbor walks, mixing 75% reflected finite perturbations
with 25% uniform scalar resets, plus optional in-world periodic segment copies.
No field is fitted to the corpus, and no prebuilt circuit or task-solving
organism initializes evolution. These mutation choices remain hypotheses.

Four dimensions are a tested implementation default, **not a proven optimum**.
More dimensions shorten geometric routes at fixed site count but add coordinate
planes, synchronization, indexing and locality costs. One phase always updates
`volume/4` blocks. `--phases-per-bit 0` is the default and resolves to a complete
all-plane cycle: 2, 6 or 12 phases in 2D, 3D or 4D. Explicit
`--phases-per-bit 2` remains a diagnostic control, not the 4D default. Twelve
phases cost **six times the block updates per bit** of two phases; a matched
wall budget therefore trades evolutionary throughput for causal reach.

With the default 4D side-8 geometry, input site 0 and observation sites
2048–2079, the earliest structural input-to-output lags under two-phase
stepping are **`[5,4,3,3,2,4]` bits**, for input reveals beginning at phase
indices `[0,2,4,6,8,10]` respectively. Each life resets at phase zero, so its
first revealed bit has lower lag 5. Full-cycle stepping permits that bit to
affect the next prediction and removes the six bit-dependent schedule classes.
These are structural light-cone bounds: a path permits, but does not guarantee,
a nonzero numerical response in a particular state or the mean decoder.

Probe 6443 tested next-bit input interventions at all six old schedule classes:
the measured NLL effect was exactly zero with two phases under both laws,
but nonzero with twelve phases in all six cases (h2: 0.110–0.210 bits;
`P`: 0.000284–0.000287 bits). This is measured causal bandwidth in the probed
states, not useful target alignment or acquisition.

The fused CUDA path retains one fitting world in shared memory for a whole
life; larger worlds use global phase launches without a physics change.
Throughput and useful causal effects must be measured under the same budget.

### Evidence, recovery and diagnostic interpretation

Each individual is evaluated on the same K sequential raw-byte windows before
birth selection. All scores are bit NLL divided by actual scored **bytes**,
including a short final corpus window. Every life resets to inherited state
and schedule phase zero. Within a life, prediction precedes each bit reveal;
no target, loss or correctness indicator enters physics.

Reproduction uses tie-averaged linear rank with 5% uniform exploration and
complete generational replacement. Development never selects parents. With an
explicit development file, every candidate is scored on that complete fixed
file for exported-champion selection. Without one, the export is the current
cohort's training winner: historical minima over rotating text are invalid.
Reported bpb is predictive loss, not model-description cost or a native charged
score. A short calibration source is development evidence, not an untouched
test merely because its filename differs.

Checkpoint commit order is durable journal → atomic initial/latest snapshot →
derived best export. Latest carries the complete evaluated population, identities,
source copies' hashes, generation cursor, counters and journal prefix digest.
Recovery rejects inconsistent committed data, truncates an uncommitted journal
suffix, and replays deterministic generation-indexed RNG. Missing first latest
can recover from durable initial; corrupt latest is not silently bypassed.
Implementation and PTX identity are checked, so preserve the executable with runs.
Old h1/h2 checkpoints require their frozen original binaries; the removed
restoration API and new physics identity are a clean cutover, not a replay shim.
Historical journals can still be plotted without loading them as current physics.

The diagnostic compares the same scored suffix after actual input, all-neutral
input, neutral prefix only, and byte-permuted prefix only. Initial state, targets
and phase schedule are matched. Positive paired differences establish useful
input/history dependence at that horizon, not a learned update algorithm.
Constant prefixes can make permutation a no-op. The spatial viewer displays
actual captured autonomous trajectories and paired perturbations, including
fourth-coordinate slices; activity and signal spread alone earn no learning
claim. Acquisition, generality and cumulative invention remain separate gates.

## Collective predictive contribution

The collective experiment keeps predictive bpb rather than adding diversity
or activity rewards. Geographic locality alone delays takeover when organisms
face the same opportunities and one consistently dominates. A useful coexistence
mechanism instead needs population-dependent predictive contribution.

`collective` (`collective.rs`, `collective_ecology.rs`, `collective_life.rs`,
`collective_cuda.rs`) makes an overlapping, quota-limited population the
compressor. Each predictor has one shared 256-way categorical byte readout and an
authority readout from its own recurrent graph:

`P_t(y) = sum_i a_i,t p_i,t(y) / sum_i a_i,t`.

`--authority uniform` (default) fixes a=1 and recovers equal arithmetic pooling.
`--authority evolved` clips the authority state to [0,1]; if everyone abstains,
P=1/256 for every byte. This is an evolved readout, not an external trained
router. Both modes start from identical Member populations, including an
authority allele drawn on an isolated RNG stream. Both mutate that allele;
uniform mode ignores it. The mutation-locus rule is paired, not the subsequent
selection trajectory.

Birth is free: there is **no food charge, reserve transfer, or child
accuracy-admission gate**. Evaluation capacity paces opportunities. Below quota,
produced children fill vacancies; at quota a child replaces an incumbent that has
received its promised trial contexts. Every produced child enters even if worse.
Recent repeated predictive contribution biases parent/victim selection. Only
training evidence participates; held-out evaluation remains a separate experiment.

Selection uses the whole-context guild-relative marginal:

`advantage_i = bpb(guild without i) - bpb(guild)`.

An empty/all-abstaining guild predicts uniform8. Above-uniform individual
accuracy does not guarantee positive advantage versus the current guild.
These leave-one-out values are not additive or Shapley credits. CUDA uses
positive prefix/suffix numerator and authority sums rather than subtracting
dominant votes; identical observed predictions are exactly neutral when a
voter remains. No per-byte positive clipping or gradient update is involved.

Predictive parameters and guild membership remain frozen inside each life.
Probabilities, not logits or losses, are pooled. Loss is
`sum_bytes -log2(P(actual byte))/scored_bytes`, without another factor of eight.

**Prediction contract (schema 9; unchanged from schema 8).** One shared readout has 256 inherited logits,
`bias + weight * (2 * source_state - 1)`, with real-valued weight/bias and a stable
graph-node source ID. Deleted sources read 0.5. All 256 logits start from
corpus-blind near-uniform random parameters and remain mutation targets.
Stable f64 softmax is mixed with total `DEFAULT_EPS=1e-6` uniform mass before
f32 storage. This preserves support without independently clipping categories.

The initial next-byte prediction reads inherited state, before any input.
Within a d-byte UTF-8 character, each subsequent byte prediction follows one
synchronous **neutral-input tick** and uses the same shared readout/authority.
Only after all d predictions exist are the complete character's bytes revealed,
MSB-first, with eight synchronous ticks per byte. The next character's first
prediction immediately uses that updated state. There are no carried forecasts,
separate horizon heads, invented observed bytes, or inter-character resets.

Targets never drive graph dynamics or segmentation. The harness scans source
inputs to schedule feedback, but neither character values nor a length signal
enter the organism before completion. Malformed bytes are singleton units.
Valid truncated final prefixes stay pending: neutral continuation predictions
occur, but none of their true bits reach predictive or terminal controller state.
Neutral-prefix controls mask feedback values while retaining source segmentation.
Query evidence becomes available after its containing character completes;
acquisition comparisons separate the first 64 query bytes from later effects.

The organism receives actual completed input, not its loss, correctness flag,
gradient, or an automatic learning update. Within-life acquisition must be
implemented by its own recurrent dynamics. Byte framing, categorical output
normalization and the readout equation are explicitly supplied interface priors:
the experiment no longer requires inventing a byte clock just to name a byte prior.
Unobserved-prefix byte marginals do not guarantee valid UTF-8 generation or
provide an observed-prefix-conditioned joint character distribution. Grapheme
clusters can span multiple code points.

Every forecast byte pays NLL, including the initial prediction. Training terminal
capture consumes all **complete-unit** feedback, even after the last prediction;
pending prefixes remain withheld. Ordinary frozen scoring may omit unused final
feedback without changing probabilities. Collective schema 9 rejects older
snapshots with frozen-executable guidance, without conversion or timing switches.
Native `evolve` and standalone `emerge` are unchanged by this fair-sampling cutover.
The earlier connected-growth change moved standalone `emerge` to schema 3.

**Fair-sampling lifecycle contract.** Defaults are 64 founders, quota 1,024,
32 predictor nodes, eight lifecycle nodes, 8-KiB contexts and
`--trial-contexts K=8`. K is both the minimum evaluated contexts before removal
and the rolling rank-history length. Eight is a declared initial experiment
setting, **not a measured optimum**. Founders and offspring receive the same
trial floor. A tested child may reproduce before finishing probation; no child is
guaranteed offspring, and no quality test controls its admission.

Each context gives current guild-relative advantages average tied percentile
ranks in [0,1], high=good; singleton rank is .5. Store the most recent K ranks,
oldest first, and use their mean `s_i` for `exp(4*s_i)` parent weights and
`exp(4*(1-s_i))` victim weights. Only living originals with K evaluated contexts
can be victims; all evaluated living originals can be parents. Negative current
advantages remain eligible. Old luck ages out rather than becoming a permanent
elite exemption. The recent history is evaluator metadata, not predictor memory
or proof of stationary individual quality: companions and contexts change.

After each completed evaluation, add the number evaluated to integer credit.
Divide by K+1 to obtain this round's birth opportunities, retaining only the
remainder. At quota, an opportunity without an eligible victim is forfeited
before child construction, mutation or ID allocation; unspent whole opportunities
never bank. Below quota, opportunities fill vacancies. Thus population 1 still
progresses even when K is larger than the quota. The K+1 rate is below the N/K
theoretical trial-service ceiling, leaving capacity for incumbent reevaluation.
At N=1,024 and K=8 it grants about 114 opportunities per encounter.

This paces **production opportunities**, not admission quality. Finite quota,
unlimited production and a multi-context guarantee cannot all hold simultaneously.
Slower turnover deliberately exchanges some new variants per GPU-minute for more
evidence and opportunities per variant. The environment now always supplies birth
opportunities, so the independent-death floor for birth-suppressed immortality
is removed. Death is only paired quota replacement; a nonempty guild cannot go
extinct under these rules. There is no rescue, reseeding or permanent elite.

After evaluation, CUDA ticks each inherited recurrent lifecycle graph once.
Its six sensors are age, time since reproduction, current predictive
advantage, recent selection rank, crowding and offspring count. Age/time/count use
`x/(1+x)`; advantage uses `.5+.5*a/(1+abs(a))`; rank/crowding are already
normalized. It can read terminal predictor state. Neither predictive graphs
nor controllers receive per-bit losses, gradients or automatic parameter
updates.

Two source/weight/offset heads remain: mutation dose `64*sigmoid(raw[0])` and
structural probability `sigmoid(raw[1])`. Initial raw offsets have +/-0.25
jitter around dose 2 and structural probability .02, with random sources/weights.
Controller size remains bounded by 32 nodes. Death probability, birth weight,
maturity, cooldown and birth phase are removed from host/device layout, mutation,
initialization, storage and telemetry—not retained as ineffective controls.
This narrows life-history search deliberately; it does not supply a predictor.

Opportunities execute at the completed-round boundary, without phase or a
within-round timing race. Still-living original parents and eligible victims
are sampled separately; inheritance precedes removal, preserving self-replacement.
Children wait until next round to act. Birth mutates body/lifecycle loci and
structure without altering the parent. Children reset inherited controller state,
evaluation count, recent-rank history and reproduction history.

Ages, offspring counts, last reproduction, current advantage/rank, evaluation
counts, recent-rank histories, credit remainder and controller memory persist
across contexts; predictive states do not.
Source IDs remain stable in separate body/controller namespaces: deleted
sources are neutral and never-allocated IDs invalid. Genetic soft parameters
and ecological sensors lie in [0,1]. Recurrent state is finite f32 without
clipping; valid rounding excursions above 1 survive ticks/checkpoints.

**Emergent growth and sensory access.** Duplication copies exact parameters,
initial state and inputs, then alternates matching consumers between original
and copy. Ownership-aware predictor duplication includes recurrent edges,
categorical/authority reads and lifecycle predictor taps; lifecycle duplication
includes recurrent edges and control heads. Equal-valued copies preserve all
predictions/actions before subsequent specialization. With too few consumers,
one copy can remain unused. Monotone IDs never revive dangling references.
Deletion remains neutral-on-dangling, not an exact inverse of connected growth.

Source mutation selects kind before address: uniform internal/input/constant
for predictors; uniform internal/predictor/sensor/constant for controllers;
uniform addresses within the selected kind. Thus graph growth cannot dilute the
probability of choosing an input kind. The inherited tagged source encodes kind
and address; there is no extra meta-controller, compulsory sensory edge,
input-sensitivity bonus, or supplied learning circuit. These fixed mutation
priors are explicit, not a claim of prior-free evolution.

**Training-only evolution and recovery.** Each staged round is
`prepare -> terminal predictions -> predictive advantages/ranks -> CUDA controls
-> paced opportunities -> commit`. Incomplete rounds consume no committed
evidence, credit or sampling position. Training requires at least K full,
nonoverlapping windows. A corpus/seed-qualified permutation is built once per
invocation and cycled with committed round as cursor. Any K consecutive windows
are distinct, including at cycle boundaries; distinct positions do not imply
statistical independence. The final incomplete training tile is ignored and
logged. Competitors share each context and need not encounter the whole file.
There is no development stage, validation gate, champion selection or patience.
Round target and native wall limit stop evolution; explicitly empty recovery
also stops without reseeding.

Held-out scoring is a separate read-only `collective-eval --checkpoint --data`
experiment on an initial/latest snapshot. It scores the entire explicitly
supplied nonempty UTF-8 file with independent predictive lives and byte-weighted
short tails/chunks, without ticking controllers or advancing selection.
Canonical path and content hash must both differ from recorded training.
The source identity and snapshot digest accompany the result; no score feeds
back into evolution. An empty guild is the uniform 8-bpb compressor.

Schema-9 initial/latest snapshots record the complete ecology and
configuration/training/source/dependency/PTX digests. The recovery file stores
the current population and journal offsets, not a selected champion; fsynced
JSON rename is the commit point. Resume truncates incomplete metrics/events
and rebuilds derived TensorBoard exports.
Lossless JSON float decoding preserves evaluated advantages and event times exactly.
Round/organism/action RNG namespaces are independent of diagnostics and staging.
`--additional-rounds N` continues N rounds beyond the committed round; terminal
no-op resume only repairs exports. Older frozen runs are not modified.

**Physics and compute.** Birth never debits a parent or mints a newborn food
endowment. Prediction comes from the shared physical compute supply; at quota,
a newborn takes an eligible displaced organism's place. Checked population ledgers
reconcile founders, births, competitive deaths and live IDs; opportunity ledgers
reconcile total evaluations, K+1 pacing, deferred births and remainder credit.
`--resource-supply` and `--initial-reserve` remain removed, not reinterpreted.

Pooling and authority are supplied composition, not an organism-invented
collaboration protocol. K64x32 costs 2,048 recurrent updates per revealed bit,
plus neutral continuation ticks and 256 logits/softmax per forecast byte/member.
`--work-per-bit` reserves a conservative nine-ticks-per-byte envelope, giving
`floor(8*work_per_bit/9)` body nodes (**113** at the default 128); memory may
reduce that further. Actual counters charge `8*revealed_bytes + continuation_ticks`
per node. A pending prefix incurs prediction ticks, not unrevealed feedback.
Predictor semantic memory is `4136 + 58*n_nodes` bytes: graph and double-buffered
state plus 4,112 bytes of shared readout genes; there is no persistent FIFO.
`--memory-bytes` reserves the maximum controller. Raw bpb excludes transmission.
Complementarity can be calibration rather than learning; longer survival is not
evidence that exploration became productive.

Categorical traces cost 1,028 bytes/member/corpus byte: K64 on 8 KiB is 514 MiB.
The 16-GiB default working-set budget bounds the population quota and aligned
development chunks, with staging reserve; the CUDA context is separate.
Stable leaveout residuals add 16 bytes/member/corpus byte in both authority
modes, and the three mixture planes cost 24 bytes/corpus byte.
No full prediction matrix is downloaded by the training runtime.
Metrics/events expose evaluated/protected population, recent selection ranks,
trial counts, both variation controls, opportunities/deferred births and ledgers.
Birth-event selection evidence refers to the parent; death evidence to the victim.
`examples/collective_bench.rs` measures authenticated schema-9 terminal/advantage,
controller and explicitly supplied full-development workloads, without training
or mutation. Offline acquisition diagnostics likewise take an explicit
development source and use the latest population.

**Why fair sampling replaced the schema-8 lifecycle.** The committed audit of
`causal_schema8_8cec478_seed1` at round 1119 / 332.944 seconds reconciled
1,136,159 organism-evaluations: 303,167 competitive deaths, 2,256 independent
deaths, 306,383 births and 1,024 survivors. Of 306,135 organisms reaching a first
evaluation, 91,199 (29.79%) died there; 86,534 (28.27%) died there childless.
Completed lives saw a median three evaluations. Positive contributors faced
7.95% death per evaluation versus 40.16% for negative contributors, so selection
worked directionally while giving little contextual evidence. These are
training-window contribution statistics, not proof that extinct branches would
beat survivors on held-out data. Audit: `runs/causal_schema8_8cec478_seed1.analysis/lifecycle.json`.

**Schema-9 implementation verification.** Queued release job 6292 passed
**352 tests**, none failed or skipped, including real CUDA and nine CLI scenarios.
Behavioral checks cover the exact trial boundary, reproduction during probation,
history aging and selection, capacity deferral before mutation, small quotas,
deterministic resume over sampling cycles, and discarded CUDA evaluations without
consuming history, credit or the next window. CUDA-disabled all-targets compilation
and both offline diagnostic builds passed. Two independent reviews found no
concrete issues.

Actual CLI fixture job 6293 used synthetic data, quota 4, K=8 and 40 encounters:
14 replacements with minimum nine evaluations at death, 17 opportunities, three
deferred, credit remainder seven; every eight consecutive windows were distinct.
Compute Sanitizer job 6294 passed all 12 lifecycle/terminal CUDA fixtures with
zero hazards/errors/warnings. All jobs used `max-parallel-runs=1`, hard limits
12/5/8 minutes respectively. Evidence and frozen executables are stored outside
the disposable worktree at `runs/fair_sampling_verification_6292/`.
No new learning experiment was launched: the contract is verified, not an
evolutionary bpb gain.

**Historical schema-8 verification.** Queued release job 6287 passed **352 tests**, zero
failed or ignored, including real CUDA, train-only CLI/resume, charged neutral
ticks, independent character-delay/target-separation oracles, pending-prefix
withholding, and connected duplication with later specialization. CUDA-disabled
all-targets compilation and both offline diagnostic builds passed.
Compute Sanitizer jobs 6288/6289 passed **12 terminal/lifecycle** and **9 predictor**
fixtures with **zero hazards, errors or warnings**. Independent acquisition
job 6290 passed its analytic shared-readout, masked-feedback, pending-terminal,
authority, life-reset and prefix-state checks. All jobs used `max-parallel-runs=1`;
hard limits were 12, 8, 8 and 5 minutes respectively. Two fresh independent
read-only reviews found no concrete issues. These are implementation and causal
invariant checks, not evidence of an evolved learning gain under the new substrate.

**Historical schema-7 verification.** Queued release job 6274 (`max-parallel-runs=1`,
ten-minute hard limit) passed all **343 tests**, none failed or ignored.
The seven real-CUDA CLI scenarios cover train-only startup, deterministic
resume despite missing/changed unrelated development files, journal recovery,
no champion export, extinction without rescue, source/provenance rejection,
and separate immutable whole-file byte-weighted held-out evaluation.
CUDA-disabled all-targets compilation, both offline diagnostic builds and
actual CLI help checks passed. Two independent read-only reviews found no
concrete issues. Kernels and ecological selection are unchanged.
These checks establish the cutover, not a measured full-run speedup or learning gain.

**Historical schema-6 verification.** Queued release job 6216 (`max-parallel-runs=1`,
eight-minute hard limit) passed all **343 tests**, none failed or ignored.
Coverage includes predictive-rank reproductive/mortality advantage, compulsory
mortality at controller extremes, free births of negative contributors,
quota-one self-replacement, newborn trial protection, exact recovery/event
replay, full-guild byte-weighted evaluation and CPU/CUDA marginal-score parity.
Queued Compute Sanitizer job 6221 (six-minute hard limit, same exclusivity)
passed all 11 lifecycle/advantage CUDA fixtures with **zero hazards, errors or
warnings**. CUDA-disabled all-targets compilation and 19 core ecology tests
also passed. Two independent read-only reviews found no confirmed issues.
These establish implementation behavior, not improved learning efficiency.

**Historical schema-5 implementation verification (retired resource model).** Queued job 6166 (`max-parallel-runs=1`,
six-minute hard timeout) passed all 336 release tests, with none failed or
ignored. This includes exact ecological resume/event histories, funded
descendants, preserved parental genomes, source/provenance rejection,
read-only byte-weighted evaluation, nested run paths, extinction/champion
retention, and CPU/CUDA terminal/controller/credit fixtures. Seven lifecycle
CUDA fixtures passed race-checking with zero hazards/errors/warnings.
CUDA-disabled all-targets compilation passed separately.

One production-shape correctness transaction used 64 organisms, 32-node
predictors, 8-node controllers and 8-KiB contexts. Frozen latest-state replay
matched exactly over all 4,008,800 development bytes. The benchmark's three
synchronized repeats after one warmup, on the initial snapshot, measured
87.35 ms for terminal prediction/mixture/loss/credit, 1.60 ms for all 64
controllers, and 5.505 s for full development. These exclude host event
processing/checkpoint work and are not a cross-version speedup claim.
Saved-run acquisition diagnostics and their independent analytic fixtures
also passed. The initial random population remained near 8 bpb: no learning,
better compression, or valley-crossing result is claimed.

Independent review corrections included lossless f64 checkpoint decoding,
finite (not unit-clipped) dynamic-state validation, nested directory creation,
and preserving pre-extinction champions. The implementation and benchmark
executables are frozen alongside the local evidence:
`runs/resource_ecology_verification_20260911T034747Z/summary.json`,
`benchmark.json`, `acquisition.json`, and `frozen-executables.json`.

### Historical measurements under retired collective selection

**Categorical runtime optimization.** The first full-size schema-4 run
(`runs/collective_categorical_20260910T225510Z`) reached development bpb
5.644533019805529 at generation 60 within 720 seconds, with K64,
16,384 candidates, 8-KiB lives and seed 1. Proposal evaluation accounted for
480.6 seconds. The optimized kernel preserves the original f64 addition tree
while reducing block barriers; graphs up to 32 nodes synchronize recurrence
within a warp. Exact per-life softmax memoization skips only repeated pure
arithmetic, never recurrent updates or authority reads. Full-vector equality
rejects mismatches early, and contiguous row copies need no index upload.

Five synchronized repetitions on the saved champion measured 1.35× throughput
for 289 candidate rows including replacement-gain scoring, and 2.27× for
64 × 14 development lives including individual scoring. Initial-population
candidate throughput was unchanged. Full-vector/authority fingerprints and
f64 loss/gain bits matched the baseline. This is measured stage throughput,
not a whole-run speedup or an acquisition claim. Reproduce with
the frozen schema-4 benchmark source/executables; evidence is
[`runs/categorical_performance_20260911T000745Z/softmax-cache.json`](runs/categorical_performance_20260911T000745Z/softmax-cache.json)
against `initial-baseline.json` in the same directory.

**Exact-copy identity and continuation.** The first optimized run completed
104 generations in 720 seconds, with a generation-100 development champion at
5.459586072857522 bpb. Its rebalancing phases spent 171 seconds without inference.
Fresh inference now assigns process-local row identities; only exact device
copies propagate them through snapshots, gathers, concatenation and replacement.
Overwrite invalidates the old identity before copying, including failure paths.
Known-identical rows bypass GPU equality; independent evaluations still compare
all active categorical probabilities and authority. This is a proof about
already-computed traces, not a genome-equivalence or cross-input shortcut.

The second pass also memoizes unchanged logit source/index pairs. Five-repeat
stage measurements: 289 identity-equal rows, 3.23 ms → 0.35 µs; development
inference/scoring +7% throughput; candidate inference/gain scoring −5%. Do not
claim an overall speedup from these stages. All 298 release tests and both
collective CUDA race-check suites passed. Before the generation-104 continuation,
initial/latest/champion benchmark results matched bit-for-bit, and full-file
development diagnostics for latest and champion matched exactly between frozen
executables. A one-off, locked provenance handoff preserves every other checkpoint
field, with original checkpoint backups; the initial manifest remains the
historical creation record and normal source checks remain strict. The existing
720-second native limit starts afresh on resume. Proof:
[`runs/categorical_performance2_20260911T010711Z/handoff.json`](runs/categorical_performance2_20260911T010711Z/handoff.json).

**Evidence and neutral construction.** Frozen `collective-eval` reports every
standalone bpb, authority coverage, best-standalone replacement gains, and the
best existing copy donor for each victim. A worse standalone resident with
negative replacement gain contributes complementary probabilities on that file.
This is a local finite-slot counterfactual, not proof of global optimality.
Acquisition, mechanistic novelty and transfer remain separate research gates.

Exact-neutral replacement is enabled by default; `--neutral-replacement false`
disables it. Each victim also retains one randomized genotype-distinct candidate
matching its proposal contribution.
If no positive birth is available, a fair coin can admit a candidate only after
exact equality with the current victim on proposal and all confirmation lives.
Contribution equality means identical authority and the entire active categorical
distribution; a private distribution at authority zero is irrelevant. Tiny positive authority
is never approximated as zero. This permits neutral construction without
accepting negative credit, but sampled equality is not universal equivalence
and does not solve fitness valleys generally.

`--rebalancing false` and `--diverse-shortlists false` expose controlled ablations.
Defaults use both. The new baseline jointly changes rebalancing, shortlisting,
and confirmation; it is not a one-variable comparison with the original run.

**Categorical schema-4 verification.** All 297 release tests passed with actual
CUDA and none ignored. The 16 collective regressions passed again after
integration. Production acquisition fixtures passed. Separate one-generation
CLI correctness runs exercised uniform/evolved authority, schema-4 persistence,
and budget-limited staging (3 MiB, configured batch 5, effective batch 1).
Both frozen replays matched saved bpb exactly. CUDA-disabled all-targets
compilation passed; two independent static reviews found no must-fix production
defects. These cutover checks alone make no categorical learning-performance
claim. Proof and corrected-fixture chronology:
[`runs/categorical_contract_check_20260910T213755Z/verification.json`](runs/categorical_contract_check_20260910T213755Z/verification.json).

**Historical schema-3 scalar four-byte cutover proof.** The full 290-test release suite passed with real
CUDA and no ignored tests: explicit complete-code-point FIFO equivalence,
unchanged carried forecasts, whole-character probability/authority
noninterference, exact delayed influence, source-prefix masking, life resets,
short tails and delayed CPU-reference parity. Legacy graph parity remains
next-bit. Acquisition fixtures and a one-generation CLI correctness run passed;
saved/replayed bpb agreed exactly. No-CUDA all-targets compilation passed.
These were correctness checks of the retired scalar protocol, not categorical results.

**Bpb interpretation audit.** An independent diagnostic loaded the authenticated
original schema-2 GPU prediction PTX and downloaded raw resident probabilities
for a frozen generation-2120 checkpoint. Separate host f64 clipping, probability
averaging, MSB-first target selection, base-two logs and byte normalization
reproduced **5.905687824719768 bpb exactly** over 4,008,800 development bytes
(489 full 8192-byte lives and a 2912-byte tail). No production loss kernel or CPU
graph evaluator participated. The snapshot was frozen because another
continuation was updating the historical run directory.

Eight train-fitted, fixed bit-position probabilities score **5.975129868437565
development bpb** and threshold to backtick on every byte, despite its actual
frequency of **774/4,008,800 = 0.0193%**. Thresholding loses confidence and, under
historical teacher forcing, is neither generation nor a full-byte MAP decode.
The original generation-1135 result (5.98555) was worse than this simple
baseline; generation 2120 is only **0.06944 bpb** better. The arithmetic is
consistent; treating roughly 6 bpb as strong predictive competence was not.
Neither this comparison nor the old prefix-acquisition controls establish
acquired learning. Historical search advantages below have not been remeasured
under the categorical four-byte protocol.

Evidence, raw-score summaries, and the exact old checkpoint/PTX/audit program:
[`runs/four_byte_contract_check_20260910T045613Z/`](runs/four_byte_contract_check_20260910T045613Z/).

**Original schema-1 implementation proof.** GPU behavioral fixtures cover a standalone-inferior
predictor helping the mixture, its gain reversing after the first copy becomes
resident, f64 preservation of a tiny gain, production/reference causal traces,
partial-life normalization, and data/reset mismatch rejection. CLI fixtures
cover batch-independent decisions, extension/recovery, repaired partial journals,
missing champion export recovery, cumulative timing, and split authorization.
Neither these fixtures nor throughput measurements count as learning evidence.

**Original schema-1 batching.** At K64, 16,384 proposals, 8 KiB lives and the same seed,
batch 256 took 1.557/1.550 seconds per generation; batch 2048 took 0.411/0.422.
The resulting population hashes were identical. This selected batch 2048.
Those timings and 512 MiB traces describe the original one-readout implementation;
schema 2 stores both p and a in both modes and uses 1 GiB for that proposal batch.
Evidence: `runs/collective_20260910T002200Z/batch-throughput.json`.

**First schema-1 full-size execution (jobs 5941/5942).** Seed 1, K64, 16,384
candidates, 8 KiB lives, unchanged random graph initialization/mutation:
1,001 generations completed before the 540-second internal cap discarded the
next incomplete generation. There were 16,400,384 generated candidates and
11,506 accepted births. Initial development bpb was 7.997842276; the saved
whole-population champion at generation 990 scored **6.657616527**, reproduced
exactly on all **4,008,800 development bytes** including the short final life.
This is development-selected evidence, not an untouched-test claim.

Every resident was worse alone than the collective: the best standalone bpb was
**9.337074929**, the worst 43.846640671. **47 of 63 non-best residents** had
negative gain when replaced by the best standalone resident. Slot 5 scored
32.747417564 alone, yet replacing it increased collective bpb by
**0.004064937**. Thus inferior standalone prediction is compatible with useful
population-dependent contribution in an actually evolved population, not just
in a constructed fixture. These counterfactuals do not establish acquired
competence, algorithmic novelty, or superiority at equal total inference cost.
The champion contains 2,161 nodes, 109,586 semantic inherited bytes and 17,288
writable life-state bytes, executing 2,161 node updates per bit.

The final release verification (job 5936) passed all **279 tests**, including
CUDA and recovery fixtures; CUDA-disabled all-target compilation also passed.
Independent numerical and evolutionary reviews were completed. Missing derived
champion recovery and stale elapsed counters were reproduced, corrected and
covered by regression. Earlier launch jobs 5937/5940 failed before evolution
because the legacy supervisor rejected the new metric; the specialized
supervisor was checked before successful jobs 5941/5942. Both successful jobs
used max-parallel-runs 1 and 585-second hard limits. All provenance, frozen
binaries, commands and full counterfactuals are retained under
`runs/collective_20260910T002200Z/`; summary: `results.json`.

**Schema-2 implementation proof (jobs 5986/5987).** All 287 release tests passed
with real CUDA; CUDA-disabled all-target compilation also passed. Independent
numerical, evolutionary and acquisition reviews completed. The uniform sum-row
accounting defect found in review was corrected: both modes allocate two f64
sum rows (1 MiB per 8 KiB life). Evolved mode additionally keeps positive
leave-one-out numerator/authority sums (64 MiB per life at K64) to avoid
catastrophic cancellation on dominant-member removal. These are individual
buffer sizes, not peak memory.

Analytic acquisition fixtures verify production replay, causal timing, matched
query boundaries, carried-state sensitivity, authority semantics and early/late
byte weighting including short final lives. `examples/collective_acquisition.rs`
compares correct, neutral and mismatched 4 KiB prefixes on 64 disjoint development
lives, with the last prefix bit held fixed and common query inputs/targets.
It separates the first 64 query bytes from the remaining 4,032. Useful persistent
state is evidence to investigate, not proof of a novel learner; rapid within-query
adaptation can also make this prefix diagnostic negative.

Two full-size generations per arm measured pipeline execution only: 1.06–1.27
seconds per generation, identical initial population hashes, approximately
50–56% observed parent-copy proposals but only 11.6–11.9% all-input-proven aliases.
Cached rebalancing made zero new prediction calls; the neutral arm admitted
39 exact-neutral births. These are correctness/throughput observations, not
learning evidence. Preregistered full-size comparisons and frozen binaries:
`runs/collective_improvements_20260910T014327Z/experiment-plan.json`.

**Full-size schema-2 comparison (jobs 5992–5994).** Seed 1, K64, 16,384 mutation
proposals, four confirmation lives, distinct observed shortlists and cached
rebalancing. All arms share the initial Member hash and verified common-generation
proposal/confirmation schedules. Authority and neutral construction were tested
separately, not combined. A later single-variable probe disabled only rebalancing
(job 6002), after observing the baseline plateau.

| Arm | Champion development bpb | Champion gen | Observed gens | Champion node updates/bit |
|---|---:|---:|---:|---:|
| New baseline | 7.642451257 | 270 | 407 | 2010 |
| + evolved authority | 7.326419390 | 425 | 462 | 1981 |
| + exact-neutral construction | **6.771568252** | 500 | 521 | 2146 |
| Without extra rebalancing | 7.731439911 | 365 | 467 | 2070 |

Authority improved the matched baseline by 0.31603 bpb; neutral construction
improved it by 0.87088 and admitted 11,941 exact-neutral births. Disabling
rebalancing worsened the baseline by 0.08899 bpb: the extra copy phase alone
does not explain this plateau. Neither conclusion is a multi-seed reliability
estimate. Across the full runs, conservative aliases avoided 71.7–88.7% of
mutation-proposal inference; observed parent-copy fractions were 76.5–90.3%.
This does not make other work free: cached scoring, equality, fingerprinting,
mixture rebuilding and confirmation still cost time.

**No new overall record and no established acquired learner.** The strongest
new arm remains 0.11395 bpb worse than the original 6.65762 run. The new baseline
jointly changes confirmation, shortlisting, rebalancing and runtime costs; the
original comparison does not isolate those effects. At this stage authority and
neutral remained independently controlled opt-ins; the continuation below changed
the neutral default without enabling evolved authority.

Frozen evaluations (5999–6001/6003) replayed all 4,008,800 development bytes,
including the 2,912-byte tail; the largest absolute saved-score discrepancy was
3.55e-15 bpb. Complementarity witnesses numbered 46/28/60/38 respectively.
They do not establish learning. On the same 64 intervention windows, mean late
neutral-minus-correct and mismatch-minus-correct effects were exactly zero for
baseline and neutral construction, and below 3.4e-11 bpb in magnitude for the
other arms. Early effects were small/inconsistent. Thus these diagnostics found
no meaningful persistent prefix-acquired competence; fast within-query adaptation
remains outside this negative result. Every authority remained positive on the
development bits: the authority arm did not demonstrate exact abstention.

All jobs used max-parallel-runs 1 and 585-second hard limits; evolution had a
540-second internal cap and the prespecified 180-second/0.002-bpb plateau rule
after at least 128 generations. Baseline and no-rebalancing stopped on that rule
at 410.5 and 349.0 seconds. Supervisor exit 78 is intentional; the success-only
diagnostic dependencies were replaced by terminal-state dependencies with an
explicit expected-stop check. No training was restarted. Their durable population
checkpoints are generations 396 and 447, versus 407 and 467 complete generation
records observed before termination; both saved champions replay successfully.

Full counters, resource accounting, stopping qualifications, original and revised
job IDs, frozen executables, commands and paired acquisition summaries:
`runs/collective_improvements_20260910T014327Z/results.json`.

**Twelve-minute continuation and neutral-default promotion (job 6007).** Continue
the latest neutral population at generation 521, not the generation-500 champion.
Preserve the full population, lineage, seed 1, data and search settings; change
only the per-invocation time allowance from 540 to 720 seconds in an isolated
copy of the checkpoint/journals. The frozen executable validates the unchanged
population hash before resume. The original run remains untouched.

The continuation completed **666 additional generations**, ending at 1187 after
720.00059 seconds. Its generation-1135 champion scores **5.985545191 development
bpb**, a 0.78602 improvement over its starting champion and **0.67207 below the
earlier 6.657616527 record**, the promotion threshold declared before this run.
Frozen evaluation (6012) reproduces all 4,008,800 development bytes with a
6.22e-15 bpb discrepancy. Late neutral/mismatched-prefix contrasts remain exactly
zero; the score improvement does not establish persistent prefix-acquired learning.

Per the requested conditional promotion, neutral replacement now defaults to true
for new `collective` runs. Its explicit CLI form is
`--neutral-replacement true|false`, matching the other boolean experiment controls.
Authority still defaults to uniform; reproducing the previous authority-only arm
requires `--authority evolved --neutral-replacement false`. Saved settings remain
explicit in checkpoints; use their matching frozen executable for continuation.

This continuation had additional training compute, not a matched-budget causal
comparison. Both jobs use max-parallel-runs 1. Evolution had a 780-second hard cap;
verification used 180 seconds, based on a measured prior 29.846-second evaluation.
The overly generous queued verification job 6010 was cancelled before starting
and replaced by 6012 to fit scheduler backfill; no training was repeated.
Post-promotion verification (6016, max-parallel-runs 1, 180-second hard cap)
passed all 287 release/CUDA tests. The CLI fixture observes actual neutral births
with no flag, and zero births for the same purely neutral proposals under explicit
`--neutral-replacement false`; resume/batch invariance also passed with the new
default. CUDA-disabled all-target compilation passed.
Evidence and provenance: `runs/neutral_continue_20260910T031014Z/results.json`.

## Emergence-first challenger: experimental contract

The `emerge` command is a controlled challenger to the native design documented
below, not a silent change to its historical measurements. The working question
is now whether generic heritable computation can construct useful prediction
without a supplied learner. The existing fitted/constructed organisms remain
reference results, not members of this experiment's initial population.

The comparison is an unseeded VM versus a recurrent soft-logic graph, each under
global versus local two-parent tournaments. All four arms use one previous-bit
input and one next-bit probability, raw bpb selection under hard per-bit work
and memory ceilings, and the same rotating training windows. The VM keeps its
single writable code/data bulk; the graph intentionally challenges that lock
with inherited random wiring/truth tables and synchronous writable state.
Graph initialization, low fan-in, synchrony and retention are explicit priors,
not proof of greater evolvability. The graph's node update is not a VM op-cost
unit; compare evaluated data and measured runtime as separate axes.

Before attributing an outcome to the substrate, VM-only native/charged,
thin/charged and thin/raw controls separate removal of the emission-width
economy from the changed I/O. Raw bpb under caps is a changed scientific objective,
not a claim that description/compute rent was mathematically redundant.

Local parents come from self+north+south+east+west on a square torus. Both arms
draw twice with replacement, select the lower score (random exact ties), mutate
once and replace synchronously. Nonzero reproductive support does not guarantee
lineage survival. There is no archive, novelty reward, age shelter or inherited
reproduction mechanism in this comparison. Those remain conditional experiments
only if the observed failure mechanism warrants them.

Training and development are separately supplied raw UTF-8 files; development
selects champions and is explicitly **not test data**. A frozen champion is tested
only through a separate command with a new source and explicit freshness
attestation. Exact source fingerprints are checked, but corpus/document
deduplication and the history of human inspection remain external obligations.

`README.md` documents flags, distributions, resource accounting, ancestry,
same-window birth deltas, input interventions and crash recovery. The runnable
infrastructure and its correctness fixtures are not evidence of discoverability.
Success requires a lineage that constructs useful history-dependent prediction
and improves unseen-data loss; more diversity without useful descendants is a
negative result for the ecology. No substantial training was launched as part
of implementing this contract.

The native `--seed-frac 0` path no longer secretly plants predictors in half of
its random allocation, but it still initializes native blank ports. The new
`emerge` VM uses genuinely unstructured uniform tapes apart from execution
entry routing. Native `evolve` rejects `Config::thin_io` rather than exporting
native-only previews for a thin-protocol genome.

## Organism-owned learning: competence before ecology

The objective is **evolutionary discovery of a learning program**, not a predictor
trained by a harness-supplied optimizer. External GRU/backpropagation prototypes
were rejected and removed from active source. A hand-constructed low-bpb tape
establishes expressibility, not a construction path. The earlier graph runs at
roughly 7.7 bpb are not a sufficient competence regime for promoting an ecology.

The earlier authorized intervention was an **environment curriculum** with
structure-blind random VM tapes, not an architecture curriculum. Those trials
did not install an optimizer, recurrent neural architecture, memory layout,
clock, counter, context table or mechanism-specific reward. Their instruction
execution had to construct useful state. This was a bounded historical approach,
not a continuing requirement to retain the VM or expand the curriculum.

One inherited native-interface restriction was removed: thin prediction and
birth no longer erase the unused sensor region or stamp `LEN`. Only actual input
and execution-control `IP` are harness-owned; other cells can retain state,
survive birth and mutate. Native semantics are unchanged. This corrects a
construction restriction; it is **not itself evidence of better compression**.

The implemented first environments are hidden per-life Bernoulli frequencies and
hidden first-order binary transitions. Complementary reset-life pairs prevent a
constant predictor or autonomous clock from exploiting the task schedule. Only
raw prediction NLL selects parents. A true-latent oracle and one shared fitted
lag-one oracle are readouts, never organism inputs. Synthetic validation,
natural-text transfer and their champions are separate. Whole-population stage
continuation preserves evolved material without introducing a hand-built seed.

### Evidence-gated compression route

1. **Establish discovered adaptation.** Require better prediction than the fixed
   one-bit-reactive reference on fresh hidden regimes, a causal benefit from
   observations, and retention of useful behavior through real births. Mere
   history sensitivity, low synthetic loss, lineage count or tape growth is not
   sufficient. Do not advance a curriculum that only finds another fixed answer.
2. **Reach 5 bpb on actual text.** Transfer the evolved population through hidden
   transition tasks to natural UTF-8, without planting byte structure. The
   organism must construct the temporal/contextual discrimination needed to
   cross the byte-unigram neighborhood. Earlier ~5.04 unigram and ~4.30
   constructed-learner results are references under other interfaces, not
   discoveries credited to this curriculum. Keep text-only evolution as the
   direct-transfer control.
3. **Toward 3 bpb: conditional on the 5-bpb gate.** Measure the competent
   organism's remaining context and estimation failures. Environments with longer
   hidden dependencies and sparse evidence can select for reusable conditional
   memory and statistical sharing; they must not supply a backoff implementation.
   Proceed only when transferred improvements occur on actual text. No 3-bpb
   unseeded learner has been demonstrated here.
4. **Toward 2 bpb: conditional on the 3-bpb gate.** Investigate longer-lived,
   compositional/reusable predictive state and more capable organism-owned
   adaptation. Scale memory, lifetime or work only when measured useful execution
   is constrained by them, not to grow inert bulk. There is no established
   guarantee that the present ISA, mutation process and resource caps can reach
   2 bpb; this is a research objective, not a promised consequence of scaling.

All substantial trials remain bounded below ten minutes through `mlq` with
`--max-parallel-runs 1`. Prune on the current environment's predictive progress,
not on an unrelated transfer metric, and do not interpret a handful of completed
VM generations as a proof of impossibility. Development guides this work; an
untouched test is reserved for a frozen final claim.

**Current decision after the bounded trials:** stop curriculum expansion and
environment-sampling experiments. None demonstrated an organism-owned learner.
The corrected text-only VM reached 7.92376 development bpb in eight completed
generations. The sixteen-life hidden-bias trial reached 7.60896 synthetic
validation bpb, worse than its 7.53141 shared fixed lag-one reference; its
synthetic champion transferred at 8.21387 text bpb. Two-life and sixteen-life
validation suites differ, so their raw synthetic losses are not a matched
comparison. Evidence: `runs/competence_20260909T051536Z/organism-owned-results.json`.

Before further curriculum or ecology work, investigate the ordinary
**mutation → selection → accumulation** chain on real evolved populations.
Measure whether mutations alter executed computation usefully, whether those
advantages produce descendants, and whether descendants preserve and extend
the gain. A fixed reactive predictor is not yet a learned update procedure.
No supplied optimizer, recurrent neural architecture or handcrafted learner
belongs in this path; general stateful computational physics remains permissible.
The long-term research target is **1 bpb through emergence**. The 5-bpb discovery
gate remains unmet; 3, 2 and 1 bpb are conditional research objectives, not
consequences established by the present substrate or by scaling its runtime.

### Construction experiments: output routing and mutation dose

`runs/construction_20260909T210652Z/results.json` records the matched natural-text
experiments and their negative result. All used fresh, identically seeded
unstructured populations of 16,384 VM tapes, 8,192-byte lives, the existing
128-unit allowance and ordinary global two-draw tournaments. No learner,
optimizer, recurrence implementation or seed program was supplied.

The production CUDA execution footprint, checked bit-exact against raw scoring,
showed that about 37% of changed cells had inherited values consumed by their
parent. Nevertheless, only **3 of the best 1,024 organisms wrote the fixed
output cell**. This motivated an explicit routed-output experiment: interpret
the live motor cell as an address using the existing decoder, then read one
selected value (dangling = neutral). It added no cells or learning operation.

| Treatment | Observed generations | Best development bpb | Champion history-loss benefit |
|---|---:|---:|---:|
| Fixed output, two mutation events | 20 | 7.923659 | 0.000000 |
| Evolvable output address | 16 | 7.923428 | 0.000000 |
| Fixed output, existing heavy-dose law on 10% of births | 19 | 7.923138 | 0.000000 |

All saved improvement snapshots replayed on the complete 4,008,800-byte
development source; every snapshot had zero measured history-loss benefit.
Ordinary-birth probes on two natural-text windows found **0 / 1 / 0**
improving children out of 1,024, respectively. The routed improvement was only
about 0.00001 bpb. Recorded ancestry replay reconstructed both fixed/routed
durable populations exactly; successive record holders were not descendants
of earlier recorded champions. That alone does not rule out cumulative change
elsewhere in the genealogy, and equal masked/unmasked loss is not a proof that
prediction streams are identical. None of these results demonstrated learning.

**Decision:** remove routed output from active code; keep the frozen source,
executables and measurements in the experiment directory. Leave mutation and
selection defaults unchanged. The heavy-dose treatment raised mean events
from 2 to roughly 3.3 without a meaningful compression gain. Do not respond by
blindly escalating dose, retaining an unsuccessful physics variant, or
claiming these tiny differences establish a route to 1 bpb.

Each job used `max-parallel-runs=1` and a 585-second hard limit. Fixed/routed
supervisors allowed at most 570 seconds; the variable-dose runner allowed
540 seconds and used the production initialization, window, tournament and
birth operators. Plateau decisions required at least 16 generations and
180 seconds without a 0.0001-bpb material improvement. These are bounded
single-seed negative results, not impossibility claims. No untouched test was
opened. The routed implementation passed 281 release tests before its trial;
after removing it, all 274 existing release tests passed, including CUDA parity.

## Goals

1. **Organism** = learned bit program only (bits in → predictions out).
2. **Physics, not architecture**: fixed chemistry (ops, ports, costs); free bulk pattern.
3. **Fitness** = validation **bits-per-byte (bpb)** under a hard **ops budget** per input bit.
4. **Signal from gen 0**: dense binary NLL every bit; finite loss; peer competition.
5. **Heritable germline** \(G\); **writable soma** \(C\) (self-mod during life); Darwinian inheritance by default.
6. **Scale**: population \(10^4\)–\(10^5\) evaluable on CPU (rayon); layout ready for later GPU batching.
7. **Corpus**: UTF-8 text from `../parameter-golf` (tokenizer corpus / FineWeb-adjacent sources); score like golf — **bpb**.

## Non-goals (v1)

- Hardcoded tokenizers, embeddings, attention, softmax-over-bytes heads inside the organism.
- Lamarckian writeback of final \(C\) into \(G\) (optional flag later; off by default).
- Beating full parameter-golf Transformers at unrestricted compute on day one.
- Sparse “quest” rewards or argmax accuracy as primary fitness.

## Design locks

| Choice | Decision |
|--------|----------|
| Substrate | Soft-bits \(C_i \in [0,1]\) (hard decisions via threshold where needed) |
| Bulk | Single writable array; program = data |
| Germline | \(G \in [0,1]^N\); \(C \leftarrow G\) at life start |
| Inheritance | Darwinian: only \(G\) mutates across generations |
| Unit of I/O | **Raw UTF-8 bit**, MSB-first. Nothing marks a character boundary |
| Port widths | Soft `K_IN` / `K_OUT` → \(1..168\) **stream bits**, re-read every step |
| Sensor | The last \(k_{\mathrm{in}}\) stream bits before the cursor (left-padded 0) |
| Motor | The next \(k_{\mathrm{out}}\) stream bits, as independent Bernoullis |
| Stream | UTF-8 bytes → bit stream; \(n_{\mathrm{bits}} = 8\,n_{\mathrm{bytes}}\) exactly |
| Predict | Teacher-forced; advance by \(k_{\mathrm{out}}\) bits (partial tail OK) |
| Fitness | \(\mathrm{bpb} = \mathrm{NLL}_{\mathrm{bits}} / n_{\mathrm{utf8\_bytes}}\) of **scored** bits |
| Budget | Fixed per-step allowance `hard_ops_budget / n_bits`; a life is granted `allowance × steps` |
| Selection | Rank by charged score; 95% gated exponential exploitation + 5% systematic full-support exploration; no elite clones |
| Recurrence | Emergent: \(C\) is **not** wiped between steps |
| Code/data split | Emergent only (locality + cost pressure) |

## Chemistry (fixed VM)

### Layout (fixed ports, free bulk)

```
C[0]              IP
C[1]              LEN      (soft length proposal at birth)
C[2]              K_IN     (soft → 1..=168 context stream bits)
C[3]              K_OUT    (soft → 1..=168 emitted stream bits)
C[4 .. 172)       SENSOR   (168 soft-bits of revealed history)
C[172 .. 340)     MOTOR    (168 soft-bits of prediction)
C[340 ..]         bulk     (free)
```

All cells writable. Protecting motor/sensor/code is the organism’s problem.
Default seeds plant \(k_{\mathrm{in}}=k_{\mathrm{out}}=8\) and COPY sensor lane → motor lane (lag-1 byte).

**The 168-bit patch width is inherited, not derived.** It was `K_MAX × CP_BITS`
under the codepoint head; it is kept so `BULK_START` stays at 340 and every
`ADDR_ABS_WINDOW` argument, tile-alignment number and checkpoint in the tree
keeps its meaning. Nothing in the physics privileges it now — it is simply how
far back an organism may look and how far ahead it may commit.

### Instruction word

Each instruction occupies `INSN_STRIDE = 4` consecutive cells starting at hardened `IP`:

| Offset | Field | Interpretation |
|--------|-------|------------------|
| 0 | opcode | `floor(c * 16)` clamped → 16 soft bins (0..7 scalar, **9 LERP**, **10 HALT**, **11 NLERP**, **12 INDEXED_LOAD**, **13 INDEXED_STORE**, 8 and 14 reserved NOP, **15 BLOCK_MAC**) |
| 1 | dest | position-independent address (below) |
| 2 | src_a | position-independent address (below) |
| 3 | src_b | position-independent address (below) |

After a non-jump op, `IP ← (IP + INSN_STRIDE) % N`.

### Addressing (position-independent)

```
u = floor(c * 2048)                    clamped to 2047
u <  1024   ->  absolute   addr = u
u >= 1024   ->  relative   addr = IP + rel_offset(u - 1024 - 512)
                                       signed index in [-512, +511], mapped
                                       linearly to +-384 and quadratically
                                       beyond, out to +-16768 (see below)
live iff 0 <= addr < N, else *dangling*
```

`N` appears **only in the liveness test**. Nothing wraps: a chromosome is
linear, and a reference off the end is dangling rather than aliased onto some
unrelated cell.

**A dangling reference is neutral, not fatal.** A dangling source reads the
constant `NULL_READ = 0`; a dangling destination drops the write; `JMP`/`HALT`
with a dangling target fall through to the next word; `BLOCK_MAC` with any
dangling base computes nothing — and is still charged the optimal **64**, not 1,
because cost is a property of the instruction, not of its data. Charging 1 there
would put a 64× compute cliff exactly where growth acts. The instruction
**always executes and is always charged**. Skipping it would be conditional *execution*
selected by a data value — strictly stronger than `LERP`'s conditional
*emission*, and a control-flow primitive nothing in the design asked for.

A write whose `dest` resolves to `IP_IDX` is a **computed jump**: the value
written is decoded in this same frame, relative to the writing instruction, and
the cell is canonicalised immediately. So control flow obeys one law everywhere.

*Why this shape.* The old encoding was `floor(c·N)` — every address a fraction
of the whole genome, so genome length was its own coordinate system and an indel
rescaled every reference in both directions at once. Worse than a DNA
frameshift, which at least only corrupts downstream. Growth was lethal on
arrival, so the length channel was a random walk between two cliffs and no
complexity ratchet was possible. Real genomes have no coordinates at all — a
transcription factor finds its site by binding a motif — but content addressing
is an O(N) search per operand, dead on a GPU at `pop = 16384`. The split above
is the pragmatic substitute, and it is what biology does at the local scale:
promoters act on the gene immediately downstream, operons are contiguous,
enhancer reach is bounded. The absolute window exists because the I/O ports at
`0..340` are the one genuinely global resource — a 6502 zero page, not an ad-hoc
carve-out.

*The measured win.* Over all 2,097,152 `(IP, cell)` pairs at `N = 1024 → 1040`
(1,835,008 of them live): zero retargets, zero live→dangling. Resolution is
`1/2048` per cell everywhere, so a fixed mutation step no longer means a
different number of addresses at different lengths.

*Growth is neutral, not inert.* It never moves or kills a live reference, but it
does bring dangling ones into range, and for an instruction the program actually
runs that is a real semantic change. Appending 16 cells activates 0.38% of all
pairs (3.07% of the previously-dangling ones); a whole-bulk copy at the first
rung, `1024 → 1708`, is much bigger at **6.2% of operand slots**, so 17.6% of
instruction words have at least one operand that now points somewhere. The rung
after that is 3.7%, then 3.1%, 1.6%, 0.8% — extension gets quieter as the tape
gets longer. This is the guarantee for extension *at the end*; the growth
operator below is a tandem insert and retargets downstream absolute references by
construction.

*The cost, honestly.* Not every cell value resolves. The live fraction is
**81.50% at `n_min = 1024`**, 86.1% at 2048, 89.3% at 4096, 95.1% at `n_max`,
never 1 — measured, since the quadratic reach has no closed form (the old linear
±512 map gave `0.5 + 0.5·(1 − 512/(2N))`, i.e. 87.5% / 93.8% / 96.9% / 99.2%). That dead space is measured every generation as
`program/mean_dangling_frac`, and the share of it that is pure waste as
`program/mean_null_frac`.

*No program-visible fraction of `N` is left anywhere.* `C[0]` was the last one,
and the argument that it was harmless — "the machine rewrites it every
instruction, so no organism value survives there" — was wrong, because the cell
is **readable**. A program can name address 0 absolutely from anywhere, so
`COPY motor, IP` made an emitted probability a function of `L`, and `LERP IP, x,
y` — one opcode-cell mutation from the `JMP` every seed plants — made a computed
jump move when the tape grew. Measured: `COPY IP, IP` at `IP = 340` landed on
681 at `N = 1024` and 680 at `N = 1025`. `C[0]` is now framed against the
constant `ABSOLUTE_N_MAX = 16384`, exactly like `C[1]` (`LEN`), so reading it
gives the same value at every length.

### Opcodes

| Code | Name | Effect | Budget |
|------|------|--------|--------|
| 0 | NOP | no-op | 1 |
| 1 | COPY | `C[d] ← C[a]` | 1 |
| 2 | NAND | `C[d] ← 1 - C[a]*C[b]` (soft NAND; universal with COPY) | 1 |
| 3 | AVG | `C[d] ← 0.5*(C[a]+C[b])` | 1 |
| 4 | MUL | `C[d] ← C[a]*C[b]` | 1 |
| 5 | SATADD | `C[d] ← clamp(C[a]+C[b], 0, 1)` | 1 |
| 6 | JMP | `IP ← decode_addr(C[a])`; a dangling target falls through to `IP+4` (dest unused) | 1 |
| 7 | LUT | `C[d] ← clamp(C[a] + C[b] - 0.5, 0, 1)` (biased linear) | 1 |
| 8 | (reserved) | decode as NOP (blank tape lands here) | 1 |
| 9 | LERP | `C[d] ← C[d] + (C[a] − C[d])·C[b]` — blend `a` into `d` at strength `b` | 1 |
| 10 | HALT | end this step's share; `IP ← decode_addr(C[a])` | 1 |
| 11 | NLERP | `C[d] ← C[d] + ((1 − C[a]) − C[d])·C[b]` — blend the **complement** of `a` into `d` | 1 |
| 12 | INDEXED_LOAD | `C[d] ← C[decode_addr(a) + floor(C[b]·16384)]`; out of range reads `NULL_READ` | 1 |
| 13 | INDEXED_STORE | `C[decode_addr(d) + floor(C[b]·16384)] ← C[a]`; out of range drops the write | 1 |
| 14 | (reserved) | decode as NOP | 1 |
| 15 | BLOCK_MAC | k×k tile MAC: `C_tile += (A'_tile @ B'_tile)/k` (see below) | **efficiency** (opt. **64**; a dangling base computes nothing and still pays 64) |

### Relative addressing is non-linear

Operand slots `[ADDR_ABS_WINDOW, ADDR_UNITS)` carry a signed index
`t ∈ [−512, 511]`, and the cells it spans are

```text
k = |t|;   k <  ADDR_FINE_REACH (384)  ->  k
           k >= ADDR_FINE_REACH        ->  384 + (k − 384)^2      (max 16768)
```

so the reachable set covers the whole tape from any instruction at any length,
while `|offset| < 384` keeps one-cell resolution for local edits.

**Reach cannot be a function of `L`.** The property this scheme exists to provide
is that appending cells retargets no live reference, and it holds precisely
because `n` appears nowhere in the offset — only in the liveness test. Any reach
that scales, quantises or steps with `n` re-derives every relative address from
genome length, which is the fraction-of-`L` disease that cost **+34.7 bpb** for a
512 → 528 growth with no content mutation. The soluble complaint was that the
reach was a *small* constant, not that it was a constant.

Measured cost: the live-address fraction falls at every length (0.815 / 0.861 /
0.893 / 0.951 at `n =` 1024 / 2048 / 4096 / 16384, against 0.875 / 0.938 / 0.969
/ 0.992 under the old linear ±512 map), and a duplication rung now activates
4.4% of operand slots rather than 6.2%. What is bought is coverage, not density:
at `n_max` a head-resident program could previously name 1024 of 16384 cells
(6.2%) and can now name all of them. Dangling stays neutral, so the price is
mutational surface rather than damage.

Addressability is **necessary and not sufficient** for growth to matter:
`examples/duplication_expression.rs` measures the old whole-bulk *append* as
bit-identical across four rungs even after this change, because a seed ends in
`JMP` back to its entry and the IP never falls through into the copy however
reachable it is. That is what drove the switch to tandem duplication — see the
growth operator below.

**Bin 15, not bin 8.** `decode_opcode` bins on `floor(c·16)`, so the blank/random
cell value `0.5` lands in bin 8. With the 64-unit tile op parked there, an
unstructured tape executed the most expensive instruction in the ISA by default:
`runs/full_cp5` champions spent ~100% of a 4.19M-unit budget on BLOCK_MAC
(`mac_cost_frac=1.000`, `mac_opt/sub=0/7`). Bin 8 is NOP; blank tape idles.

**Bin 9 = LERP: the population needs an *online learner*, not a static model.**
Every run converges onto the position-wise bit marginal at ~5.8 bpb with
`ctx_dep == 0` *exactly* — bit-identical output on two disjoint val windows —
and never leaves. Four measurements locate why.

*The prize is real and incremental.* Prequential (predict → score → update, so
every figure is an honest compressed size) on held-out val at the shipping
4096-byte life, conditioning on the low `m` bits of the previous byte:

| m | 1 | 2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|-----|
| Δ bpb vs the adaptive marginal | −0.049 | −0.053 | −0.148 | −0.230 | −0.393 | −0.424 | **−0.624** |

Smooth and monotone from the very first bit. There is no threshold to clear.
Full order-2 is worth −0.85 bpb. (`examples/online_prize.rs`.)

*A frozen table transfers only where the statistic is corpus-stationary.* A
**lag-1** conditional table fit on one 4 KB val window is worth ~**0.02 bpb** on
the next, and 5 of the 8 informative lanes are *negatively* coupled, so a
one-sided blend captures essentially none of it
(`examples/context_landscape.rs`). That measurement stands, and it is why the
lag-1 rung has to be estimated online — but it does **not** generalise to
static conditioning as such, and this document asserted for a long time that it
did ("static conditioning is worthless here"). The refutation is
`genome::reference::chain_rule_unigram`: a *byte-categorical* table fit once on
64 KiB of train text is worth ~0.95 bpb against the positional floor on 64
windows drawn across the whole 195 MB pool, none of them seen by the fit (see
*The chain-rule tape*). The byte distribution of UTF-8 prose is stationary at
corpus scale; lag-1 lane coupling within a 4 KB window is not. **The boundary
is the statistic's stationarity, not static-versus-online.** Within-life
estimation remains the only thing that pays for structure finer than the
corpus-stationary byte distribution — which is a much narrower claim than the
one it replaces, and it means the population is failing at *both* a static
model and a learner.

*Running a learner needs two shapes.* A **multiplexer** to select which stored
estimate to speak — the only *single-instruction* way to index state by the
input, since an operand address is decoded from the instruction word rather than
from a register — and a **rate-controlled update** to move that estimate toward
the bit just revealed. `LERP` is both, in one instruction. No pre-existing
opcode is a multiplexer; the cheapest opcode-level equivalent is four (`NAND`,
`MUL`, `MUL`, `SATADD`) plus three scratch cells.

The machine does have **computed operand addressing**, and this document used to
deny it. Instruction words are ordinary writable cells, so a program can compute
an address value and store it into a later instruction's operand slot; absolute
slots decode as `floor(c · 2048)`, which makes cell arithmetic address
arithmetic. That is a genuine indirect load, and `chain_rule_unigram` indexes a
255-cell table with it. The cost is two extra words (compute, poke) plus the
scratch cells — a real mutational-distance difference from `LERP`'s one word,
which is what justifies `LERP`, but not a categorical one.

*And a 1/t rate, from the same instruction.* The first version of this used a
constant rate and lost: at a fixed rate, conditioning on one context bit *costs*
0.054 bpb where Laplace counts gain 0.049. The gap is the sample count — Laplace
weights a bucket by how many observations it has, which an exponential window
throws away — and the ISA has no division to compute one. But `LERP r, zero, r`
(`src_b` aliased to `dest`) writes `r(1 − r)`, which decays as `1/t`: a
Robbins–Monro schedule, i.e. a running **mean**, in one instruction with no
counter. Gate it (`LERP r, zero, g` with `g = r·(1−ctx)`) and each branch of a
multiplexer keeps its own sample count implicitly. Worth **0.11 bpb**.

*Demonstrated.* `examples/adaptive_organism.rs` hand-builds a 137-instruction
organism from nothing but `COPY`, `LERP`, `SATADD` and `HALT` that runs a
genuine online conditional predictor on the real machine: gated 1/t rates per
branch, two running means multiplexed on a context bit, backed off toward the
running lane marginal at a strength set by how many `SATADD s,s,s` doublings the
genome carries (cells live in [0,1], so a multiplier above 1 is an instruction
count, not a constant). Held out, it reaches **5.97 / 5.73 / 5.73 / 5.68 bpb**
on the four val windows — beating its own conditioning-removed control on 4/4
(−0.009 to −0.032) and landing within 0.002–0.026 of an *in-sample* static
oracle that no online organism can reach for free. The machine can express a
learner. See the `mem_coeff` finding below for why it was never selected.

**Do not overstate what LERP adds.** As a conditional *emitter* it is a
convenience, not new expressive power: `MUL scratch,s,w` then
`SATADD motor,scratch,base` already emits `{base, base+w}`, the same
two-parameter family, in two instructions. What `LERP` buys is mutational
distance and automatic recentring. Among *single scalar* opcodes it is the only
one that can condition at all — with a hard sensor bit `s ∈ {0,1}` and constant
`c`, every other emits a pair anchored at a certainty (`COPY → {0,1}`,
`MUL → {0,c}`, `SATADD → {c,1}`, `NAND → {1,1−c}`) or with a gap fixed at ½
(`AVG`), and under BNLL with the `eps` clamp a certainty claim costs ~20 bits
when wrong.

**No run isolates LERP's contribution.** It ships alongside the bin-8→15
`BLOCK_MAC` move and the birth-mutation rework. An ablation is owed.

**Bin 10 = HALT: end the step, resume at `src_a`.** There was no way to stop.
The IP is state and persists across steps, so a body ending in `Jmp` is an
implicit infinite loop: `B` instructions under a per-step share
`S = hard_ops_budget / n_preds` run `S/B` times, and `S` comes from the *config*.
Anything not idempotent under repetition therefore had a budget-dependent
meaning — an EMA at rate `lr` applied `R` times is an EMA at rate
`1 − (1−lr)^R`. The learner in `examples/adaptive_organism.rs` scored 6.14 bpb
at `--hard-ops-budget 4194304` and 14.87 at `128e6`, same genome, same data.
(`128e6` *was* the default; it then became `4194304`, because a default budget
that disagrees with the budget `mem_coeff` is derived for is a config that is
wrong about itself in two ways at once — and is `8388608` today, doubled
together with `train_bytes`, which leaves that agreement intact.) Evolution cannot tune a body whose semantics move under it. The only
pre-existing early exit was to spin on a self-`Jmp`, which idles the rest of the
share *and every later step*, since the IP never resets.

`Halt` is exactly `Jmp` plus "stop here", so it is **one cell** from the tail
jump every looping organism already has, and `src_a` names the entry to resume
from — the genome, not the schedule, fixes where a step begins and ends. It does
not end the *life*: scoring continues and the next step resumes at `src_a`.
Tests: `halt_makes_semantics_independent_of_the_budget` (same genome, budgets
32× apart, bit-identical bpb; the tail-`Jmp` control separates by >0.1) and
`halt_cpu_cuda_parity`.

**HALT forced a change to the objective.** `compute` used to price
`ops_executed`. That was harmless only while nothing could stop early; with
`Halt` it becomes a bribe to be inert. At `L = 512` and the shipping budget,
halting at instruction 0 was worth **0.061 bpb** against **0.049** for the whole
first rung of the learning ladder, and the cheapest way to collect it is to emit
the genome's own motor cells and run no program at all. `compute` now prices the
budget an organism is *granted*, so the ops term is a per-generation constant
and cannot move a ranking — the same argument that removed `bpb_marg`. Thrift is
still selected for, through behaviour: a body that repeats `S/B` times computes
something different from one that runs once. `ops_executed` is still logged
(`gen/mean_ops`, `gen/best_ops`) as the readout for whether the population
learns to halt.

**The objective was rejecting a working learner.** This is the load-bearing
finding of the whole investigation, and it is about `mem_coeff`, not the ISA.
Rent enters the score only as `mem_coeff·L·n_pred / hard_ops_budget`, so the
knob and `--hard-ops-budget` are **not independent**: the runs then shipped
`4194304`, 30× below the `Config::default()` the old `mem_coeff = 0.25` was set
against, which made length pressure 30× steeper than intended. (Today's
`8388608` default doubled `n_pred` with it, so the ratio — and everything in
this section — is unchanged.) Measured on
window #0 at the shipping budget:

| | bpb | `L` | score at `mem_coeff` 0.25 | at 0.002 |
|---|---|---|---|---|
| online learner | 5.9739 | 954 | 6.4563 | **6.1520** |
| do-nothing tape | 5.9829 | 512 | **6.3656** | 6.1588 |
| | | | idler wins by 0.091 | learner wins by 0.007 |

The learner is *better at the task* on 4/4 held-out windows and lost the ranking
by **9× its own margin**, purely for carrying 442 more cells. The crossover is
near `mem_coeff = 0.007`; the default is now **0.002**, which leaves ~3× margin
and still charges ~0.07 bpb to grow from `n_min` to `n_max`. Reproduce with
`cargo run --release --example adaptive_organism`. Re-derive it if you change
`--hard-ops-budget`.

**BLOCK_MAC** (fixed chemistry, one structured op — no separate weight substrate):

- `k = K_TILE = 16`. Bases: `C_base = decode_addr(dest)`, `A_base = decode_addr(src_a)`, `B_base = decode_addr(src_b)`.
- Tiles are row-major k×k starting at those bases; cell index `(base + i·k + j) % N`.
- Cells are **centered** for the product: `x' = 2x − 1 ∈ [−1, 1]`, and the dot
  product is scaled by `1/k`, so one fire moves a cell by at most 1.0.
  f32 GEMM on CPU and CUDA; budget prices as if optimal tiles were
  **bf16/TC-class** (η=64).
- Write-back: each of the k² result cells is `clamp01`. A/B **and** C are
  snapshotted before write-back so wrap-aliased tiles behave identically on
  both backends.

*Why centered:* under the previous raw-`[0,1]` form `C += Σ_p A[i,p]·B[p,j]`, the
increment averages `k·E[a]·E[b]` = **4.0** for a tape at the blank value 0.5 —
every output cell clamps to 1.0. Non-saturating required mean cell < 1/4. The op
was not a GEMM but a "fill tile with ones", incapable of representing any
function of its inputs. Centered, a blank tape gives `x' ≈ 0` → the op is a
no-op rather than a flood, and structured tiles mix and cancel in both directions.
- Under-budget words **stall or park, never freeze**. A word pricier than the *whole* per-step offer (`cost > min(share, ops_left)`) charges 1 unit as a stall and the IP advances past it — nothing is written, the step's remaining allowance keeps walking the tape. A word that fits the offer but not what is left of this step (or life) parks the IP unchanged, to retry on the next step's fresh share. The distinction is sound because offers are non-increasing over a life: a word the whole offer cannot cover will never become affordable, so waiting on it would be the old whole-life freeze — which made one cell drifting into the tile-op bin with misaligned operands lethal for the entire organism. Placement still costs (a stalled word burns a unit every pass), it just no longer bricks the machine. CPU and CUDA implement this in exact lockstep, and the census (`OpCensus`, recorded inside the real `run_ops`) reports per-bin fires, costs and stalls at the run's real share.

All scalar results clamped to \([0,1]\).

### Step cycle (one emission)

1. Read soft `K_IN` / `K_OUT` → \(k_{\mathrm{in}}, k_{\mathrm{out}} \in 1..168\) **stream bits**.
2. Inject the \(k_{\mathrm{in}}\) stream bits before the cursor into the sensor patch; left-pad with 0.
3. Run the step's ops allowance (`ops_per_step`, default fixed 128; `0` = auto `hard_ops_budget / n_bits`).
4. Read motor patch; accumulate BNLL vs the next \(k_{\mathrm{out}}\) stream bits (or partial tail).
5. Advance the cursor by \(k_{\mathrm{out}}\) bits.
6. bpb = total NLL bits / UTF-8 byte length of scored bits (`n_bits / 8`, exact).

**Both widths are re-read every step**, so how far back the organism looks and
how far ahead it commits are its own decisions *at each position*, not constants
of the harness. At \(k_{\mathrm{out}} = 1\) the sensor holds the true prefix, the
product over steps is the chain rule — an identity — and any distribution over
the stream is expressible. Larger \(k_{\mathrm{out}}\) asserts the emitted bits
are independent given the context that ended \(k_{\mathrm{out}}\) bits ago, and
buys back steps. That trade is the design; it is priced in the cost model below
and measured in `examples/representation_tax.rs`.

### Cost model

**The allowance is per step, not per life.** `ops_per_step = hard_ops_budget /
n_bits` (auto), the same number every step of the life, so an organism emitting
`m` bits at a time runs `1/m` as many steps and is granted `1/m` of the compute:

```text
compute   = ops_per_step * n_steps + mem_coeff * L * n_pred
score     = bpb + kappa * ln(1 + compute / hard_ops_budget)
```

This is the **only** place in the objective where `K_OUT` appears, and it is
what makes emission length a decision rather than a free parameter. It used to
ceil-split the remaining budget over the remaining steps, so every organism
retired the same total however wide it emitted; nothing in the score could tell
a one-bit emitter from a 168-bit one and `K_OUT` drifted.

At `L = 1024` under the shipping constants (any window — the derived budget
cancels it) the rent is
0.1785 bpb at `m = 1`, 0.0386 at `m = 8`, 0.0117 at `m = 168` — a span of
~0.17 bpb. Against it, committing 8 bits at once costs ~1.14 bpb of accuracy
with a byte of context (`examples/representation_tax.rs`). So the trade is real
and accuracy wins it *wherever accuracy is available*; early on, before any
context is used, a constant emitter gains 1.9 bpb by moving from `m = 1` to
`m = 8` (byte-phase parameters), so the pressure points at byte alignment first
and back down only as prediction develops. Modulating `m` by position is how an
organism gets both, and it can, because both widths are re-read every step.

Wall clock is bounded, not raised: total ops are `allowance × steps ≤
hard_ops_budget`, with equality only at `m = 1`. Read `hard_ops_budget` as the
total for a one-bit emitter.

Length pressure *strengthens* under this: both terms sit inside one `ln`, so a
smaller ops term makes the mem term a larger share of the argument. The
`n_min → n_max` gradient was 0.067 bpb when every life was granted the whole
budget and is 0.108 bpb at `m = 8`.

- Scalar ops (including NOP/JMP/reserved): **1** charged unit per executed instruction.
- **BLOCK_MAC**: `cost = max(1, ceil(k³ / η · waste))` with **η=64** (bf16/TC efficiency assumption). Optimal aligned contiguous non-overlapping tiles → **64** (not raw 4096). Waste > 1 for unaligned bases, wrap tiles, or C∩A|B.
- `run_ops(share)` spends **budget units** (not merely instruction count); expensive ops need a large enough share. An unaffordable instruction is refused **with the IP unchanged**, so a fixed share smaller than the pending word parks the machine permanently. Any driver that must advance exactly one instruction per external event (the replication chemistry, one word per injected noise bit) therefore prices the word first via `Machine::pending_cost()` — no constant works, since a live tile op's cost depends on operand alignment and contiguity (a misaligned base already costs 96, not the optimal 64).
- Worst case for a single instruction is **`block_mac_cost_max()` = 2160** (33.75× waste: three misaligned bases, three tiles off the end, C∩A|B). Any budget that must be able to *finish* is floored at that, or it holds words it can never afford and aborts at instruction 0 with the tank full — which reads, in the metrics, exactly like a program that ran and did nothing. The **prediction path is deliberately not floored**: at the shipping config the per-step allowance is 128 units, which affords two optimally aligned tile ops (64 each) and the reference learner's whole body seven times over, but not a badly misaligned tile. That cliff is the point — `gemm_waste` exists to price geometry, and pricing it out of reach at the top end is the strongest form of that.
- Locality is not mandatory in v1 addressing (full modulo-N), but waste charges suboptimal geometry.

### Chemistry census (gen best)

Each generation profiles the train champion cheaply:

- **Static** O(L/4): opcode bins at instruction-aligned bulk cells (presence).
- **Dynamic** O(probe): ≤8k ops on a short byte prefix (use + cost + BLOCK_MAC opt/suboptimal fires).

Appended to `chem_history.jsonl`, sent to TensorBoard `chem/*`, and printed in
the one-line generation log. `chem_latest.json` refreshes only with the
10-minute/final recovery commit.

## Genome, birth & variation

### Principle

**Do not bake a smart mutator into the harness.** Variation should come from
**programs** (seeded, then evolved), not from Θ(N) random cell noise.

| Layer | What | Baked? |
|-------|------|--------|
| Chemistry | ops, ports, costs | yes |
| Selection | rank by score; V-MPO gate + softmax | thin yes |
| Birth | run parent in **replication phase**; child ← soma | thin yes |
| Thermal bath | sensor ← random bits during replication | yes (environment) |
| Mutator / copy logic | bit patterns in \(G\) | **seeds only** (IC) |
| Fallback edits | O(1) cell kicks if identity / with small p | dumb last resort |

### Germline / soma

- \(G \in [0,1]^N\) initializes \(C\).
- Prediction life: sensor ← corpus bits; score motor; bulk persists.
- Replication phase (after selection, per birth; **opt-in**, `replication_ops`
  default 0 = skipped):
  1. \(C \leftarrow G_{\mathrm{parent}}\)
  2. IP ← `replicate_entry` (island after the predictor)
  3. For `replication_ops`: sensor ← thermal bit; run 1 instruction
  4. Child \(G' \leftarrow C\) with zygotic reset (sensor clear, IP → predict entry)

  Off by default on a measurement: with it on, the organism's chemistry was
  95–99% of the per-birth mutation load, so `birth_mutation_cells` — the knob
  the Eigen error-threshold argument is about — governed only the residual few
  percent. The channel remains for experiments in self-modification; when it
  runs, the mutating-replicator seed now targets the **live predictor island**,
  so its edits are expressed rather than silently parked in never-executed bulk
  — and it perturbs *softly*, `Lerp`ing each target toward the thermal bit at a
  rate read from a spare heritable cell (`seeds::mutation_rate_cell`, planted
  at 0.25), rather than copying the saturated 0/1 in. A hard copy snaps an
  operand to address 0 or a dangling extreme and an opcode to bin 0 or the tile
  op — an error catastrophe, not a mutation channel — while the rate cell being
  heritable means a lineage under `--replication-ops` evolves its own mutation
  rate.
- Elites: exact clone of \(G\) (no replication noise).

### Seed organisms (initial conditions, not laws)

Documented library in `genome/seeds.rs`:

1. **Predictor + mutating replicator** — COPY sensor→motor (+ JMP loop) at
   predict entry; at replicate entry, COPY sensor→several bulk targets then JMP spin.
   Under thermal noise this sparsely edits the description.
2. **Predictor + identity replicator** — same predictor; replicate entry is JMP spin only.
3. **Random soup** — free bulk; optional predictor stub.

Gen-0: `seed_frac` seeds (mixed species) + remainder random; shuffled.
`chain_seed_share` of that seed allocation uses the adaptive within-byte chain
scaffold: the phase ring, heap descent, and indirect table access are planted,
while all 255 probabilities begin at 0.5 and are learned online with one shared,
evolvable rate cell. The full 168-bit history port is exposed while the seed
reads only its newest truth. A neutral executable NOP garden follows the fixed
body; by default every cell in it is blank, so no cross-byte lag or operand
wiring is supplied. Tandem duplication inside the garden preserves the upstream table.
This is a constructed algorithmic prior, not evidence that
cell mutation discovered the scaffold; `--chain-seed-share 0` is the legacy
initialization ablation. Measured over the production 4,000,000-byte held-out
slice (488 independent 8 KiB lives), the compact scaffold scores 4.8363 /
**4.8147** / 4.8425 val bpb at shared rates 0.02 / 0.04 / 0.06. At 0.04 its
fully charged score is **5.1488** (including 0.1557 description bpb), so it
clears 5.7 under both the project metric and the selection economy before any
evolution. `examples/adaptive_chain.rs` reproduces the measurement and writes
it under `runs/adaptive_chain/tb`. Every evolve writes the `rate = 0.04` result
as `reference/adaptive_chain_val_bpb` and
`reference/adaptive_chain_val_score` from generation zero onward.

The explicit typed-bridge control (`--chain-low5-seed-share 0
--chain-bridge-seed-share 1`) prewires a
lag-8 residual whose opcode activation is a single-cell birth. Its rate 0.008
was selected on the separate train calibration slice (4.8140 bpb there); on val
it improves raw prediction to **4.8093**, but its **5.1491 charged** score is
statistically tied with and fractionally worse than the scaffold. Across the 488
independent val lives it wins raw on 448 and charged on **214/488**; paired
base-minus-bridge improvement is +0.00532 ± 0.00018 raw and −0.00029 ± 0.00018
charged. Evolve
logs it as `reference/adaptive_chain_lag8_bridge_*`.
This is evidence for activation of hand-specified wiring, not discovery of the
dependency. The required experiment holds low5 share at 0 and crosses bridge
share 0/1 with rank/QD;
`chain_seed_share=0` is too broad because it also removes the within-byte learner.

The same example logs a corpus-blind lag-8 positive-control tape that conditions
each within-byte node on the bit one byte back. It scores **4.7004 raw / 5.0420
charged** at rate 0.04. It is intentionally not a default seed: it bounds the
cross-byte destination while the compact history-ready scaffold tests whether
evolution can discover the dependency.

The larger constructed prior (`--chain-low5-seed-share`, fresh default 0.05 of
the chain allocation) conditions every within-byte node on the previous byte's
low five bits. Its 8,160-cell table is still exactly blank at birth and learned
online; what is supplied is the generic cross-byte architecture, so this is an
engineering baseline, not a claim of evolutionary discovery. Two generic scalar
RAM ops make it compact: one 37-word body accesses a contiguous table outside
the absolute window through an ordinary position-independent relative base plus
a fixed-frame index. The true tape length is 9,184 only for this species; other
gen-0 organisms remain at `n_init=1024`. A learning rate selected on a separate
train-pool calibration slice (`0.12`) scores **4.295860 raw / 4.915612 charged**
on 488 independent 8,192-byte lives from the 4,000,000-byte named held-out
region (3,997,696 scored bytes), including
**0.403325 description bpb** and **0.216427 compute rent**. It executes 38 scalar
ops/bit. `examples/cross_byte_chain.rs` reproduces the calibration and held-out
measurement. The opcode change is an explicit ISA/search-topology change: old
checkpoints and random-soup results predate bins 12/13 becoming active.

Ablate seeds in experiments; they are priors, not privileged ISA.

### Optional harness sex

**Off by default** (`crossover_p = 0`): the operator transplants an expected
L/3 of an unrelated program into the child and is measured overwhelmingly
destructive — asexual birth plus the mutation background is the shipped
physics. The knob remains for reproducing the measurement.

When enabled: two-point crossover, spliced **between** the parent's replication
chemistry and the harness mutation background, with probability `crossover_p`
(thin fusion physics). Not the main mutator.

The child's length is `parent_a`'s — `parent_b` contributes content, never
capacity. It used to be `max(len_a, len_b)` with `parent_b`'s tail appended
whole, which is a one-way length ratchet (a 1024-cell parent paired with a
16384-cell one produced a 16384-cell child every time) and not recombination at
all: the tail is an unrelated program grafted on wholesale, paying the full rent
of that extra length for material the child's control flow has never reached.
Length moves through the length channel alone.

The shared prefix takes its segment from `parent_b` at the *same offsets*, which
is the operation position-independent addressing makes meaningful: an absolute
operand in the segment names the cell it named in `parent_b`, and a relative one
is measured from its own instruction word, which lands at the same index. Under
the old `floor(c·N)` a transplanted segment was retargeted by the length
difference and crossover was noise.

Ordering matters: the harness background runs *after* the transplant, so it is
applied once and undiluted. Running a whole birth and then topping it up gave
crossover children two content doses — 25% of the population living under
different physics from the rest.

### Harness mutation background

Every birth gets `birth_mutation_cells` mutations on **heritable** cells,
unconditionally. Cells the harness overwrites at birth anyway (`IP`, `LEN`, the
sensor patch) are neither counted as variation nor targeted — on a 512-cell genome
the sensor patch alone is a third of the address space.

Unconditional, not a floor against what the parent's chemistry produced, because
any such detector is gameable: `pair_distance` counts a changed cell at `|Δ| > 0`,
so two **1-ULP** writes (no functional effect at all) suppressed the entire dose
1000/1000 times. A lineage finding those two instructions would replicate
perfectly, flood the gate with copies of a champion, and evolution would stop.
Organisms can still add and aim variation on top; they cannot switch physics off.

Step magnitude is **log-uniform** over `[birth_mutation_min_step, 1]`, not a fixed
scale. An address operand resolves at `1/2048` per cell while a motor cell is a
probability where `1e-3` matters, and with `INSN_STRIDE = 4` three of every four
code cells are address operands — so a Gaussian σ tuned for probabilities is a
uniform jump across most of the genome, and one tuned for addresses can never
nudge a probability. One log-uniform operator covers both without knowing which
cell it hit.

The **dose is heavy-tailed** (`birth_heavy_tail_p`, default 0.1): that share of
births draws its event count from the fast-GA power law `min(⌊u^-2⌋, 64)` —
`P(K ≥ k) ≈ k^(−1/2)`, so `P(K=1) ≈ 0.29` and ~18% of heavy draws land 8–31
events — instead of the constant `birth_mutation_cells`. This is the variation
half of the answer to the measured clock plateau: the step from the
byte-position marginal to conditioning needs several *coordinated* cell changes
whose intermediates do not pay (`examples/first_step.rs` found no single-cell
rescue of the `full_cp7` champion at all, and three runs across three machine
revisions parked on the marginal family), which is a jump function in the
fast-GA sense, and a constant dose of 2 prices a coordinated k-cell move at
essentially zero. The 90% of births still carrying the base dose keep the
population under the Eigen ceiling the base dose was sized against; the mean
dose rises 2.0 → ≈ 3.3. `0` restores the constant dose (asserted in
`genome::replicate` tests); note the tail *roll* is still drawn every birth at
every `heavy_p`, so ablations across `heavy_p` values compare doses on aligned
RNG streams — but replay of runs from builds predating the roll is not
preserved (those never consumed the draw, and this change also reordered the
content/length draws deliberately).

### Length change: tandem-duplicate a segment, or delete one

Growth used to be the most destructive operator in the system. Under `floor(c·N)`
addressing, on the `full_cp6` champion with no content mutation at all: 512 → 520
cost +0.93 bpb, 512 → 528 gave 40.9 (worse than the constant-0.5 baseline of 21),
512 → 544 gave 78.4. A length step at `p = 1.0` alone broke 77% of children —
more than the entire old content dose did. (That 77% is the `floor(c·N)` figure;
under position-independent addressing the same forced step breaks 23%, and the
operator that replaced it 44.9% — see the table below.)

Position-independent addressing makes appending cells **exactly** neutral
(`tests/chemistry.rs::appending_cells_does_not_change_what_a_program_predicts`
asserts bit-identical bpb at +1, +4, +16, +512, +1024, +4096 cells). But neutral
is not the same as useful: blank tape decodes to NOP, so a neutral-minus-rent
append gives selection nothing to act on, and the length channel is then pure
downward pressure whatever the addressing does.

So growth duplicates a **segment, in tandem**: a word-aligned run `C[at .. at+len)`
is copied and the copy inserted at `at + len`, directly after its original.
Shrink is the exact inverse — the same draw, removing `C[at .. at+len)`.

This is Ohno's model of gene duplication: the copy is born functional and
redundant, so one copy keeps doing the job while the other is free to drift. The
part the earlier design got wrong was *placement*, not redundancy. It duplicated
the whole bulk and appended it at `L`, on the reasoning that the harness cannot
know where an organism's genes begin and end. Reference-exact it was — the
original region untouched, so every reference in it resolved where it did — and
inert. Ohno's mechanism needs the duplicate to be **expressed**: a duplicated
gene brings its own promoter and is transcribed the moment it exists. The only
promoter here is the IP arriving, and a copy past the end of the tape sits
downstream of a body that ends in `JMP` back to its own entry. The IP never falls
through into it.

`examples/duplication_expression.rs` is the measurement. For the shipped seeds
four bulk-doubling rungs are **bit-identical** — eff_len 22, ip_uniq 22, active 26,
bpb 56.3106 at every rung. Widening the address space does not help and was
tried: after `rel_offset` made every appended cell nameable from every
instruction, the ladder measured exactly as inert as before. Addressability is
necessary and not sufficient. Evolved genomes are not always inert under it, and
that is no defence: their IP runs off the end of the body and lands in the copy
by *falling out* of the original rather than running alongside it, which is a
tail graft, and the ladders swing wildly and mostly down (`full_cp5`: 59.00 →
70.99 → 42.45 → 42.45 bpb).

A tandem copy is in the instruction stream, so the IP runs it on the child's
first step whenever the insertion point is upstream of the body's terminating
jump. Tandem arrays are also what unequal crossing-over actually produces, so
this is the common case in biology rather than an exotic one. On the same
genomes, one length step:

| genome | moved `eff_len` | worse bpb | better bpb | mean Δbpb |
|---|---|---|---|---|
| seeds (L = 1024) | 30/512 (5.9%) | 0 | 0 | +0.0000 |
| `full_cp5` (L = 1340) | 506/512 (98.8%) | 261 | 251 | +9.06 |
| `full_cp6` (L = 512) | 507/512 (99.0%) | 356 | 134 | +24.88 |
| `full_cp7` (L = 515) | 504/512 (98.4%) | 202 | 310 | −4.75 |

Net-harmful on one of the three, net-helpful on another, balanced on the third.
That is what a variation channel looks like; it is not a claim of benefit. The
append operator's column reads 0/512 for the seeds, which is the difference
between a channel with two tails and no channel.

*The price, side by side.* `examples/mutation_load` on `full_cp6` (L = 512),
`length_p = 1.0` with the content dose off, against a control that is the
parent's own chemistry and nothing else. Conditioned on the step actually firing
— the channel is gated on the chemistry having left `L` alone, and here the
chemistry moves `L` about half the time, so even at `p = 1.0` only 52% of births
take a step:

| row | fired | mean bpb | P(≥ +0.5 bpb) |
|---|---|---|---|
| control (chemistry only, no length channel) | — | 62.79 | 25.0% |
| whole-bulk append | 134/256 | 84.94 | 44.0% |
| **in-frame tandem** | 134/256 | **120.26** | **85.8%** |
| *(content dose `cells = 2`, no length step)* | — | 77.73 | 44.5% |

The tandem step is roughly **twice as damaging as the shipped content dose**, and
twice as damaging as the append it replaced. That is the bill for expression and
should be read as one: the append is cheap on this genome because it lands past
the end and mostly does nothing, and free on the seeds because it does nothing at
all. There is no version of this operator that runs the copy without disturbing
what follows it. Charged at `birth_length_p = 0.02`, ~1% of births take a step
once the chemistry gate is accounted for.

The append row is the only number here that cannot be reproduced from HEAD; it
needed `length_step` reverted to the retired operator.

The rate is set by the organism, not by a knob. A copy inserted *after*
everything the IP reaches changes nothing; one inserted at or before the end of
the executed region either runs or displaces what does. So the rate is the share
of the bulk the running program spans, and it saturates fast: a 22-instruction
seed in a 1024-cell tape is missed 94% of the time, while the evolved genomes
above — bulks of 172 to 1000 cells — are hit on essentially every draw. A gen-0
population gets very little from this operator and gets more as its tapes earn
their length. Right direction for the pressure to point, and it does mean the
channel is nearly silent at the start of a run.

*In frame.* `len` is a multiple of `INSN_STRIDE`. An insertion that is not
re-frames every downstream instruction word — each opcode cell becomes an operand
of the previous word — which is a frameshift in the strict sense and very nearly
always lethal. Biology has both, and in-frame indels are the ones that survive to
be seen. Out-of-frame steps are left to the point mutator, which can already
reach any single cell.

*The harness's own absolutes move too.* `predict_entry` (= `BULK_START`) and
`replicate_entry` (= 432) are fixed addresses the harness restamps on every
child, so a step landing below them leaves the germline program somewhere other
than where the harness jumps. Measured over real draws: 6.1% of steps at `n_min`,
6.6% at `L = 1200`, 1.8% at 4096, 0.6% at 16000. Such a child still predicts; it
loses its own replication chemistry and falls back on the harness background — a
duplicate that broke its promoter, which is how biology's duplicates usually
fail. It is not separable from the benefit: an insert is expressed *because* it
lands in running code, and displacing what follows is the same event from the
other side.

*What still breaks, honestly.* Downstream **absolute** references are retargeted:
cells after the insertion point have moved, and `u < 1024` names a position, not
content. That is the price of the copy being expressed at all, and it is bounded
to the downstream side exactly as a DNA frameshift is. **Relative** references
inside the copied segment are measured from their own instruction word, so they
carry their displacement and point into the copy — the duplicate is internally
self-consistent for exactly the addressing mode position-independence was built
for, which is the half of Ohno's model that matters.

*How Ohno-correct it is.* The copy's instruction words are its own and can drift
without touching the original. Its **absolute** data references mostly cannot: an
absolute operand in the copy names the same cell the original names, so the twin
recomputes into shared state rather than into its own. That is right for the
ports and wrong for a routine's scratch cells, and it is not a rare case —
measured, the shipped seed's live operands are **100% absolute** (every target it
plants sits below `ADDR_ABS_WINDOW`), and a gen-0 population at `seed_frac 0.5`
averages **63.6%**. So a fresh duplicate is closer to a shared-state twin than to
an independent one, and the road to neofunctionalisation runs through mutations
that make its references local: the absolute/relative split is a single threshold
at cell value `0.5`, so one log-uniform step on one operand cell converts a shared
reference into a copy-local one.

*Separating the channels.* A tandem insert moves existing cells, and the birth
readouts compare parent and child index by index — so without care one length
step reads as a mutation storm over half the tape, which is the same defect the
old max-length scan had, moved to a new operator. `length_step` therefore returns
the `LengthEdit` it made, and `birth_delta` / `apply_residual_entropy` compare
against a parent re-cut by the same edit. Displacement lands in `birth/length_*`
(rungs); only real content change lands in `birth/cells_*`, which is what Eigen's
error threshold is judged against.

*One exception, deliberately.* When the **organism itself** asks to be longer by
writing `LEN`, the harness pads at the end and shifts nothing. The request was
for tape, and the program that made it computed its absolute addresses against
the layout it was standing in; a tandem insert would move cells out from under a
program mid-birth in response to a request it had no way to know would be granted
at that offset. The new cells are filled from the organism's own bulk rather than
blank tape, and they are reachable but not on the instruction path — an organism
that asked for scratch got scratch.

*The walk must not drift.* Rent is meant to be the only systematic force on `L`,
and getting deletion wrong breaks that quietly. Drawing the deletion with the
same **cell count** as the duplication looks symmetric and is not:
`log(1+x) + log(1−x) < 0`. Measured on the real operator over 200k draws per
length, `E[Δlog2 L]` came out at −0.051 at 4096 and −0.060 at 8192, and 200
unselected steps — no rent, no selection, nothing but the operator — pulled a
lineage from 8192 down to a median of 1760. A complexity ratchet cannot work if
`L` cannot hold a gain.

So deletion is the inverse **in ratio**: growth multiplies the bulk by `1 + f`,
deletion divides by it, which removes `W·f/(1+f)` words for a duplication of
`W·f`. Interior drift is then zero by construction — re-measured at +0.0030 at
4096 and +0.0010 at 8192 — and the same walks settle at a median of ~4200 from
every starting length, the geometric centre of `[n_min, n_max]`.

The direction is chosen among the directions the drawn magnitude *fits*, and a
draw that fits neither is refused. Choosing direction first and refusing an
infeasible one turned half the length budget into no-ops at the floor (24% of
births firing at `p = 1.0` instead of 52%), exactly where a lineage most needs to
move. Shortening the segment to fit is worse than either: the shrink draw's range
is wider than `L − n_min` at every length, so a fixed share of shrinks land
exactly on the floor — 29.8% of them at `L = 1200` — which is an absorbing pile,
not a boundary. The price is rent, not
damage. At `mem_coeff = 0.002` and the shipping budget the doublings cost
`0.0051` (1024→2048), `0.0099`, `0.0187`, `0.0336` (8192→16384) of score: because
`mem ≪ B` keeps the `ln` nearly linear, **each doubling costs about twice the
last**, so the restoring force grows with length by itself and no extra length
penalty is warranted. The first one is cheap against the 0.049 first rung of the
learning ladder; unbounded bloat is not. `birth_length_p = 0.02` still tries
~160 duplications per generation at `pop = 16384`.

**Watch `program/mean_eff_len`, not `genome/mean_len`.** Duplication grows `L`
whether or not the copy ever runs, so a length curve can draw a ratchet made
entirely of junk. Effective program length — distinct IP sites that executed
*and changed a cell* — only moves when the organism actually runs more distinct
code. It is deliberately an absolute count and **not** a coverage fraction: a
coverage metric divides by instruction-word capacity, so a duplication halves it
while the program is unchanged and the readout reports a neutral event as a
collapse. It also excludes instructions whose destination dangles, which run and
are charged and provably do nothing — otherwise a body of dangling words reports
a long program.

**`birth/frac_chem_exhausted` separates a quiet replicator from a broke one.**
`birth/cells_before ≈ 0` has two causes that matter differently: the parent's
replication program copied faithfully and changed nothing, or it ran out of
compute partway through. `birth/chem_insn_frac` (mean share of the offered
instructions that actually executed) and `birth/frac_chem_exhausted` (share of
births that stopped early because they could not afford the next word) tell them
apart. A rising exhausted fraction means replicators are reaching for tile ops
they cannot pay for — the phase budget, not the chemistry, is the binding
constraint.

### Forbidden as primary engine

Uniform per-cell mutation rate independent of structure (crushes long genomes).

This is not advisory. A per-cell rate `p` caps maintainable complexity at Eigen's
error threshold: `F ≲ ln(s) / −ln(1−p)` functional cells for selective advantage
`s`. Since `p` does not depend on `L`, that ceiling is *constant* in length — what
collapses as genomes grow is the maintainable **fraction** `F/L`, so a long genome
can only ever be a short program in a sea of junk. A 5%-of-`L` residual target put
the ceiling at ~20 cells ≈ 5 instructions (~2 at a realistic `s = 1.5`), which is a
constant-motor emitter and nothing more; the `full_cp5`/`full_cp6` collapse to a
single output character was the population sitting exactly on it, not a local
optimum it failed to escape. An absolute dose `μ` gives `p = μ/H` over the `H`
heritable cells, so `F ≲ ln(s)·H/μ` grows with length. Measure before changing
this: `cargo run --release --example mutation_load`.

### Held-out scoring runs train-length lives

A life longer than a train life is a different machine from the one selection
ranked, in either share mode: under the auto share (`hard_ops_budget /
n_bits`, read off the window being evaluated) a 4×-longer val stream scored as
one life runs at a 4×-smaller ops-per-step share; under the default fixed share
the per-step allowance holds but `hard_ops_budget` is per-*life*, so the same
stream exhausts the budget a quarter of the way through and runs the rest
frozen. Val and the val preview are therefore scored as consecutive
`train_bytes`-length lives, each with a fresh machine and the full budget. A
trailing remainder too short for a full window is dropped for the same reason,
and `baseline::report_windowed` drops the identical bytes so both sides of every
comparison see the same stream.

**Exactly train-length, not near-equal.** Splitting the whole slice into
`round(total/target)` equal pieces loses nothing but leaves every window up to
`1 + 1/(2k)` times `target` — 25% at the `val_bytes = 2·train_bytes` floor
`Config::validate` allows, i.e. 20% off the training allowance, reintroducing
the confound in the one place the design says there must not be one. The cost of
dropping instead is at most `target − 1` bytes and exactly zero at the shipping
16384/4096.

## Population dynamics

1. Evaluate all individuals on a **shared** train bit slice (same bytes → fair ranks).
2. Rank by selection score ascending (`bpb` plus compute rent).
3. Elites preserved — **off by default** (`--elite 0`); the gate already keeps
   the best quarter eligible, so freezing individuals only removes variation.
4. Fill remainder: parent sample (below); optional crossover; replicate.
5. Periodic **val** eval of elites / best on held-out bits; report `val_bpb`.
6. Stop: generations, target bpb, or wall clock.

### Parent selection is order-based

Selection reads the *ordering* of scores, never their numeric spacing. Two
schemes ship (`--selection`, default `rank`):

- **`rank`** — 95% exponential exploitation inside the top-`select_frac` gate,
  with the decay length in ranks:
  `w_r ∝ exp(−r / (select_rank_temp · pool))`. The effective parent count is
  `≈ e · select_rank_temp · pool` — set by the configuration, with ties the only
  thing that moves it and moving it *up* (a fully tied gate reads `pool`). Tied
  scores share weight, because a converged population ties constantly and the
  sort order is the genome index. The remaining 5% of births use one randomly
  shifted systematic grid across the full finite ranking. This costs no extra
  evaluations, but does spend offspring slots; it is not an elite, and every
  descendant takes the full mutation process. Its RNG is generation-namespaced,
  so enabling it leaves future rotating windows and baseline parent pairs
  identical. Broad lineages can bridge transient rank reversals, while narrow
  or repeatedly losing lineages can still disappear.

- **`qd`** — a MAP-Elites behaviour archive (`pop/archive.rs`). This is the
  selection half of the answer to the clock plateau, and it exists because that
  plateau is **deception**, not a sampler defect: every intermediate on the
  road from the byte-position marginal to conditioning scores *worse* than the
  clock, so any scheme that ranks on the objective — rank included — starves
  the road every generation. The archive bins organisms by behaviour and keeps
  the best charged score per occupied cell; parents are drawn **uniformly over
  occupied cells**, so a sensor-reading organism at 6.5 bpb keeps re-earning
  its niche each generation while the objective still rules within each cell.
  (Ownership is per-generation, not tenure: only the ctx axis is probe-fixed —
  the emit and description axes read off the rotating window, so organisms can
  migrate cells and be evicted where they land.)

  Descriptors (12 × 8 × 8 grid): mean emission width (`n_pred / n_steps`;
  widths 1..8 get one bin each, then octaves to 168), context dependence
  (mean per-bit absolute prediction change on one fixed normal/ablated probe:
  lag-8 and older sensor history is replaced by the absent marker while the
  newest truth and current-byte prefix are preserved; **exact zero is its own
  bin — causal invariance**; unlike the retired signed sketch projection, L1
  changes cannot cancel; CPU/CUDA parity is asserted in
  `tests/gpu_parity.rs`). The intervention deliberately preserves `pos-1` at a
  byte boundary as the teacher-update channel, so a model using only the prior
  byte's final bit for that boundary prediction is a documented blind spot.
  The third axis is description bits
  (log-spaced). The archive is **rebuilt from scratch every generation**: last
  generation's elites rejoin the candidate batch and are re-scored on the
  current train window, so incumbent-vs-challenger comparisons are same-window
  — an archive keeping stale records would fill with window luck (sd ~0.077
  bpb, larger than most real improvements).

  Under uniform-over-cells draws `select/effective_n_realized` equals the
  occupied-cell count — tens, far below rank's ~1113. That is not the softmax
  collapse returning: the softmax lottery was fatal because a lineage that
  lost the draw died, re-rolling standing variation every generation; here an
  elite survives without being drawn at all, so persistence is decoupled from
  parent-draw multiplicity.

  The champion and early stop stay keyed on held-out val bpb regardless of
  scheme. Readouts: `qd/cells` (the parent pool), `qd/ctx_cells` and
  `qd/ctx_nonzero_frac` (occupancy outside exact causal invariance — still
  cheap for random tape that happens to consume old sensor slots, so watch the
  score rather than celebrating the first nonzero), and
  **`qd/ctx_best_score`** — the
  best charged score standing in a `ctx > 0` cell. That number closing on the
  archive best is the actual discovery signal: a causally cross-byte predictor
  becoming competitive. Population aggregates
  (means/medians, genome-length stats) cover the pop-sized child cohort only,
  so they stay comparable across schemes. `rank` remains the default until qd
  is measured against it on a full run.

#### ε-lexicase was measured, lost, and was removed

ε-lexicase over per-case errors of the train window was implemented (two case
partitions: `contiguous` stretches of text, and `lane` — bit `p` in case
`p mod C`, at `C = 8` the eight bit-lanes of a UTF-8 byte, the axis the ladder
8.0 → 6.0846 → 5.0427 → 3.9789 runs along) and measured head-to-head on
identical, truncation-advanced populations at pop 2048 (job 1632), reporting
realised `effective_n` = `exp(H)` over 2048 parent draws:

| gen | lane C=8 | lane C=16 | contiguous C=8 | contiguous C=16 | rank |
|---|---|---|---|---|---|
| 0 | 8.0 | 10.8 | 1.0 | 1.0 | 316.6 |
| 4 | 37.5 | 36.3 | 10.0 | 10.0 | 143.0 |
| 8 | 15.3 | 19.1 | 1.0 | 1.0 | 139.7 |
| 12 | 31.6 | 34.6 | 12.9 | 23.3 | 174.7 |
| 16 | 8.4 | 11.2 | 1.5 | 2.5 | 221.6 |
| 20 | 10.8 | 10.0 | 4.9 | 6.5 | 220.1 |

Lane beat contiguous 3-10× (contiguous repeatedly hit `1.0` — one parent for
the whole generation, argmax by another name), and neither came close to rank:
8-38 effective parents out of 2048 against rank's 140-320. The `disagree`
statistic explains why: cases cut from one text window separate a random pair
of organisms only 0.2-28% of the time, and a case that cannot separate two
organisms cannot keep the weaker one alive. Lexicase's power in GP comes from
genuinely independent test cases; a single text window does not supply them,
whichever way it is cut.

The plumbing (~1000 lines: `--selection`, `pop/lexicase.rs`, per-case error
collection on both backends, `examples/lexicase_cases.rs`) was removed with the
measurement retained here. Revisiting requires genuinely independent cases —
several *disjoint* corpora, say — and is a deliberate re-implementation, not a
flag flip.

#### Why the score softmax was removed

Selection used to be Boltzmann with `τ = select_temp · (s_max − s_min)` inside
the gate. Because τ tracked the score *range*, the sampler sharpened exactly as
the population converged. Measured on `runs/btcheck`:

| | gen 0 | gen 24 | min |
|---|---|---|---|
| `select/pool` | 512 | 512 | 512 |
| `select/effective_n` | 507.5 | **2.90** | **1.28** |
| `select/temperature` | 3.905 | 0.0019 | 0.0006 |

The schedule was inverted — near-uniform sampling while everything was equally
bad, near-argmax exactly when the differences were subtle and noisy. That is
fatal on this ladder specifically: the first rung out of the constant emitter is
worth 0.026 bpb (`examples/online_prize`) against generation-to-generation window
noise of sd 0.077 (`examples/selection_snr`). With ~2 effective parents a
63%-accurate signal is a lineage lottery re-rolled every generation and no
standing variation survives to accumulate. `runs/full_bit1` (job 1587, 16384
agents, the last run under the old sampler) early-stopped at gen 270 with
`val_bpb` 5.7785 — the byte-position marginal — flagged `CLOCK (motor moves but
never reads the sensor)`, `ctx_dep` 0.0.

`select/effective_n_realized` — `exp(H)` over the generation's actual parent
draws — is the statistic to watch. It counts
`pa` only (the lineage the child continues; `pb` donates material to the
`crossover_p` share of births), and it carries a Miller-Madow correction, without
which one draw per child over a whole gate reads a permanent ~8% low against the
design value at `pop = 16384` — and ~22% low at a 512-agent pool. That correction
is exact for iid exploit draws and only approximate for the systematic reserve;
compare it to the complete mixture target `select/effective_n`, while
`select/exploit_effective_n` retains the gated-only diagnostic.

Default knobs (CLI-overridable):

| Knob | Default |
|------|---------|
| `n_init` / `n_min` (tape cells) | 1024 (= `ADDR_ABS_WINDOW`) |
| `n_max` | 16_384 (= `ABSOLUTE_N_MAX`) |
| `pop` | 10_000 (smoke 512; full 16_384) |
| `hard_ops_budget` | 8_388_608 (= `ops_per_step · 8·train_bytes` at the defaults — per life, and the rent denominator; `0` = that derivation explicitly, which keeps rent invariant when the window scales) |
| `ops_per_step` | **128** (fixed physics constant — affords an aligned `BlockMac` (64), not a maximally misaligned one (2160); equals the old auto share at the default budget and window; `0` = auto `hard_ops_budget / (8·train_bytes)`) |
| `mem_coeff` | 0.00525 |
| `replication_ops` | **0** (chemistry opt-in; on, it was 95–99% of birth mutation load) |
| `crossover_p` | **0** (off; measured overwhelmingly destructive) |
| `seed_frac` | 0.5 |
| `chain_seed_share` | **0.5** (share of handcrafted seeds using the corpus-blind online chain scaffold; 0 restores legacy initialization) |
| `chain_bridge_seed_share` | **0** (share of chain seeds with the typed lag-8 activation control; 0 leaves the executable garden fully untyped) |
| `chain_low5_seed_share` | **0.05** (share of chain seeds using the constructed previous-byte-low5 learner; old serialized configs default to 0) |
| `select_frac` | 0.25 (top-quarter exponential exploit gate) |
| `select_rank_temp` | 0.1 (decay length / gate size, in ranks → τ_r = 409.6 ranks, ~1113 effective parents at pop 16384; ties raise it, ceiling 4096) |
| `select_explore_frac` | **0.05** (systematic full-support birth reserve; no extra eval, no elites; old serialized configs default to 0) |
| `selection` | `rank` (default) or `qd` — MAP-Elites behaviour archive; see *Parent selection is order-based* |
| `birth_heavy_tail_p` | 0.1 (share of births drawing the fast-GA power-law dose `min(⌊u^-2⌋, 64)`; the rest keep the constant `birth_mutation_cells`) |
| selection score | `bpb + κ·ln(1 + compute/B_ref) + description_bits/bytes`, κ = 0.25 (additive compute rent + the model half of the two-part code, both priced in bpb) |
| `elite` | 0 (off; optional ablation only) |
| `train_bytes` | **8192** (smallest window where charging description length is resolved for the learner; landed together with the charge and the doubled budget) |
| `val_bytes` | **4000000** (named validation never joins the train pool) |
| `early_stop_patience` / `early_stop_delta` | 200 gens / **0.05** bpb on held-out val (sized against the ~0.077 window sd; 1e-4 could never fire) |
| `ε` | 1e-6 |

## Data

### Sources

Primary path (repo-relative):

- `../parameter-golf/data/tokenizer_corpus/{train,val}.jsonl` — NDJSON `{"text": "..."}`.

Also accept:

- Raw `.txt` / `.bin` / `.utf8` byte files.
- Directory of such files.

### Pipeline

1. Load text → UTF-8 bytes (skip invalid by lossy or require valid UTF-8).
2. Concatenate documents with a single `0x0A` separator (or EOT byte `0x00` option).
3. Expand to bits MSB-first: byte `b` → bits `(b>>7)&1, (b>>6)&1, …, b&1`.
4. Freeze train/val split by **byte** counts from CLI.
5. Cache bit vector in memory for the run (`Vec<u8>` packed or `BitVec`).

### bpb

\[
\mathrm{bpb} = \frac{1}{n_{\mathrm{bytes}}} \sum_{t=0}^{8 n_{\mathrm{bytes}}-1}
\big[ -x_t \log_2 p_t - (1-x_t)\log_2(1-p_t) \big]
\]

Report also:

- mean NLL bits/bit  
- unigram baseline bpb on same slice  
- best / median / p10 population bpb  

## Baselines (harness only, not organisms)

1. **Constant** \(p=0.5\) → 1.0 bits/bit = 8 bpb.  
2. **Unigram** empirical \(P(bit=1)\) on train slice (or per-byte-position later).  
3. Optional **order-k Markov** on bits (k≤8) for a stronger floor.

4. **Byte-position marginal** — Laplace `p[b]` for each of the 8 bit positions
   within a byte. This is the *strongest static predictor available for free*
   once an organism is byte-aligned, and the attractor evolution falls into.

5. **Categorical unigram / order-1** over *whole bytes* (`cat_unigram`,
   `cat_markov1`). These are logged as the rungs above the emitter — and on the
   raw bit substrate they are **expressible**, which they were not before. See
   below.

Baselines use **zero** organism ops; they bound “structure found.”

### The ladder (measured)

Under the codepoint head, every predictor in this system — baselines and
organisms alike — was a product of 21 independent Bernoullis over a codepoint's
binary expansion, because that was the shape of the motor patch. Such a product
**cannot represent a categorical distribution**: no way to say "either `a`
(0x61) or `b` (0x62)" without also putting mass on 0x60 and 0x63. The whole
learnable prize inside that head measured **~0.11 bpb**, near-flat in window
size, while a one-table categorical unigram paying full two-part freight cleared
the best expressible organism by 0.71–0.90 bpb. The structure was in the data
and unreachable through the I/O contract. That was a ceiling, and it is what the
raw-bit substrate exists to remove.

**It is removed by the chain rule, not by a bigger head.** At an emission width
of one bit (`K_OUT` decoding to 1) the
sensor holds the already-revealed prefix of the current byte, so the product
over steps telescopes into the exact joint: a program mapping that prefix to a
probability *is* a byte-level categorical model. `examples/representation_tax.rs`
confirms the identity numerically — the `m = 1` row of its tax table reads
0.0000 in every block, in-sample and held-out. Nothing about the contract stands
between an organism and `cat_unigram` now; only the cost of building the
multiplexer tree does. That is the difference between a ceiling and a climb.

The ladder, end to end on one 65536-byte window (`examples/bit_ladder.rs`, every
emitter row a real tape through `eval_genome`):

| rung | bpb | how it is reached |
|------|-----|-------------------|
| blank tape | 8.0000 | nothing |
| constant emitter, unaligned | 7.88 | tune the motor cells at any `m` |
| **byte-aligned** constant emitter | **6.0846** | land `K_OUT` on a multiple of 8 — *one cell mutation* |
| byte unigram (chain within the byte) | 5.0427 | `m = 1` plus a prefix→probability map |
| byte order-1 (bigram over bytes) | 3.9789 | the above, conditioned on the previous byte |

The first two rungs are worth 1.9 bpb between them and are reachable by the
mutation operator with no program at all (`examples/reach_horizon.rs`) — against
a 0.11 bpb *total* prize before. Every pressure in the score is now small
against the ladder rather than comparable to it, which is the property the
migration was for.

What has *not* changed is that the shipped reference organisms do not climb it
yet: `learner/lag1_lerp` sits at 5.76–5.89 in `examples/description_length.rs`,
short of the 5.04 unigram rung. The gap is now a construction problem, which
evolution can work on, rather than a representational one, which it cannot.

Caveat on how far to read the categorical lines: both are in-sample, and
`cat_markov1` is the optimistic one — `V²` bigrams on a `V ~ 82` alphabet over a
few thousand bytes, so its held-out value is materially worse (not measured
here). Neither reserves escape mass for unseen symbols, so neither is a valid
code out of sample. **`cat_unigram` is the solid line**; `cat_markov1` is an
in-sample bound. Evolve prints both every run.

### Description length is measured, and charged

`bpb` prices the residual and `L` prices the tape, but neither prices the
organism's **information content**: a motor patch of hand-tuned constants and a
loop that recomputes those constants are charged identically. The honest total is
a two-part code, `L(model)/bytes + L(data | model)/bytes`.

`chem::CellTrace` measures the first term. A cell is a **parameter** iff the life
reads it before ever writing it — a cell the program writes first is
reconstructed, so its birth value carries no information however specific it
looks in the genome.

**There is no bits-per-parameter knob.** Each parameter contributes one symbol
to a blank/nonblank **flag sequence** — `0` means its inherited value is the
substrate's exact blank `0.5`, `1` means a nonblank payload follows — and that
sequence is coded by `chem::kt_flag_bits` (see *The blank/nonblank flag
sequence* below). Nonblank parameters are then charged at the resolution the
physics decodes them at (`chem::CellRole`):

| role | bits | why |
|------|------|-----|
| opcode cell | 4 | `log2(NUM_OPCODES)` |
| address cell | 11 | `log2(ADDR_UNITS)` |
| IP | `log2(n)` | one of `n` tape positions |
| soft port width | 7.39 | `log2(MOTOR_BITS_MAX)` — one of 168 stream widths |
| fitted magnitude | `0.5·log2(steps)` | resolves to `1/sqrt(steps)`; one observation per **emission step**, not per scored stream bit |

The flag code is Kraft-valid and applies to every cell and role, not just
online tables. It makes known blank state cost a fraction of an activation bit
instead of pretending that 255 corpus-blind `0.5` cells are 255 fitted
magnitudes. A cell written before it is read still costs zero because the life
reconstructs it.
For a nonblank cell used in several roles, decoder partitions need not be
nested. Its payload is therefore the conservative joint-partition bound
`log2(sum(2^role_bits))`, not merely the largest marginal rate; for one role it
reduces exactly to that role's rate. An infinitesimal inherited mutation away
from `0.5` therefore pays the full activation payload—the intended sparsity
cliff.

Every discrete payload is charged at `log2(distinct decoded outcomes)`: behaviour
depends on what a cell decodes **to**, never on the cell's own float resolution,
so that is the only defensible marginal convention and it is used uniformly.
Joint use merges those decoder partitions as above.

This matters more than it looks. A plain nonblank instruction word is one
`1+4`-bit cell and three `1+11`-bit cells, so *any* single average rate both
over- and under-charges the same word, by amounts comparable to the margins
below. Reading the rates off the decoders removes the choice.

#### The cross-byte learner is sample-starved, not context-starved

`examples/context_width.rs` simulates the *estimator* rather than the substrate
— same protocol (fresh blank table per window, teacher-forced, one fixed-rate
EMA per cell, first byte blind and non-updating) in plain arithmetic, so a
variant can be priced before a tape is written for it. It reproduces the
shipping tape's 4.2959 exactly, which is what licenses reading the rest as
upper bounds on what building each variant could buy. All rows: 488 held-out
windows, EMA rate swept per row.

| context on previous byte | classes | cells | fits `ABSOLUTE_N_MAX`? | val bpb | vs shipping |
|---|---:|---:|---|---:|---:|
| none (order-0) | 1 | 255 | yes | 4.8429 | +0.5470 |
| `& 7` | 8 | 2040 | yes | 4.5541 | +0.2582 |
| `& 15` | 16 | 4080 | yes | 4.4150 | +0.1191 |
| **`& 31` (shipping)** | 32 | 8160 | yes | **4.2959** | — |
| `& 63` | 64 | 16320 | no | 4.2925 | −0.0033 |
| `& 63`, case-folded | 64 | 16320 | no | 4.2816 | −0.0143 |
| full byte (true order-1) | 256 | 65280 | no | 4.1886 | −0.1072 |

**Widening the context is not worth building.** Doubling to six bits buys
0.003 bpb and does not fit; even the *full* order-1 table — 4x past the address
frame — buys 0.107. The touched-cell column says why: at 32 classes only ~1500
of 8160 cells are reached in an 8 KiB window, so each carries a handful of
observations, and more classes divide the same evidence into more cells.

The binding constraint is what the estimator does with two observations:

| estimator at 32 classes | val bpb | vs shipping | buildable? |
|---|---:|---:|---|
| EMA per `(node, class)` (shipping) | 4.2959 | — | ships |
| `avg(order-0 EMA, order-1 EMA)` | 4.2243 | **−0.0716** | **yes** — one `avg`, 255 extra cells |
| KT counts per `(node, class)` | 4.1238 | −0.1721 | needs division |
| KT counts backed off to order-0 | 4.0515 | **−0.2443** | needs division |

Backing a sparse conditional table off to the coarser model is worth **2.3x
more than full order-1 context**, and the cheap blend alone beats six-bit
context by a factor of twenty. So the next construction on this line is a
second, order-0 table blended into the order-1 one — not a wider table — and
the standing question for the ISA is whether the lack of a division op is what
caps this family at ~4.22 instead of ~4.05.

#### The within-byte emission order is already optimal (built, measured, removed)

MSB-first is a design lock, but it looked like a free one: permuting which bit
of a byte is emitted at which step re-indexes the same context tree, so it costs
no cells and changes no arithmetic. It is also the obvious suspect for the
**four-level flat** on the chain-rule road — depths 0–4 buy ~0.00 bpb because
under MSB-first the early splits carry almost no entropy (the high bit of a
UTF-8 byte has `H = 0.0645`). Front-load the entropy, the argument goes, and the
road pays from level 1.

That argument was implemented in full — eight heritable sort-key cells at
`1016..1024`, quantised and **stably** sorted so blank ties decode to the
identity and one cell mutation moves exactly one bit; latched at birth so a byte
cannot have one bit scored twice and another never; charged `log2(8)` per key
cell; CPU/CUDA parity on permuted schedules including NaN keys — and then
removed, because it is wrong. The measurement is kept in
`examples/context_width.rs`.

The entropy analysis itself holds up. Over all `8!` permutations of the corpus
byte histogram, the payoff-optimal order is `06243157`; it is stable across five
disjoint 4 MiB slices and the train-chosen order is the val-optimal one at every
depth, so it is a real property of the text and costs only `log2(8!) ≈ 15.3`
bits to name. But it is computed against a **fully fitted** tree, and the
organism never has one:

| under the real online learner, 488 held-out windows | val bpb | vs MSB-first |
|---|---:|---:|
| MSB-first `01234567` (shipping) | **4.2959** | — |
| entropy-optimal `06243157` | 4.3402 | **+0.0443** |
| best of 400 randomly searched orders | 4.2959 | +0.0000 — *it is MSB-first* |

MSB-first ranks **1 of 400** orders searched under the objective (tuned on 122
windows, confirmed on all 488). And on the *road*, where the entropy argument
should be strongest because a shallow tree is not yet sample-starved, the flat
survives the reordering intact:

| tree depth | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MSB-first | 5.9790 | 5.9790 | 5.9767 | 5.9651 | 5.9004 | 5.7319 | 5.5149 | 5.1862 | 4.8425 |
| entropy-optimal, Δ | +.0000 | +.0000 | +.0020 | −.0026 | +.0301 | +.0543 | +.0946 | +.0409 | +.0409 |

Worse or neutral at eight of nine depths; the single win is −0.0026 at depth 3.

**Why the entropy argument fails: front-loading information also front-loads
branching.** A high-entropy first split sends traffic down both children and
fans the tree out evenly, so every node sees a fraction of the window.
MSB-first's near-constant high bit keeps almost all traffic on one branch, which
*concentrates* evidence — and a learner with ~1500 reached cells and a handful
of observations each is limited by estimation error, not by where the
information sits. The flat is not the order; it is that a shallow tree has
nothing to condition on yet.

So the emission order is not a free knob but a strictly negative one: any drift
off MSB-first costs bpb *and* the description bits to name itself. Revisit only
with an estimator that is not sample-starved — which is the same blend/backoff
question as the previous section, one level down.

#### The blank/nonblank flag sequence

The flags were originally charged a flat bit each. That is the *uniform-prior*
code for a binary string, and on this substrate the prior is wrong by a lot:
`0.5` is the distinguished blank, `blank8` exists precisely to make blank runs,
and any organism that indexes a table sweeps thousands of still-blank cells. A
flat bit charges each of them a full bit to announce that it holds the default.

The measured size of that mismatch (`examples/description_code.rs`, **64 windows
x 8192 B** drawn from the train pool, mean +- sem — how many cells an online
table reaches depends on the text it reaches them with, so `m` is itself a
random variable and a single-window split is noise):

| organism | read-first `m` | nonblank `k` | flat flags | KT flags | flat bpb | KT bpb | paired Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| constructed cross-byte learner (9184) | 1683.8 ± 33.9 | 177.0 (10.5%) | 1683.8 b | 819.0 ± 5.2 b | 0.4035 | 0.2980 | **−0.1056 ± 0.0035** |
| evolved compact tape (`low5_rank`, 1024) | 240.5 ± 2.2 | 109.1 (45.4%) | 240.5 b | 242.7 ± 1.9 b | 0.1487 | 0.1490 | **+0.0003** |
| pre-seed champion `refval1` (1024) | 27.0 | 27.0 (100%) | 27.0 b | 3.2 b | 0.0311 | 0.0282 | −0.0029 |

So the flat bit was a **0.106 bpb architecture-specific tax** on the learner —
it was charged 0.2056 bpb of flags where the honest code charges 0.1000 — and
the tax falls almost entirely on organisms that learn online into blank tables.
Note the sign of the middle row: the tape nearest a balanced flag sequence is
charged **more** under KT, not less. That is the no-discount property below,
observed rather than asserted.

`chem::kt_flag_bits` codes the sequence with the Krichevsky-Trofimov estimator,
the parameter-free universal code for an unknown-bias Bernoulli source. No rate
is chosen, so this introduces no knob, and it is the same MDL family as the
`0.5·log2(m)` `Value` rate above. Three properties are pinned by unit test:

- **Kraft-valid** — the mass over all `m+1` count-classes sums to ≤ 1, so it is
  a code and not a discount.
- **No discount for dense tapes** — at `k/m = 1/2` KT charges the flat rate
  *plus* its universal redundancy `~0.5·log2(m) + 1`. The incumbents therefore
  pay marginally **more** than before, which is the direction that matters: this
  change must not work by quietly making the competition cheaper.
- **Non-monotone in `k` only in the near-dense corner, and negligibly.** Because
  the code is exchangeable, an all-nonblank flag sequence is *more* predictable
  than one with a single blank in it, so filling that last blank moves the flag
  cost by `log2((m−k−0.5)/(k+0.5))` — negative once `k > (m−1)/2`. The cheapest
  role payload (4 bits, an opcode cell) dominates that slope across the whole
  ordinary regime, so total charge is strictly increasing in nonblankness
  wherever real organisms sit; the densest competing tape is ~45% nonblank. In
  the corner the largest achievable saving is `log2(2m−1) − 4` ≈ 7 bits at
  `m = 1024`, or 0.0009 bpb on the default window — three orders of magnitude
  under the rungs being selected on. Under the retired flat code this direction
  was impossible, so it is pinned by test rather than left to be rediscovered
  and "fixed".
- **Exchangeable** — the cost depends only on `(m, k)`, never on touch order.
  Both backends therefore sum the `k` ones before the `m − k` zeros: same math,
  same evaluation order, and every term is non-negative so the sum cannot
  cancel. CUDA reads the pristine `genomes` buffer rather than the mutated
  `c_workspace`, so *birth* blankness is what both backends test even for a
  self-modifying tape.

What a large blank table costs, it costs through the compute rent, which prices
`L` directly — not through a description charge for cells that carry no
parameter. This decided a live selection failure rather than a cosmetic one: on
488 held-out windows the cross-byte learner beat the evolved compact organism on
98.0% of windows under the flat flag and **100.0%** under KT, its worst-case
per-window margin moving from −0.0605 to +0.0817.

Two-part totals, every subject refit on the window it is scored on, **64 windows
averaged per row** (`examples/description_length.rs`). Positive means the learner
wins:

| train window | static − learner | verdict |
|--------------|------------------|---------|
| 4096 B  | −0.0172 ± 0.0138 | unresolved |
| 8192 B  | +0.0558 ± 0.0164 | learner wins |
| 16384 B | +0.0836 ± 0.0060 | learner wins |
| 65536 B | +0.1252 ± 0.0100 | learner wins |

So the term is not wrong — it is **window-dependent**, and the retired
`train_bytes = 4096` default was the one setting that could not pay for the
learner. The crossover is between 4096 and 8192, and above it the margin grows
monotonically with the window.

An earlier version of this table had the 65536 row at +0.0367 — *smaller*
than 16384 — and correctly blamed the per-step allowance, not the code length:
the share was then auto-derived as `hard_ops_budget / n_bits`, which at 65536
bytes under the old 4194304 budget was **8 units per step**, and the reference
learner's 17-instruction body does not fit in eight. That row measured a
starved organism. The share is now the fixed constant 128 and the sweep scales
the budget with the row (`hard_ops_budget = 0` semantics), so the starved
regime is unreachable from the shipping config; it survives here as the
sharpest available statement of why `train_bytes` and `hard_ops_budget` must
move together — see below.

**Correction.** This table used to be read off a single window per row and
placed the crossover between 16384 and 65536, calling the 16384 row "0.002 bpb,
unresolved". That was noise: the margins are hundredths of a bpb, single-window
totals swing by tenths, and the four windows were nested prefixes of one passage
at the head of the corpus, so window size and window content were confounded.
Every conclusion that rested on the old table — in particular "raise
`train_bytes` to 65536 first" — is superseded by the ± column above.

**The charge is live.** `AgentScore::from_life` adds
`description_bits / scored bytes` to the ranked score, and the defaults moved
with it as one change: `train_bytes = 8192`, `hard_ops_budget = 8388608` —
the same doubling on both sides, exactly like `mem_coeff` and the retired-ops
switch had to land together. The budget must scale because it is a per-life
total: it equals what a one-bit emitter spending its full 128-unit share every
step uses in exactly one life, so a longer window at a fixed budget cuts such
a life short while an eight-bit emitter never notices — `Config::validate`
rejects `ops_per_step · train_bits > hard_ops_budget` outright. Scaling both
together leaves the compute rent
exactly invariant (`fitness::score`,
`scaling_the_window_and_the_ops_budget_together_leaves_rent_untouched`), so
window size and objective stay separable knobs.

Both backends produce the trace: the CPU evaluator runs `eval_genome_traced`
(measured as the same physics — `traced_eval_is_the_same_physics_as_untraced`),
and the CUDA kernel keeps a per-cell role mask that reduces to
`description_bits` on device, one `f64` per agent downloaded. Parity is
bit-exact on the current toolchains and bounded at 1e-9 relative in
`tests/gpu_parity.rs` (`assert_description_parity`), the slack being `log2`
libm rounding only. A **stalled** word charges its opcode + three address
cells — the word was decoded to price it, and the stall is behaviour a
receiver must reproduce; its value operands were never read and stay free.
Run readout: `compute/best_description_bpb`, `compute/mean_description_bpb`.

The champion and early stop still key on held-out **val bpb**, not the charged
val total — deliberately. bpb is the project metric; description length is a
search-time regularizer, and every champion candidate has already paid it at
the train gate, so the val key picks the best raw compressor *among*
description-charged winners. The charged val total is logged every val pass,
so if a run ever shows the two keys disagreeing materially, revisit this
choice with that scalar in hand rather than by assumption.

Cost, measured at `--pop 16384` on this box (mlq jobs 1520/1523): median **17 s/gen
of eval** at 4096 and **255 s/gen** at 65536 — ratio 15.0 against a 16× window, so
linear. Eval only; birth is on top. 10 000 generations is therefore ≥2 days at
4096, and roughly ×2 / ×4 / ×15 that at 8192 / 16384 / 65536.

#### The 8 KiB economy prices out the first conditioning rung (measured)

Three full runs (`full_cp6` 6.158, `full_cp7` 6.086, `full_bit1` 5.7785, then
`qd1` 5.7829) parked on the byte-position-marginal family, and the working
diagnosis was objective deception — a jump with unpaying intermediates. Three
measurements sharpened that into something more specific: **at 8 KiB windows
the completed rung itself does not pay, so the collapse is the cost model
telling the truth**, and the unpaying-intermediates story was true of the
destination, not just the road.

* `examples/jump_probe.rs` — 32 768 real births from the qd1 champion at
  forced doses 1–64 plus the shipping mixture, each scored on a fixed held-out
  window: ~0.4–5 % of births improve, best Δ **−0.0045**, median exactly 0
  (96.5 % of single-cell mutations are *exactly* neutral — flat landscape over
  a discrete skeleton). No birth moved up a ctx bin while clearing window
  noise (rate < 3.7e-4/birth, rule of three on the mixture row). At the doses
  the mixture actually draws, a third to half of the improvements come from
  the 2 % `birth_length_p` duplication channel, not cell mutation.
* `examples/hill_probe.rs` — a resumable (1+64) charged-score hill climb from
  the same champion, real birth operator, two economies. At 8 KiB the walk
  **strips context sensitivity to exact 0** while shedding description bits
  (429→416) and length (1076→1024): selection actively pays organisms to
  become purer clocks. At 64 KiB the identical operator and seed *keeps and
  grows* ctx (6.5e-5 → 1.1e-4). The collapse mechanism, reproduced in
  miniature in five CPU-minutes.
* `examples/rung_economics.rs` — the same three tapes (qd1 champion; the
  `genome::reference::adaptive_learner` conditioner; its matched idler,
  conditioning wired to a constant) scored under four economies, budget
  auto-derived so only the rents move:

  | window | champion | learner | idler | charged ordering |
  |--------|----------|---------|-------|------------------|
  | 8 KiB  | **6.0925** | 6.2796 | 6.3087 | champion first, by 0.187 |
  | 16 KiB | **6.0089** | 6.0685 | 6.1083 | champion first, by 0.060 |
  | 32 KiB | 5.9616 | **5.9523** | 6.0025 | learner first, by 0.009 |
  | 64 KiB | 6.0085 | **5.9686** | 6.0157 | learner first, by 0.040 |

  Description rent is `bits / window`, so the learner's ~2 600-bit tape costs
  0.320 bpb at 8 KiB and 0.040 at 64 KiB while its bpb advantage *grows* with
  the window (at 64 KiB its 5.8935 is **below** that window's static-marginal
  floor of 5.9426 — genuine conditional signal). The crossover sits near
  32 KiB. The `train_bytes = 8192`
  default was sized on the *bpb* gap (`static − learner` resolved at 8 KiB);
  the **charged** gap needs roughly 32 KiB to change sign. What this rung needs is
  window scaling (`--train-bytes 32768+` with `--hard-ops-budget 0`) — but
  see the next subsection before reading that as the plateau's diagnosis:
  the conclusion is specific to the *adaptive* rung's rent-to-signal ratio,
  and the chain-rule tape shows the big static rung pays at 8 KiB already.

Two operational findings from the same sweep:

* **The old qd ctx descriptor measured adaptation, not conditioning.** Calibrated
  on the learner/idler pair — identical tapes except conditioning — the sketch
  axis reads 8.98e-3 vs **9.55e-3** (idler *higher*), while the champion sits
  2+ decades below both at 6.5e-5. Any organism running an online EMA
  saturates the axis whether or not it multiplexes on context, so
  `qd/ctx_best_score` could not flag the discovery it was built to flag. It has
  since been replaced by the paired per-bit-L1 causal history ablation above;
  CPU tests pin exact invariance of the compact within-byte learner and a
  nonzero effect for the lag-8 positive control. A full multi-seed qd run is
  still required before promoting qd over rank.
* **Early stop patience interacts with qd.** `qd1` was stopped by the default
  200-gen patience at gen 285 — correctly for rank, where a 200-gen val
  plateau means convergence, but under qd the archive is *designed* to sit on
  plateaus while stepping stones accumulate, so a qd run needs
  `--early-stop-patience 0` (as `qd2` used) or a val-side rung it can climb.

#### The chain-rule tape: the big rung pays, and the road to it is priced (measured)

The section above is true of the rung it measured — the online-EMA
conditioner — and false as a general statement about conditioning. The proof
is `genome::reference::chain_rule_unigram`: the order-0 byte categorical as a
real tape, built and measured (`examples/chain_rule.rs`, unit tests at trace
level, CPU/CUDA parity in `tests/gpu_parity.rs`).

The construction settles design question #23's expressibility half. A 1-bit
emitter's sensor holds the current byte's revealed prefix, so the chain rule
is an identity — what was missing was a way to *index* 255 tree nodes by that
prefix. The ISA has one, undersold by its own docs: **operand cells are
ordinary writable tape**, so a program can compute an address value and store
it into the operand slot of a later instruction — a von Neumann indirect
load. Absolute address slots decode as `floor(c · 2048)`, so cell arithmetic
*is* address arithmetic, and the heap descent `node ← 2·node + 1 + bit` is
three `SatAdd`/`Mul` words on a cell holding `node/2048` (every quantity a
multiple of `1/4096`, exact in f32 because `ADDR_UNITS` is a power of two).
Seventeen instructions total — a 9-word one-hot ring for the byte phase, a
5-word gated descent, a poke, the indirect load, `Halt` — all cost 1, 17 of
the 128-unit step share. The trace test pins every emitted probability to its
fitted node's conditional; the parity test pins the self-modifying load to
the device kernel bit-for-bit.

**What does it score held out?** Fitted once on the first 64 KiB of the train
pool, then scored on 64 windows of the **val** side and, separately, 64 across
the train pool (what the train gate charges on). One- or two-window verdicts
are noise — the between-window spread runs ±0.08 on val and ±0.27 on the
pool — so both columns are 64 draws:

| tape | val bpb | val bpb − floor | below floor | train-pool bpb − floor |
|------|---------|-----------------|-------------|------------------------|
| champion (qd1) | 6.0810 ± 0.6547 | +0.1272 ± 0.4249 | 0/64 | +0.0684 ± 0.1334 |
| `marginal_emitter` | 6.0791 ± 0.7078 | +0.1253 ± 0.4897 | 0/64 | +0.0941 ± 0.1723 |
| **chain tape** | **5.1216 ± 0.7097** | **−0.8322 ± 0.4797** | **63/64** | −0.8419 ± 0.2280 |

(The raw-bpb sd is window difficulty, which is common-mode within a
generation — hence the paired `bpb − floor` column, and why that is the one to
read.)

Charged margin, champion − chain: **+0.6681 ± 0.1497 on val (64/64)**,
+0.6151 ± 0.1401 on the pool (63/64). Two things fall out beyond the headline.
The champion is statistically indistinguishable from the hand-built
`marginal_emitter`, so "the evolved champion is in the positional family" is
now *measured*, not inferred — and both sit **above** the analytic floor, i.e.
the champion does not reach the free static prior.

**The two-window validation defect is fixed.** The loader now preserves the
named `train.jsonl` / `val.jsonl` boundary even when a smaller validation tail
is requested, and the default `val_bytes = 4000000` covers nearly the complete
4,008,800-byte decoded validation text. The predecessor concatenated both files
and put all but the final 16 KiB into the rotating train pool, then keyed every
champion decision and early stop on a two-window estimate against a ±0.08
between-window sd. A validation pass scores only the small finalist set, so the
wider held-out estimate remains negligible beside population training.

The default-relative charge still gives an offline fitted table no free pass.
`CellTrace` charges cells a life *reads*, so tree nodes the window never visits
do not enter that life's transmitted model: a mean 1692 b (0.2065 bpb) per
8 KiB window, with 121 of 255 nodes reached. Which nodes are reached is itself
window-dependent, so all of this is measured over the same 64 held-out windows.
Charging all 255 birth values gives a conservative strict bound:

| convention | table+tape bits | bpb | margin vs champion |
|---|---|---|---|
| MDL, `0.5·log2 n` per node (defensible estimate) | 594 | 0.0725 | +0.8021 |
| default-relative — cells the life reads | 1692 | 0.2065 | +0.6681 ± 0.1497 (64/64) |
| strict — all 255 nodes at prefix + `Value` payload | 2297 | 0.2804 | **+0.5942 ± 0.1478 (64/64)** |

This table is stated under the **KT flag code** (see *The blank/nonblank flag
sequence* below). Because the chain tape's table is *fitted*, its flags are
nearly all "nonblank", so KT charges it marginally **more** than the retired
flat bit did (1682 → 1692 b) — the change moves this rung's margin up only
because it is measured against a champion, not because tables got cheaper.

**+0.5942 is the conservative all-node bound, not an estimate.** The
textbook per-parameter MDL convention — a parameter is worth `0.5·log2 n` bits
when `n` observations informed it — charges the strict tape nearly 4x less, because
only 163 of 255 nodes were observed by the 64 KiB fit at all and most of the
rest are rare enough that their probability is not identifiable to the
substrate's flat 8 b. The default-relative charge sits inside the bracket. So
quote **+0.59** and say it is a bound: the rung clears the bar under every
convention, and the reviewer objection ("your read-first rule flatters a
lookup table") is already priced in rather than left open.

One asymmetry is intentionally conservative: only the chain pays the all-node
correction, on the grounds that the champion carries no corresponding table.
Applying hypothetical unseen-cell charges to both would only move the margin
up; charging them to the chain alone understates its advantage.

**What the road costs.** Hold the scaffold perfect and degrade the *table*
past depth `d`, two fallbacks bracketing what a real intermediate would hold
— the level's byte-position marginal (best a positional arrival could carry;
depth 0 is then the incumbent model re-expressed at `m = 1`) and blank 0.5
(what fresh tape holds). Charged Δ against the champion:

| depth | nodes | 8 KiB marg | 8 KiB blank | 64 KiB marg | 64 KiB blank |
|-------|-------|-----------|-------------|-------------|--------------|
| 0 | 0   | +0.3338 | +2.2021 | +0.1849 | +2.1846 |
| 2 | 3   | +0.3322 | +1.1143 | +0.1829 | +1.0668 |
| 4 | 15  | +0.3172 | +0.3529 | +0.1527 | +0.2823 |
| 5 | 31  | +0.1653 | +0.1282 | +0.0010 | +0.0510 |
| 6 | 63  | **−0.0197** | **−0.0392** | **−0.1869** | **−0.1336** |
| 7 | 127 | −0.3132 | −0.3614 | −0.4907 | −0.4949 |
| 8 | 255 | −0.6333 | −0.6333 | −0.7888 | −0.7888 |

Three readings, and together they correct the conclusion this section
originally drew.

* **An `m = 1` entry toll.** A positionally-*perfect* organism that switches
  to one-bit emission is 0.334 charged worse at 8 KiB before it has learned
  anything. Of that, **0.140 is the `m = 1` − `m = 8` compute-rent difference
  (0.1785 − 0.0386), which the cost model makes window-invariant**; the rest
  is description on a table that does not condition yet. Window scaling
  removes the description half only: 0.334 at 8 KiB → 0.185 at 64 KiB,
  asymptote 0.14. (This toll is specific to arriving via the 255-cell
  scaffold; a minimal `m = 1` positional organism would pay the 0.14 plus a
  much smaller table. It is never zero.)
* **The first four tree levels are worth nothing.** bpb moves 5.8837 → 5.8650
  across depths 0–4, and depth 3 is *worse* than depth 0. The high bits of
  UTF-8 prose are already captured by the byte-position marginal; the entire
  prize lives in levels 5–8. So the objective assigns no gradient to the
  first half of the tree at any window size.
* **Break-even is depth 6** (63 nodes) at 8 KiB, and depth 5–6 at 64 KiB.
  Window scaling halves the toll and moves break-even by about one level —
  real, and not the difference between possible and impossible.

**"Reachability, not economy" is a false dichotomy, and the earlier wording
here was wrong.** The reachability barrier is *constituted* by the economy:
every intermediate loses, roughly half the entry toll is compute rent no
window size removes, and the flat stretch is four levels long. The defensible
claim is narrower and more useful: **window scaling is not the binding
constraint** (the completed rung pays by 0.58 at the shipping window, and the
barrier is a fixed toll plus a flat stretch, neither of which a bigger window
removes), and the plateau is a *joint* variation-and-pricing failure.

What that rules in and out. It points at **seeded scaffolds** — the design
already seeds a lag-1 predictor island, and a chain scaffold with a blank or
marginal table is the same kind of object — and at **re-examining the `m = 1`
compute rent**, since a window-invariant 0.14 bpb toll on the only emission
width that gets the chain rule for free is a design choice, not a law. It
points *away* from expression-biased mutation: that changes step size, and
what is in the way is a flat stretch sitting 0.3 below the incumbent followed
by a cliff needing ~48 more nodes jointly right. Selection that can hold a
charged-worse stepping stone (a repaired-descriptor qd, where the chain
family occupies its own cells by construction — emit width 1 vs 8, ctx bin 5
vs 0) addresses the valley but not the flat.

**Once there, it is inheritable.** 8 192 births from the chain tape through
the shipping operator: median Δ exactly 0, ~66 % of children exactly neutral,
**6.5 % improving** (best −0.036) against ~1–5 % and best −0.0045 around the
qd1 champion — the neighbourhood is refinement-rich, as the depth ladder
predicts, and 85–90 % of births are at or better than the incumbent, so a
lineage 0.65 ahead is trivially maintainable under a top-25 % gate. Fragility
is coordinate-specific, not diffuse: mutating `K_OUT` off `m = 1` costs
3.2–4.5 bpb and a one-cell ring-phase shift costs 9.7 bpb — but that is 3
cells of 1024. Best Δ over 8 192 births is −0.007, so the tape is also a
local fixed point, which is what "selection would keep it" requires.

**Every run now draws these lines.** `pop::evolve::ReferenceLines` fits the
chain tape and the marginal emitter on the head of the train pool at startup,
scores them on the run's own val slice under the run's own economy, prints
them, and logs `reference/chain_rule_val_bpb`, `reference/chain_rule_val_score`
and `reference/marginal_emitter_val_bpb` to TensorBoard at every val step.
The existing `baseline/*` scalars are harness models that no tape has to be
able to reach; these are real genomes that were built and run through the same
scorer, so a champion curve sitting above the chain line is visibly parked
below something a hand build already reached. The plateau family sits on the
marginal line by construction.

**Still untested:** whether selection would *find* it. Everything above
bounds "would keep", and the scaffold-assembly ladder (what `k` of the 17
instructions score before all 17 are present) has not been measured — only
the table-fill ladder has.

### Can selection see the prize at all? (`examples/selection_snr.rs`)

Separate question from how big the prize is, and the one that decides whether a
long run is worth starting. Both organisms fitted **once** on a held-out slice,
then scored on rotated windows. Window difficulty is common-mode within a
generation, so what matters is the spread of the *gap*:

| train window | 1-lane rung: mean ± sd | win% | all 8 lanes: win% |
|---|---|---|---|
| 4096 B  | 0.0480 ± 0.0765 | 69.2% | 97.5% |
| 8192 B  | 0.0452 ± 0.0638 | 76.8% | 97.5% |
| 16384 B | 0.0442 ± 0.0526 | 87.0% | 99.2% |
| 65536 B | 0.0436 ± 0.0253 | 98.8% | 96.0% |

**Read this as the SNR of a *late* rung, not the first one.** The subject here is
the lag-1 `Lerp` across bytes — worth 0.16 bpb wired in full — and at the
shipping 4096 a newly arisen single-lane version of it is ranked below the
degenerate emitter in ~30% of generations, with `--elite 0` holding nothing
through a bad draw. By 16384 that is 13%, by 65536 1%. The mean gap barely
moves; only the noise does, which is the signature of a sample-size problem
rather than a signal problem.

The *actual* first rung on this substrate is byte alignment, and its SNR is not
in question: it is worth **1.9 bpb** against a between-window emitter spread of
0.5, and one cell mutation reaches it. The table above is what selection faces
*after* that. Alignment SNR alone never forced a window past 4096; the shipping
window is 8192 because that is where the description-length charge resolves,
and the argument for raising it further is about the rungs above alignment.

One non-obvious result: `mean/sd` is **not** monotone in lanes wired. The tail
lanes fire on rare bytes, so they add mean more slowly than variance, and the
most selectable organism in the table is a partial one. Wiring everything is not
the most visible thing to be.

(Window-*specific* memorisation is already priced and never needed this term: the
train window rotates every generation over a ~1.9e8-byte pool, so no genome
sees a window twice.)

The count ships now as a readout, `program/mean_params`, next to
`program/mean_eff_len`. They measure different things: effective length counts
the sites the IP *runs*, parameters count the cells the organism *depends on and
does not produce*. A static table has no effective length at all and is pure
parameter; a loop that recomputes it is the reverse.

### Early stopping keys on held-out val, not the rotating window

Same root cause as the section above, on the operational axis. `early_stop_*`
used to plateau on `best_score` — the best score in *this* generation, on *this*
generation's freshly drawn train window. Window difficulty varies by sd ~0.81 bpb
at 4096 bytes, against a whole learnable prize of ~0.11, so a running minimum
over `best_score` is a running minimum over window luck. Records in an iid
sequence arrive roughly logarithmically, so the gap between them outgrows any
fixed patience and the run quits for reasons unrelated to the population.

This was not hypothetical. `runs/full10k_v2` was configured for 10 000
generations and stopped at **441**:

```
early stop at gen 441: no best_score improve ≥ 0.0001 for 200 gens
  (best_score=7.326953 bpb=7.270796)
```

7.27 bpb, while the do-nothing constant emitter scores ~5.87 — it gave up 1.4 bpb
*short of the trivial baseline*, because a window got harder. Every "10 000-gen"
run in `runs/` is really a few hundred generations for this reason
(`full_cp7` ends at 235).

`val` is a fixed slice, so val-to-val comparisons are apples to apples. Patience
stays denominated in generations; only the record updates on validation
generations. With `val_every = 0` there is no held-out number, so early stopping
is off rather than falling back to the statistic that does not work. Locked by
`tests/evolve_smoke.rs::early_stop_keys_on_held_out_val_not_the_rotating_window`,
which the old rule fails at gen 18 of 40.

The improvement threshold is deterministic on the fixed, nearly full validation
slice: `early_stop_delta` defaults to **0.002** bpb so real hill-climbing steps
reset patience without treating floating-point dust as progress.

**The champion is keyed the same way.** `best_genome.json` and the returned
`best_genome` are the per-gen train winner with the best *held-out val* bpb —
keying the champion on train `best_score` is the same mistake in genome form
(a running minimum over window luck; it froze champions on whichever generation
drew the easiest window). Only with `val_every = 0` does the train score key the
champion. Append-only `chem_history.jsonl` and `val_history.jsonl` are telemetry,
not recovery. Fresh runs truncate them; resume trims uncommitted generations
before replay. Exact state is streamed every 600 monotonic seconds at a
post-birth boundary, plus final/early-stop, into two atomic A/B slots. It
includes the child population, QD elites, ChaCha position, champion records,
plateau counters, carried aggregates, and run/corpus identities. The older
valid slot is the corruption fallback. Canonical `best_genome.json` remains an
immediate semantic event and has no duplicate `.f32` payload.

### Baselines are reported, never ranked

The position-wise marginal must **not** enter the selection score. It is a
per-window constant, identical for every agent in a generation, so subtracting
it cannot change a within-generation ranking — it can only rescale the
objective. `runs/full_cp5` ranked `(bpb − marginal) × efficiency` and failed two
ways at once:

- the objective went to ≈0 at exactly the optimum it was meant to escape (gate
  scores collapsed to |score| ~ 1e-2 and selection became numerical noise);
- multiplying a **signed** quality by a compute factor **reverses the sign of
  compute pressure** below the reference, so once `bpb < marginal`, burning ops
  and carrying a longer genome scored *better*. Mem rent put the factor at 1.245
  (> 1), so the reversal was live, not hypothetical.

### Collapse detectors

Two metrics, logged every val snapshot, because they catch different failures:

| `ctx_sens` | `ctx_dep` | champion is |
|-----------|-----------|-------------|
| 0 | 0 | **constant emitter** — one fixed prediction forever (`full_cp5`) |
| > 0 | 0 | **a clock** — motor moves on a fixed period, never reads the sensor |
| > 0 | > 0 | actually conditioning on context |

- `context_sensitivity`: mean per-lane variance of emitted motor `p` across
  positions. Necessary but **not** sufficient — a periodic program scores high
  while being input-blind.
- `context_dependence`: mean `|Δp|` between two *disjoint* val windows run from
  a fresh soma. **Exactly 0 ⟺ output is a function of time alone.** This is the
  one that actually shows input reaching the output.

The signature in the artifacts
is that NLL becomes a pure function of the target character: in
`runs/full_cp5/val_latest.json`, 22 distinct characters over 96 positions had
zero characters with more than one distinct NLL value, and the recovered motor
vector MAP-decoded to a single fixed character (`0x60`, backtick — the earlier
run's `e` is the same failure with a slightly different vector). A run whose bpb
is flat *and* whose sensitivity is 0 has stopped computing; it is not learning
slowly.

## Performance

- Represent pop genomes as flat agent-major `f32[pop * N]`.
- **CPU:** rayon per agent (cap with `RAYON_NUM_THREADS` / `--cpu-threads`).
- **CUDA:** `kernels/eval_agents.cu` — 1 thread/agent, shared bitstream, global cell-major soma.
  - Build: `build.rs` → PTX (`sm_120` preferred); load via `cudarc`.
  - Feature: `cuda` (default on). CLI `--device auto|cpu|cuda`.
  - Birth/replication still CPU (thermal noise + self-mod); eval is the hot path.
  - Sensor injection is one eager, coalesced 168-cell pass per prediction step.
    The attempted six-dirty-mask virtual overlay preserved semantics but routed
    every VM access through range and mask branches; measured throughput fell
    26% at the full-pop byte-emitter path and 72% at one-bit emitters, so it was
    removed. Direct workspace access keeps self-modifying sensor code and
    `BLOCK_MAC` overlap exact without taxing every ordinary load.
  - Populations are split into length cohorts and exact entry-body siblings are
    warp-packed. Adjacent cohorts merge when the combined launch adds at most
    50% padding, retaining occupancy for ordinary 2K–4K growth while isolating
    sparse 9K architectural seeds. Transfers and allocations use each cohort's
    real active stride, so a few 9K tapes do not inflate every 1K organism to 9K.
    Paired causal evaluation keeps genomes resident and downloads only its L1
    result; redundant launch synchronization and fourteen unused score copies
    are gone.
  - Tensor cores are intentionally not used: a warp currently interprets 32
    divergent organisms, whereas WMMA needs a warp cooperating on one tile;
    reduced-precision or changed accumulation would also violate exact CPU/CUDA
    parity. The opcode census reports no useful `BLOCK_MAC` traffic in current
    runs. Revisit only after sustained tile use justifies a queued, explicitly
    different matrix execution path.
- Deterministic mode: `--device cpu --parallel false` + fixed seed.
- Parity: CPU vs GPU NLL with `nvcc --fmad=false`.

## Crates / modules

```
bitlearn/
  PLAN.md
  README.md
  Cargo.toml
  src/
    main.rs          # CLI
    lib.rs
    chem/
      mod.rs
      isa.rs         # opcodes, decode
      machine.rs     # C bulk, step, life eval
      gemm.rs        # BLOCK_MAC tile + efficiency cost
      profile.rs     # cheap gen-best chem census
    genome/
      mod.rs
      init.rs
      mutate.rs
      crossover.rs
    data/
      mod.rs
      load.rs        # jsonl / raw bytes
      bits.rs        # byte↔bit
    fitness/
      mod.rs
      bpb.rs
      baseline.rs
    pop/
      mod.rs
      evolve.rs
      select.rs
    config.rs
    rng.rs
  tests/
    chemistry.rs
    fitness_smooth.rs
    evolve_smoke.rs
    heritability.rs
  benches/
    eval_throughput.rs
```

## CLI

```bash
# Smoke evolution
cargo run --release -- evolve \
  --data ../parameter-golf/data/tokenizer_corpus \
  --pop 512 --gens 40 \
  --n-init 1024 --n-min 1024 --n-max 1024 \
  --train-bytes 1024 --val-bytes 4096 \
  --hard-ops-budget 4194304 --seed 1

# Full-scale (queue with mlq, --max-parallel-runs 1)
cargo run --release -- evolve \
  --data ../parameter-golf/data/tokenizer_corpus \
  --pop 16384 --gens 10000 \
  --n-init 1024 --n-min 1024 --n-max 16384 \
  --train-bytes 8192 --val-bytes 16384 \
  --hard-ops-budget 8388608 --select-frac 0.25 --select-rank-temp 0.1 --elite 0 \
  --seed 1

# Baselines only
cargo run --release -- baseline --data ... --train-bytes 8192 --val-bytes 16384
```

Logs (stdout + optional JSONL): gen, best_train_bpb, median_train_bpb, best_val_bpb, unigram_val_bpb, eval_ms.

## Success criteria

| Milestone | Criterion |
|-----------|-----------|
| M0 | VM runs; NLL finite for random G |
| M1 | Gen 0 score **variance** ≫ noise; ranks stable under re-eval |
| M2 | Parent–offspring score correlation > 0 |
| M3 | Best train bpb **decreases** over generations on smoke |
| M4 | Best **val** bpb beats constant-0.5; approaches/beats unigram on longer runs |
| M5 | Throughput documented (agents·bits/s) on this machine |

## Testing

- Unit: decode, each opcode, clamp, IP wrap.
- Property: BNLL ≥ 0; bpb finite for p in (ε,1-ε).
- Integration: 32-pop, 20 gens, synthetic alternating bits → bpb improves.
- Heritability: mutate lightly; correlation of scores.
- Determinism: same seed → same best genome hash.

## Implementation order

1. `chem` + unit tests  
2. `data` + `fitness` + baselines  
3. single-genome eval end-to-end  
4. `genome` + `pop` evolve loop  
5. CLI + README  
6. smoke on parameter-golf corpus  
7. review pass, fix, bench  

## Review policy

- After core VM: correctness review (ops, bpb math, teacher forcing).  
- After evolve loop: heritability, selection bugs, eval fairness (shared stream).  
- Before declare done: full `cargo test`, release smoke evolve, document results in README.

## Open extensions (not blocking v1)

- **Port geometry vs tile geometry.** `K_TILE = 16` (256-cell tiles, 16-aligned)
  does not commensurate with the I/O ports (`SENSOR_BASE = 4`, `MOTOR_BASE = 172`,
  168 cells wide). No tile fits inside a port, no port base
  is 16-aligned, and the tile row stride (16) is not the lane stride (21). Every
  `BLOCK_MAC` touching a port therefore pays waste it cannot evolve away. Making
  the bases 16-aligned is cheap but invalidates saved genomes and is unmeasured;
  it should be justified by a run, not assumed.
- **Growth is now an evolvable operator, and unmeasured.** Position-independent
  addressing plus bulk duplication replaced the old lethal `floor(c·N)` growth,
  and the invariance is asserted in `tests/chemistry.rs`. What is *not* known is
  whether a population uses it: whether duplicated bulk diverges into new
  function, or just accumulates as rent-paying junk that selection then sheds.
  `program/mean_eff_len` versus `genome/mean_len` is the readout that
  decides it, and no run has produced that pair yet. Do not add a second
  mechanism before reading them.
- **`n_min` is now 1024, and that is a floor set by the ISA, not by taste.**
  `ADDR_ABS_WINDOW = 1024`, so a shorter tape leaves part of the absolute range
  permanently dangling; `Config::validate` rejects it. A 137-instruction learner
  needs `L ≈ 954` anyway, so starting below the window was never useful.
- **`mem_coeff` is coupled to `--hard-ops-budget`.** Rent is
  `κ·ln(1 + (B + mem_coeff·L·n_pred)/B)`, so the memory knob only ever acts
  through `mem/B` and silently rescales 30× between the default budget and the
  shipping one. That coupling is what hid the finding above for so long. A
  separate `ref_compute` knob would decouple them; not done, because adding a
  knob nobody asked for is worse than documenting the one that exists.
- **No ablation isolates any of the three changes.** `LERP`, `HALT` and the
  `mem_coeff` cut ship together, on top of the bin-8→15 `BLOCK_MAC` move. If the
  next run leaves the marginal, which one did it is unknown.
- **Budget monoculture.** `runs/full_cp7`'s champion spent 99.9% of its budget on
  18 sub-optimal `BLOCK_MAC` fires (`mac_opt/sub = 0/18`) and executed only 23
  ops per step, leaving ~13 of 127 instruction words live — so ~90% of point
  mutations landed on dead tape and were exactly neutral
  (`examples/first_step.rs`). That champion cannot be rescued by any single-cell
  mutation, `LERP` included. This is a *consequence* of having no expressible
  conditioning — saturating a tile to a constant was the cheapest route to the
  marginal — so it may resolve on its own once `LERP` gives spare budget an
  opportunity cost. `dyn_ops`, `mac_cost_frac` and `prog_frac_sensor_to_motor_lerp`
  are the numbers that decide it. Do not add a second mechanism before reading them.
- **Saved genomes changed meaning, twice.** Cells that decoded as NOP in bins 9
  and 10 now execute `LERP` and `HALT`, so offline `score`/`predict` on an
  archived champion can differ from what its run logged. Measured over
  `runs/*/best_genome.json` under the chem probe: `full_cp5` fires 50 LERPs and
  27 HALTs, `runs/tb` 16 and 32 — but the two champions this investigation
  actually cites, `full_cp6` and `full_cp7`, fire **zero** of either, so their
  quoted bpb (6.158 / 6.086) is unaffected. Budget is unaffected either way —
  both cost 1. `program/nop_frac` shifts discontinuously, so TB curves are not
  comparable across this change.

- Long-range address cost  
- Soft-only IP (no harden)  
- Island models / novelty  
- Lamarckian flag  
- GPU batch VM  
- Bit-serial Markov baseline k>8  
- Export best genome visualization (activity over time)
