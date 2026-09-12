# bitlearn

bitlearn studies **evolutionary discovery of learning systems**: inherited
computation that acquires useful predictive knowledge from experience, without
a supplied learning algorithm. Raw UTF-8 compression provides an objective
environment; the longer-term goal is to study useful discovered mechanisms and
test whether their principles improve conventional learning systems.

Predictive bits-per-byte (bpb) is lower-is-better; a fair coin scores 8.0 bpb.
A better fixed predictor is not by itself a discovered learner. The governing
criteria are acquisition, generality and cumulative invention, documented in
[PLAN.md](./PLAN.md#governing-research-objective). The aspirational target is
1 bpb, not a result or an established consequence of scaling.

The native backend uses a writable code/data tape and a fixed instruction set.
Discovery experiments may challenge that representation; alternative substrates
must disclose their priors and cannot contain a supplied task-solving learner.
Historical native results retain their original physics and accounting.

## Universal soft substrate

`substrate` is a separate **homogeneous scalar lattice**, not a graph of supplied
neurons or a tape of supplied opcodes. Every site is one writable `f32` in
`[0,1]`. Evolution changes initial conditions; the local physics never learns
parameters or receives gradients, losses, or correctness signals.

The rule is the **conservative multiaffine extension `P(x)`** of the Boolean
billiard-ball permutation, with no restoration. Disjoint 2×2 blocks alternate between
even and odd partitions in every coordinate plane. Supported dimensions are
2–4; default **4D, side 8 = 4096 scalar sites**. The published universal 2D BBM
embeds exactly in every higher dimension by copying its Boolean configuration
along extra axes. Extra-plane blocks are then fixed adjacent pairs. See
[the construction and its limits](./PLAN.md#universal-soft-substrate).

In real arithmetic, every block conserves its scalar sum and every uniform field
is fixed; `f32` execution has rounding drift. Mixed Boolean structures can retain
graded values, but generic soft fields homogenize. **Universality and available
storage are not learning results or optimality claims.** Births still mix local
reflected perturbations with 25% finite uniform resets and optional spatial
segment copies. All founder fields are corpus-blind random values; there are no
task-solving seeds.

**Measured status:** conservative physics reached **7.9320 audit bpb**, versus
historical h2's **8.1185**, on the same previously inspected 64 KiB slice.
The new 660-second runs reached 7.9330 at two phases/bit and 7.9320 at twelve;
evolution contributed 0.0286 and 0.0261 bpb beyond their respective random
starts. Forecast dispersion cost fell from 0.1863 to 0.0029 bpb without changing
the decoder. **This is still not a discovered learner:** a mean-only initial
field reproduces the evolved field's later history benefits, and autonomous
spatial structure vanishes. Most gain is density calibration plus physical
smoothing, not an invented update rule. A separate stable-material initializer
probe did not improve the predictive foothold and was not integrated.
See `PLAN.md` for paired ablations, frozen artifacts, timing costs and the
remaining construction barrier. The two current runs appear in main TensorBoard
as `substrate_v3_p2_seed1/tb` and `substrate_v3_p12_seed1/tb`.

The task boundary predicts each raw stream bit **before revealing it**, MSB
first, then advances `--phases-per-bit` partition phases. The default `0` means
one whole all-plane cycle: **12 phases in default 4D**, 6 in 3D, 2 in 2D.
Probability is the arithmetic mean of up to 32 fixed observation sites, mixed with endpoint
support `ε = 1/65536`; there are no fitted readout weights. Input overwrites one
fixed site. These ports, periodic geometry, schedule, decoder, and fresh-window
resets are explicit harness priors—not evolved organization. Explicit
`--phases-per-bit 2` remains a diagnostic comparison; the 4D default costs six
times as many block updates per bit. At the default ports, two-phase stepping
has earliest structural input-to-output lags of `[5,4,3,3,2,4]` bits across its
six schedule classes. Full-cycle stepping permits an effect on the next bit,
but a structural path does not guarantee a numerical effect.

Every candidate receives the same `--trials` complete training windows before
reproduction (default 8 × 256 bytes, with corpus-tail byte weighting). Selection
uses tie-averaged linear rank plus 5% uniform exploration; there are no elites.
`--development` evaluates the **entire explicitly supplied file for every
candidate**, only to select the exported champion. Use a deliberately sized
calibration file; passing a large corpus increases every generation's cost.
Without development, `best.json` exports the **current training-cohort winner**,
never the historical minimum across incomparable rotating windows.

```bash
cargo build --release
mlq submit --name bitlearn-substrate --max-parallel-runs 1 \
  --time-limit 12m --cwd "$PWD" -- \
  target/release/bitlearn substrate \
  --train /absolute/path/train.utf8 \
  --development /absolute/path/calibration.utf8 \
  --run-dir runs/substrate --phases-per-bit 0 --time-limit-seconds 660

mlq submit --name bitlearn-substrate-resume --max-parallel-runs 1 \
  --time-limit 12m --cwd "$PWD" -- \
  target/release/bitlearn substrate-resume --run-dir runs/substrate

mlq submit --name bitlearn-substrate-diagnose --max-parallel-runs 1 \
  --time-limit 12m --cwd "$PWD" -- \
  target/release/bitlearn substrate-diagnose \
  --checkpoint runs/substrate/best.json --data /absolute/path/probe.utf8 \
  --report runs/substrate/trace.json --html runs/substrate/viewer.html
```

TensorBoard logs live to `RUN_DIR/tb`. Pass `--tb-logdir` to place a run under
another checkout's existing TensorBoard root; the path is preserved on resume.
The main curves are `fitness/{best,mean,median}_bpb`,
`development/best_bpb` (when calibration is supplied), and
`baseline/uniform_bpb`. Work, evidence, mutation and state-variance counters
are also logged. Resume rebuilds the projection from the committed journal,
discarding stale uncommitted events and recovering missing event history.
Each log directory has one active writer; backfill refuses a live destination
rather than interrupting its curves. Export to a different directory or wait
until that writer closes.

Backfill an existing run without GPU execution:

```bash
target/release/bitlearn substrate-tensorboard \
  --run-dir runs/substrate \
  --log-dir /absolute/path/main/runs/substrate/tb
```

Backfilled events use export-time wall timestamps. Use generation steps or
`time/elapsed_seconds` for the original trajectory, not the relative wall axis.

Open the exported HTML locally: orbit/zoom, time playback, fourth-coordinate
slicing, clipping, physical values, saved-frame activity, and signed paired
differences. It displays captured states, not a different browser simulation.
Autonomous activity does not establish prediction. Diagnostic paired losses
hold targets and timing fixed while removing all input, neutralizing only the
prefix, or permuting only the prefix; useful dependence is still weaker evidence
than acquisition of a learning procedure.
Paired state interventions report their realized signed `f32` change;
requested perturbations that round to no change are rejected.

CUDA uses fused shared-memory lives for fitting worlds and device-resident,
global partition launches for larger worlds. The latter avoids a shared-memory
shape ceiling but incurs per-phase launch overhead. There is **no production
CPU inference fallback**. CPU code is the deterministic correctness oracle.
`block_updates` reports actual dense 2×2 updates; predictive bpb excludes model
description and compute rent and is not a charged native-VM score.

Schema-1 checkpoints contain the complete evaluated population, ancestry,
cursor, champion, immutable configuration, source identities, implementation/PTX
digest, and journal commit offset/digest. Replay uses isolated source copies;
metrics after the last committed checkpoint are discarded. `latest.json` is
authoritative, `best.json` a derived export. Resume requires the original
implementation; keep the executable with long-running experiments. Current
physics is `conservative-multiaffine-bbm-all-planes-v3`; old h1/h2 checkpoints
require their original binaries and cannot be reinterpreted as conservative runs.
Frozen `substrate-eval --checkpoint ... --data ...` rejects training/development source
identity and scores every byte of the explicitly supplied file without changing
the run. Distinct files alone do not certify an untouched scientific test set.

Correctness fixtures: `tests/substrate_physics.rs`, `tests/substrate_cuda.rs`,
and `tests/substrate_cli.rs`. Real-device fixtures are ignored by default and
must run through exclusive `mlq` with `BITLEARN_REQUIRE_CUDA=1`.

## Collective predictive contribution

`collective` evolves a **population with free births and prediction-driven
turnover under a quota**. Better predictive contributors reproduce more often
and face less mortality. CUDA performs all predictor and recurrent lifecycle
inference. Native `evolve` is unchanged; shared graph mutation also affects `emerge`.

Residents use **one shared 256-way categorical next-byte readout**. Each logit
has an inherited graph-node source, real-valued weight and bias:
`bias + weight * (2 * state - 1)`. Initialization is corpus-blind, near-uniform
random output—not a fitted frequency table.

True bytes remain hidden until their complete UTF-8 character is finished:

1. Predict the next byte from the current graph state, initially inherited state.
2. For each further byte of the unfinished character, advance the graph once
   with neutral `0.5` input, then predict using the same shared readout.
3. Only after all predictions for the complete character exist, reveal **all
   its bytes**, MSB-first, with one synchronous recurrent tick per input bit.
4. Predict the next character immediately from the updated state.

There is no stale four-byte forecast queue, no reset between characters, and
no feedback of a guessed byte as though it were truth. The organism receives
actual completed input, not loss, correctness flags, gradients or automatic
parameter updates. Within-life learning must arise through recurrent state;
parameters change only at birth.

Predictive state resets per scoring life; lifecycle state does not. Valid UTF-8
code points occupy 1–4 bytes. Malformed bytes, including orphan continuations,
are singleton feedback units. A **valid but truncated final prefix remains
withheld**, including from terminal controller state. Its continuation
predictions still receive neutral ticks. Predictions do not enforce valid UTF-8
output or form an observed-prefix-conditioned joint character distribution.
Grapheme clusters may span multiple code points.
Stable f64 softmax is mixed with a total `1e-6` uniform probability mass before
f32 storage, preserving support without independently clipping categories.

`--authority uniform` (default) uses equal weights.
`--authority evolved` adds a heritable readout from each organism's own graph:

```text
P(y) = sum_i a_i * p_i(y) / sum_i a_i
uniform: a_i = 1; evolved: a_i = clipped authority readout in [0,1]
all abstain: P(y) = 1/256
predictive advantage_i = bpb(guild without i) - bpb(guild)
```

### Fair trials and capacity-paced free births

Every living organism predicts on the same sampled training context.
`--trial-contexts K` (default **8**) guarantees K evaluated contexts before quota
replacement and sets the recent-rank history length. Eight is an explicit initial
experiment setting, **not a calibrated optimum**. Founders receive the same protection.
After its first evaluation, a child can reproduce while still protected; no organism
is guaranteed offspring, and newborns cannot act again within their birth round.

Scarcity is the population quota and evaluation capacity—not a food balance.
There is **no construction charge, reserve transfer, funding balance, or child
accuracy-admission test**. Each round adds its evaluated population to an integer
credit counter. Every **K+1 organism-evaluations** grants one birth opportunity;
only the remainder carries forward. At quota, an opportunity needs a living
incumbent with at least K evaluations. Otherwise it is forfeited without producing
a child or saving a later burst. Below quota, produced children fill vacancies.
Every produced child is admitted, even if worse. A parent can replace itself.

Advantage is the whole-context leave-one-out loss difference above. Removing
a useful contributor raises loss; removing a harmful contributor lowers it.
An empty or all-abstaining guild predicts uniform8. Being better than uniform
does not imply being useful to the current guild. These advantages are **not
additive credits**, Shapley values, or gradient updates.

Each context assigns percentile ranks: 1 best, 0 worst, average rank for ties,
and .5 for a singleton. Let `s_i` be the mean of organism i's most recent
`min(K, evaluated_contexts)` ranks:

```text
parent weight_i = exp(4*s_i)                 # every evaluated living original
victim weight_i = exp(4*(1-s_i))             # only originals with K evaluations
```

Selection remains stochastic and uses order rather than raw score spacing.
Old lucky or bad encounters age out; the newest context does not overwrite
the entire selection history. This is recent guild-relative evidence, not
proof of held-out superiority or a stationary estimate of individual quality.
The history is evaluator metadata, not an organism-supplied learning algorithm.

There is **no independent mortality** or evolved permission to suppress births.
The environment supplies recurring opportunities, so the old compulsory-death
defense against birth-suppressed immortality is unnecessary. Death only occurs
when a produced child replaces an eligible incumbent. No elites or reseeding.
At quota 1,024 and K=8, the clock grants about **114 opportunities per encounter**.
The K+1 rate stays below the N/K trial-service ceiling, leaving capacity for
incumbent reevaluation; it is disclosed physics, not an empirically optimal rate.

Training consumes all **complete-character** terminal feedback so the lifecycle
controller can observe final predictor state without changing any scored prediction.

### Inherited, state-dependent offspring variation

Each genome also carries a recurrent soft-logic controller, initially eight
nodes, with mutable connections, truth tables, retention, initial state and
readout offsets/weights. It observes predictor terminal state and six
normalized ecological sensors: **age, time since last reproduction,
current predictive advantage, recent selection rank, crowding, and offspring count**.

Only two outputs remain: **mutation dose and structural-mutation probability**.
Death, birth weight, maturity, cooldown and birth phase are no longer inherited
controls. Controllers tick after current evidence is recorded. Predictors receive
neither ecological sensors nor automatic parameter updates; neither graph receives
per-bit losses or gradients.

Birth opportunities are processed at the completed-round boundary. Parents
and victims are sampled from still-living original residents; children wait
until the next evaluation. This removes the old within-round timing race.

Reproduction mutates the child's predictor and lifecycle genome, never the
parent's. Offspring reset inherited controller initial state rather than
copying parental age or controller memory. A worse child is still admitted:
this is not a return to greedy replacement.

Growth copies exact node parameters, inputs and initial state, then alternates
existing consumers between the original and copy. Predictions remain unchanged
until a later mutation specializes either node. Predictor duplication includes
categorical/authority readouts and lifecycle taps; controller duplication includes
its recurrent consumers and control heads. Sparse consumers can still leave one
copy unused. Deletion leaves dangling sources neutral and is not an exact inverse.

Source mutation first chooses a kind uniformly, then an address: predictor
internal/input/constant, or controller internal/predictor/sensor/constant.
Constants are uniform among zero/half/one. These are explicit mutation priors;
input connections are heritable, not compulsory, and input access no longer
becomes rarer merely because a graph grows. No activity bonus or planted learner
is supplied.

Defaults: **64 founders**, quota **1,024**, 32 predictor nodes, eight lifecycle
nodes, 8-KiB contexts and **eight trial contexts**. Lifecycle initialization uses
jittered, mutable raw offsets centered on mutation dose `2` and structural
probability `.02`. These remain disclosed initialization priors.
Bounds are 32 controller nodes and 64 mutation events per birth.
Evaluation counts, protected residents, opportunities/deferred births, recent
selection ranks and realized parent/victim ranks are logged.

```bash
cargo build --release
mlq submit --name bitlearn-collective --max-parallel-runs 1 --time-limit 12m --cwd "$PWD" -- \
  target/release/bitlearn collective \
  --train train.utf8 \
  --run-dir runs/collective-example --time-limit-seconds 570
```

Training needs at least **K complete, nonoverlapping windows**: 64 KiB at the
defaults. A seeded shuffled order cycles through full windows; any K consecutive
encounters use distinct source windows, including across cycle boundaries.
The final incomplete training tile is ignored and its byte count logged.
Distinct windows are not a guarantee of statistically independent content.
**There is no development evaluation, validation gate, champion selection or
patience in evolution.** Organisms need not encounter the entire environment.
The run directory must be new. `--rounds` defaults to 10,000; the native time
limit discards an incomplete transaction. Quota replacement cannot extinguish a
nonempty guild; an explicitly empty recovered guild stops without reseeding.

`collective-resume --run-dir runs/collective-example` resumes the saved target;
`--additional-rounds N` sets a target N rounds beyond the committed round.
Ages, reproduction history, controller state, evaluation counts, recent rank
histories, credit remainder, IDs and sampling position survive resume exactly.
Predictive states reset per context. A finished resume repairs exports without advancing life.

Checkpoints use **schema 9**. `initial.json` preserves the founding population;
`latest.json` stores the current complete ecology and committed
`metrics.jsonl`/`events.jsonl` offsets, not a population chosen by a held-out score.
Resume truncates uncommitted suffixes and rebuilds TensorBoard exports. Full
snapshot digests and source/dependency/PTX provenance reject incompatible replay.
JSON preserves exact floating-point state. **Schema-4/5/6/7/8 collective runs remain
untouched and require their original frozen executables; no conversion exists.**
Standalone `emerge` checkpoints are now schema 3 because shared graph mutation
changed; its older checkpoints likewise require their frozen executable.

Randomness is isolated by seed, round, stable organism ID and action domain.
Diagnostics and GPU staging do not advance birth/window streams. Fixed-round
trajectories are reproducible with the same executable, device, data and
settings; wall-clock completion and timing counters are not deterministic.

```bash
mlq submit --name bitlearn-collective-replay --max-parallel-runs 1 --time-limit 9m45s --cwd "$PWD" -- \
  target/release/bitlearn collective-eval \
  --checkpoint runs/collective-example/latest.json --data development.utf8
```

Held-out evaluation is a **separate, explicitly requested experiment**, not a
stage of evolution. It scores the entire supplied nonempty raw UTF-8 file,
including short tails with byte weighting, and reports its path, byte count and
digest alongside the frozen population's bpb and snapshot digest. The source
must differ from training in both canonical path and content hash.
Evaluation resets predictive state per life but **does not tick controllers,
perform selection, reproduce, or alter checkpoints**. It can score `initial.json`
or `latest.json` without the original training file being present.
An empty guild is the uniform 8-bpb predictor, not an automatic rescue.

For a frozen acquisition diagnostic, build the matching
`collective_acquisition` example and queue it separately:

```bash
cargo build --release --example collective_acquisition
mlq submit --name bitlearn-collective-acquisition --max-parallel-runs 1 --time-limit 9m45s --cwd "$PWD" -- \
  target/release/examples/collective_acquisition \
  --run-dir runs/collective-example --development development.utf8 \
  --output runs/collective-example-acquisition.json
```

It scores the current saved population on the supplied development file, then
compares correct, neutral and mismatched 4 KiB prefixes on 64 disjoint lives.
Neutral intervention masks prefix input bits while retaining character boundaries;
query inputs and targets are matched. Query evidence first becomes available
after the containing character completes. First-64-byte and later-query effects
are separated to distinguish boundary transients from persistent state.
Useful persistent state is not automatically a learned algorithm, and fast
within-query adaptation can escape this diagnostic.

`metrics.jsonl` and TensorBoard's `collective/*`, `ecology/*`, `turnover/*`,
`actions/*`, `advantage/*` and `timing/*` expose sampled training loss,
population/age, evaluation counts, protection, opportunities/deferred births,
parent/victim ranks and decoded variation controls. `events.jsonl` records stable
parent/child IDs, boundary times, reasons, instantaneous advantage/rank, recent
selection rank, evaluated contexts and mutation counts. Birth-event evidence
belongs to the parent; a child starts with no inherited evaluation credit.
Training loss varies with sampled context difficulty; it is not a held-out
progress curve. Separate frozen evaluations measure generalization without
feeding their results back into the ecology.

The ensemble is not free: K64×32 nodes perform 2,048 updates per revealed input
bit, plus neutral continuation ticks and 256 logits/softmax per forecast byte/member.
`--work-per-bit` bounds recurrent updates with a conservative nine-ticks-per-byte
envelope: the body cap is `floor(8*work_per_bit/9)`, or **113 nodes** by default,
further bounded by memory. Counters charge actual work: eight ticks per revealed
byte plus one per continuation prediction. Pending final prefixes pay no feedback
ticks. Categorical output work is separate. `--memory-bytes` includes the complete
organism, reserving space for the maximum controller. The shared readout costs
4,112 persistent bytes, with no forecast FIFO; raw bpb excludes genome transmission.

Each f32 categorical trace plus authority costs **1,028 bytes per organism per
corpus byte**—514 MiB for K64 on 8 KiB. `--gpu-memory-bytes` defaults to 16 GiB
and bounds full-guild/development working sets; CUDA context storage is
separate. Full development is chunked without changing independent-life
boundaries or byte weighting. Traces and policy execution stay on CUDA.

The current benchmark replays authenticated schema-9 initial/latest snapshots,
terminal prediction/leave-one-out advantages, every controller, and separately
supplied full development:

```bash
cargo build --release --example collective_bench
mlq submit --name bitlearn-ecology-bench --max-parallel-runs 1 --time-limit 6m --cwd "$PWD" -- \
  target/release/examples/collective_bench \
  --run-dir runs/collective-example --corpus train.utf8 --development development.utf8 \
  --reps 3 --output /tmp/ecology-bench.json
```

It uses synchronized timings and unchanged checkpoint/result checks, not a
training allocation or evidence that an online learner was discovered.
See [PLAN.md](./PLAN.md#collective-predictive-contribution) for the research contract.

**Schema-9 verification:** **352 release tests passed**, none failed or skipped,
including real CUDA and nine CLI scenarios. Recovery tests cross sampling cycles
with nonzero history/credit, and discard a real interrupted CUDA evaluation without
consuming the next sample. Twelve lifecycle/terminal CUDA fixtures passed
Compute Sanitizer with zero hazards/errors/warnings. Two independent reviews found
no concrete issues.

The actual CLI correctness fixture used quota 4, K=8 and 40 synthetic-data
encounters: 14 replacements, minimum nine evaluated contexts at death, 17
opportunities, three deferred and credit remainder seven. Every eight consecutive
windows were distinct. This is **implementation proof, not learning evidence**.
Jobs 6292/6293/6294 used `max-parallel-runs=1` and hard limits 12/5/8 minutes.
Frozen executables and proof: `runs/fair_sampling_verification_6292/`.

**Historical schema-5 verification:** all **336 release tests passed**, zero failed or
ignored, including real CUDA recurrence/credit/terminal parity and CLI recovery.
CUDA race-checking of the seven lifecycle fixtures reported **zero hazards,
errors or warnings**. CUDA-disabled all-targets compilation also passed.
A production-shape correctness transaction used 64 organisms and 8-KiB lives;
frozen replay matched exactly across all **4,008,800 development bytes**.
The benchmark and saved-run acquisition diagnostic passed without changing
their snapshots. These are implementation checks, **not learning evidence**.
Local evidence and frozen executables:
`runs/resource_ecology_verification_20260911T034747Z/` (`summary.json`,
`benchmark.json`, `acquisition.json`, `frozen-executables.json`).

### Historical measurements: retired selection protocols

**Categorical performance.** The first full-size categorical run reached
**5.64453 development bpb at generation 60 in 720 seconds** (K64, 16,384
candidates, 8-KiB lives, seed 1). This is development-selected compression,
not evidence that the organisms acquired an online learning algorithm.

The optimized CUDA path preserves the f64 reduction tree, uses warp-local
synchronization for graphs of at most 32 nodes, and reuses softmax arithmetic
only when its inputs are exactly equal. Recurrence and authority reads are
never skipped. Unequal trace comparisons stop early; contiguous cached-row
copies avoid host index uploads.

On the saved champion, five synchronized benchmark repetitions measured
**1.35× candidate inference-plus-gain throughput** and **2.27× development
inference-plus-individual-scoring throughput**, with identical fingerprints
and bit-exact losses/gains. The random initial population's candidate throughput
was essentially unchanged. These are stage timings, not a measured whole-run
speedup; source packing, allocation and the named scoring reductions are included.
That schema-4 benchmark used 289 candidate rows and 64 × 14 independent
8-KiB development lives. Reproduction requires its frozen before/after
executables and benchmark source, not the current schema-9 command.
The archived `--compare` check required identical workloads and results. Evidence:
[`runs/categorical_performance_20260911T000745Z/softmax-cache.json`](runs/categorical_performance_20260911T000745Z/softmax-cache.json),
paired with `initial-baseline.json` in that directory.

A second pass preserves process-local row identities through exact device
copies, so known-identical cached traces need no GPU equality scan. Fresh
inference always gets fresh identities; this never licenses inference reuse on
another input. Logit arithmetic also reuses an unchanged source/index pair.
On the generation-100 champion, the 289-row identity-equality benchmark fell
from **3.23 ms to 0.35 µs**; development inference/scoring improved **7%**, while
candidate inference/gain scoring was **5% slower**. These stage measurements do
not establish a whole-run speedup.

The existing run was preserved at generation 104 for continuation. All **298
release tests** passed, CUDA race checks found **zero hazards**, and the old/new
executables agreed exactly on full-development diagnostics for both the latest
population and its champion. The explicit provenance handoff changes no
population, lineage, counters, RNG generation, patience or journal offsets;
original checkpoints are archived, and normal resume provenance checks remain
strict. Evidence:
[`runs/categorical_performance2_20260911T010711Z/handoff.json`](runs/categorical_performance2_20260911T010711Z/handoff.json)
and `speedups.json` beside it.

**Categorical schema-4 verification:** all **297 release tests passed on real
CUDA**, with none ignored. The 16 targeted collective regressions passed again
after integration. Acquisition fixtures passed, including full distributions,
whole-codepoint feedback, unchanged carryover, masking, byte-weighted NLL and
partial lives. One-generation CLI correctness runs passed in uniform and evolved
authority modes; both replayed with **0.0 bpb error**. A 3-MiB test budget reduced
the configured five-row batch to one without preventing either run.
Two independent static reviews found no must-fix production defects.
These cutover correctness checks alone do not establish better compression or
an acquired learning algorithm.
Evidence: [`runs/categorical_contract_check_20260910T213755Z/verification.json`](runs/categorical_contract_check_20260910T213755Z/verification.json).

**Historical schema-3 scalar four-byte verification:** all 290 release tests passed, including real
CUDA FIFO equivalence, whole-code-point noninterference for probabilities and
authorities, fresh-life/short-tail behavior, and delayed CPU-reference parity.
Acquisition fixtures and CLI save/resume/evaluation passed; replay error was
0.0 bpb. The CLI run was a one-generation correctness check, not learning
evidence. The no-CUDA all-targets build check also passed.

**Historical scalar-bit bpb audit—not categorical results.** Bpb summed
`−log2(P(actual bit))` over every scored bit and divided by actual bytes.
Thresholding at 0.5 discards confidence. Eight fixed bit-position probabilities
fitted on training text score **5.97513 development bpb** while their hard output
is always `0x60` (backtick), a byte occurring in only **0.0193%** of that file.
The historical generation-1135 score of 5.98555 did not beat this baseline.
A separately frozen, later schema-2 generation-2120 checkpoint scores
**5.905687824719768**, reproduced exactly by independent host arithmetic over its
authenticated original GPU probability traces across all 4,008,800 bytes.
That is only **0.06944 bpb** ahead of the fixed baseline, not evidence by itself
of acquired learning. This audit is of the old next-bit protocol.
Evidence and the frozen audit inputs:
[`runs/four_byte_contract_check_20260910T045613Z/`](runs/four_byte_contract_check_20260910T045613Z/).

The training results below used the **retired next-bit collective protocol**.
Their replacement/selection mechanisms are retired; measured advantages are not
evidence for the resource ecology.

**Original schema-1 run:** collective development bpb **7.99784 → 6.65762** after
1,001 completed generations (champion at 990), on 4,008,800 development bytes.
The best standalone resident scored **9.33707**; replacing 47 worse standalone
residents with that individual **worsened** collective bpb. For example, a
32.74742-bpb resident contributed enough that its replacement cost 0.004065
collective bpb. This is measured complementarity, not evidence of a novel learning
algorithm. The champion uses 2,161 total node updates per bit and 109,586 semantic
inherited bytes. Jobs 5941/5942 used max-parallel-runs 1 and 585-second hard caps;
evolution stopped at its 540-second internal cap. Full replay matched the saved
score exactly. Evidence: `runs/collective_20260910T002200Z/results.json`.

**Schema-2 comparisons:** one seed, identical initial populations and matched
proposal/confirmation schedules, 540-second internal caps with preregistered
plateau stopping:

| Profile | Best development bpb | Champion generation |
|---|---:|---:|
| Four-life, distinct-shortlist, cached-rebalancing baseline | 7.64245 | 270 |
| Baseline + evolved authority | 7.32642 | 425 |
| Baseline + exact-neutral replacement | **6.77157** | 500 |
| Baseline without the extra rebalancing phase | 7.73144 | 365 |

Neutral construction was the strongest tested addition (+0.87088 bpb over the
new baseline), with 11,941 exact-neutral births. Removing rebalancing did not
explain or fix the baseline's plateau. **None beat the original 6.65762 run**;
the new baseline jointly changes several mechanisms, so this does not isolate
which change caused the regression. At that stage authority and neutral replacement
were separate opt-ins; the continuation below determined the current neutral default.

All four frozen scores replayed across 4,008,800 development bytes within
3.6e-15 bpb. Prefix interventions found **no meaningful persistent acquired-state
benefit**: late mean contrasts were zero or below 3.4e-11 bpb. This does not rule
out rapid within-query adaptation. All 287 release tests passed with real CUDA.
Jobs 5992–5994/6002 ran evolution; 5999–6001/6003 completed frozen diagnostics.
All used max-parallel-runs 1 and 585-second hard limits. Expected supervisor
plateau stops exit 78; saved champions remain valid even when the last durable
population checkpoint predates the final observed generation.
Evidence: `runs/collective_improvements_20260910T014327Z/results.json`.

**Twelve-minute neutral continuation:** resuming the latest neutral population
at generation 521, with the same seed and all search settings, reached generation
1187 and a generation-1135 champion at **5.98555 development bpb**. This beat the
earlier 6.65762 record by **0.67207 bpb** and led to promoting neutral replacement
to the default. Authority remains uniform by default.
Explicit controls take boolean values: `--neutral-replacement true|false`.
The corresponding controls for a new four-byte run are
`--authority evolved --neutral-replacement false`; these do not reproduce the old
prediction protocol.

The continuation received 720 additional seconds (job 6007, max-parallel-runs 1,
780-second hard cap), so this is a longer-training result, not an equal-compute
comparison. Frozen verification (job 6012) replayed 4,008,800 bytes within
6.3e-15 bpb; late prefix-acquisition contrasts remained exactly zero.
The original run and matching frozen executables are preserved.
After promotion, all 287 release/CUDA tests passed, including real CLI checks
for default neutral births, explicit opt-out and deterministic resume/batching.
Evidence: `runs/neutral_continue_20260910T031014Z/results.json`.

## Emergence-first controlled experiments

`emerge` tests discovery without supplied prediction algorithms. It does **not**
replace or retroactively reinterpret the native `evolve` experiments below.

| Axis | Choices |
|---|---|
| Substrate | Unseeded shared-code/data VM; recurrent two-input soft-logic graph |
| Protocol | `thin`: previous bit only (0.5 initially), one prediction per bit; `native`: existing VM ports |
| Objective | `raw`: bpb under hard resource ceilings; `charged`: existing VM score control |
| Ecology | `global` or five-site square-torus `local`; identical two-draw tournaments with replacement |

The earlier comparison was **VM/graph × global/local**, all with `thin` and `raw`.
Before interpreting it, use VM-only `native/charged`, `thin/charged`, and
`thin/raw` contrasts to separate the changed interface and economy. Keep the
seed, population, data, life length, mutation dose and caps fixed across arms.
The corpus schedule and per-child birth streams are independent of selection
and diagnostics. There are no elite clones, novelty rewards, fitted tables,
prewired learners, crossover, replication chemistry or heavy-tailed birth doses.
Locality slows mixing; it does not guarantee stable niches or escape from minima.

The thin VM ignores width ports as I/O controls and overwrites only its one input
cell. Other cells—including unused native sensor slots and `LEN`—retain writable
state and inherited values. Birth resets only input and execution-control `IP`;
mutation covers every other cell. Its initial tape is iid uniform `[0,1)`, except
for execution entry routing. The graph has random wiring and output, four truth-table
values and an initial state sampled from `0.5 + U[-0.01,0.01)`, and a random
retention/update coefficient. Every node reads the previous synchronous state:

```text
F(u,v) = (1-u)(1-v)q00 + (1-u)vq01 + u(1-v)q10 + uvq11
h_next = (1-lambda)h + lambda F(u,v)
```

Output is read after the synchronous commit and before the current target is
revealed. State resets each life; learned state is not inherited. Stable node
IDs make duplication neutral until recruited; deleted references read 0.5.
This graph deliberately separates inherited wiring/parameters from writable
state. It is **not** a claim that removing shared writable code is superior, or
that its initialization is prior-free.

Use explicit **raw UTF-8 files** for training and development, not the existing
JSONL containers. Extract their text first; do not concatenate their splits.
The training window starts at a uniformly drawn byte offset. Development scores
the whole supplied file as fresh `--window-bytes` lives, including the short tail.
Development selects saved champions, never parents; it is not an untouched test.

```bash
mlq submit --name bitlearn-emerge-vm-global --max-parallel-runs 1 --time-limit 9m45s --cwd "$PWD" -- \
  cargo run --release -- emerge \
  --train /path/train.utf8 --development /path/development.utf8 \
  --run-dir runs/emerge-vm-global --substrate vm --ecology global
```

Use a fresh run directory for each arm; change only `--substrate` and `--ecology`
for the 2×2 comparison. Defaults: population 16384, 10000 generations, 8192-byte
lives, 128 work units/bit, 65536 semantic memory bytes, initial VM 1024 cells or
graph 32 nodes. Graph growth is also bounded by the per-bit node-update cap.
`--patience 0` disables early stopping; when enabled, stopping is assessed only
after a development pass.

**Resource comparisons:** a VM opcode-cost unit is not a graph node update or a
FLOP. VM semantic storage is `8 × cells` (germline+soma); graph storage is
`24 + 58 × nodes` (tagged genotype+double-buffer state). These omit allocator,
device-packing and diagnostic storage. Compare progress against both evaluated
bytes and measured time. `evaluator_wall_seconds` includes packing, transfers,
launch and completion; it is not a CUDA-event kernel timer.

Development and final-test scoring batch independent lives on CUDA, sharing
pristine genotypes while resetting writable state and input history for every
life. Pooling retains ascending window order and weights the short tail by its
actual bytes. The graph launches a block per life; the VM uses bounded
genome-major life batches with one warp per block. Raw VM loss evaluation
specializes the same interpreter without unused description/sketch tracing;
charged/native analytics keep the full traced path.

Per-generation `train_evaluator_seconds`, `development_evaluator_seconds`,
`birth_seconds`, and `birth_diagnostic_seconds` separate the main costs. The
production-shape benchmark uses the experiment's 16,384 organisms, 8,192-byte
lives, seed and initial distributions, not a reduced training run:

```bash
mlq submit --name bitlearn-emergence-profile --max-parallel-runs 1 \
  --time-limit 9m45s --cwd "$PWD" -- \
  cargo run --release --example emergence_throughput -- \
  --substrate graph --train /path/train.utf8 --development /path/development.utf8 \
  --output runs/graph-throughput.json --batched
```

Omit `--batched` for the serial-development baseline. For VM profiling,
`--substrate vm --batched --raw` measures both optimizations; omitting `--raw`
retains traced training evaluation. The benchmark reports scores and the
selected genotype index alongside timings so a speedup cannot hide changed
predictions. Freeze before/after executables for real comparisons. Every
profiling or evolution job must retain the current sub-ten-minute runtime cap;
the experiment supervisor additionally culls stalled progress and plateaus.

Each run writes a source-hashed `manifest.json`, `metrics.jsonl`,
generation/site parent maps in `ancestry.jsonl`, a complete atomic `latest.json`,
and immutable per-improvement champion snapshots plus `champion.json`. Checkpoints
occur at the configured time cadence, on champion improvement, and at termination.
Resume restores deterministic streams and truncates uncommitted log suffixes;
a process lock prevents two writers. Timing counters exclude interrupted work.

```bash
mlq submit --name bitlearn-emerge-resume --max-parallel-runs 1 --time-limit 9m45s --cwd "$PWD" -- \
  cargo run --release -- emerge-resume --run-dir runs/emerge-vm-global
```

Diagnostics include founder persistence, observed parent entropy, same-window
parent/child loss deltas and size changes, and champion loss under neutralized
input. Entropy is not functional diversity; a history intervention is useful
only if removing history worsens held-out prediction. These quantities and saved
ancestry support investigation; they do not themselves prove useful novelty.

### Environment-only curriculum

The current discovery target is the **unseeded writable VM**, not a supplied
recurrent network, optimizer, byte parser or learning rule. `--environment
hidden-bias` samples a new unknown bit frequency per life; `hidden-markov` samples
two unknown previous-bit transition probabilities. These are synthetic prediction
environments, **not natural UTF-8 compression results**. Only observations enter
the organism; latent probabilities and report-only oracles never do.

Each original life is paired with its exact bitwise complement, with the VM reset
before both. Thus even an autonomous clock cannot beat 8 bpb without using input.
The shared fitted lag-one oracle is an optimistic fixed reactive reference, not
proof of learning. `--environment-lives` is positive and even (default 2);
validation uses four times that many lives on a separate fixed RNG stream.

```bash
mlq submit --name bitlearn-hidden-bias --max-parallel-runs 1 --time-limit 9m45s --cwd "$PWD" -- \
  cargo run --release -- emerge \
  --train /path/train.utf8 --development /path/development.utf8 \
  --run-dir runs/hidden-bias --environment hidden-bias \
  --development-every 1 --diagnostics-every 0 --checkpoint-seconds 30 --patience 8
```

`champion.json` remains the **real-text development champion**.
`environment-champion.json` independently records the synthetic champion and its
real-text transfer score. Metrics keep the two losses separate; curriculum
patience follows the fixed synthetic validation score. Executed-work census is
omitted for pooled curriculum batches rather than fabricated; scored bytes and
evaluator time remain recorded.

Advance only after measured competence, not after an arbitrary number of stages:

```bash
mlq submit --name bitlearn-hidden-markov --max-parallel-runs 1 --time-limit 9m45s --cwd "$PWD" -- \
  cargo run --release -- emerge-stage --from-run runs/hidden-bias \
  --run-dir runs/hidden-markov --environment hidden-markov --generations 10000
```

Stages preserve the **entire evolved population**, founder identities and RNG
generation namespace, hash the source checkpoint, and use a fresh output
directory and fresh score records. No champion cloning or hand-seeded program is
inserted. A later `--environment text` stage selects on actual text again.
Schema 2 marks the corrected thin boundary: old checkpoints require their
original frozen executable, not silent replay under different physics.

### Frozen final evaluation

Final testing is a separate command on a frozen champion and a newly supplied,
uninspected source. No test file is opened during evolution:

```bash
mlq submit --name bitlearn-emerge-test --max-parallel-runs 1 --cwd "$PWD" -- \
  cargo run --release -- emerge-eval \
  --checkpoint runs/emerge-vm-global/champion.json \
  --test-data /path/untouched-test.utf8 --fresh-test
```

`--fresh-test` is an explicit provenance attestation. Exact source path/hash reuse
is rejected, but the program cannot certify historical noninspection or detect
semantic/document overlap. Deduplicate and freeze the dataset outside this loop.
The test report hashes the exact checkpoint bytes evaluated and never changes
selection state. Do not repeatedly use final-test results to redesign the model.

Correctness checks, including the explicitly ignored real-device graph parity
case, also go through the queue:

```bash
mlq submit --name bitlearn-emergence-tests --max-parallel-runs 1 --cwd "$PWD" -- \
  cargo test --release -- --include-ignored
```

The tiny CLI fixtures check causality, parentage, persistence and split handling;
they are not training experiments or evidence that this substrate learns better.
No emergence/escape-from-minima claim follows from passing them.

## Model at a glance

Input is the corpus's UTF-8 bytes expanded MSB-first. Nothing marks byte or
character boundaries for the organism.

```text
germline genome
      │ initialize
      ▼
writable soma C ── read prior stream bits ── run ISA ── emit probabilities
      ▲                                                    │
      └──────────── state persists between steps ──────────┘
                                                           ▼
                                              binary NLL / UTF-8 bytes
```

| Property | Current design |
|---|---|
| Stream | raw UTF-8 bits, MSB-first |
| Memory | one writable code/data array |
| Sensor | 1..=168 already-revealed stream bits |
| Motor | probabilities for the next 1..=168 stream bits |
| Instruction | four soft cells: opcode, destination, source A, source B |
| Addressing | fixed absolute window plus position-independent relative offsets |
| Compute | fixed per-step allowance, capped by a hard per-life budget |
| Growth | in-frame tandem segment duplication; deletion is its inverse |
| Selection | rank-based by default; MAP-Elites is opt-in |
| Objective | bpb + compute rent + description rent |

Emission width is part of the organism's behavior. Short emissions can use the
chain rule accurately but take more steps; wide emissions are cheaper and assume
more independence between predicted bits.

## Requirements

- Stable Rust
- A UTF-8 corpus
- For the default build: CUDA, `nvcc`, and a supported NVIDIA GPU
- For long GPU runs: `mlq` configured locally

The default corpus path is:

```text
../parameter-golf/data/tokenizer_corpus/{train,val}.jsonl
```

Corpus files may be NDJSON records shaped as `{"text":"..."}`, raw
`.txt`/`.bin`/`.utf8` files, or directories containing those formats.

## Build and test

CPU-only:

```bash
cargo build --release --no-default-features
cargo test --release --no-default-features
```

CUDA:

```bash
cargo build --release
cargo test --release
cargo bench --bench eval_throughput
```

The focused backend parity check is:

```bash
cargo test --release cuda_matches_cpu_on_small_batch -- --nocapture
```

## CLI

Discover all flags from the binary:

```bash
cargo run --release -- --help
cargo run --release -- evolve --help
```

### Measure corpus baselines

```bash
cargo run --release -- baseline \
  --data ../parameter-golf/data/tokenizer_corpus \
  --train-bytes 8192 \
  --val-bytes 4000000
```

The important reference points on the default corpus are:

| Predictor | Approximate validation bpb |
|---|---:|
| Fair coin | 8.000 |
| Bit unigram | 7.916 |
| Byte-position marginal | 5.792 |
| Categorical byte unigram | 4.734 |
| Categorical byte order-1 | 3.780 |

Baselines are diagnostics only. Selection ranks organisms by their charged
score, never by a gap against a baseline.

### Run a smoke evolution

This is a local integration check, not an experiment:

```bash
cargo run --release -- evolve \
  --data ../parameter-golf/data/tokenizer_corpus \
  --device cuda \
  --pop 512 \
  --gens 40 \
  --n-init 1024 \
  --n-min 1024 \
  --n-max 1024 \
  --train-bytes 1024 \
  --val-bytes 4096 \
  --hard-ops-budget 4194304 \
  --birth-threads 16 \
  --seed 1 \
  --tb-logdir runs/smoke/tb \
  --checkpoint-every-secs 600
```

### Queue a full evolution

All long evolve/GPU work must go through `mlq`, with one parallel run:

```bash
cargo build --release
RUN=full_cp2
mlq submit --name "bitlearn-$RUN" --max-parallel-runs 1 --cwd "$PWD" -- \
  target/release/bitlearn evolve --device cuda \
  --pop 16384 --gens 10000 --n-init 1024 --n-min 1024 --n-max 16384 \
  --hard-ops-budget 8388608 --select-frac 0.25 \
  --select-rank-temp 0.1 --elite 0 \
  --tb-logdir "runs/$RUN/tb" \
  --checkpoint-every-secs 600
```

```bash
mlq status
mlq show JOB_ID
mlq logs JOB_ID --follow
mlq cancel JOB_ID
```

Exact recovery is committed at safe post-birth boundaries no more often than
every 600 monotonic seconds, plus final/early-stop. `recovery-A.bin` and
`recovery-B.bin` retain the newest two atomic snapshots; resume falls back to
the older slot if the newest is corrupt:

```bash
# Repeat the original evolutionary options exactly, then add:
target/release/bitlearn evolve ... --gens 10000 \
  --tb-logdir "runs/$RUN/tb" --checkpoint-every-secs 600 \
  --resume "runs/$RUN"
```

`best_genome.json` remains an immediate held-out-selection artifact and is not
throttled. `chem_history.jsonl` and `val_history.jsonl` are telemetry; their
`*_latest.json` views refresh only with recovery. `--save-genome` is only for a
distinct final export path, not the canonical champion path.

### Inspect a genome

Score consecutive train-sized lives:

```bash
cargo run --release -- eval \
  --genome runs/full_cp2/best_genome.json \
  --data ../parameter-golf/data/tokenizer_corpus \
  --bytes 16384 \
  --window-bytes 8192
```

Render a teacher-forced prediction trace:

```bash
cargo run --release -- predict \
  --genome runs/full_cp2/best_genome.json \
  --text "The quick brown fox jumps over the lazy dog."
```

Without `--genome`, `predict` uses the lag-1 COPY seed.

## Scoring and defaults

For one life:

```text
ops_granted = min(ops_per_step × emission_steps, hard_ops_budget)
compute     = ops_granted + mem_coeff × genome_length × predicted_bits
score       = bpb
            + efficiency_kappa × ln(1 + compute / hard_ops_budget)
            + description_bits / scored_bytes
```

Description bits use a universal default-relative code. Every cell read before
it is written contributes one symbol to a blank/nonblank flag sequence, which is
coded by the parameter-free Krichevsky-Trofimov estimator rather than at a flat
bit each; nonblank values additionally pay for the joint partition of every
decoder role in which they are used. Write-first state remains free. This
distinguishes stored fitted parameters from known blank memory filled during the
life — and it does so without taxing an organism 0.22 bpb merely for sweeping a
table that is still entirely at the substrate default. A balanced tape pays the
flat rate plus KT's universal redundancy, so the code is never a discount.

Key defaults:

| Flag | Default | Meaning |
|---|---:|---|
| `--train-bytes` | 8192 | rotating training window per life |
| `--val-bytes` | 4000000 | fixed held-out validation region (named validation stays outside train) |
| `--ops-per-step` | 128 | fixed instruction allowance per emission |
| `--hard-ops-budget` | 8388608 | total instruction budget per life |
| `--n-min` / `--n-max` | 1024 / 16384 | genome length range |
| `--selection` | `rank` | parent-selection strategy |
| `--select-frac` | 0.25 | exponential exploit-gate fraction |
| `--select-rank-temp` | 0.1 | exponential decay length in rank space |
| `--select-explore-frac` | 0.05 | systematic full-support birth reserve for noisy-window survival |
| `--elite` | 0 | free elite copies |
| `--replication-ops` | 0 | organism-run replication chemistry |
| `--crossover-p` | 0 | two-parent crossover |
| `--birth-mutation-cells` | 2 | base mutation events per birth |
| `--birth-heavy-tail-p` | 0.1 | births using a heavy-tailed event dose |
| `--seed-frac` | 0.5 | generation-zero population receiving handcrafted initial conditions |
| `--chain-seed-share` | 0.5 | handcrafted seeds using the corpus-blind adaptive chain learner |
| `--chain-bridge-seed-share` | 0 | chain seeds prewired as the typed lag-8 activation control |
| `--chain-low5-seed-share` | 0.05 | chain seeds using the constructed previous-byte-low5 online learner |

Set `--hard-ops-budget 0` to derive it as
`ops_per_step × train_bits`. This is the supported way to scale the training
window while keeping compute rent invariant. Configuration validation rejects
budgets that starve the declared per-step physics.

## Selection and variation

Half of the handcrafted generation-zero allocation is an adaptive one-bit
chain-rule scaffold. Its 255 probabilities start corpus-blind and are learned
online from teacher-forced stream bits using one shared, evolvable rate cell;
only the phase/index/indirect-load algorithm is seeded. Its full 168-bit sensor
exposes older history without changing the seed's within-byte predictions. A
neutral executable NOP garden leaves the learned table fixed while giving
tandem duplication somewhere safe to expand. The default garden is entirely
untyped: it supplies no cross-byte lag or operand wiring. This crosses
the measured multiword reachability valley without fitting table values in the
harness. Set `--chain-seed-share 0` for the legacy lag-1/random initialization
ablation. On the production 4,000,000-byte held-out protocol, the unmutated
`rate = 0.04` seed measures **4.8147 val bpb** and **5.1488 charged score** over
488 independent lives (`cargo run --release --example adaptive_chain`).
The example writes these measurements to `runs/adaptive_chain/tb`; evolve runs
also log the `rate = 0.04` lines as `reference/adaptive_chain_val_bpb` and
`reference/adaptive_chain_val_score` from step zero.

A small, separate share of chain seeds uses a stronger constructed cross-byte
prior. It conditions the within-byte prefix node on the previous byte's low five
bits while learning all 8,160 probabilities from exact 0.5 online state. Its
rate is selected on train calibration, not validation. On 488 independent
8,192-byte lives from the 4,000,000-byte held-out region (3,997,696 scored
bytes) it reaches **4.295860 raw bpb / 4.915612 charged score** at
38 scalar ops per bit—a 0.519 raw-bpb and 0.233 charged-score improvement over
the within-byte scaffold. Run
`cargo run --release --example cross_byte_chain` to reproduce it.
This supplies the architecture, not corpus values, and is labeled accordingly;
set `--chain-low5-seed-share 0` for the discovery-only ablation. Only these seeds
start at 9,184 cells; all other species retain the 1,024-cell start. When
`n_max >= 9184`, evolve logs the target directly as
`reference/cross_byte_low5_val_bpb` and
`reference/cross_byte_low5_val_score`, including at TensorBoard step zero.
An explicit `--chain-low5-seed-share 0 --chain-bridge-seed-share 1` activation
control types one dormant
word as a lag-8 residual. Activating its opcode improves raw prediction to
**4.8093**, but its **5.1491 charged** score is fractionally worse: it wins
charged on only 214/488 independent validation lives (paired base-minus-bridge
−0.00029 ± 0.00018 bpb). It is logged as
`reference/adaptive_chain_lag8_bridge_*`.
This demonstrates activation of hand-specified wiring, not discovery. Cross
`--chain-bridge-seed-share 0|1` with `--selection rank|qd` for the 2×2 ablation,
holding `--chain-low5-seed-share 0` in every arm.

The default rank selector spends 95% of births inside the top-`select_frac`
exploit gate, weighted exponentially by rank. The remaining 5% are sampled by a
randomly shifted systematic grid over the full finite ranking. This exploration
reserve adds no evaluations and creates no elites—every child still mutates—but
lets a broad lineage survive an atypical rotating window and recover when later
windows correct its rank. It uses an independent RNG stream, so turning it on
does not change future training windows or baseline parent draws. Score spacing
never affects reproductive pressure. Compare `select/effective_n_realized` to
the complete mixture target `select/effective_n`; the gated-only target remains
available as `select/exploit_effective_n`.

`--selection qd` enables a MAP-Elites archive over behavior descriptors. It is
experimental: its context axis now measures the causal prediction change when
lag-8-and-older sensor history is masked on the same fixed stream, preserving
the newest teacher-forced truth so generic online adaptation is invariant. It
uses mean per-bit absolute change, so opposing effects cannot cancel into the
exact-invariance bin. Its deliberate blind spot is the previous byte's final
bit at a byte boundary: that slot stays visible as the teacher-update channel,
so a predictor using only that one boundary dependency remains in bin zero.
Archive runs should disable plateau stopping with `--early-stop-patience 0`.
Rank remains the supported default until this repaired descriptor has a full
multi-seed comparison.

Birth is asexual by default. Background mutation uses an absolute cell count,
with occasional heavy-tailed doses for coordinated changes. Length mutations
duplicate an aligned segment next to its source or perform the inverse deletion.
Replication chemistry and crossover remain available as explicit experiments.

## Reading a run

TensorBoard logs to `--tb-logdir`; optional JSONL metrics are secondary.

```bash
tensorboard --logdir runs/full_cp2/tb --reload_interval 5
```

Watch these groups first:

| Metric | Why it matters |
|---|---|
| `fitness/best_val_bpb` | held-out progress and champion key |
| `fitness/best_train_bpb` | progress on the rotating training window |
| `select/effective_n` / `select/effective_n_realized` | configured mixture diversity / realized lineage diversity |
| `select/explore_birth_frac` | actual offspring share spent on full-support reliability |
| `select/below_gate_birth_frac` | births that preserved lineages outside the exploit gate |
| `birth/expressed_frac` | births whose predictions actually changed |
| `program/mean_eff_len` | executed program size |
| `program/mean_params` | read-before-write parameter count |
| `program/mean_emit_bits` | learned prediction horizon |
| `program/frac_byte_aligned_emit` | alignment behavior |
| `program/mean_dangling_frac` | cost of unresolved operands |
| `chem/stalled_ops` | instructions too expensive for the step offer |
| `compute/best_description_bpb` | champion's description-length charge |

Early stopping and `best_genome.json` use held-out validation bpb when
validation is enabled. Training score is only the fallback when
`--val-every 0`.

## Current research status

The measured ladder on a 64 KiB window is:

```text
blank 8.0000
  → unaligned constant 7.88
  → byte-aligned constant 6.0846
  → byte unigram 5.0427
  → byte order-1 3.9789
```

A hand-built chain-rule unigram tape proved that the large categorical rung is
expressible and economically competitive under the current objective, while
evolution repeatedly settled near the byte-position marginal (5.9765 val bpb).
The plateau was a joint variation-and-pricing failure: intermediate scaffolds
pay a fixed one-bit-emission toll, and the first four prefix-tree levels provide
almost no fitness gradient — a larger window alone removes neither barrier.

**Seeded scaffolds broke it.** Generation zero now includes a corpus-blind
online byte-order-1 learner (`genome::cross_byte`) whose 8,160-cell table starts
entirely blank and is filled inside each window, which reads **4.2959 val bpb**
over the full 488-window validation split. The best *evolved* tape on top of
those seeds reads 4.8021 from 1024 cells. Pricing had to be fixed for either to
survive selection: the retired flat blank/nonblank flag charged such a learner
0.22 bpb simply for touching still-blank cells, which cost it 2% of its
per-window duels against dense tapes; under the KT flag code it wins 100% of
them. See the “chain-rule tape”, “prefix-tree depth ladder”, and “blank/nonblank
flag sequence” sections of [PLAN.md](./PLAN.md) for the evidence.

CUDA evaluation injects the 168-bit sensor patch with one coalesced eager pass
per prediction step. A virtual per-cell overlay was measured and removed: its
range/dirty-mask branches expanded the interpreter hot path enough to lose
26–72% throughput. Ragged tapes are grouped by length, with adjacent groups
merged when padding is at most 50%, identical execution prefixes are warp-packed,
only active buffers are transferred, and paired causal probes avoid redundant
synchronization. Tensor cores
are not a good match today: each warp executes 32 divergent organisms, current
runs do not use `BLOCK_MAC` productively, and WMMA precision would break exact
CPU/GPU parity. They become worthwhile only with enough real matrix traffic to
justify a separate warp-cooperative execution queue.

## Repository layout

```text
src/cli/       argument definitions and subcommand implementations
src/chem/      soft-bit VM, ISA, tracing, and chemistry profiles
src/data/      corpus loading and raw bit-stream views
src/eval/      CPU and CUDA population evaluation
src/fitness/   bpb baselines, compute rent, and description rent
src/genome/    seeds, mutation, replication, growth, and crossover
src/pop/       evolution loop, reporting, selection, analytics, and archive
kernels/       CUDA evaluation kernel
examples/      measured probes and reference constructions
tests/         chemistry, evolution, and backend parity tests
scripts/       TensorBoard and run-support utilities
```

For code changes, use idiomatic Rust and run `cargo test --release`. Kernel
changes also require CPU/CUDA parity checks. Do not start a full evolution as
part of ordinary development.

## License

MIT
