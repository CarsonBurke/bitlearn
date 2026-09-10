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

## Collective predictive contribution

`collective` keeps **bpb as the objective**, but scores the arithmetic probability
mixture of a fixed-capacity population rather than ranking individual predictors.
This is a separate CUDA-only graph experiment; native `evolve` and the earlier
`emerge` controls keep their semantics.

Before each bit is revealed, all residents predict from their own life-local state:

```text
P(y) = sum_i p_i(y) / K
replacement gain = sum_bits log2(1 + (p_child(y) - p_victim(y)) / (K * P(y))) / bytes
```

A worse standalone predictor can deserve a slot if its probabilities improve the
current mixture. Its advantage changes as similar predictors become abundant.
No diversity reward, learned router, online mixture-weight optimizer or supplied
learner is used. Equal-weight pooling and outer evolutionary selection are
explicitly supplied mechanisms, not discoveries.

The default is **64 resident slots**, **16,384 candidate births per generation**,
and **2,048 candidates per GPU batch**. Parent and victim slots are independently
uniform; parents are frozen for the generation. Existing random graph
initialization and mutation are unchanged. Each victim retains four proposal
shortlist entries. A distinct, nonoverlapping training window confirms births:
victims are visited in randomized order, each shortlist is rescored against the
updated mixture, and only a strictly positive best gain installs a child.
Exact neutral replacements are not forced. No development data selects births.

```bash
cargo build --release
mlq submit --name bitlearn-collective --max-parallel-runs 1 --time-limit 9m45s --cwd "$PWD" -- \
  target/release/bitlearn collective \
  --train train.utf8 --development development.utf8 \
  --run-dir runs/collective-example --time-limit-seconds 540
```

Both inputs must be distinct raw UTF-8 files; training needs two full lives.
`--window-bytes` defaults to 8192. The run directory must be new. The internal
time limit discards an incomplete generation and saves the last complete state.
`--patience` optionally stops after that many development evaluations without
strict champion improvement; it defaults to disabled. Development runs initially
and every five completed generations, not automatically at a generation limit.

`collective-resume --run-dir runs/collective-example` resumes the saved horizon;
`--additional-generations N` extends that configured horizon by N. Checkpoints
include the complete population, lineage, source identities and source/PTX
provenance. Resume repairs partial journals and derived champion/TensorBoard
exports. Preserve the run's executable: incompatible code/data replay is rejected.

```bash
mlq submit --name bitlearn-collective-replay --max-parallel-runs 1 --time-limit 9m45s --cwd "$PWD" -- \
  target/release/bitlearn collective-eval \
  --checkpoint runs/collective-example/champion.json --data development.utf8
```

Frozen evaluation reports collective bpb, all standalone resident scores, and
the exact gain from replacing each slot with the best standalone resident.
A negative gain at a worse standalone resident is a **complementarity witness on
that file**, not proof of learning or generalization. `--fresh-test` explicitly
permits a separately supplied file and rejects train/development identities.

Charts live under `run-dir/tb`: `collective/development_bpb` and
`collective/champion_development_bpb` describe **whole populations**, unlike the
historical `fitness/best_*` individual charts. Proposal and confirmation charts
are rotating-window training measurements. `resources/*` exposes total resident
nodes, inherited and writable bytes, and inference node updates per bit.

The ensemble is not free: 64 initial 32-node graphs execute **2,048 node updates
per bit**. Work/memory caps are per organism; inference cost is population-wide.
Raw bpb excludes transmitting the inherited population. Report both costs in
comparisons. Traces use 16 MiB for residents, up to 512 MiB for a default proposal
batch, and up to 64 MiB for confirmation candidates at an 8 KiB life; device sums
and staging are additional. Traces remain on CUDA; no CPU inference fallback.
See [PLAN.md](./PLAN.md#collective-predictive-contribution) for the research contract.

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
