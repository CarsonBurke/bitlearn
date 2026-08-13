# bitlearn

bitlearn evolves soft-bit von Neumann programs that compress raw UTF-8 under a
hard compute budget. The optimization target is held-out validation
bits-per-byte (bpb); lower is better, and a fair coin scores exactly 8.0 bpb.

An organism is one writable array used as both code and data. There is no
tokenizer, embedding layer, or neural network inside it—only a fixed instruction
set, raw bit-stream ports, and evolutionary selection.

The implementation follows the design lock in [PLAN.md](./PLAN.md). That file
contains the experiment history and the rationale behind the current physics;
this README is the practical guide.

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
  --save-genome runs/smoke/best_genome.json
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
  --save-genome "runs/$RUN/best_genome.json"
```

```bash
mlq status
mlq show JOB_ID
mlq logs JOB_ID --follow
mlq cancel JOB_ID
```

There is no population checkpoint/resume path. The validation champion is saved,
but a failed run cannot continue from its complete population.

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

Description bits use a universal default-relative prefix. A cell read before it
is written pays one bit to distinguish the substrate's exact blank `0.5` from a
nonblank inherited value; nonblank values additionally pay for the joint
partition of every decoder role in which they are used. Write-first state
remains free. This distinguishes
stored fitted parameters from known blank memory filled during the life.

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

A hand-built chain-rule unigram tape proves that the large categorical rung is
expressible and economically competitive under the current objective. Evolution
has repeatedly settled near the byte-position marginal instead. The plateau is
a joint variation-and-pricing failure: intermediate scaffolds pay a fixed
one-bit-emission toll, and the first four prefix-tree levels provide almost no
fitness gradient. A larger window alone does not remove either barrier. Current
directions include seeded chain scaffolds, reconsidering the one-bit compute
rent, and selection that can retain charged-worse stepping stones. See the
“chain-rule tape” and “prefix-tree depth ladder” sections of
[PLAN.md](./PLAN.md) for the evidence.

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
