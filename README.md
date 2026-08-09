# bitlearn

Evolve soft-bit programs that compress UTF-8 text under a hard compute budget.

Each individual is a **von Neumann soft-bit machine**: one writable array that is both code and data. There is no tokenizer, embedding, or neural net inside the organism—only a fixed ISA and selection. The reported metric is **validation bits-per-byte (bpb)** on held-out text.

Design lock: [PLAN.md](./PLAN.md). Agent notes: [CLAUDE.md](./CLAUDE.md).

## Idea

Most language models bake in architecture. bitlearn does the opposite:

1. **Fixed chemistry** — tiny ISA, fixed I/O ports, hard ops budget per life.
2. **Free bulk** — everything else is pattern in a soft-bit array `C ∈ [0,1]^L`.
3. **Darwinian search** — rank by compression efficiency; memory, mutators, and any code/data split must emerge (or start as seeds that can be rewritten).

### Codepoint I/O

Streams are **Unicode codepoints**, never mid-UTF-8 bytes:

| Piece | Value |
|-------|--------|
| Soft-bits per codepoint | `CP_BITS = 21` (scalar plane, MSB-first) |
| Context / predict patch | soft `K_IN` / `K_OUT` → `k ∈ 1..=K_MAX` (`K_MAX = 8`) |
| Sensor | last `k_in` codepoints (left-padded with 0) |
| Motor | next `k_out` codepoints (partial final patch OK) |
| Fitness | `bpb = NLL_bits / UTF-8_bytes` of scored codepoints |

On this corpus, fair-coin motors land near **~21 bpb** (21 soft-bits per mostly-1-byte codepoint), not 8. Unigram / Markov-1 on the soft-bit stream are the real floors to beat.

## How a life works

```
UTF-8 → codepoint stream (21 soft-bits each)
              │
              ▼
 ┌──────────────────────────────────────┐
 │ C[0] IP · C[1] LEN                   │
 │ C[2] K_IN · C[3] K_OUT               │
 │ sensor ← last k_in codepoints        │
 │ run ISA (share of remaining budget)  │
 │ motor  → next k_out codepoints       │
 │ accumulate binary NLL vs truth       │
 │ advance by k_out; C persists         │
 └──────────────────────────────────────┘
              │
              ▼
     bpb = NLL_bits / UTF-8 bytes scored
```

- **Germline** `G` initializes soma `C` at life start.
- **Prediction life**: teacher-forced patches; state is not wiped between steps (recurrence is free).
- **Birth**: short replication phase (parent program + thermal noise on the sensor), then a small unconditional harness mutation background. Optional soft crossover, spliced between those two so each channel is applied exactly once; the child keeps the replicating parent's length, so crossover cannot ratchet `L` upward. **No free elites** by default (`--elite 0`).
- **Mutation background**: `--birth-mutation-cells` (default 2) *cells* per birth, absolute rather than a fraction of `L`. A fraction is a per-cell rate, which caps maintainable complexity at Eigen's error threshold `F ≲ ln(s)/p` regardless of length, so a longer genome buys only more junk; the earlier 5%-of-`L` setting put the cap at ~5 instructions — a constant-motor emitter. Step magnitude is log-uniform over `[--birth-mutation-min-step, 1]` so one structure-blind operator covers both `1/2048`-resolution address operands and finely-tuned motor probabilities. Unconditional rather than a floor, because a "did the chemistry vary?" detector is suppressible by two functionally-null writes.
- **Length steps duplicate a segment in tandem, or delete one** (`--birth-length-p`, default 0.02). Addresses are position-independent, so appending cells is *exactly* neutral — under the old `floor(cell*n)` encoding, growing the `full_cp6` champion by 16 cells with no other mutation took it from 6.16 bpb to 40.9. But neutral is not useful, and neither is a *duplicate* appended past the end: Ohno's model needs the copy to be **expressed**, and the only promoter here is the IP arriving. A body that ends in `JMP` back to its entry never falls through into a copy at the tape end, and `examples/duplication_expression.rs` measures four bulk-doubling rungs of the shipped seeds as bit-identical (eff_len 22, bpb 56.3106 at every rung). Widening the address space did not help — addressability is necessary and not sufficient. Growth therefore copies a word-aligned segment `C[at..at+len)` and inserts it at `at + len`, in the instruction stream directly after its original, which the IP runs on the child's first step. On evolved genomes a single step moves the expressed program on **98–99%** of draws (against 0% for the append on the seeds) and moves bpb both ways — net-harmful on one of three genomes tested, net-helpful on another, balanced on the third. That is a variation channel, not a free lunch: conditioned on the step firing it breaks 85.8% of `full_cp6` children by ≥0.5 bpb, about twice the shipped content dose, which is the bill for expression. The rate is the organism's own, not a knob — a copy inserted after everything the IP reaches changes nothing, so the rate is the share of the bulk the running program spans, 5.9% for a 22-instruction seed in a 1024-cell tape and ~99% for the evolved genomes; a gen-0 population gets very little from it. Segment lengths are multiples of `INSN_STRIDE` (an out-of-frame insert re-frames every downstream instruction word — a frameshift in the strict sense), and deletion is the inverse **in ratio**, not in cells: same-cell-count deletion is unbiased in `L` and biased *down* in `log L`, which measured at −0.06 rungs per step and walked an unselected lineage from 8192 to a median of 1760 with no selection at all. Dividing the bulk by `1+f` where growth multiplies by it makes the interior drift zero (+0.003) and the unselected walk settle at the band's geometric centre. The Ohno analogy holds for the copy's *code* and for its *relative* data references, which carry their displacement into the copy; an **absolute** operand in the copy still names the original's cell (100% of the shipped seed's operands, 63.6% of a gen-0 population's), so a fresh duplicate starts as a shared-state twin and localises its references one operand mutation at a time. Check any change with `cargo run --release --example mutation_load` and `cargo run --release --example duplication_expression`.

Each generation evaluates everyone on a **rotating train window** (~`--train-bytes` of UTF-8 from a shared pool) so ranks stay fair while the slice moves. Val is a fixed held-out slice, scored as consecutive train-length **lives** — the ops budget is a per-life total, so one long val life would run the organism at a smaller per-step op share than selection ever ranked it at.

## Build

Rust stable. Default feature enables CUDA (`nvcc` + GPU). CPU-only:

```bash
cargo build --release --no-default-features
cargo test --release --no-default-features
```

With CUDA:

```bash
cargo build --release
cargo test --release
cargo bench --bench eval_throughput
```

CPU/GPU eval parity:

```bash
cargo test --release cuda_matches_cpu_on_small_batch -- --nocapture
```

## Data

Default path (repo-relative):

```text
../parameter-golf/data/tokenizer_corpus/{train,val}.jsonl
```

NDJSON `{"text": "..."}`. Also accepts raw `.txt` / `.bin` / `.utf8` or a directory of those files.

Example baselines on a 4 KiB slice of this corpus (approximate):

| Predictor | val bpb |
|-----------|---------|
| Constant `p=0.5` | ~21 |
| Soft-bit unigram | ~13–14 |
| Soft-bit Markov-1 | ~12–13 |

```bash
cargo run --release -- baseline \
  --data ../parameter-golf/data/tokenizer_corpus \
  --train-bytes 4096 --val-bytes 16384
```

## Commands

### Smoke evolve (local debug only)

```bash
cargo run --release -- evolve \
  --data ../parameter-golf/data/tokenizer_corpus \
  --pop 512 --gens 40 \
  --n-init 1024 --n-min 1024 --n-max 1024 \
  --train-bytes 1024 --val-bytes 4096 \
  --hard-ops-budget 4194304 \
  --device cuda --birth-threads 16 --seed 1 \
  --tb-logdir runs/smoke/tb \
  --save-genome runs/smoke/best_genome.json
```

### Full evolve (queue with `mlq`)

Long GPU jobs go through `mlq` with `--max-parallel-runs 1` — not bare `nohup`:

```bash
cargo build --release --features cuda
RUN=full_cp2
mlq submit --name "bitlearn-$RUN" --max-parallel-runs 1 --cwd "$PWD" -- \
  target/release/bitlearn evolve --device cuda \
  --pop 16384 --gens 10000 \
  --n-init 1024 --n-min 1024 --n-max 16384 \
  --hard-ops-budget 4194304 \
  --select-frac 0.25 --select-temp 0.1 --elite 0 \
  --tb-logdir "runs/$RUN/tb" \
  --save-genome "runs/$RUN/best_genome.json"
```

```bash
mlq status
mlq logs JOB_ID --follow
mlq cancel JOB_ID
```

### Inspect a genome

```bash
# score on a corpus slice
cargo run --release -- eval \
  --genome path/to/best_genome.json \
  --data ../parameter-golf/data/tokenizer_corpus \
  --bytes 16384

# teacher-forced codepoint trace (omit --genome for lag-1 COPY seed)
cargo run --release -- predict \
  --genome path/to/best_genome.json \
  --text "The quick brown fox jumps over the lazy dog."
```

## Chemistry

### Memory layout

```text
C[0]              IP
C[1]              LEN      soft length proposal at birth
C[2]              K_IN     → 1..=8 context codepoints
C[3]              K_OUT    → 1..=8 predicted codepoints
C[4 .. 172)       SENSOR   K_MAX × CP_BITS = 168 cells
C[172 .. 340)     MOTOR    168 cells
C[340 ..)         free bulk
```

Minimum length is the absolute addressing window: `n_min` default **1024** = `ADDR_ABS_WINDOW`, below which part of the address range is permanently dangling (`Config::validate` rejects it). Open-ended genomes live in `[n_min, n_max]` (defaults 1024…16384; GPU pads to `n_max`).

### Addressing

An operand cell is **not** a fraction of the genome. `u = floor(c·2048)`; `u < 1024` is an absolute address `u`, `u ≥ 1024` is PC-relative `IP + (u−1024) − 512` (offsets −512…+511). `N` enters only in the liveness test, and nothing wraps — a reference off the end **dangles**.

Dangling is *neutral*, not fatal: a dangling source reads `0`, a dangling destination drops the write, `JMP`/`HALT` fall through, `BLOCK_MAC` computes nothing but still pays the optimal 64 (cost is a property of the instruction, not its data — charging 1 would put a 64× compute cliff exactly where growth acts). The instruction always executes and is always charged; skipping it would be data-selected conditional *execution*, strictly stronger than LERP's conditional *emission*. A write to `C[0]` is a computed jump decoded in the same frame.

This is what makes growth survivable: appending cells leaves every reference that resolves exactly where it was (zero retargets over all 2,097,152 `(IP, cell)` pairs at 1024→1040, 1,835,008 of them live). Neutral is not inert, though — growth *activates* references that pointed past the end: 0.38% of pairs for a 16-cell append, 6.2% of operand slots for a whole-bulk copy. (That guarantee is about extension at the *end*; the length channel's tandem insert deliberately retargets downstream absolute references — see above.) The standing price is dead space — 81.50% of cell values resolve at `n_min`, rising to 95.1% at `n_max`, measured rather than closed-form since `rel_offset` is quadratic (the old linear ±512 map gave `0.5 + 0.5·(1 − 512/(2N))`, 87.5% and 99.2%) — logged every generation as `program/mean_dangling_frac`, with the share that is pure waste as `program/mean_null_frac`.

### ISA

Each instruction is four soft cells: `opcode, dest, src_a, src_b`.
Opcode soft-decode uses **16 bins** (`floor(c·16)`): 0..7 scalar, **9 = LERP**, **10 = HALT**, **11 = NLERP**, 8 and 12..14 reserved (NOP), **15 = BLOCK_MAC**.

Relative operands are **non-linear**: index magnitude `k < 384` means exactly
`k` cells, and `k >= 384` means `384 + (k−384)²`, out to 16768 — so every cell of
the tape is nameable from every instruction at every length, while local edits
keep one-cell resolution. Reach is a *constant* and must be: `n` appears only in
the liveness test, which is what makes appending cells retarget nothing. Live
address fraction drops (0.815 at `n_min`, 0.951 at `n_max`, against 0.875/0.992
before); coverage at `n_max` goes from 6.2% of the genome to all of it.

`NLERP` is `LERP` toward `1 − C[a]`. `LERP`'s rate operand is a cell, so it is
non-negative and a single blend can only move `C[d]` *toward* `C[a]`; every
anti-correlated relationship needed a `NAND` to complement the source first, at
double the mutational distance for no reason the data supports. Both keep
`rate = 0 ⇒ no-op`, which is why this is a second opcode rather than a signed
rate: a freshly mutated blend's operand cell dangles, dangling reads `0.0`, and
under a signed rate that would mean *full anti-blend* on arrival instead of a
free neutral insertion. Measured on a 4096-byte window, wiring each varying lane
to its best blend reaches 5.7765 bpb with `LERP` alone and **5.7473** with both,
against a 5.7455 lag-1 oracle and a 5.8741 static optimum.
BLOCK_MAC sits at bin 15 because `floor(0.5·16) == 8` — the blank/random cell value. With the 64-unit tile op at bin 8, unstructured tape executed the ISA's most expensive instruction by default.

| Op        | Effect                                      | Cost |
|-----------|---------------------------------------------|------|
| NOP       | —                                           | 1    |
| COPY      | `C[d] ← C[a]`                               | 1    |
| NAND      | `C[d] ← 1 − C[a]·C[b]`                      | 1    |
| AVG       | `C[d] ← ½(C[a]+C[b])`                       | 1    |
| MUL       | `C[d] ← C[a]·C[b]`                          | 1    |
| SATADD    | `C[d] ← clamp(C[a]+C[b])`                   | 1    |
| JMP       | `IP ← addr(a)` (dangling → fall through)    | 1    |
| LUT       | `C[d] ← clamp(C[a]+C[b]−0.5)`               | 1    |
| LERP      | `C[d] ← C[d] + (C[a]−C[d])·C[b]`            | 1    |
| NLERP     | `C[d] ← C[d] + ((1−C[a])−C[d])·C[b]` — blend toward `1−src_a`, so a soft bit can express negative correlation | 1    |
| HALT      | `IP ← addr(a)` then end the step; unspent share earns no rent rebate | 1    |
| BLOCK_MAC | k×k `C += (A'@B')/k` tiles (k=16), centered `x' = 2x−1`; wrap `%N` | **η-cost** (opt. **64**) |

Results clamped to `[0,1]`. BLOCK_MAC cost is `ceil(k³/η · waste)` with η=64 (bf16/TC-class assumption); optimal aligned tiles cost **64**, not raw 4096. Insufficient remaining budget → skip without write.

BLOCK_MAC centers its operands (`x' = 2x−1`) and scales the dot product by `1/k`. Under the previous raw-`[0,1]` form the increment averaged `k·E[a]·E[b] = 4.0` at the blank value 0.5, so every output cell clamped to 1.0 — the op was "fill tile with ones", not a GEMM, and could not represent any function of its inputs. Centered, a blank tape is a fixed point and structured tiles mix in both directions.

**LERP exists because the organism has to *learn during its life*.** The prize
from context is real and smooth — prequentially, reading one bit of the previous
codepoint is worth 0.049 bpb and seven bits 0.62 — but only if it is estimated
online. A conditional table frozen from one 4 KB window is worth ~0.02 bpb on
the next, and the train window rotates every generation, so static conditional
structure is fit to text the organism will never see again.

An online learner needs three things, and one instruction supplies all three.
`LERP d,a,b` → `d + (a−d)·b` is a **multiplexer** (`decode_addr` reads the
instruction word and never a value, so selection is the only way to index state
by input), a **rate-controlled update**, and — with `src_b` aliased to `dest` —
a **1/t clock**: `LERP r, zero, r` writes `r(1−r)`, turning the update into a
running *mean* with no counter and no division. That last one carries the
result: at a fixed rate, conditioning on a context bit *loses* 0.054 bpb; with
the decaying rate it gains 0.035.

**HALT exists because there was no way to stop.** The IP persists across steps,
so a body ending in `JMP` repeats `hard_ops_budget / n_preds / length` times per
step — the program's meaning was a function of a config knob. `HALT` is `JMP`
plus end-of-step, one cell away from the tail jump every loop already has.

`examples/adaptive_organism.rs` hand-builds an online conditional predictor from
`COPY`, `LERP`, `SATADD` and `HALT` alone: **5.97 / 5.73 / 5.73 / 5.68 bpb** on
four held-out windows, beating its own conditioning-removed control on 4/4.

**And it still lost the ranking.** At `mem_coeff = 0.25` and the shipping
`--hard-ops-budget 4194304`, that learner scored 0.091 worse than a do-nothing
tape at `n_min` — 9× its own bpb margin — purely for carrying 442 more cells.
Rent only ever acts through `mem_coeff·L·n_pred / hard_ops_budget`, so the knob
had silently become 30× steeper than the default budget it was tuned against.
`mem_coeff` is now `0.002`. See `PLAN.md`; reproduce with the example above.

Gen-0 seeds (ICs, not laws): lag-1 codepoint COPY predictor plus mutating or identity replicators. See `src/genome/seeds.rs`.

## Fitness and selection

| Quantity | Meaning |
|----------|---------|
| **bpb** | Binary NLL of motor soft-bits ÷ UTF-8 bytes of scored codepoints |
| **pos_marg** | Free static prior: Laplace position-wise \(P(\mathrm{bit}_b{=}1)\) over 21 lanes on the window. **Reported, never ranked** |
| **gap** | `bpb − pos_marg` — diagnostic only: negative means the organism beat the free static prior |
| **cat_unigram** | Categorical unigram over *whole codepoints*. **Unreachable under the current head** — see below |
| **params** | Cells the life read before ever writing: its parameter count. Logged (`program/mean_params`), not charged |
| **compute** | `hard_ops_budget + mem_coeff · L · n_pred` — capacity **granted**, not retired (`n_pred` = scored soft-bits) |
| **score** | `bpb + κ · ln(1 + compute / hard_ops_budget)` — lower better |
| **ctx_sens** | Mean per-lane variance of emitted motor `p` across positions. **0.0 ⇒ constant emitter** |
| **ctx_dep** | Mean `\|Δp\|` across two disjoint val windows. **0.0 ⇒ input-blind** (constant *or* clock) |
| **gate** | Only top `--select-frac` may parent; score-softmax inside at `--select-temp` |

Defaults: `ops_per_bit=0` (auto-split remaining hard budget across remaining patch steps), `mem_coeff=0.002`, `κ=0.25`, `select_frac=0.25`, `select_temp=0.1`, `elite=0`.

Compute rent is **additive and priced in bpb**: spending the entire budget costs
`κ·ln2 ≈ 0.17` bpb. It must stay a tiebreaker — an organism that finds structure
has to be able to afford the ops that found it. The earlier multiplicative form
(`gap · ln(e+κC)/ln(e+κB_ref)`) reversed the sign of compute pressure wherever
`bpb < pos_marg`, and vanished to numerical noise at the static-marginal optimum.
See PLAN.md → *Baselines are reported, never ranked*.

CLI flag `--ops-per-bit` is historical naming: it is ops **per prediction step** (one codepoint patch), not per soft-bit.

### The head caps the prize at ~0.11 bpb

Every predictor here — organisms and baselines alike — is a product of 21
independent Bernoullis over a codepoint's binary expansion, because that is the
shape of the motor patch. No such product can represent a categorical
distribution over codepoints. From `bitlearn baseline` (in-sample per window):

| | `pos_marg` (head's oracle) | `cat_unigram` | `cat_markov1` |
|---|---|---|---|
| train | 5.8741 | **4.9378** | **3.8760** |
| val | 5.7885 | **4.7230** | **3.7709** |

The whole ladder inside this head is worth ~0.11 bpb, near-flat in window size —
a ~2% gain that costs ~90 correctly-addressed cells to assemble — so the constant
emitter sits within 2% of the frontier and there is next to nothing for selection
to climb. A one-table categorical unigram, charged in full for its own alphabet
and parameters, still clears the best expressible organism by 0.75–0.90 bpb
(`cargo run --release --example description_length`, which charges both sides and
averages 64 windows per row).

Worse, selection can barely *see* even that 0.11. Fit two organisms once and
score them on 400 rotated windows (`cargo run --release --example selection_snr`):
at the shipping `train_bytes = 4096`, a newly arisen single-lane improvement is
ranked **below** the degenerate emitter in ~30% of generations, and with
`--elite 0` nothing carries a rare lineage through a bad draw. At 16384 that is
13%; at 65536, 1%. The mean gap hardly moves across those windows — only the
noise does.

Both categorical lines are in-sample and reserve no escape mass for unseen
symbols, so neither is a valid code out of sample; `cat_markov1` is the
optimistic one and its held-out value is materially worse (not measured). Read
`cat_unigram` as the solid line. Evolve prints a `head ceiling val:` line every
run. See PLAN.md → *The head's ceiling*.

**Description length** (`fitness::description_rent`, `chem::CellTrace`) is
implemented and tested but deliberately **not** in the score. Each parameter is
charged at the resolution the physics decodes it at — 4 bits for an opcode cell,
11 for an address, `0.5·log2(steps)` for a fitted magnitude — so there is no
bits-per-parameter knob. Under that accounting, averaged over 64 windows per row,
the two-part code ranks the constant emitter *above* the best organism only at
`train_bytes = 4096` (by 0.041 ± 0.010); the learner wins at 8192 (0.026 ±
0.012), 16384 (0.058 ± 0.008) and 65536 (0.094 ± 0.007). **Turning it on requires
raising `train_bytes` to at least 8192**, and raising `hard_ops_budget` by the
same factor so each step keeps its compute share — that pair leaves the compute
rent exactly invariant. PLAN.md → *Description length is measured, not charged*.

## Metrics

Evolve writes **native TensorBoard** under `--tb-logdir` (default `runs/tb/seed{N}`). Optional `--metrics-jsonl` is secondary.

Scalar groups include `fitness/*`, `baseline/*`, `compute/*`, `genome/*`, `birth/*`, `select/*`, `program/*`, `data/*`, `wall/*`.

```bash
tensorboard --logdir runs/full_cp2/tb --reload_interval 5
```

## Success bar

1. Gen 0 has real score spread (not pure noise ranks).
2. Parent–offspring score correlation > 0 (replication is heritable).
3. Best train bpb falls over generations.
4. Best val bpb beats constant (~21), then soft-bit unigram, then Markov-1.
   Note that `cat_unigram` (~4.7 val) is **not** on this ladder: it is below the
   head's floor, not a rung of it.

## Layout

```text
src/chem/      soft-bit VM (ISA, step, life)
src/genome/   seeds, birth/replication, crossover
src/eval/     CPU + CUDA population scoring
src/fitness/  bpb, baselines, efficiency score
src/pop/      evolve loop, V-MPO selection
src/data/     corpus load, codepoint streams
src/tb.rs     native TensorBoard writer
kernels/      CUDA agent eval (1 thread / agent)
scripts/      optional JSONL → TB helpers
```

## License

MIT
