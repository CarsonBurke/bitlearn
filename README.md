# bitlearn

Evolve soft-bit programs that compress UTF-8 text under a hard compute budget.

Each individual is a **von Neumann soft-bit machine**: one writable array that is both code and data. There is no tokenizer, embedding, or neural net inside the organism—only a fixed ISA and selection. The reported metric is **validation bits-per-byte (bpb)** on held-out text.

Design lock: [PLAN.md](./PLAN.md). Agent notes: [CLAUDE.md](./CLAUDE.md).

## Idea

Most language models bake in architecture. bitlearn does the opposite:

1. **Fixed chemistry** — tiny ISA, fixed I/O ports, hard ops budget per life.
2. **Free bulk** — everything else is pattern in a soft-bit array `C ∈ [0,1]^L`.
3. **Darwinian search** — rank by compression efficiency; memory, mutators, and any code/data split must emerge (or start as seeds that can be rewritten).

### Raw bit I/O

The stream is the corpus's **UTF-8 bytes expanded MSB-first**. Nothing is tokenized, aligned, or bucketed on the way in — `n_bits = 8 · n_bytes` exactly:

| Piece | Value |
|-------|--------|
| Stream | raw UTF-8 bits, MSB-first |
| Sensor reach | soft `K_IN` → `1..=168` **bits** of already-revealed prefix |
| Emission width | soft `K_OUT` → `1..=168` **bits** predicted per step |
| Sensor | the last `k_in` stream bits before the cursor (left-padded with 0) |
| Motor | the next `k_out` stream bits (partial final emission OK) |
| Fitness | `bpb = NLL_bits / UTF-8_bytes` scored |

A fair coin is exactly **8.0 bpb** here — the metric and the substrate are the same units, so every number below is directly comparable to a real compressor.

**Emission width is the organism's own decision, and it is the whole learning knob.** At one bit per step the sensor holds the true prefix of the current byte, so the product over steps telescopes into the exact joint: any byte-level distribution is expressible. Wider emissions assert independence *inside* the chunk — cheaper (fewer steps, see the cost model) but strictly less expressive. The organism chooses where on that curve to sit, every step.

## How a life works

```
UTF-8 bytes → raw bit stream (MSB-first)
              │
              ▼
 ┌──────────────────────────────────────┐
 │ C[0] IP · C[1] LEN                   │
 │ C[2] K_IN · C[3] K_OUT               │
 │ sensor ← last k_in stream bits       │
 │ run ISA (fixed per-step allowance)   │
 │ motor  → next k_out stream bits      │
 │ accumulate binary NLL vs truth       │
 │ advance by k_out bits; C persists    │
 └──────────────────────────────────────┘
              │
              ▼
     bpb = NLL_bits / UTF-8 bytes scored
```

- **Germline** `G` initializes soma `C` at life start.
- **Prediction life**: teacher-forced emissions; state is not wiped between steps (recurrence is free).
- **Birth**: short replication phase (parent program + thermal noise on the sensor), then a small unconditional harness mutation background. Optional soft crossover, spliced between those two so each channel is applied exactly once; the child keeps the replicating parent's length, so crossover cannot ratchet `L` upward. **No free elites** by default (`--elite 0`).
- **Mutation background**: `--birth-mutation-cells` (default 2) *cells* per birth, absolute rather than a fraction of `L`. A fraction is a per-cell rate, which caps maintainable complexity at Eigen's error threshold `F ≲ ln(s)/p` regardless of length, so a longer genome buys only more junk; the earlier 5%-of-`L` setting put the cap at ~5 instructions — a constant-motor emitter. Step magnitude is log-uniform over `[--birth-mutation-min-step, 1]` so one structure-blind operator covers both `1/2048`-resolution address operands and finely-tuned motor probabilities. Unconditional rather than a floor, because a "did the chemistry vary?" detector is suppressible by two functionally-null writes.
- **Length steps duplicate a segment in tandem, or delete one** (`--birth-length-p`, default 0.02). Addresses are position-independent, so appending cells is *exactly* neutral — under the old `floor(cell*n)` encoding, growing the `full_cp6` champion by 16 cells with no other mutation took it from 6.16 bpb to 40.9. But neutral is not useful, and neither is a *duplicate* appended past the end: Ohno's model needs the copy to be **expressed**, and the only promoter here is the IP arriving. A body that ends in `JMP` back to its entry never falls through into a copy at the tape end, and `examples/duplication_expression.rs` measures four bulk-doubling rungs of the shipped seeds as bit-identical (eff_len 22, bpb 56.3106 at every rung). Widening the address space did not help — addressability is necessary and not sufficient. Growth therefore copies a word-aligned segment `C[at..at+len)` and inserts it at `at + len`, in the instruction stream directly after its original, which the IP runs on the child's first step. On evolved genomes a single step moves the expressed program on **98–99%** of draws (against 0% for the append on the seeds) and moves bpb both ways — net-harmful on one of three genomes tested, net-helpful on another, balanced on the third. That is a variation channel, not a free lunch: conditioned on the step firing it breaks 85.8% of `full_cp6` children by ≥0.5 bpb, about twice the shipped content dose, which is the bill for expression. The rate is the organism's own, not a knob — a copy inserted after everything the IP reaches changes nothing, so the rate is the share of the bulk the running program spans, 5.9% for a 22-instruction seed in a 1024-cell tape and ~99% for the evolved genomes; a gen-0 population gets very little from it. Segment lengths are multiples of `INSN_STRIDE` (an out-of-frame insert re-frames every downstream instruction word — a frameshift in the strict sense), and deletion is the inverse **in ratio**, not in cells: same-cell-count deletion is unbiased in `L` and biased *down* in `log L`, which measured at −0.06 rungs per step and walked an unselected lineage from 8192 to a median of 1760 with no selection at all. Dividing the bulk by `1+f` where growth multiplies by it makes the interior drift zero (+0.003) and the unselected walk settle at the band's geometric centre. The Ohno analogy holds for the copy's *code* and for its *relative* data references, which carry their displacement into the copy; an **absolute** operand in the copy still names the original's cell (100% of the shipped seed's operands, 63.6% of a gen-0 population's), so a fresh duplicate starts as a shared-state twin and localises its references one operand mutation at a time. Check any change with `cargo run --release --example mutation_load` and `cargo run --release --example duplication_expression`.

Each generation evaluates everyone on a **rotating train window** (~`--train-bytes` of UTF-8 from a shared pool) so ranks stay fair while the slice moves. Val is a fixed held-out slice, scored as consecutive **exactly** train-length **lives** — the per-step allowance is `hard_ops_budget / n_bits`, so a val life even 25% long runs the organism at 20% less compute per step than selection ranked it at. A trailing remainder shorter than one life is dropped (zero at the shipping 16384/4096), and the baselines drop the same bytes.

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

Baselines on this corpus (`--train-bytes 4096 --val-bytes 16384`), in-sample per window:

| Predictor | train bpb | val bpb |
|-----------|-----------|---------|
| Constant `p=0.5` | 8.000 | 8.000 |
| Bit unigram (one `p` for the whole stream) | 7.869 | 7.916 |
| Bit Markov-1 (on the *bit* stream) | 7.868 | 7.914 |
| **Byte-position marginal** (8 `p`s, one per bit index) | **5.898** | **5.792** |
| Categorical unigram over bytes | 4.961 | 4.734 |
| Categorical order-1 over bytes | 3.905 | 3.780 |

The bit-level unigram and Markov-1 are nearly worthless — the structure in UTF-8 lives *across* bit positions, not in the bit marginal. `pos_marginal` is the rung a byte-aligned organism gets for free, and both categorical rows are now **expressible** on this substrate (they were not under the old codepoint head).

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
cargo build --release
RUN=full_cp2
mlq submit --name "bitlearn-$RUN" --max-parallel-runs 1 --cwd "$PWD" -- \
  target/release/bitlearn evolve --device cuda \
  --pop 16384 --gens 10000 \
  --n-init 1024 --n-min 1024 --n-max 16384 \
  --hard-ops-budget 4194304 \
  --select-frac 0.25 --select-rank-temp 0.1 --elite 0 \
  --tb-logdir "runs/$RUN/tb" \
  --save-genome "runs/$RUN/best_genome.json"
```

```bash
mlq status
mlq logs JOB_ID --follow
mlq cancel JOB_ID
```

Budget from measurement (mlq jobs 1520/1523, `--pop 16384`): median **17 s/gen of
eval** at `--train-bytes 4096` and **255 s/gen** at 65536 — linear in window, and
eval only, so add birth on top. The recipe above is therefore ≥2 days for 10 000
generations; roughly ×2 at 8192, ×4 at 16384, ×15 at 65536. **There is no
population checkpoint and no resume** — a crash loses everything but
`best_genome.json`, so prefer several bounded runs to one very long one.

`--early-stop-patience` (default 200) plateaus on held-out val bpb, which needs
`--val-every > 0`; with `--val-every 0` early stopping is off. It deliberately
does *not* watch the train `best_score` — the train window rotates and its
difficulty swamps any real improvement. PLAN.md → *Early stopping keys on
held-out val*.

### Inspect a genome

```bash
# score on a corpus slice
cargo run --release -- eval \
  --genome path/to/best_genome.json \
  --data ../parameter-golf/data/tokenizer_corpus \
  --bytes 16384

# teacher-forced bit-stream trace (omit --genome for lag-1 COPY seed)
cargo run --release -- predict \
  --genome path/to/best_genome.json \
  --text "The quick brown fox jumps over the lazy dog."
```

## Chemistry

### Memory layout

```text
C[0]              IP
C[1]              LEN      soft length proposal at birth
C[2]              K_IN     → 1..=168 context stream bits
C[3]              K_OUT    → 1..=168 emitted stream bits
C[4 .. 172)       SENSOR   SENSOR_BITS_MAX = 168 cells
C[172 .. 340)     MOTOR    MOTOR_BITS_MAX  = 168 cells
C[340 ..)         free bulk
```

The 168-cell port width is **inherited, not derived** — it was `K_MAX × CP_BITS` under the retired codepoint head, and is kept so `BULK_START` stays at 340 and every stored genome, seed and address constant keeps its meaning. It happens to be a good width anyway: 21 whole bytes of context.

Minimum length is the absolute addressing window: `n_min` default **1024** = `ADDR_ABS_WINDOW`, below which part of the address range is permanently dangling (`Config::validate` rejects it). Open-ended genomes live in `[n_min, n_max]` (defaults 1024…16384; GPU pads to `n_max`).

### Addressing

An operand cell is **not** a fraction of the genome. `u = floor(c·2048)`; `u < 1024` is an absolute address `u`, `u ≥ 1024` is PC-relative with signed index `t = (u−1024) − 512 ∈ [−512, 511]`. The index maps to cells by `rel_offset`: `|t| < 384` means exactly `|t|` cells (unit resolution for local edits), and beyond that it goes quadratic, `384 + (|t|−384)²`, out to ±16768 — so from any instruction, at any length, *some* cell value names any cell of the tape. `N` enters only in the liveness test, and nothing wraps — a reference off the end **dangles**.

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
from context is real and smooth — prequentially, reading one bit of context is
worth 0.049 bpb and seven bits 0.62 — but only if it is estimated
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
so a body ending in `JMP` repeats `share / length` times per step — the
program's meaning was a function of a config knob. `HALT` is `JMP` plus
end-of-step, one cell away from the tail jump every loop already has. Halting is
*not* saving: the allowance is per step and an unspent share is **forfeited**,
never pooled for later.

`examples/adaptive_organism.rs` hand-builds an online conditional predictor from
`COPY`, `LERP`, `SATADD` and `HALT` alone: **5.97 / 5.73 / 5.73 / 5.68 bpb** on
four held-out windows, beating its own conditioning-removed control on 4/4.

**And it still lost the ranking.** At `mem_coeff = 0.25` and the shipping
`--hard-ops-budget 4194304`, that learner scored 0.091 worse than a do-nothing
tape at `n_min` — 9× its own bpb margin — purely for carrying 442 more cells.
Rent only ever acts through `mem_coeff·L·n_pred / hard_ops_budget`, so the knob
had silently become 30× steeper than the default budget it was tuned against.
`mem_coeff` is now `0.00525`, calibrated so growing from `n_min` to `n_max`
costs a real but payable fraction of a bpb at the default budget and window.
See `PLAN.md`; reproduce with the example above.

Gen-0 seeds (ICs, not laws): lag-1 COPY predictor plus mutating or identity replicators. See `src/genome/seeds.rs`.

## Fitness and selection

| Quantity | Meaning |
|----------|---------|
| **bpb** | Binary NLL of the motor bits ÷ UTF-8 bytes scored. A fair coin is exactly 8.0 |
| **pos_marg** | Free static prior: Laplace position-wise `P(bit_b = 1)` over the 8 bit-lanes of a byte. **Reported, never ranked** |
| **gap** | `bpb − pos_marg` — diagnostic only: negative means the organism beat the free static prior |
| **cat_unigram** | Categorical unigram over whole bytes. **Expressible** on this substrate (it was not under the retired codepoint head) |
| **params** | Cells the life read before ever writing: its parameter count. Logged (`program/mean_params`), not charged |
| **share** | Per-step op allowance, `hard_ops_budget / n_bits` when `--ops-per-step 0` (auto). Fixed for the whole life |
| **compute** | `ops_granted + mem_coeff · L · n_pred`, where `ops_granted = min(share · n_steps, hard_ops_budget)` and `n_pred` = stream bits scored |
| **score** | `bpb + κ · ln(1 + compute / hard_ops_budget)` — lower better |
| **emit_bits** | Mean decoded `K_OUT` across the population (`program/mean_emit_bits`), with `program/frac_byte_aligned_emit` alongside |
| **ctx_sens** | Mean per-lane variance of emitted motor `p` across positions. **0.0 ⇒ constant emitter** |
| **ctx_dep** | Mean `\|Δp\|` across two disjoint val windows. **0.0 ⇒ input-blind** (constant *or* clock) |
| **gate** | Only top `--select-frac` may parent (rank scheme); lexicase has no gate |
| **effective_n** | `exp(H)` over the generation's actual parent draws (`select/effective_n_realized`) — how many lineages are actually reproducing |

Defaults: `ops_per_step=0` (auto: `hard_ops_budget / n_bits` units per step — 128 at the default 4 MiB budget and 4 KiB window), `mem_coeff=0.00525`, `κ=0.25`, `selection=rank`, `select_frac=0.25`, `select_rank_temp=0.1`, `elite=0`.

### Selection is order-based

`--selection rank` (default) applies a hard top-`--select-frac` gate and then
exponential ranking inside it, with the decay length measured **in ranks**:
`w_r ∝ exp(−r / (select_rank_temp · pool))`. Scores enter only through their
ordering, so the effective number of parents — `≈ e · select_rank_temp · pool`,
about 1113 of the 4096-agent gate at `pop = 16384` — is set by the configuration
rather than drifting as the population converges. Tied scores share weight; a
converged population ties constantly, and without that the sort order (i.e. the
genome index) would pick the winner. Ties are also the one thing that moves the
number, and they move it *up*: a fully tied gate reads 4096, its ceiling. So the
design value is a floor, not a target.

`--selection lexicase` runs ε-lexicase over `--lexicase-cases` cases of the train
window. There is no gate and no aggregate: each parent draw shuffles the cases and
filters the population case by case until one candidate remains, so an organism
that is best on one case parents even when its `bpb` is mediocre. `ε` is the
population's median absolute deviation per case, times `--lexicase-eps-scale`.
Compute rent is folded into every case error, so it still discriminates where
`bpb` ties exactly. The per-case code lengths are a by-product of a sum the eval
loop already computes, so cases are nearly free; they are only produced when
lexicase is selected.

`--lexicase-case-mode` decides *what a case is*, and it is not a detail. `lane`
(default) puts bit `p` in case `p mod C`, so at `C = 8` the cases are the eight
bit-lanes of a UTF-8 byte — the axis the measured ladder runs along. `contiguous`
cuts the window into stretches of text, the GP-style reading, and it fails here:
the population is mostly constant emitters and every stretch of prose prefers the
same constant, so the cases agree and lexicase degenerates into argmax on the
aggregate. Measured in `examples/lexicase_cases.rs`.

The predecessor was a Boltzmann softmax with `τ = select_temp · (s_max − s_min)`,
which sharpened as the population converged: `select/effective_n` fell from 507.5
to 2.90 (min 1.28) against a constant gate of 512 within 25 generations. The
first rung out of the constant emitter is worth 0.026 bpb against window noise of
sd 0.077, so at ~2 effective parents that signal is a lineage lottery. See
`src/pop/select.rs`.

**Emission width is priced, and this is the point.** The allowance is per *step*, so an organism emitting `m` bits at a time takes `1/m` as many steps and is granted `1/m` the compute — at `L = 1024` on a 4 KiB window the rent runs 0.1785 bpb at `m = 1`, 0.0386 at `m = 8` and 0.0117 at `m = 168`. Predicting further ahead genuinely buys compute; it also costs accuracy, since a wide emission asserts independence inside the chunk (measured at 1.06 bpb held-out for `m = 8`). Nothing in the genome names the emission width as a parameter — `K_OUT` is re-read every step, so the organism is choosing, continuously, the longest stream it can still predict accurately.

Compute rent is **additive and priced in bpb**: spending the entire budget costs
`κ·ln2 ≈ 0.17` bpb. It must stay a tiebreaker — an organism that finds structure
has to be able to afford the ops that found it. The earlier multiplicative form
(`gap · ln(e+κC)/ln(e+κB_ref)`) reversed the sign of compute pressure wherever
`bpb < pos_marg`, and vanished to numerical noise at the static-marginal optimum.
See PLAN.md → *Baselines are reported, never ranked*.

`--ops-per-step` (alias `--ops-per-bit`, retained for old configs) is ops **per emission step**, not per stream bit. `0` means auto.

### The ladder

The retired codepoint head made every predictor here a product of 21 independent
Bernoullis over a codepoint's binary expansion, and no such product can say
"either `a` or `b`" without also putting mass on `` ` `` and `c`. The whole
learnable prize inside that head measured **~0.11 bpb**, near-flat in window
size, while a one-table categorical unigram paying full two-part freight cleared
the best expressible organism by 0.71–0.90 bpb. That ceiling is what the raw-bit
substrate exists to remove, and it is removed by the **chain rule**, not by a
bigger head: at one bit per step the sensor holds the true prefix, so the product
over steps telescopes into the exact joint (`examples/representation_tax.rs`
reads 0.0000 tax in every `m = 1` block).

End to end on one 65536-byte window (`examples/bit_ladder.rs`; every emitter row
is a real tape run through `eval_genome`):

| rung | bpb | how it is reached |
|------|-----|-------------------|
| blank tape | 8.0000 | nothing |
| constant emitter, unaligned | 7.88 | tune the motor cells at any `m` |
| **byte-aligned** constant emitter | **6.0846** | land `K_OUT` on a multiple of 8 — *one cell mutation* |
| byte unigram (chain within the byte) | 5.0427 | `m = 1` plus a prefix→probability map |
| byte order-1 (bigram over bytes) | 3.9789 | the above, conditioned on the previous byte |

The first two rungs are worth 1.9 bpb between them and need no program at all.
Every pressure in the score — compute rent, memory rent, emission-width rent —
is now small against that ladder rather than comparable to it, which is the
property the migration was for.

What has *not* changed is that the shipped reference organisms do not climb it
yet: `learner/lag1_lerp` sits at 5.76–5.89, short of the 5.04 unigram rung. That
is now a construction problem, which evolution can work on, rather than a
representational one, which it cannot.

**How well selection sees a rung** (`cargo run --release --example selection_snr`,
two organisms fit once and scored on rotated windows). The subject is a *late*
rung — a lag-1 `Lerp` across bytes, worth 0.16 bpb wired in full — so read the
table as the SNR *after* alignment, not of the first step:

| train window | 1-lane gap: mean ± sd | win% |
|---|---|---|
| 4096 B | 0.0480 ± 0.0765 | 69.2% |
| 8192 B | 0.0452 ± 0.0638 | 76.8% |
| 16384 B | 0.0442 ± 0.0526 | 87.0% |
| 65536 B | 0.0436 ± 0.0253 | 98.8% |

The mean barely moves; only the noise does, which is a sample-size problem, not
a signal problem. Byte alignment — the actual first rung — is not in question:
1.9 bpb against a between-window emitter spread of ~0.5.

Both categorical lines are in-sample and reserve no escape mass for unseen
symbols, so neither is a valid code out of sample; `cat_markov1` is the
optimistic one and its held-out value is materially worse (not measured). Read
`cat_unigram` as the solid line. Evolve prints both every run. See PLAN.md →
*The ladder (measured)*.

**Description length** (`fitness::description_rent`, `chem::CellTrace`) is
implemented and tested but deliberately **not** in the score. Each parameter is
charged at the resolution the physics decodes it at — 4 bits for an opcode cell,
11 for an address, `log2(168)` for a port width, `0.5·log2(steps)` for a fitted
magnitude — so there is no bits-per-parameter knob. Under that accounting,
averaged over 64 windows per row, `static − learner` reads −0.011 ± 0.010 at
`train_bytes = 4096` (unresolved), then +0.058 ± 0.012 at 8192 and +0.083 ±
0.008 at 16384. The 65536 row falls back to +0.037 ± 0.007 — not because the
code got longer but because the auto allowance there is 8 units per step, which
does not fit the learner's 17-instruction body. **Turning it on requires raising
`train_bytes` to at least 8192 *and* raising `hard_ops_budget` by the same
factor**, which leaves the compute rent exactly invariant. PLAN.md →
*Description length is measured, not charged*.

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
4. Best val bpb beats the blank tape (8.0), then the unaligned constant emitter,
   then the **byte-aligned** one (~6.08), then `cat_unigram` (~4.7 val) — which
   is now a genuine rung of this ladder, not an unreachable line below it.
5. `program/mean_emit_bits` moves, and `program/frac_byte_aligned_emit` rises:
   emission width is a decision the organism should be *making*, not drifting.

## Layout

```text
src/chem/      soft-bit VM (ISA, step, life)
src/genome/   seeds, birth/replication, crossover
src/eval/     CPU + CUDA population scoring
src/fitness/  bpb, baselines, efficiency score
src/pop/      evolve loop, rank + ε-lexicase selection
src/data/     corpus load, raw UTF-8 bit streams
src/tb.rs     native TensorBoard writer
kernels/      CUDA agent eval (1 thread / agent)
scripts/      optional JSONL → TB helpers
```

## License

MIT
