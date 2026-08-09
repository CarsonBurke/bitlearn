# bitlearn — Plan

Evolutionary discovery of **bit programs** that compress a language bitstream under a compute budget. No neural architecture is privileged. The substrate is a single **writable soft-bit bulk** (von Neumann): code and data are the same cells. Recurrence, memory, and any code/data split must **emerge**.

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
| Unit of I/O | **Unicode codepoint** (never mid-UTF-8); each scalar = `CP_BITS=21` soft-bits |
| Patch sizes | Soft `K_IN` / `K_OUT` → \(k \in 1..K_{\max}\) (\(K_{\max}=8\)); learned |
| Sensor | Patch of last \(k_{\mathrm{in}}\) codepoints (padded left with 0) |
| Motor | Patch of next \(k_{\mathrm{out}}\) codepoints (partial last patch OK) |
| Stream | UTF-8 → codepoint stream; soft-bit planes are MSB-first scalars |
| Predict | Teacher-forced codepoint patches; advance by \(k_{\mathrm{out}}\) |
| Fitness | \(\mathrm{bpb} = \mathrm{NLL}_{\mathrm{bits}} / n_{\mathrm{utf8\_bytes}}\) of **scored** codepoints |
| Budget | Hard total ISA ops per life; auto-split across remaining patch steps |
| Selection | Rank by efficiency score; V-MPO-style top-half gate + score softmax; no elite clones by default |
| Recurrence | Emergent: \(C\) is **not** wiped between steps |
| Code/data split | Emergent only (locality + cost pressure) |

## Chemistry (fixed VM)

### Layout (codepoint-aligned patches)

```
C[0]              IP
C[1]              LEN      (soft length proposal at birth)
C[2]              K_IN     (soft → 1..=K_MAX context codepoints)
C[3]              K_OUT    (soft → 1..=K_MAX predicted codepoints)
C[4 .. 172)       SENSOR   (K_MAX * CP_BITS = 168 soft-bits)
C[172 .. 340)     MOTOR    (K_MAX * CP_BITS = 168 soft-bits)
C[340 ..]         bulk     (free)
```

All cells writable. Protecting motor/sensor/code is the organism’s problem.
Default seeds plant \(k_{\mathrm{in}}=k_{\mathrm{out}}=1\) and COPY sensor-plane → motor-plane (lag-1 codepoint).

### Instruction word

Each instruction occupies `INSN_STRIDE = 4` consecutive cells starting at hardened `IP`:

| Offset | Field | Interpretation |
|--------|-------|------------------|
| 0 | opcode | `floor(c * 16)` clamped → 16 soft bins (0..7 scalar, **9 LERP**, **10 HALT**, **11 NLERP**, 8 and 12..14 reserved NOP, **15 BLOCK_MAC**) |
| 1 | dest | position-independent address (below) |
| 2 | src_a | position-independent address (below) |
| 3 | src_b | position-independent address (below) |

After a non-jump op, `IP ← (IP + INSN_STRIDE) % N`.

### Addressing (position-independent)

```
u = floor(c * 2048)                    clamped to 2047
u <  1024   ->  absolute   addr = u
u >= 1024   ->  relative   addr = IP + (u - 1024) - 512      offsets [-512, +511]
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
| 12..14 | (reserved) | decode as NOP | 1 |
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
4096-byte life, conditioning on the low `m` bits of the previous codepoint:

| m | 1 | 2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|-----|
| Δ bpb vs the adaptive marginal | −0.049 | −0.053 | −0.148 | −0.230 | −0.393 | −0.424 | **−0.624** |

Smooth and monotone from the very first bit. There is no threshold to clear.
Full order-2 is worth −0.85 bpb. (`examples/online_prize.rs`.)

*But only prequentially.* A **frozen** conditional table fit on one val window is
worth ~**0.02 bpb** on the next, and 5 of the 8 informative lanes are
*negatively* coupled, so a one-sided blend captures essentially none of it
(`examples/context_landscape.rs`). The train window rotates every generation, so
any static conditional structure an organism evolves was fit to text it will
never see again. **Static conditioning is worthless here; only within-life
estimation gets paid.** This is the correction that matters: the population is
not failing to find a static conditional model, it is failing to *run a learner*.

*Running one needs two shapes.* A **multiplexer** to select which stored
estimate to speak — an operand address comes from the instruction word and never
from a data cell, so the machine has no computed *operand* addressing (only
computed jumps) and selection is the only way to index state by input — and a
**rate-controlled update** to move that estimate toward
the bit just revealed. `LERP` is both, in one instruction. No pre-existing
opcode is a multiplexer; the cheapest equivalent is four (`NAND`, `MUL`, `MUL`,
`SATADD`) plus three scratch cells.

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
(`128e6` *was* the default; it is now `4194304`, because a default budget that
disagrees with the budget `mem_coeff` is derived for is a config that is wrong
about itself in two ways at once.) Evolution cannot tune a body whose semantics move under it. The only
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
knob and `--hard-ops-budget` are **not independent**: the shipping runs use
`4194304`, 30× below the `Config::default()` the old `mem_coeff = 0.25` was set
against, which made length pressure 30× steeper than intended. Measured on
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
- If remaining step share or life budget `< cost`, the op is **skipped** (no write, charge 0, IP unchanged) so a later larger share can retry.

All scalar results clamped to \([0,1]\).

### Step cycle (one codepoint patch)

1. Read soft `K_IN` / `K_OUT` → \(k_{\mathrm{in}}, k_{\mathrm{out}} \in 1..K_{\max}\).
2. Inject last \(k_{\mathrm{in}}\) codepoints (21 soft-bits each) into the sensor patch; left-pad with 0.
3. Run ops share (fixed `ops_per_bit` or auto-split remaining hard budget over remaining steps).
4. Read motor patch; accumulate BNLL vs true next \(k_{\mathrm{out}}\) codepoints (or partial tail).
5. Advance stream position by \(k_{\mathrm{out}}\).
6. bpb = total NLL bits / UTF-8 byte length of scored codepoints.

### Cost model

- Scalar ops (including NOP/JMP/reserved): **1** charged unit per executed instruction.
- **BLOCK_MAC**: `cost = max(1, ceil(k³ / η · waste))` with **η=64** (bf16/TC efficiency assumption). Optimal aligned contiguous non-overlapping tiles → **64** (not raw 4096). Waste > 1 for unaligned bases, wrap tiles, or C∩A|B.
- `run_ops(share)` spends **budget units** (not merely instruction count); expensive ops need a large enough share. An unaffordable instruction is refused **with the IP unchanged**, so a fixed share smaller than the pending word parks the machine permanently. Any driver that must advance exactly one instruction per external event (the replication chemistry, one word per injected noise bit) therefore prices the word first via `Machine::pending_cost()` — no constant works, since a live tile op's cost depends on operand alignment and contiguity (a misaligned base already costs 96, not the optimal 64).
- Worst case for a single instruction is **`block_mac_cost_max()` = 2160** (33.75× waste: three misaligned bases, three tiles off the end, C∩A|B). Any budget that must be able to *finish* is floored at that, or it holds words it can never afford and aborts at instruction 0 with the tank full — which reads, in the metrics, exactly like a program that ran and did nothing. The prediction path needs no floor: auto-split raises the share as steps remain, so an expensive op retries rather than aborting.
- Locality is not mandatory in v1 addressing (full modulo-N), but waste charges suboptimal geometry.

### Chemistry census (gen best)

Each generation profiles the train champion cheaply:

- **Static** O(L/4): opcode bins at instruction-aligned bulk cells (presence).
- **Dynamic** O(probe): ≤8k ops on a 32-cp prefix (use + cost + BLOCK_MAC opt/suboptimal fires).

Written to `chem_latest.json` + `chem_history.jsonl`, TensorBoard `chem/*`, and a one-line gen log.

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
- Replication phase (after selection, per birth):
  1. \(C \leftarrow G_{\mathrm{parent}}\)
  2. IP ← `replicate_entry` (upper-half island)
  3. For `replication_ops`: sensor ← thermal bit; run 1 instruction
  4. Child \(G' \leftarrow C\) with zygotic reset (sensor clear, IP → predict entry)
- Elites: exact clone of \(G\) (no replication noise).

### Seed organisms (initial conditions, not laws)

Documented library in `genome/seeds.rs`:

1. **Predictor + mutating replicator** — COPY sensor→motor (+ JMP loop) at
   predict entry; at replicate entry, COPY sensor→several bulk targets then JMP spin.
   Under thermal noise this sparsely edits the description.
2. **Predictor + identity replicator** — same predictor; replicate entry is JMP spin only.
3. **Random soup** — free bulk; optional predictor stub.

Gen-0: `seed_frac` seeds (mixed species) + remainder random; shuffled.

Ablate seeds in experiments; they are priors, not privileged ISA.

### Optional harness sex

Two-point crossover, spliced **between** the parent's replication chemistry and
the harness mutation background, with probability `crossover_p` (thin fusion
physics). Not the main mutator.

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

`hard_ops_budget` is a per-life total that the machine auto-splits over the life's
prediction steps, so scoring a 4×-longer val stream as one life runs the organism
at a 4×-smaller ops-per-step share — a different machine from the one selection
ranked. Val and the val preview are therefore scored as consecutive
`train_bytes`-length lives, each with a fresh machine and the full budget. A
trailing remainder too short for a full window is dropped for the same reason.

## Population dynamics

1. Evaluate all individuals on a **shared** train bit slice (same bytes → fair ranks).
2. Rank by train bpb ascending.
3. Elite preserved.
4. Fill remainder: V-MPO-style parent sample — hard top-`select_frac` gate, then
   score-softmax inside with `τ = select_temp · (s_max−s_min)`; optional crossover; replicate.
5. Periodic **val** eval of elites / best on held-out bits; report `val_bpb`.
6. Stop: generations, target bpb, or wall clock.

Default knobs (CLI-overridable):

| Knob | Default |
|------|---------|
| `N` (bulk size) | 256 |
| `pop` | 10_000 (smoke 512; full 100_000) |
| `ops_per_bit` | 64 |
| `replication_ops` | 128 |
| `seed_frac` | 0.5 |
| `select_frac` | 0.25 (hard top-quarter gate, V-MPO-style) |
| `select_temp` | 0.1 (softmax τ / gated score range; peaky) |
| selection score | `bpb + κ·ln(1 + compute/B_ref)`, κ = 0.25 (additive compute rent, priced in bpb) |
| `elite` | 0 (off; optional ablation only) |
| `train_bytes` | 4096 |
| `val_bytes` | 16384 |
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

4. **Position-wise bit marginal** — Laplace `p[b]` per each of the 21 codepoint
   lanes. This is the *strongest static predictor available for free*, and the
   attractor evolution falls into.

5. **Categorical unigram / order-1** over *whole codepoints* (`cat_unigram`,
   `cat_markov1`). Unlike every line above, these are **not reachable by any
   organism under the shipped head**, and that is why they are logged. See
   below.

Baselines use **zero** organism ops; they bound “structure found.”

### The head's ceiling (measured, unresolved)

Every predictor in this system — baselines 1–4 and every organism — is a product
of 21 independent Bernoullis over a codepoint's binary expansion, because that
is the shape of the motor patch. Such a product **cannot represent a categorical
distribution**: it has no way to say "either `a` (0x61) or `b` (0x62)" without
also putting mass on 0x60 and 0x63. The bits of a Unicode scalar value are an
arbitrary positional code, not independent features, and the mutual information
between lanes is discarded by construction.

Measured with `bitlearn baseline` (in-sample per window, the same protocol as
every other baseline):

| | `pos_marginal` (head's oracle) | `cat_unigram` | `cat_markov1` |
|---|---|---|---|
| train | 5.8741 | **4.9378** | **3.8760** |
| val   | 5.7885 | **4.7230** | **3.7709** |

This is not an artifact of leaving the categorical model's description unpaid.
`examples/description_length.rs` charges both sides in full — the alphabet at 21
bits per symbol plus a fitted magnitude per symbol, far more than a real coder
would spend on sorted ASCII — and the unigram still clears the best expressible
organism:

Each row averages 64 windows drawn at random from the train pool, `±` being the
standard error of the mean:

| window | best organism (two-part total) | `cat_unigram` (two-part total) | gap |
|--------|------|------|------|
| 4096 B  | 5.9110 ± 0.0300 | **5.2009 ± 0.0356** | 0.71 |
| 8192 B  | 5.9038 ± 0.0258 | **5.0686 ± 0.0279** | 0.84 |
| 16384 B | 5.8516 ± 0.0198 | **4.9950 ± 0.0240** | 0.86 |
| 65536 B | 5.8169 ± 0.0124 | **4.9127 ± 0.0151** | 0.90 |

("best organism" is the better of the constant emitter and the lag-1 learner at
that window — which one wins is itself the subject of the next section.)

Two things follow, and they are why the population collapses:

- The **entire learnable prize inside this head is ~0.11 bpb** (static marginal →
  best expressible learner, refit per window), and it is near-flat in window
  size: 0.120 / 0.117 / 0.106 / 0.110 across the four rows. That is a ~2%
  improvement, and it costs ~90 correctly-addressed cells to assemble. The
  degenerate emitter is within 2% of the frontier, so there is almost nothing
  for selection to climb, and every other pressure in the score is comparable in
  size to the entire prize.
- A one-table categorical unigram, paying full freight, clears the best organism
  by 0.75–0.90 bpb — seven to eight times the entire prize inside the head.
  The structure is in the data; it is unreachable through the I/O contract.

Caveat on how far to read these: both categorical lines are in-sample, like
every baseline here, but `cat_markov1` is the optimistic one — `V^2` bigrams on
a `V ~ 82` alphabet over a few thousand codepoints, so its held-out value is
materially worse (not measured here). Neither reserves escape mass for unseen
symbols, so neither is a valid code out of sample. **`cat_unigram` is the solid
line**; `cat_markov1` is an in-sample bound. Evolve prints both as a
`head ceiling val:` line every run.

This is a design lock (`codepoint I/O`, 21 soft-bits) and changing it is a
deliberate decision, not a bug fix.

### Description length is measured, not charged

`bpb` prices the residual and `L` prices the tape, but neither prices the
organism's **information content**: a motor patch of hand-tuned constants and a
loop that recomputes those constants are charged identically. The honest total is
a two-part code, `L(model)/bytes + L(data | model)/bytes`.

`chem::CellTrace` measures the first term. A cell is a **parameter** iff the life
reads it before ever writing it — a cell the program writes first is
reconstructed, so its birth value carries no information however specific it
looks in the genome.

**There is no bits-per-parameter knob.** Each parameter is charged at the
resolution the physics decodes it at (`chem::CellRole`):

| role | bits | why |
|------|------|-----|
| opcode cell | 4 | `log2(NUM_OPCODES)` |
| address cell | 11 | `log2(ADDR_UNITS)` |
| IP | `log2(n)` | one of `n` tape positions |
| soft port width | 3 | `log2(K_MAX)` |
| fitted magnitude | `0.5·log2(steps)` | resolves to `1/sqrt(steps)`; one observation per **prediction step**, not per scored soft-bit |

Every discrete role is charged at `log2(distinct decoded outcomes)`: behaviour
depends on what a cell decodes **to**, never on the cell's own float resolution,
so that is the only defensible convention and it is used uniformly. A cell read
in several roles pays the most expensive one — the finest constraint it has to
satisfy.

This matters more than it looks. A plain instruction word is one 4-bit cell and
three 11-bit cells, so *any* single average rate both over- and under-charges the
same word, by amounts comparable to the margins below. Reading the rates off the
decoders removes the choice.

Two-part totals, every subject refit on the window it is scored on, **64 windows
averaged per row** (`examples/description_length.rs`). Positive means the learner
wins:

| train window | static − learner | verdict |
|--------------|------------------|---------|
| 4096 B  | −0.0413 ± 0.0095 | static emitter wins |
| 8192 B  | +0.0255 ± 0.0117 | learner wins |
| 16384 B | +0.0580 ± 0.0077 | learner wins |
| 65536 B | +0.0936 ± 0.0066 | learner wins |

So the term is not wrong — it is **window-dependent**, and the shipping
`train_bytes = 4096` is the one setting on the wrong side. The crossover is
between 4096 and 8192.

**Correction.** This table used to be read off a single window per row and
placed the crossover between 16384 and 65536, calling the 16384 row "0.002 bpb,
unresolved". That was noise: the margins are hundredths of a bpb, single-window
totals swing by tenths, and the four windows were nested prefixes of one passage
at the head of the corpus, so window size and window content were confounded.
Every conclusion that rested on the old table — in particular "raise
`train_bytes` to 65536 first" — is superseded by the ± column above.

**So: to turn it on, raise `train_bytes` to at least 8192.** The two changes have
to land together, exactly like `mem_coeff` and the retired-ops switch.
`fitness::description_rent` is implemented and tested for that day. Raise
`hard_ops_budget` by the same factor at the same time: it is a per-life total,
so a longer life at a fixed budget shrinks each step's share proportionally, and
at 65536 the share falls to ~64 units — one perfectly aligned `BlockMac` and
nothing else. Scaling both together leaves the compute rent exactly invariant
(`fitness::score`, `scaling_the_window_and_the_ops_budget_together_leaves_rent_untouched`),
so window size and objective stay separable knobs.

Cost, measured at `--pop 16384` on this box: ~15 s/gen at 4096 and ~250 s/gen at
65536, linear in window. 10 000 generations is ~42 h at 4096, ~3.5 d at 8192,
~7 d at 16384, and ~29 d at 65536.

### Can selection see the prize at all? (`examples/selection_snr.rs`)

Separate question from how big the prize is, and the one that decides whether a
long run is worth starting. Both organisms fitted **once** on a held-out 400 k
codepoints, then scored on 400 rotated windows. Window difficulty is common-mode
within a generation, so what matters is the spread of the *gap*:

| train window | 1-lane rung: mean ± sd | win% | all 16 lanes: win% |
|---|---|---|---|
| 4096 B  | 0.0500 ± 0.0767 | 69.5% | 95.5% |
| 8192 B  | 0.0476 ± 0.0638 | 78.2% | 95.8% |
| 16384 B | 0.0463 ± 0.0522 | 87.2% | 98.5% |
| 65536 B | 0.0447 ± 0.0257 | 99.0% | 100% |

At the shipping 4096, a **newly arisen single-lane improvement is ranked below
the degenerate emitter in ~30% of generations**, and with `--elite 0` there is
nothing holding a rare lineage through a bad draw. By 16384 that is 13%, and by
65536 1%. The mean gap barely moves; only the noise does, which is exactly the
signature of a sample-size problem rather than a signal problem.

One non-obvious result: `mean/sd` is **not** monotone in lanes wired. The tail
lanes fire on rare codepoints, so they add mean more slowly than variance, and
the most selectable organism in the table is a 4-lane partial one (`mean/sd`
1.12 at 4096, against 0.40 for the full 16-lane organism). Wiring everything is
not the most visible thing to be.

(Window-*specific* memorisation is already priced and never needed this term: the
train window rotates every generation over a ~1.9e8-codepoint pool, so no genome
sees a window twice.)

The count ships now as a readout, `program/mean_params`, next to
`program/mean_eff_len`. They measure different things: effective length counts
the sites the IP *runs*, parameters count the cells the organism *depends on and
does not produce*. A static table has no effective length at all and is pure
parameter; a loop that recomputes it is the reverse.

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
- **CUDA:** `kernels/eval_agents.cu` — 1 thread/agent, shared bitstream, local `C[N]`.
  - Build: `build.rs` → PTX (`sm_120` preferred); load via `cudarc`.
  - Feature: `cuda` (default on). CLI `--device auto|cpu|cuda`.
  - Birth/replication still CPU (thermal noise + self-mod); eval is the hot path.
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
  --pop 512 --n 128 --gens 50 \
  --train-bytes 1024 --val-bytes 4096 \
  --ops-per-bit 32 --seed 1

# Full-scale
cargo run --release -- evolve \
  --data ../parameter-golf/data/tokenizer_corpus \
  --pop 100000 --n 256 --gens 200 \
  --train-bytes 4096 --val-bytes 16384 \
  --ops-per-bit 64 --seed 1

# Baselines only
cargo run --release -- baseline --data ... --train-bytes 4096 --val-bytes 16384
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
  168 cells = 8 codepoints × 21 lanes). No tile fits inside a port, no port base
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
