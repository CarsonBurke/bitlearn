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
| 0 | opcode | `floor(c * 8) % 8` → 8 opcodes |
| 1 | dest | `floor(c * N) % N` |
| 2 | src_a | `floor(c * N) % N` |
| 3 | src_b | `floor(c * N) % N` |

After a non-jump op, `IP ← (IP + INSN_STRIDE) % N`.

### Opcodes

| Code | Name | Effect (one op of budget) |
|------|------|---------------------------|
| 0 | NOP | no-op |
| 1 | COPY | `C[d] ← C[a]` |
| 2 | NAND | `C[d] ← 1 - C[a]*C[b]` (soft NAND; universal with COPY) |
| 3 | AVG | `C[d] ← 0.5*(C[a]+C[b])` |
| 4 | MUL | `C[d] ← C[a]*C[b]` |
| 5 | SATADD | `C[d] ← clamp(C[a]+C[b], 0, 1)` |
| 6 | JMP | `IP ← floor(C[a]*N) % N` (dest unused; still costs 1 op) |
| 7 | LUT | `C[d] ← clamp(C[a] + C[b] - 0.5, 0, 1)` (biased linear) |

All results clamped to \([0,1]\). No other primitives.

### Step cycle (one codepoint patch)

1. Read soft `K_IN` / `K_OUT` → \(k_{\mathrm{in}}, k_{\mathrm{out}} \in 1..K_{\max}\).
2. Inject last \(k_{\mathrm{in}}\) codepoints (21 soft-bits each) into the sensor patch; left-pad with 0.
3. Run ops share (fixed `ops_per_bit` or auto-split remaining hard budget over remaining steps).
4. Read motor patch; accumulate BNLL vs true next \(k_{\mathrm{out}}\) codepoints (or partial tail).
5. Advance stream position by \(k_{\mathrm{out}}\).
6. bpb = total NLL bits / UTF-8 byte length of scored codepoints.

### Cost model

- Exactly **1** charged op per executed instruction (including NOP/JMP).
- No free global matmuls.
- Locality is not mandatory in v1 addressing (full modulo-N); optional cost penalty for long-range can be added without changing ISA.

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

Two-point crossover after replication with probability `crossover_p` (thin fusion
physics). Not the main mutator.

### Forbidden as primary engine

Uniform per-cell mutation rate independent of structure (crushes long genomes).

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
| `fallback_edits` | 2 (O(1) last resort) |
| `select_frac` | 0.5 (hard top gate, V-MPO-style) |
| `select_temp` | 0.5 (softmax τ / gated score range) |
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

Baselines use **zero** organism ops; they bound “structure found.”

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

- Long-range address cost  
- Soft-only IP (no harden)  
- Island models / novelty  
- Lamarckian flag  
- GPU batch VM  
- Bit-serial Markov baseline k>8  
- Export best genome visualization (activity over time)
