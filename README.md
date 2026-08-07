# bitlearn

Evolutionary discovery of **soft-bit programs** that compress language under a compute budget. Fitness is **bits-per-byte (bpb)** on UTF-8 bytes. There is no hardcoded neural net, tokenizer, or embedding inside the organism—only a fixed **chemistry** (von Neumann soft-bit bulk) and selection.

I/O is **codepoint-aligned**: soft `K_IN` / `K_OUT` learn patch sizes in \(1..K_{\max}\); each Unicode scalar is a 21-bit soft plane. Mid-character splits never occur.

See [PLAN.md](./PLAN.md) for the full design lock.

## Ideas in one page

| Piece | Choice |
|-------|--------|
| Organism | Single writable bulk \(C \in [0,1]^L\) (code = data) |
| Germline | \(G\) initializes \(C\); Darwinian inheritance |
| I/O unit | Unicode **codepoint** (21 soft-bits); patches of \(k_{\mathrm{in}}/k_{\mathrm{out}}\) |
| Ports | IP, LEN, K_IN, K_OUT + sensor/motor patches + free bulk |
| Task | Teacher-forced next-codepoint-patch prediction |
| Fitness | Val/train **bpb** = NLL_bits / UTF-8 bytes under hard ops budget |
| Selection | Efficiency score; **V-MPO-style** top-half gate + score softmax (no elite clones by default) |
| Birth | **Replication phase**: parent program + thermal sensor; residual entropy if cold |
| Seeds | Lag-1 codepoint COPY + mutating/identity replicators (ICs, not laws) |
| Not used | 1-bit stream I/O; mid-UTF-8 splits; Θ(L) random mutation as main engine |

Recurrence, mutators, and any code/data split must **emerge** (or start as seeds and be rewritten).

## Build

```bash
# default enables CUDA (needs nvcc + GPU). CPU-only: --no-default-features
cargo build --release
cargo test --release
cargo bench --bench eval_throughput
```

Agent / automation notes: **`CLAUDE.md`** (and `AGENTS.md` → `CLAUDE.md`).

### Queue evolve with `mlq` (required for long GPU runs)

Do **not** `nohup` / bare-background evolve. Submit through the machine-wide queue with **`--max-parallel-runs 1`**:

```bash
cargo build --release --features cuda
RUN=full_cp2
mlq submit --name "bitlearn-$RUN" --max-parallel-runs 1 --cwd "$PWD" -- \
  target/release/bitlearn evolve --device cuda \
  --pop 16384 --gens 10000 \
  --n-init 512 --n-min 512 --n-max 16384 \
  --hard-ops-budget 4194304 --select-frac 0.5 --select-temp 0.5 --elite 0 \
  --tb-logdir "runs/$RUN/tb" --save-genome "runs/$RUN/best_genome.json"
mlq status
mlq logs JOB_ID --follow
```

### GPU eval (CUDA)

Population scoring runs as **one thread per agent** on the GPU (`kernels/eval_agents.cu`).
Selection/replication stay on CPU (use `--cpu-threads N` to keep the machine cool).

```bash
# short local debug only — full runs use mlq above
cargo run --release -- evolve --device cuda --birth-threads 16 --cpu-threads 4 ...
```

Parity: `cargo test --release cuda_matches -- --nocapture` (expects ~0 abs error with `--fmad=false` PTX).

### Why GPU power may stay “low”

The 5090 can draw ~550 W on dense matmuls. Our kernel is **1 thread = 1 agent**, each running a **branchy sequential ISA** (JMP/divergence, gather loads). That is latency-bound, not tensor-core bound, so **low SM occupancy / ~100–200 W is normal** unless:

| Knob | Effect |
|------|--------|
| Larger `--pop` (50k–200k) | More concurrent threads → higher util |
| Longer `--train-bytes` / ops | More work per launch (amortize PCIe) |
| Global workspace C (now default) | Far better occupancy than local `C[N]` |
| Persistent device buffers (now) | Less H2D idle time |

You will not see 550 W until the workload looks more like “fill every SM with independent ALUs for many ms.”

### Open-ended genomes + compute cost

Genomes have length \(L \in [n_{\min}, n_{\max}]\) (default 512…16384; `n_min` must cover ports+patches ≈340 cells).
Birth can grow/shrink; GPU pads to `n_max` (cell-major workspace ≈ `2 · pop · n_max · 4` bytes on device).

**Hard budget** `hard_ops_budget` (default **128M** ISA ops/life): execution freezes when spent.
Ops are auto-split across remaining **patch steps** (`--ops-per-bit 0`).

**Compute used:** `compute = ops_executed + mem_coeff * L * n_scored_softbits`  
**Selection score (lower better):**  
`score = bpb * ln(e + κ·compute) / ln(e + κ·hard_ops_budget)`  

Raw bpb is still logged; ranking uses efficiency. Analytics only every `--analytics-every` gens (default 5) so they do not thrash the GPU hot path.

`mean_genome_len` tracks open-ended **L**. `prog_mean_eff_len` (when analytics run) is active instruction sites — often small while unigram motors win; mem rent resists pure bloat.

## Data

Default corpus path:

```text
../parameter-golf/data/tokenizer_corpus/{train,val}.jsonl
```

NDJSON records `{"text": "..."}`. Also accepts raw `.txt` / `.bin` files or directories of them.

## Commands

```bash
# Baselines on the split
cargo run --release -- baseline \
  --data ../parameter-golf/data/tokenizer_corpus \
  --train-bytes 4096 --val-bytes 16384

# Smoke evolution
cargo run --release -- evolve \
  --data ../parameter-golf/data/tokenizer_corpus \
  --pop 512 --n-init 128 --n-min 64 --n-max 512 --gens 40 \
  --train-bytes 1024 --val-bytes 4096 \
  --ops-per-bit 0 --hard-ops-budget 128000000 \
  --device cuda --birth-threads 16 --seed 1 \
  --save-genome best_genome.json

# Larger run
cargo run --release -- evolve \
  --data ../parameter-golf/data/tokenizer_corpus \
  --pop 10000 --n 256 --gens 100 \
  --train-bytes 4096 --val-bytes 16384 \
  --ops-per-bit 64 --seed 1

# Throughput bench
cargo run --release --bench eval_throughput
```

## ISA (fixed chemistry)

Instructions are 4 soft cells: `opcode, dest, src_a, src_b`.

| Op | Effect |
|----|--------|
| NOP | — |
| COPY | `C[d]←C[a]` |
| NAND | `C[d]←1-C[a]*C[b]` |
| AVG | `C[d]←0.5*(C[a]+C[b])` |
| MUL | `C[d]←C[a]*C[b]` |
| SATADD | `C[d]←clamp(C[a]+C[b])` |
| JMP | `IP←addr(a)` |
| LUT | `C[d]←clamp(C[a]+C[b]-0.5)` |

## Metrics / TensorBoard

Each evolve writes JSONL (default `runs/seed{N}/metrics.jsonl`) with fitness,
baseline gaps, birth mutation rates, and program-activity probes.

```bash
# one-shot evolve + TB export
SEED=1 POP=512 GENS=30 ./scripts/evolve_tb.sh

# or manually
python3 scripts/jsonl_to_tensorboard.py runs/seed1/metrics.jsonl --logdir runs/seed1/tb
tensorboard --logdir runs/seed1/tb
```

Scalar groups: `fitness/*`, `baseline/*`, `birth/*`, `program/*`, `wall/*`.

### What “unigram-level” means

**Unigram** = predict every next bit with a single constant \(p=\hat P(\text{bit}=1)\)
fit on the stream (no context). On UTF-8 FineWeb bits, \(p\approx 0.43\) so
\(\mathrm{bpb}\approx 8\cdot H_2(p)\approx 7.9\) (slightly better than fair coins at 8.0).

Hitting unigram quickly is **not a coincidence**: the easiest organism is “ignore
context, set motor ≈ \(p\)”. Beating unigram requires **context** (memory /
structure). Markov-1 on bits is the next floor once the baseline math is correct.

## Success bar

1. Gen 0 has score spread (not pure noise ranks).  
2. Parent–offspring score correlation > 0.  
3. Best train bpb decreases over generations.  
4. Best val bpb beats constant \(p=0.5\) (8 bpb); then unigram; then Markov-1.

## License

MIT
