# bitlearn

Evolve soft-bit von Neumann programs that compress UTF-8 under a compute budget. Metric: **val bpb**. Design lock: `PLAN.md` / `README.md`.

**Locks:** codepoint I/O (21 soft-bits, soft `K_IN`/`K_OUT` patches) · single writable bulk · V-MPO top-`select_frac` gate + score softmax (`select_temp`) · **no elites** (`--elite 0`) · asexual birth (+ optional crossover) · thin harness, free bulk.

**Work:** idiomatic Rust · `cargo test --release` after real changes · CUDA/CPU parity if kernels change · don’t start full evolves unless the user asks.

## mlq (required)

All evolve / GPU work through `mlq`. Always `--max-parallel-runs 1`. No bare `nohup` / background evolve. Keep the job in the runner’s foreground process group.

```bash
cargo build --release --features cuda
RUN=full_cp2
mlq submit --name "bitlearn-$RUN" --max-parallel-runs 1 --cwd "$PWD" -- \
  target/release/bitlearn evolve --device cuda \
  --pop 16384 --gens 10000 --n-init 512 --n-min 512 --n-max 16384 \
  --hard-ops-budget 4194304 --select-frac 0.5 --select-temp 0.5 --elite 0 \
  --tb-logdir "runs/$RUN/tb" --save-genome "runs/$RUN/best_genome.json"
# mlq status | show JOB | logs JOB --follow | cancel JOB
```

Report job id + max-parallel-runs after submit. Corpus default: `../parameter-golf/data/tokenizer_corpus`.
