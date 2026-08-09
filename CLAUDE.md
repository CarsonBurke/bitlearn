# bitlearn

Evolve soft-bit von Neumann programs that compress UTF-8 under a compute budget. Metric: **val bpb**. Design lock: `PLAN.md` / `README.md`.

**Locks:** codepoint I/O (21 soft-bits, soft `K_IN`/`K_OUT` patches) · single writable bulk · **position-independent addressing** (abs window 1024 / rel reach ±512, dangling = neutral) · **growth = in-frame tandem segmental duplication** (deletion is its inverse) · V-MPO top-`select_frac` gate + score softmax (`select_temp`) · **no elites** (`--elite 0`) · asexual birth (+ optional crossover) · thin harness, free bulk.

`n_min >= 1024` (= `ADDR_ABS_WINDOW`). Complexity readout is `program/mean_eff_len` + `program/mean_params`, **not** `genome/mean_len` — duplication grows `L` with or without function.

**Known ceiling:** the 21-Bernoulli head caps the whole learnable prize at ~0.11 bpb, near-flat in window size; `cat_unigram` 4.72 val vs best organism ~5.79, and the gap survives charging both sides a full two-part code (0.75–0.90). Worse, selection can barely see it: at the shipping `train_bytes` 4096 a first-rung improvement is ranked below the degenerate emitter in ~30% of generations (13% at 16384, 1% at 65536) — `examples/selection_snr.rs`. Description length is implemented (`fitness::description_rent`, `chem::CellRole` — rates read off the decoders, no knob) but **not charged**: it prefers the constant emitter only at 4096, and the learner from 8192 up, so it must land together with `train_bytes >= 8192` *and* a proportional `hard_ops_budget` (per-life total; scaling both leaves compute rent invariant). All measured over 64+ windows per row — single-window verdicts here are noise. Documented in `PLAN.md`.

**Work:** idiomatic Rust · `cargo test --release` after real changes · CUDA/CPU parity if kernels change · don’t start full evolves unless the user asks.

## mlq (required)

All evolve / GPU work through `mlq`. Always `--max-parallel-runs 1`. No bare `nohup` / background evolve. Keep the job in the runner’s foreground process group.

```bash
cargo build --release --features cuda
RUN=full_cp2
mlq submit --name "bitlearn-$RUN" --max-parallel-runs 1 --cwd "$PWD" -- \
  target/release/bitlearn evolve --device cuda \
  --pop 16384 --gens 10000 --n-init 1024 --n-min 1024 --n-max 16384 \
  --hard-ops-budget 4194304 --select-frac 0.25 --select-temp 0.1 --elite 0 \
  --tb-logdir "runs/$RUN/tb" --save-genome "runs/$RUN/best_genome.json"
# mlq status | show JOB | logs JOB --follow | cancel JOB
```

Report job id + max-parallel-runs after submit. Corpus default: `../parameter-golf/data/tokenizer_corpus`.
