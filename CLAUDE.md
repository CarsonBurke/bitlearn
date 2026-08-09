# bitlearn

Evolve soft-bit von Neumann programs that compress UTF-8 under a compute budget. Metric: **val bpb**. Design lock: `PLAN.md` / `README.md`.

**Locks:** **raw UTF-8 bit I/O** (MSB-first, `n_bits = 8·n_bytes`; soft `K_IN`/`K_OUT` decode to `1..=168` *stream bits*) · single writable bulk · **position-independent addressing** (abs window 1024; rel index ±512 → `rel_offset`: unit to ±384, quadratic to ±16768; dangling = neutral) · **growth = in-frame tandem segmental duplication** (deletion is its inverse) · **fixed per-step op allowance** `hard_ops_budget / n_bits`, unspent share forfeited · **order-based selection** (`--selection rank`: top-`select_frac` gate + exponential *rank* weights `exp(−r/(select_rank_temp·pool))`; `lexicase`: ε-lexicase over `lexicase_cases` cases cut by `lexicase_case_mode`, default `lane` = bit `p` → case `p mod C`, i.e. the byte's bit-lanes — *not* contiguous chunks, which all rank a constant-emitter population identically and collapse lexicase to argmax) · **no elites** (`--elite 0`) · asexual birth (+ optional crossover) · thin harness, free bulk.

`n_min >= 1024` (= `ADDR_ABS_WINDOW`). Complexity readout is `program/mean_eff_len` + `program/mean_params`, **not** `genome/mean_len` — duplication grows `L` with or without function. Emission width readout is `program/mean_emit_bits` + `program/frac_byte_aligned_emit`; it is the only `K_OUT`-sensitive term in the objective, so a run is uninterpretable without it.

**Cost model.** `compute = ops_granted + mem_coeff·L·n_pred`, `ops_granted = min(share·n_steps, hard_ops_budget)`, `score = bpb + κ·ln(1 + compute/hard_ops_budget)`. An `m`-bit emitter takes `1/m` the steps and is granted `1/m` the compute — rent 0.1785 bpb at `m=1`, 0.0386 at `m=8`, 0.0117 at `m=168` (L=1024, 4 KiB window). It also pays in accuracy: the independence assumption inside an 8-bit chunk costs 1.06 bpb held out. That trade *is* task #23 — the organism learns the longest stream it can predict accurately. Consequence to remember: an IP parked on an instruction it cannot afford now freezes for the whole life (no later share is bigger). Intended lethality; at the shipping 128 units/step an optimal `BlockMac` (64) fits and a maximally misaligned one (2160) does not.

**The ladder (measured, `examples/bit_ladder.rs`, one 64 KiB window):** blank 8.0000 → unaligned constant 7.88 → **byte-aligned constant 6.0846** (one cell mutation) → byte unigram 5.0427 → byte order-1 3.9789. The retired codepoint head capped the *whole* prize at ~0.11 bpb; the chain rule at `m=1` removes that ceiling, and `examples/representation_tax.rs` confirms 0.0000 tax there. Reference organisms sit at 5.76–5.89 — a construction gap now, not a representational one. Selection SNR on a *late* rung (`examples/selection_snr.rs`, lag-1 `Lerp`): win% 69.2 / 76.8 / 87.0 / 98.8 at 4096 / 8192 / 16384 / 65536 B; the mean gap barely moves, only the noise does. Description length is implemented (`fitness::description_rent`, `chem::CellRole` — rates read off the decoders, no knob) but **not charged**: `static − learner` = −0.011 ± 0.010 at 4096 (unresolved), +0.058 at 8192, +0.083 at 16384, +0.037 at 65536 (that last row is *starved* — the auto share there is 8 units/step). It must land together with `train_bytes >= 8192` **and** a proportional `hard_ops_budget`; scaling both leaves compute rent invariant. All rows 64+ windows — single-window verdicts here are noise. Documented in `PLAN.md`.

**Selection reads order, never score spacing.** The retired gated softmax scaled τ by the gated score *range*, so it sharpened as the population converged: `select/effective_n` 507.5 → **2.90** (min 1.28) on a constant gate of 512 within 25 gens (`runs/btcheck`), τ 3.905 → 0.0019. At ~2 effective parents a 0.026 bpb first rung (`examples/online_prize`) against sd 0.077 window noise (`examples/selection_snr`) is a lineage lottery. `runs/full_bit1` (job 1587, the last run under it) early-stopped at gen 270 on `val_bpb` 5.7785 = the byte-position marginal, flagged `CLOCK`, `ctx_dep` 0.0. Watch **`select/effective_n_realized`** (`exp(H)` of the actual parent draws, `pa` only, Miller-Madow corrected) — under `rank` it sits at `≈ e·select_rank_temp·pool` (1113 at the shipping gate of 4096) and the *only* thing that moves it is ties, which move it **up**, ceiling `pool`. So the design value is a floor: a reading below it is the alarm, a reading above it is a converged population.

**Early stop keys on held-out val bpb, never the rotating train `best_score`** (and is off when `val_every == 0`). Window difficulty swamps the signal, so the old train-side rule quit `full10k_v2` at gen 441 of 10000, 1.4 bpb *worse* than the constant emitter. Every run in `runs/` predates this and is a few hundred gens, not the configured count.

**Work:** idiomatic Rust · `cargo test --release` after real changes · CUDA/CPU parity if kernels change · don’t start full evolves unless the user asks.

## mlq (required)

All evolve / GPU work through `mlq`. Always `--max-parallel-runs 1`. No bare `nohup` / background evolve. Keep the job in the runner’s foreground process group.

```bash
cargo build --release
RUN=full_cp2
mlq submit --name "bitlearn-$RUN" --max-parallel-runs 1 --cwd "$PWD" -- \
  target/release/bitlearn evolve --device cuda \
  --pop 16384 --gens 10000 --n-init 1024 --n-min 1024 --n-max 16384 \
  --hard-ops-budget 4194304 --select-frac 0.25 --select-rank-temp 0.1 --elite 0 \
  --tb-logdir "runs/$RUN/tb" --save-genome "runs/$RUN/best_genome.json"
# mlq status | show JOB | logs JOB --follow | cancel JOB
```

Report job id + max-parallel-runs after submit. Corpus default: `../parameter-golf/data/tokenizer_corpus`.
