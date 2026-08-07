#!/usr/bin/env bash
# Run a short evolve, export TensorBoard, print logdir.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SEED="${SEED:-1}"
RUN="runs/seed${SEED}"
mkdir -p "$RUN"

cargo build --release
./target/release/bitlearn evolve \
  --data ../parameter-golf/data/tokenizer_corpus \
  --pop "${POP:-512}" \
  --n "${N:-128}" \
  --gens "${GENS:-30}" \
  --train-bytes "${TRAIN_BYTES:-1024}" \
  --val-bytes "${VAL_BYTES:-2048}" \
  --ops-per-bit "${OPS:-32}" \
  --replication-ops "${REP_OPS:-64}" \
  --seed-frac "${SEED_FRAC:-0.5}" \
  --seed "$SEED" \
  --val-every 5 \
  --metrics-jsonl "$RUN/metrics.jsonl" \
  --save-genome "$RUN/best_genome.json" \
  "$@"

PYTHON="${PYTHON:-python3}"
if [[ -x ../parameter-golf/.venv/bin/python ]]; then
  PYTHON=../parameter-golf/.venv/bin/python
fi
"$PYTHON" scripts/jsonl_to_tensorboard.py "$RUN/metrics.jsonl" --logdir "$RUN/tb"
echo "TensorBoard: tensorboard --logdir $RUN/tb"
echo "Metrics:     $RUN/metrics.jsonl"
