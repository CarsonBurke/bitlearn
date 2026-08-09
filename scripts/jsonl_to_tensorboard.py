#!/usr/bin/env python3
"""Import bitlearn metrics.jsonl into TensorBoard event files.

Usage:
  python3 scripts/jsonl_to_tensorboard.py runs/seed1/metrics.jsonl --logdir runs/seed1/tb
  tensorboard --logdir runs/seed1/tb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--logdir", type=Path, required=True)
    ap.add_argument("--flush-every", type=int, default=1)
    args = ap.parse_args()

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as e:
        raise SystemExit(
            "Need torch with tensorboard: pip install torch tensorboard"
        ) from e

    args.logdir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.logdir))

    # Group keys for cleaner TB layout
    prefixes = {
        "best_train_bpb": "fitness/",
        "median_train_bpb": "fitness/",
        "mean_train_bpb": "fitness/",
        "worst_train_bpb": "fitness/",
        "p10_train_bpb": "fitness/",
        "p90_train_bpb": "fitness/",
        "best_val_bpb": "fitness/",
        "gap_best_vs_unigram_train": "fitness/",
        "gap_best_vs_markov1_train": "fitness/",
        "constant_train_bpb": "baseline/",
        "unigram_train_bpb": "baseline/",
        "markov1_train_bpb": "baseline/",
        "unigram_val_bpb": "baseline/",
        "markov1_val_bpb": "baseline/",
        "unigram_p1": "baseline/",
        "birth_mean_mutation_rate": "birth/",
        "birth_mean_l1_frac": "birth/",
        "birth_frac_identical": "birth/",
        "birth_mean_motor_drift": "birth/",
        "birth_n": "birth/",
        "birth_cells_before": "birth/",
        "birth_cells_after": "birth/",
        "birth_mean_mutation_events": "birth/",
        "birth_frac_length_step": "birth/",
        "birth_entropy_before": "birth/",
        "birth_entropy_after": "birth/",
        "birth_content_before": "birth/",
        "birth_content_after": "birth/",
        "birth_length_before": "birth/",
        "birth_length_after": "birth/",
        "prog_mean_ip_unique": "program/",
        "prog_mean_nop_frac": "program/",
        "prog_mean_jmp_frac": "program/",
        "prog_mean_active_cells": "program/",
        "prog_mean_eff_len": "program/",
        "prog_best_motor": "program/",
        "prog_mean_motor": "program/",
        "prog_frac_copy_at_predict": "program/",
        "prog_frac_sensor_to_motor_lerp": "program/",
        "eval_ms": "wall/",
        "birth_ms": "wall/",
    }

    n = 0
    with args.jsonl.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            step = int(row.get("generation", n))
            for k, v in row.items():
                if k == "generation":
                    continue
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if fv != fv:  # NaN
                    continue
                tag = prefixes.get(k, "misc/") + k
                writer.add_scalar(tag, fv, global_step=step)
            n += 1
            if n % args.flush_every == 0:
                writer.flush()

    writer.flush()
    writer.close()
    print(f"wrote {n} steps → {args.logdir}")


if __name__ == "__main__":
    main()
