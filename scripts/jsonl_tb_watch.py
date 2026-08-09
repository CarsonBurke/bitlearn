#!/usr/bin/env python3
"""Incrementally mirror metrics.jsonl → TensorBoard as lines are appended.

Usage:
  python3 scripts/jsonl_tb_watch.py runs/full1/metrics.jsonl --logdir runs/full1/tb

Only new JSONL lines are written (state file: <logdir>/.jsonl_offset).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--logdir", type=Path, required=True)
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--once", action="store_true", help="Process current file and exit")
    args = ap.parse_args()

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as e:
        raise SystemExit("need torch.utils.tensorboard") from e

    args.logdir.mkdir(parents=True, exist_ok=True)
    state_path = args.logdir / ".jsonl_offset"
    offset = 0
    if state_path.exists():
        try:
            offset = int(state_path.read_text().strip() or "0")
        except ValueError:
            offset = 0

    writer = SummaryWriter(log_dir=str(args.logdir))
    prefixes = {
        "best_score": "fitness/",
        "best_train_bpb": "fitness/",
        "median_train_bpb": "fitness/",
        "mean_train_bpb": "fitness/",
        "median_score": "fitness/",
        "best_val_bpb": "fitness/",
        "best_val_score": "fitness/",
        "gap_best_vs_unigram_train": "fitness/",
        "gap_best_vs_markov1_train": "fitness/",
        "constant_train_bpb": "baseline/",
        "unigram_train_bpb": "baseline/",
        "markov1_train_bpb": "baseline/",
        "unigram_val_bpb": "baseline/",
        "markov1_val_bpb": "baseline/",
        "unigram_p1": "baseline/",
        "best_ops": "compute/",
        "mean_ops": "compute/",
        "best_compute": "compute/",
        "mean_genome_len": "genome/",
        "max_genome_len": "genome/",
        "min_genome_len": "genome/",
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
        "prog_mean_eff_len": "program/",
        "prog_best_motor": "program/",
        "prog_frac_copy_at_predict": "program/",
        "prog_frac_sensor_to_motor_lerp": "program/",
        "eval_ms": "wall/",
        "birth_ms": "wall/",
    }

    def process() -> None:
        nonlocal offset
        if not args.jsonl.exists():
            return
        data = args.jsonl.read_bytes()
        if len(data) < offset:
            # truncated / restarted
            offset = 0
        chunk = data[offset:]
        if not chunk:
            return
        text = chunk.decode("utf-8", errors="replace")
        # Keep incomplete trailing line for next poll
        if not text.endswith("\n") and b"\n" in chunk:
            last_nl = text.rfind("\n")
            complete, incomplete = text[: last_nl + 1], text[last_nl + 1 :]
            offset += len(complete.encode("utf-8"))
            lines = complete.splitlines()
        elif text.endswith("\n"):
            offset = len(data)
            lines = text.splitlines()
        else:
            # no complete line yet
            return

        n_new = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = int(row.get("generation", 0))
            for k, v in row.items():
                if k == "generation" or v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if fv != fv:
                    continue
                tag = prefixes.get(k, "misc/") + k
                writer.add_scalar(tag, fv, global_step=step)
            n_new += 1
        if n_new:
            writer.flush()
            state_path.write_text(str(offset))
            print(f"+{n_new} steps → {args.logdir} (offset={offset})", flush=True)

    if args.once:
        process()
        writer.close()
        return

    print(f"watching {args.jsonl} → {args.logdir} (poll {args.poll}s)", flush=True)
    try:
        while True:
            process()
            # stop if evolve died and file idle? keep watching until killed
            time.sleep(args.poll)
    except KeyboardInterrupt:
        pass
    finally:
        writer.close()


if __name__ == "__main__":
    main()
