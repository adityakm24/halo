"""Classify tasks from run_agent.py output: all-pass / all-fail / mixed (GRPO-useful).

    python scripts/screen_summary.py data/screening/gemma4_base_k4.jsonl --min-valid 3 \
        --dataset data/ultraterminal/halo/train.jsonl --out-mixed data/ultraterminal/halo/train_mixed.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--min-valid", type=int, default=3)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out-mixed", default=None)
    args = ap.parse_args()
    per: dict[str, list[float]] = defaultdict(list)
    calls: dict[str, list[int]] = defaultdict(list)
    for line in open(args.results):
        r = json.loads(line)
        if r.get("valid"):
            per[r["task_id"]].append(float(r["reward"] >= 1.0))
            calls[r["task_id"]].append(int(r.get("tool_calls", 0)))
    cls = {}
    for t, v in per.items():
        if len(v) < args.min_valid:
            cls[t] = "insufficient"
        elif all(v):
            cls[t] = "all_pass"
        elif not any(v):
            cls[t] = "all_fail"
        else:
            cls[t] = "mixed"
    counts = defaultdict(int)
    for c in cls.values():
        counts[c] += 1
    total = sum(len(v) for v in per.values())
    solved = sum(sum(v) for v in per.values())
    print(f"tasks={len(per)} attempts={total} solve_rate={solved / max(total, 1):.3f}")
    print(dict(counts))
    if args.dataset and args.out_mixed:
        with open(args.out_mixed, "w") as fh:
            for line in open(args.dataset):
                row = json.loads(line)
                if cls.get(row["task_id"]) == "mixed":
                    fh.write(line)
        print(f"wrote mixed tasks -> {args.out_mixed}")


if __name__ == "__main__":
    main()
