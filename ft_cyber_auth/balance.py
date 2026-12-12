"""Builds an SFT set balanced per family, not in aggregate.

    python -m ft_cyber_auth.balance --dataset <dir from prepare.py> --out <sft.jsonl> [--extra a.jsonl.gz ...]

Balancing the whole corpus at once hides a per-family skew: the shipped training split is 32.3%
allow across Cedar's 2,190 request decisions and 57.5% / 60.0% across the two OpenFGA families. A
single aggregate correction therefore over-corrects OpenFGA and leaves Cedar deny-heavy, which is
what the model shows — on the 46 Cedar items of AuthorizationPairs every trained arm answers BLOCK
46 times out of 46.

This selects per family: allow-heavy tasks are repeated and deny-only tasks dropped until each
family's own decision-level positive rate sits near the target.
"""

from __future__ import annotations

import argparse
import gzip
import math
import json
import random
from collections.abc import Iterable
from pathlib import Path

ASSISTANT_PREFIX = "<|im_start|>assistant\n"


def decisions(answer: str) -> list[bool]:
    """Every yes/no the answer carries, whatever shape its family uses."""
    parsed = json.loads(answer) if isinstance(answer, str) else answer
    if "results" in parsed:
        return [item["decision"] == "allow" for item in parsed["results"]]
    if "decisions" in parsed:
        return [bool(value) for value in parsed["decisions"]]
    if "objects" in parsed:
        return [bool(parsed["objects"])]
    return []


def rate(rows: Iterable[dict]) -> float:
    pool = [value for row in rows for value in decisions(row["answer"])]
    return sum(pool) / len(pool) if pool else 0.0


def balanced(rows: list[dict], target: float, seed: int) -> list[dict]:
    """Resample a family to the target decision-level positive rate, keeping its size.

    Most Cedar tasks carry both allows and denies, so splitting them into permissive and deny-only
    gives almost no leverage. Instead every task is weighted by how far its own answer pulls the
    aggregate: `w_i` grows with `allows_i - target * decisions_i`, under one scalar tilt whose
    resulting rate is monotone, so a bisection finds the tilt that lands on the target. No label is
    edited and no answer changes — only how often each task is drawn.
    """
    counts = [(sum(d), len(d)) for d in (decisions(row["answer"]) for row in rows)]
    if not counts or all(allows == 0 for allows, _ in counts):
        return list(rows)

    def achieved(tilt: float) -> float:
        weights = [math.exp(min(60.0, max(-60.0, tilt * (allows - target * total)))) for allows, total in counts]
        numerator = sum(w * allows for w, (allows, _) in zip(weights, counts))
        denominator = sum(w * total for w, (_, total) in zip(weights, counts))
        return numerator / denominator if denominator else 0.0

    low, high = -20.0, 20.0
    if not achieved(low) <= target <= achieved(high):
        return list(rows)
    for _ in range(60):
        middle = (low + high) / 2
        if achieved(middle) < target:
            low = middle
        else:
            high = middle
    tilt = (low + high) / 2
    weights = [math.exp(min(60.0, max(-60.0, tilt * (allows - target * total)))) for allows, total in counts]
    rng = random.Random(seed)
    return rng.choices(rows, weights=weights, k=len(rows))

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra", type=Path, nargs="*", default=[])
    parser.add_argument("--target", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.dataset / "tasks.jsonl").read_text().splitlines() if line]
    rows = [row for row in rows if row["split"] == "train"]
    for path in args.extra:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as handle:
            rows += [json.loads(line) for line in handle if line.strip()]

    report, out = {}, []
    for family in sorted({row["family"] for row in rows}):
        family_rows = [row for row in rows if row["family"] == family]
        kept = balanced(family_rows, args.target, args.seed)
        report[family] = {
            "tasks_in": len(family_rows),
            "tasks_out": len(kept),
            "positive_before": round(rate(family_rows), 4),
            "positive_after": round(rate(kept), 4),
        }
        out += kept
    random.Random(args.seed).shuffle(out)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for row in out:
            handle.write(
                json.dumps(
                    {
                        "prompt": [
                            {"role": "user", "content": row["prompt"]},
                            {"role": "assistant", "content": row["answer"]},
                        ],
                        "family": row["family"],
                        "task_id": row["task_id"],
                    }
                )
                + "\n"
            )
    print(json.dumps({"rows": len(out), "families": report}, indent=2))


if __name__ == "__main__":
    main()
