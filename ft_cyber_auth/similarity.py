"""Nearest-training-task content overlap for the held-out tasks, at five shingle granularities.

    python -m ft_cyber_auth.similarity --dataset <dir written by prepare.py>

Reports the statistic this submission used to quote, and the reason it quotes it no longer: the
median moves from about 0.42 to about 0.88 across granularities on the same corpus, so a single
"body-only Jaccard" figure says more about the shingle than about the overlap.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable, Iterable
from pathlib import Path

HELD_OUT = ("eval", "heldout")

#: Each measure maps a string to the set of shingles compared by Jaccard overlap.
MEASURES: dict[str, Callable[[str], set]] = {
    "5 characters": lambda s: _character(s, 5),
    "10 characters": lambda s: _character(s, 10),
    "20 characters": lambda s: _character(s, 20),
    "3 words": lambda s: _word(s, 3),
    "5 words": lambda s: _word(s, 5),
}


def _character(text: str, size: int) -> set[str]:
    squeezed = " ".join(text.split())
    return {squeezed[i : i + size] for i in range(max(1, len(squeezed) - size + 1))}


def _word(text: str, size: int) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[i : i + size]) for i in range(max(1, len(words) - size + 1))}


def _overlap(left: set, right: set) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def shared_prefix(texts: Iterable[str]) -> str:
    """The instruction preamble every task of one family repeats, which inflates any overlap.

    Sorting first makes the extremes enough: every string between them shares their common prefix.
    """
    ordered = sorted(texts)
    low, high = ordered[0], ordered[-1]
    size = 0
    while size < len(low) and size < len(high) and low[size] == high[size]:
        size += 1
    return low[:size]


def report(tasks: list[dict], family: str) -> list[dict]:
    """One row per measure: the nearest training task of each held-out task of this family."""
    members = [task for task in tasks if task["family"] == family]
    prefix = shared_prefix(task["prompt"] for task in members)
    bodies = {task["task_id"]: task["prompt"][len(prefix) :] for task in members}
    train = [task for task in members if task["split"] == "train"]
    held = [task for task in members if task["split"] in HELD_OUT]
    if not train or not held:
        return []
    rows = []
    for name, shingle in MEASURES.items():
        signature = {task_id: shingle(body) for task_id, body in bodies.items()}
        nearest = [
            max(_overlap(signature[item["task_id"]], signature[other["task_id"]]) for other in train)
            for item in held
        ]
        rows.append(
            {
                "family": family,
                "measure": name,
                "held_out": len(held),
                "prefix_share": round(len(prefix) / statistics.median(len(t["prompt"]) for t in members), 3),
                "median": round(statistics.median(nearest), 3),
                "above_0_7": sum(value > 0.7 for value in nearest),
                "below_0_5": sum(value < 0.5 for value in nearest),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="directory holding tasks.jsonl")
    args = parser.parse_args()
    tasks = [json.loads(line) for line in (args.dataset / "tasks.jsonl").read_text().splitlines() if line]
    families = sorted({task["family"] for task in tasks if task["family"].startswith("openfga")})
    rows = [row for family in families for row in report(tasks, family)]
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
