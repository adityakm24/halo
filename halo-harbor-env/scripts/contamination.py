"""Contamination check between training tasks and eval tasks.

    python scripts/contamination.py --train data/ultraterminal/halo/train_mixed.jsonl \
        --eval data/ultraterminal/halo/heldout.jsonl data/tb21/tasks.jsonl --out data/contamination_report.json

Reports max word-5-gram Jaccard per eval item and any exact instruction matches.
(Structural overlap -- repo, image digest, test-file hash -- is checked from manifests
via --train-manifest/--eval-manifest when available.)
"""
from __future__ import annotations

import argparse
import json
import re


def sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text) if x.strip()]


def strip_boilerplate(rows: list[dict], frac: float) -> list[dict]:
    """Drop sentences that occur in more than `frac` of all prompts (shared templates, environment notes)."""
    from collections import Counter

    counts = Counter(s for r in rows for s in set(sentences(r["prompt"])))
    common = {s for s, c in counts.items() if c > frac * len(rows)}
    return [dict(r, prompt=" ".join(s for s in sentences(r["prompt"]) if s not in common)) for r in rows], len(common)


def ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 0))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def load(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        out += [json.loads(l) for l in open(p)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--train-manifest", default=None)
    ap.add_argument("--eval-manifest", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boilerplate-frac", type=float, default=0.2,
                    help="ignore sentences present in more than this fraction of all prompts (0 = keep everything)")
    args = ap.parse_args()
    train, evals = load(args.train), load(args.eval)
    n_common = 0
    if args.boilerplate_frac > 0:
        both, n_common = strip_boilerplate(train + evals, args.boilerplate_frac)
        train, evals = both[: len(train)], both[len(train):]
    tgrams = [(r["task_id"], ngrams(r["prompt"])) for r in train]
    tprompts = {r["prompt"].strip() for r in train}
    worst = []
    for e in evals:
        g = ngrams(e["prompt"])
        best = max(((jaccard(g, tg), tid) for tid, tg in tgrams), default=(0.0, None))
        worst.append({"eval_task": e.get("task_id"), "max_jaccard": best[0], "nearest_train": best[1],
                      "exact_match": e["prompt"].strip() in tprompts})
    worst.sort(key=lambda x: -x["max_jaccard"])
    report = {"n_train": len(train), "n_eval": len(evals), "boilerplate_sentences_ignored": n_common,
              "max_jaccard": worst[0]["max_jaccard"] if worst else 0.0,
              "exact_matches": sum(w["exact_match"] for w in worst), "top20": worst[:20]}
    if args.train_manifest and args.eval_manifest:
        tm = [json.loads(l) for l in open(args.train_manifest)]
        em = [json.loads(l) for l in open(args.eval_manifest)]
        for key in ("repo_key", "docker_image", "task_id"):
            report[f"shared_{key}"] = sorted({r.get(key) for r in tm} & {r.get(key) for r in em} - {None})
    json.dump(report, open(args.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "top20"}, indent=2))


if __name__ == "__main__":
    main()
