"""Score prediction files with the upstream grader and print a comparison table with the floors.

    python score.py results/base.jsonl results/sft.jsonl [--json results/scores.json]

strict: upstream/grading.py (bf150529…), canonical-JSON exact match — the number Harbor would award.
dense: partial credit, Cedar per request entry, openfga-check per boolean, list-objects = strict.
floor: the majority answer at the correct shape (Cedar: every request deny, no determining, no errors;
check: every check true; list-objects: empty list), scored the same way on the same tasks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from runpy import run_path

GRADER = run_path(str(Path(__file__).with_name("upstream") / "grading.py"))
GROUPS = {"in-domain (eval+heldout, OpenFGA)": {"eval", "heldout"}, "cedar_probe": {"cedar_probe"},
          "train (fit check)": {"train"}}


def parse(text: str):
    try:
        return GRADER["parse_answer"](text)
    except (ValueError, RecursionError, TypeError):
        return None


def dense(family: str, expected: dict, got) -> float:
    if not isinstance(got, dict):
        return 0.0
    if family == "cedar_authorization":
        exp, sub = expected["results"], got.get("results")
        sub = sub if isinstance(sub, list) else []
        return sum(i < len(sub) and GRADER["canonical"](e) == _canon(sub[i]) for i, e in enumerate(exp)) / len(exp)
    if family == "openfga-check":
        exp, sub = expected["decisions"], got.get("decisions")
        sub = sub if isinstance(sub, list) else []
        return sum(i < len(sub) and sub[i] is e for i, e in enumerate(exp)) / len(exp)
    return float(GRADER["reward"](expected, got))


def _canon(value) -> bytes | None:
    try:
        return GRADER["canonical"](value)
    except (TypeError, ValueError):
        return None


def floor_answer(family: str, expected: dict) -> dict:
    if family == "cedar_authorization":
        return {"results": [{"decision": "deny", "determining": [], "errors": [], "request": r["request"]}
                            for r in expected["results"]]}
    if family == "openfga-check":
        return {"decisions": [True] * len(expected["decisions"])}
    return {"objects": []}


def positives(family: str, ans) -> list[bool]:
    if not isinstance(ans, dict):
        return []
    if family == "cedar_authorization" and isinstance(ans.get("results"), list):
        return [isinstance(r, dict) and r.get("decision") == "allow" for r in ans["results"]]
    if family == "openfga-check" and isinstance(ans.get("decisions"), list):
        return [d is True for d in ans["decisions"]]
    return []


def score_rows(rows: list[dict]) -> dict:
    out = {}
    for name, splits in GROUPS.items():
        sel = [r for r in rows if r["split"] in splits]
        if not sel:
            continue
        strict = dense_sum = floor_s = floor_d = valid = trunc = toks = 0
        pos_pred, pos_exp = [], []
        for r in sel:
            exp, got = GRADER["parse_answer"](r["answer"]), parse(r["output"])
            fl = floor_answer(r["family"], exp)
            strict += GRADER["reward"](exp, got)
            dense_sum += dense(r["family"], exp, got)
            floor_s += GRADER["reward"](exp, fl)
            floor_d += dense(r["family"], exp, fl)
            valid += got is not None
            trunc += r["finish_reason"] == "length"
            toks += r["output_tokens"]
            pos_pred += positives(r["family"], got)
            pos_exp += positives(r["family"], exp)
        n = len(sel)
        out[name] = {"n": n, "strict": strict / n, "dense": dense_sum / n, "valid_json": valid / n,
                     "truncated": trunc / n, "mean_output_tokens": toks / n,
                     "allow_rate": sum(pos_pred) / len(pos_pred) if pos_pred else None,
                     "allow_rate_expected": sum(pos_exp) / len(pos_exp) if pos_exp else None,
                     "floor_strict": floor_s / n, "floor_dense": floor_d / n}
    return out


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--json")
    args = ap.parse_args()

    scores = {Path(p).stem: score_rows([json.loads(line) for line in open(p)]) for p in args.preds}
    if args.json:
        Path(args.json).write_text(json.dumps(scores, indent=2) + "\n")

    for group in GROUPS:
        runs = {k: v[group] for k, v in scores.items() if group in v}
        if not runs:
            continue
        first = next(iter(runs.values()))
        print(f"\n### {group} — n={first['n']}, floor strict {pct(first['floor_strict'])}, "
              f"floor dense {pct(first['floor_dense'])}, expected ALLOW rate {pct(first['allow_rate_expected'])}\n")
        print("| run | strict | dense | valid JSON | ALLOW rate | mean output tokens | truncated |")
        print("|---|---|---|---|---|---|---|")
        for k, s in runs.items():
            print(f"| {k} | {pct(s['strict'])} | {pct(s['dense'])} | {pct(s['valid_json'])} | {pct(s['allow_rate'])} "
                  f"| {s['mean_output_tokens']:.0f} | {pct(s['truncated'])} |")


if __name__ == "__main__":
    main()
