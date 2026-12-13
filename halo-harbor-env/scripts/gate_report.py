"""Stop/go check for a gated training run (e.g. run 3 stopped at step 10).

    python scripts/gate_report.py --completions data/train/run3_completions \
        --adapter data/train/run3_ckpt10 --reference data/adapters/run2

Reads Halo's saved rollouts (<output_dir>/completions/completions_<step>/rank00.parquet) and the gated
checkpoint's LoRA adapter. The decision rule is fixed in advance (research-plan-v2.md):

  GO   if  (1) the adapter moved >= 10x the reference run's update (attention projections, like for like)
      and  (2) tool calls OR tokens on SOLVED episodes fell between the first and second half of the steps
      and  (3) the solve rate did not fall by more than 15 points.
  else STOP.

Halves of a 10-step run are 20 groups each and draw different tasks, so (2) is a sanity check on the
direction, not a significance test; the held-out eval decides the final claim.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import sys

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_delta import delta_stats  # noqa: E402  (same folder)

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")


def load_completions(folder: str, length_weight: float = 0.15, token_budget: int = 32768) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(f"{folder}/*/rank00.parquet")):
        for r in pq.read_table(f).to_pylist():
            comp = json.loads(r["reward_components"])
            c = r["completion"]
            ln = comp.get("reward/length")
            rows.append({
                "step": r["step"], "task": r["prompt"][:120], "adv": r["advantage"],
                "obj": comp.get("reward/objective", 0.0),
                "calls": len(re.findall(r"^\[tool\]", c, re.M)),
                "chars": len(c),
                # tokens only recoverable from the length term when it is non-zero (solved episodes under run 3)
                "tok": (-ln / length_weight * token_budget) if ln else None,
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--completions", required=True)
    ap.add_argument("--adapter", required=True, help="gated checkpoint folder with adapter_config.json")
    ap.add_argument("--reference", default="data/adapters/run2")
    ap.add_argument("--length-weight", type=float, default=0.15, help="the run's length_weight (run 3: 0.15)")
    a = ap.parse_args()

    rows = load_completions(a.completions, a.length_weight)
    steps = sorted({r["step"] for r in rows})
    if not steps:
        raise SystemExit(f"no completions under {a.completions}")
    mid = steps[len(steps) // 2]
    first = [r for r in rows if r["step"] < mid]
    second = [r for r in rows if r["step"] >= mid]

    def summary(rs: list[dict]) -> dict[str, float]:
        solved = [r for r in rs if r["obj"] >= 1]
        tok = [r["tok"] for r in solved if r["tok"] is not None]
        return {"n": len(rs), "solve": st.mean(r["obj"] >= 1 for r in rs),
                "calls_solved": st.mean(r["calls"] for r in solved) if solved else float("nan"),
                "tok_solved": st.mean(tok) if tok else float("nan"),
                "chars_solved": st.mean(r["chars"] for r in solved) if solved else float("nan")}

    s1, s2 = summary(first), summary(second)
    print(f"steps {steps[0]}-{mid - 1} vs {mid}-{steps[-1]}  ({s1['n']} vs {s2['n']} episodes)")
    for k in ("solve", "calls_solved", "tok_solved", "chars_solved"):
        print(f"  {k:13s} {s1[k]:10.3f} -> {s2[k]:10.3f}   change {s2[k] - s1[k]:+.3f}")

    # signal check: how much of the advantage mass sits in all-pass (efficiency-only) groups
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["step"], r["task"])].append(r)
    mass = defaultdict(float)
    for g in groups.values():
        kind = "all-pass" if all(r["obj"] >= 1 for r in g) else ("all-fail" if not any(r["obj"] >= 1 for r in g)
                                                               else "mixed")
        mass[kind] += sum(abs(r["adv"]) for r in g)
    tot = sum(mass.values()) or 1.0
    print("  advantage mass: " + ", ".join(f"{k} {v / tot:.0%}" for k, v in sorted(mass.items())))

    new, ref = delta_stats(a.adapter), delta_stats(a.reference)
    att = lambda s: st.mean(s[p]["fro_mean"] for p in ATTN if p in s)  # noqa: E731
    ratio = att(new) / att(ref)
    mlp = {p: v["fro_mean"] for p, v in new.items() if p not in ATTN and p != "ALL"}
    print(f"  adapter: attention ||dW|| {att(new):.4g} = {ratio:.1f}x reference;  other modules {mlp}")

    c1 = ratio >= 10
    c2 = (s2["calls_solved"] < s1["calls_solved"]) or (s2["tok_solved"] < s1["tok_solved"])
    c3 = s2["solve"] >= s1["solve"] - 0.15
    print(f"\n  (1) adapter moved >= 10x reference: {c1}\n  (2) calls or tokens on solves fell: {c2}"
          f"\n  (3) solve rate held (within 15 pts): {c3}")
    verdict = "GO" if (c1 and c2 and c3) else "STOP"
    print(f"\nVERDICT: {verdict}")
    return 0 if verdict == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
