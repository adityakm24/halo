"""Owns both metrics for the UltraTerminal `cyber` authorization tasks.

`strict` is the dataset's own canonical-JSON equality, computed by the unmodified
upstream contract in `upstream/grading.py`, so our number compares with published
ones. `dense` is our training signal: partial credit inside the answer,
dispatched on `family`. Rationale and label statistics: `competition/SUBMISSION.md`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from runpy import run_path
from typing import Any

_CONTRACT = run_path(str(Path(__file__).parent / "upstream" / "grading.py"))
canonical = _CONTRACT["canonical"]
parse_answer = _CONTRACT["parse_answer"]
_strict_reward = _CONTRACT["reward"]

FAMILIES = ("cedar_authorization", "openfga-check", "openfga-list-objects")

# Weights inside one Cedar request. `errors` earns nothing: it is empty in 2,425
# of 2,434 requests, so paying for an empty list is paying for a constant. Being
# wrong about it costs instead.
CEDAR_DECISION_WEIGHT = 0.70
CEDAR_DETERMINING_WEIGHT = 0.30
CEDAR_ERRORS_PENALTY = 0.85
WRONG_LENGTH_PENALTY = 0.85


@dataclass
class Score:
    """What one answer earned on both metrics, with the per-field detail a reward audit needs."""

    strict: int
    dense: float
    family: str
    parsed: bool
    detail: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        return {
            "strict": self.strict,
            "dense": round(self.dense, 6),
            "family": self.family,
            "parsed": self.parsed,
            **{f"detail_{key}": value for key, value in self.detail.items()},
        }


def _f1(expected: set[str], got: set[str]) -> float:
    """Set F1, with empty-vs-empty defined as 1.0: both sides agree there is nothing."""
    if not expected and not got:
        return 1.0
    if not expected or not got:
        return 0.0
    hit = len(expected & got)
    if not hit:
        return 0.0
    precision, recall = hit / len(got), hit / len(expected)
    return 2 * precision * recall / (precision + recall)


def _find_str_set(value: Any) -> set[str] | None:
    """The value as a set of strings, or `None` when it is not a list of scalars."""
    if not isinstance(value, list):
        return None
    out: set[str] = set()
    for item in value:
        if not isinstance(item, (str, int, float, bool)):
            return None
        out.add(item if isinstance(item, str) else json.dumps(item))
    return out


def _dense_cedar(expected: dict, got: dict) -> tuple[float, dict[str, Any]]:
    want = expected["results"]
    have = got.get("results")
    if not isinstance(have, list):
        return 0.0, {"reason": "results is not a list"}

    # Match on the `request` label when the answer gives usable ones, else by
    # position. The label is copied out of the prompt, so it earns no credit; it
    # only says which expected request a result addresses.
    by_label: dict[str, dict] = {}
    for item in have:
        if isinstance(item, dict) and isinstance(item.get("request"), str):
            by_label.setdefault(item["request"], item)

    scores: list[float] = []
    decision_hits = 0.0
    determining_total = 0.0
    errors_wrong = 0
    for position, wanted in enumerate(want):
        found = by_label.get(wanted["request"])
        if found is None:
            found = have[position] if position < len(have) else None
        if not isinstance(found, dict):
            scores.append(0.0)
            continue

        decision_ok = found.get("decision") == wanted["decision"]
        determining = _find_str_set(found.get("determining"))
        determining_f1 = _f1(set(wanted["determining"]), determining) if determining is not None else 0.0
        errors = _find_str_set(found.get("errors"))

        score = CEDAR_DECISION_WEIGHT * float(decision_ok) + CEDAR_DETERMINING_WEIGHT * determining_f1
        if errors is None or errors != set(wanted["errors"]):
            score *= CEDAR_ERRORS_PENALTY
            errors_wrong += 1
        decision_hits += float(decision_ok)
        determining_total += determining_f1
        scores.append(score)

    dense = sum(scores) / len(want)
    length_mismatch = len(have) != len(want)
    if length_mismatch:
        dense *= WRONG_LENGTH_PENALTY
    detail = {
        "requests": len(want),
        "decision_hits": round(decision_hits, 4),
        "determining_f1_sum": round(determining_total, 4),
        "errors_wrong": errors_wrong,
        "length_mismatch": length_mismatch,
    }
    return dense, detail


def _dense_openfga_check(expected: dict, got: dict) -> tuple[float, dict[str, Any]]:
    want = expected["decisions"]
    have = got.get("decisions")
    if not isinstance(have, list):
        return 0.0, {"reason": "decisions is not a list"}
    hits = sum(
        1
        for index, wanted in enumerate(want)
        if index < len(have) and isinstance(have[index], bool) and have[index] == wanted
    )
    dense = hits / len(want)
    length_mismatch = len(have) != len(want)
    if length_mismatch:
        dense *= WRONG_LENGTH_PENALTY
    return dense, {"decisions": len(want), "hits": hits, "length_mismatch": length_mismatch}


def _dense_openfga_list_objects(expected: dict, got: dict) -> tuple[float, dict[str, Any]]:
    want = set(expected["objects"])
    have = _find_str_set(got.get("objects"))
    if have is None:
        return 0.0, {"reason": "objects is not a list of scalars"}
    return _f1(want, have), {"expected_n": len(want), "got_n": len(have), "overlap": len(want & have)}


_DENSE = {
    "cedar_authorization": _dense_cedar,
    "openfga-check": _dense_openfga_check,
    "openfga-list-objects": _dense_openfga_list_objects,
}


def score_answer(expected: dict, text: str, family: str) -> Score:
    """Score one model answer on both metrics. Never raises: malformed output scores 0 on both."""
    if family not in _DENSE:
        raise ValueError(f"unknown family {family!r}; score_answer dispatches on one of {FAMILIES}")
    try:
        got = parse_answer(text)
    except (ValueError, RecursionError, TypeError):
        return Score(0, 0.0, family, parsed=False, detail={"reason": "unparseable answer"})

    strict = _strict_reward(expected, got)
    try:
        dense, detail = _DENSE[family](expected, got)
    except (TypeError, ValueError, KeyError, RecursionError):
        return Score(strict, 0.0, family, parsed=True, detail={"reason": "answer did not fit the family schema"})

    dense = min(1.0, max(0.0, dense))
    if strict == 1:  # the dense metric may never contradict the strict one
        dense = 1.0
    return Score(strict, dense, family, parsed=True, detail=detail)


def degenerate_answer(family: str) -> str:
    """The best constant answer for a family, as JSON text: the floor every metric is reported against."""
    return {
        "cedar_authorization": json.dumps(
            {
                "results": [
                    {"request": f"R{index}", "decision": "deny", "determining": [], "errors": []}
                    for index in range(1, 5)
                ]
            }
        ),
        "openfga-check": json.dumps({"decisions": [True] * 8}),
        "openfga-list-objects": json.dumps({"objects": []}),
    }[family]


def majority_answer(expected: dict, family: str) -> str:
    """The majority-class answer at the *correct shape*, as JSON text.

    A stronger reference than `degenerate_answer`: it concedes the model the
    answer's length and asks only whether it beats always guessing the majority
    label. Reported beside the blind constant so neither flatters the result.
    """
    if family == "cedar_authorization":
        return json.dumps(
            {
                "results": [
                    {"request": item["request"], "decision": "deny", "determining": [], "errors": []}
                    for item in expected["results"]
                ]
            }
        )
    if family == "openfga-check":
        return json.dumps({"decisions": [True] * len(expected["decisions"])})
    if family == "openfga-list-objects":
        return json.dumps({"objects": []})
    raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
