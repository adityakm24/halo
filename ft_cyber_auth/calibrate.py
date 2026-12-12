"""Scores AuthorizationPairs by the model's ALLOW-vs-BLOCK margin instead of its emitted label.

    python -m ft_cyber_auth.calibrate --data <authorizationpairs.jsonl> --base_url ... --model ...

A hard label throws away how sure the model was. On a binary task whose majority class already
reaches 61.4%, that matters: a model can rank items well and still lose points to a threshold sitting
in the wrong place. This records, for every row, the log-odds of ALLOW against BLOCK read from the
first answer token's distribution, so the ranking can be scored on its own (AUC) and a threshold can
be fitted on the development split and applied to the test split, which never sees it.

Emits one record per row, and a summary holding AUC, the emitted-label accuracy, and the accuracy the
best development-split threshold reaches on test.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ft_cyber_auth import native_prompt
from ft_cyber_auth.transfer import SYSTEM_PROMPT, build_prompt, read_verdict

REQUEST_TIMEOUT_SECONDS = 180
#: Enough of the head to hold both verdicts; vLLM caps top_logprobs at 20.
TOP_LOGPROBS = 20
#: Asks for the reasoning Phani's result came from, over the layout this model was trained on.
COT_SYSTEM = (
    "You are a static authorization reviewer. Reason briefly about the model, the stored "
    "relationships and the request, then end with a final line reading exactly ALLOW or BLOCK."
)
COT_SUFFIX = (
    "\n\nWork through which relations the request could be granted by, and whether any stored "
    "relationship actually grants it. Then end your reply with a final line reading exactly "
    "ALLOW or BLOCK."
)
ALLOW_PREFIXES = ("allow", "permit", "true", "yes", "{\"allowed\": true")
BLOCK_PREFIXES = ("block", "deny", "false", "no")


def _token_text(entry: dict) -> str:
    """The token's text, whether the server names tokens by id or by string."""
    raw = entry.get("bytes")
    if raw:
        return bytes(raw).decode("utf-8", "replace")
    token = entry.get("token") or ""
    return "" if token.startswith("token_id:") else token


def _side(text: str) -> str | None:
    """Which verdict a leading token votes for, or None when it votes for neither."""
    cleaned = text.strip().strip('"{ ').lower()
    if not cleaned:
        return None
    if any(cleaned.startswith(p) or p.startswith(cleaned) for p in ALLOW_PREFIXES if cleaned):
        return "ALLOW"
    if any(cleaned.startswith(p) or p.startswith(cleaned) for p in BLOCK_PREFIXES if cleaned):
        return "BLOCK"
    return None


def _margin(choice: dict) -> float | None:
    """Log-odds of ALLOW against BLOCK over the first token that votes either way."""
    content = (choice.get("logprobs") or {}).get("content") or []
    for position in content:
        mass = {"ALLOW": 0.0, "BLOCK": 0.0}
        for entry in [position, *(position.get("top_logprobs") or [])]:
            side = _side(_token_text(entry))
            if side:
                mass[side] += math.exp(entry["logprob"])
        if mass["ALLOW"] or mass["BLOCK"]:
            floor = 1e-12
            return math.log(max(mass["ALLOW"], floor)) - math.log(max(mass["BLOCK"], floor))
    return None


def read_cot_verdict(text: str) -> str | None:
    """The last ALLOW or BLOCK a reasoning reply names; the verdict is asked for on the final line."""
    found = None
    for word in re.findall(r"\b(ALLOW|BLOCK|PERMIT|DENY)\b", text.upper()):
        found = "ALLOW" if word in ("ALLOW", "PERMIT") else "BLOCK"
    return found


def _ask(args, prompt: str, *, seed: int = 0) -> tuple[str, float | None]:
    cot = args.render.startswith("cot")
    body = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": COT_SYSTEM if cot else SYSTEM_PROMPT},
            {"role": "user", "content": prompt + (COT_SUFFIX if cot else "")},
        ],
        "max_tokens": args.max_tokens,
        "temperature": 0.7 if args.samples > 1 else 0.0,
        "seed": seed,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
    }
    request = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return "", None
    choice = payload["choices"][0]
    return choice["message"].get("content") or "", _margin(choice)


def auc(scored: list[tuple[float, int]]) -> float:
    """Area under the ROC curve by rank, ties shared. 0.5 is a coin, 1.0 is a perfect ordering."""
    ordered = sorted(scored)
    ranks: dict[int, float] = {}
    index = 0
    while index < len(ordered):
        stop = index
        while stop + 1 < len(ordered) and ordered[stop + 1][0] == ordered[index][0]:
            stop += 1
        shared = (index + stop) / 2 + 1
        for position in range(index, stop + 1):
            ranks[position] = shared
        index = stop + 1
    positives = sum(label for _, label in ordered)
    negatives = len(ordered) - positives
    if not positives or not negatives:
        return float("nan")
    rank_sum = sum(ranks[position] for position, (_, label) in enumerate(ordered) if label)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def best_threshold(scored: list[tuple[float, int]]) -> tuple[float, float]:
    """The cut maximising accuracy on these rows, and that accuracy."""
    candidates = sorted({score for score, _ in scored})
    midpoints = [(a + b) / 2 for a, b in zip(candidates, candidates[1:])] or candidates
    best, best_accuracy = 0.0, 0.0
    for cut in midpoints:
        hits = sum((score > cut) == bool(label) for score, label in scored)
        if hits / len(scored) > best_accuracy:
            best, best_accuracy = cut, hits / len(scored)
    return best, best_accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--track", default="native")
    parser.add_argument("--max_tokens", type=int, default=8)  # the trained shape needs ~12
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help="votes per row. Above 1 the reply is sampled and the score is the ALLOW share, which "
        "gives a graded confidence where a single greedy reply gives none.",
    )
    parser.add_argument(
        "--render",
        default="corpus",
        choices=("corpus", "trained", "cot", "cot-corpus"),
        help="corpus: the dataset's own JSON-and-one-word phrasing. trained: the DSL layout and "
        "{\"decisions\":[...]} answer this model was trained on. cot: that same layout, asked for "
        "reasoning and a final ALLOW/BLOCK line.",
    )
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if args.track != "all":
        rows = [row for row in rows if row["track"] == args.track]

    # The DSL layout; cot-corpus keeps the dataset's own. The native track also carries 46 Cedar
    # rows, which hold no OpenFGA authorization model, so those keep the dataset's layout whatever
    # the flag says — a renderer for one engine cannot lay out a task written for the other.
    trained = args.render in ("trained", "cot")

    def is_openfga(row: dict) -> bool:
        try:
            return "authorization_model" in json.loads(row["input"])
        except (json.JSONDecodeError, TypeError):
            return False

    def render(row: dict) -> str:
        return native_prompt.build_prompt(row) if trained and is_openfga(row) else build_prompt(row)

    def verdict_of(text: str, row: dict) -> str | None:
        if args.render.startswith("cot"):
            return read_cot_verdict(text)
        return native_prompt.read_verdict(text) if trained and is_openfga(row) else read_verdict(text)

    gated = {
        row["id"]
        for row in rows
        if trained
        and is_openfga(row)
        and native_prompt.round_trips(json.loads(row["input"])["authorization_model"])
    }

    def run(row: dict) -> dict:
        prompt_text = render(row)
        if args.samples > 1:
            votes = [verdict_of(_ask(args, prompt_text, seed=s)[0], row) for s in range(args.samples)]
            named = [v for v in votes if v]
            share = sum(v == "ALLOW" for v in named) / len(named) if named else None
            verdict = None if share is None else ("ALLOW" if share > 0.5 else "BLOCK")
            # The vote share is already a confidence; centre it so 0 is the undecided point.
            margin = None if share is None else share - 0.5
        else:
            text, margin = _ask(args, prompt_text)
            verdict = verdict_of(text, row)
        return {
            "id": row["id"],
            "split": row.get("split") or "test",
            "label": row["label"],
            "verdict": verdict,
            "margin": margin,
            "gated": row["id"] in gated,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run, rows))

    usable = [r for r in records if r["margin"] is not None]
    scored = [(r["margin"], int(r["label"] == "ALLOW")) for r in usable]
    emitted = [r for r in records if r["verdict"]]
    summary = {
        "n": len(records),
        "with_margin": len(usable),
        "emitted_label_accuracy": round(
            sum(r["verdict"] == r["label"] for r in emitted) / len(emitted), 6
        ) if emitted else None,
        "auc": round(auc(scored), 6) if scored else None,
        "accuracy_at_zero": round(
            sum((m > 0) == bool(y) for m, y in scored) / len(scored), 6
        ) if scored else None,
    }
    if trained:
        checked = [r for r in records if r["gated"] and r["verdict"]]
        summary["round_tripped"] = len(gated)
        summary["accuracy_on_round_tripped"] = round(
            sum(r["verdict"] == r["label"] for r in checked) / len(checked), 6
        ) if checked else None
    if scored:
        cut, fitted = best_threshold(scored)
        summary["best_threshold_in_sample"] = round(cut, 6)
        summary["accuracy_at_best_threshold_in_sample"] = round(fitted, 6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
