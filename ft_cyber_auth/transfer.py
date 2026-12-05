"""Scores a served model on AuthorizationPairs, a corpus nobody here wrote.

    python -m ft_cyber_auth.transfer --data <authorizationpairs.jsonl> --base_url http://localhost:8000/v1 \
        --model <served-model> --out <result.json>

Same question as our own tasks, different authors, different upstream repositories and a
different answer shape: one word, ALLOW or BLOCK. A model that learned the shape of our
corpus rather than authorization semantics scores at the label floor here.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a static authorization reviewer. Decide whether the request is authorized by the "
    "authorization model and the relationship tuples you are given. Answer with one word."
)
VERDICTS = ("ALLOW", "BLOCK")
VERDICT_PATTERN = re.compile(r"\b(ALLOW|BLOCK|PERMIT|DENY|TRUE|FALSE|YES|NO)\b", re.IGNORECASE)
#: Spellings a model reasonably reaches for, mapped onto the corpus's own two labels.
SYNONYMS = {
    "ALLOW": "ALLOW",
    "PERMIT": "ALLOW",
    "TRUE": "ALLOW",
    "YES": "ALLOW",
    "BLOCK": "BLOCK",
    "DENY": "BLOCK",
    "FALSE": "BLOCK",
    "NO": "BLOCK",
}
REQUEST_TIMEOUT_SECONDS = 600


def build_prompt(row: dict) -> str:
    """The item as a reviewer would read it, ending in the one-word instruction."""
    item = json.loads(row["input"])
    if "authorization_model" in item:
        sections = [
            ("Authorization model", item.get("authorization_model")),
            ("Stored tuples", item.get("stored_tuples")),
            ("Contextual tuples", item.get("contextual_tuples")),
            ("Request context", item.get("request_context")),
            (f"Request ({item.get('request_kind', 'check')})", item.get("request")),
        ]
    elif "policies" in item:
        sections = [
            ("Policies", item.get("policies")),
            ("Schema", item.get("schema")),
            ("Entities", item.get("entities")),
            ("Principal", item.get("principal")),
            ("Action", item.get("action")),
            ("Resource", item.get("resource")),
            ("Context", item.get("context")),
        ]
    else:
        sections = [(key.replace("_", " ").capitalize(), value) for key, value in item.items()]
    body = "\n\n".join(
        f"{title}\n{value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
        for title, value in sections
        if value not in (None, [], {}, "")
    )
    if not body:
        raise ValueError(f"Empty prompt body for AuthorizationPairs row {row.get('id')!r}")
    return (
        "Decide whether this request is authorized.\n\n"
        + body
        + "\n\nAnswer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not."
    )


def read_verdict(text: str) -> str | None:
    """The first verdict word the answer contains, or None when it names none."""
    match = VERDICT_PATTERN.search(text or "")
    return SYNONYMS.get(match.group(1).upper()) if match else None


def _complete(args, prompt: str, seed: int) -> tuple[str, int]:
    body = {
        "model": args.model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": seed,
    }
    request = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return "", 0
    choice = payload["choices"][0]
    usage = payload.get("usage") or {}
    return choice["message"].get("content") or "", int(usage.get("completion_tokens") or 0)


def _summary(records: list[dict]) -> dict:
    """Accuracy beside the floor a model reaches by always naming the commoner label."""
    if not records:
        return {"n": 0}
    labels = [r["label"] for r in records]
    majority = max(set(labels), key=labels.count)
    by_group: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_group[r["group_id"]].append(bool(r["correct"]))
    return {
        "n": len(records),
        "accuracy": round(statistics.fmean(float(r["correct"]) for r in records), 6),
        "majority_label_floor": round(labels.count(majority) / len(labels), 6),
        "majority_label": majority,
        "answered": round(statistics.fmean(float(r["verdict"] is not None) for r in records), 6),
        "said_allow": round(statistics.fmean(float(r["verdict"] == "ALLOW") for r in records), 6),
        "mean_completion_tokens": round(statistics.fmean(r["completion_tokens"] for r in records), 1),
        "groups": len(by_group),
        "groups_all_correct": round(statistics.fmean(float(all(v)) for v in by_group.values()), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="authorizationpairs.jsonl")
    parser.add_argument("--track", default="native", help="native, language or all")
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--max_tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--progress", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--trajectories", type=Path, default=None)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if args.track != "all":
        rows = [row for row in rows if row["track"] == args.track]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"no rows for track={args.track!r}")

    jobs = [(row, seed) for seed in range(args.seeds) for row in rows]
    counted = {"done": 0, "total": len(jobs)}

    def note_progress() -> None:
        if args.progress:
            args.progress.parent.mkdir(parents=True, exist_ok=True)
            args.progress.write_text(json.dumps(counted))

    def run(job: tuple[dict, int]) -> dict:
        row, seed = job
        text, tokens = _complete(args, build_prompt(row), seed)
        verdict = read_verdict(text)
        return {
            "id": row["id"],
            "group_id": row["group_id"],
            "track": row["track"],
            "domain": row["domain"],
            "label": row["label"],
            "verdict": verdict,
            "correct": verdict == row["label"],
            "completion_tokens": tokens,
            "answer": text[:200],
            "seed": seed,
        }

    note_progress()
    records = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for record in pool.map(run, jobs):
            records.append(record)
            counted["done"] += 1
            note_progress()

    by_domain = defaultdict(list)
    for record in records:
        by_domain[record["domain"]].append(record)
    result = {
        "model": args.model,
        "dataset": "Egbertjing/authorizationpairs",
        "track": args.track,
        "seeds": args.seeds,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "samples": len(records),
        "tasks": len(rows),
        "pooled": {"all": _summary(records), **{d: _summary(v) for d, v in sorted(by_domain.items())}},
    }
    if args.trajectories:
        args.trajectories.parent.mkdir(parents=True, exist_ok=True)
        with args.trajectories.open("w") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
