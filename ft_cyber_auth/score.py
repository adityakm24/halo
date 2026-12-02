"""Scores a served model on a split, on both metrics, at a fixed token budget.

    python -m ft_cyber_auth.score --dataset <dir> --split eval --base_url http://localhost:8000/v1 \
        --model <served-model> --max_tokens 8192 --seeds 3 --out <results.json>

Talks to any OpenAI-compatible endpoint over the standard library only, so it adds
no dependency to the Halo image. Reports the strict and the dense mean per family
and overall, beside the reference floors, plus mean completion tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ft_cyber_auth.reward import degenerate_answer, majority_answer, score_answer

SYSTEM_PROMPT = (
    "You are a static authorization-policy reviewer. Read the policy, the relationships and the "
    "requests, then answer with exactly one JSON object in the shape the task asks for, and nothing else."
)
REQUEST_TIMEOUT_SECONDS = 600
#: Attempts behind every published pass rate in the catalog, all 113 of them.
PUBLISHED_ATTEMPTS = 8


def _post(base_url: str, api_key: str | None, body: dict) -> dict:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def _complete(args, prompt: str, seed: int) -> tuple[str, int, str | None]:
    """The model's text, the completion tokens it spent, and the finish reason."""
    body = {
        "model": args.model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": seed,
    }
    try:
        payload = _post(args.base_url, args.api_key, body)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as error:
        return "", 0, f"request failed: {error}"
    choice = payload["choices"][0]
    usage = payload.get("usage") or {}
    return (
        choice["message"].get("content") or "",
        int(usage.get("completion_tokens") or 0),
        choice.get("finish_reason"),
    )


def _aggregate(records: list[dict]) -> dict:
    """Means per family and overall, with the within-task spread each task showed."""
    out: dict[str, dict] = {}
    by_family: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_family[record["family"]].append(record)
    for family, rows in [*sorted(by_family.items()), ("all", records)]:
        tokens = [row["completion_tokens"] for row in rows]
        out[family] = {
            "n": len(rows),
            "strict": round(statistics.fmean(row["strict"] for row in rows), 6),
            "dense": round(statistics.fmean(row["dense"] for row in rows), 6),
            "parsed": round(statistics.fmean(float(row["parsed"]) for row in rows), 6),
            "truncated": round(statistics.fmean(float(row["finish_reason"] == "length") for row in rows), 6),
            "mean_completion_tokens": round(statistics.fmean(tokens), 1),
            "median_completion_tokens": round(statistics.median(tokens), 1),
            "floor_strict_blind": round(statistics.fmean(row["floor_strict_blind"] for row in rows), 6),
            "floor_dense_blind": round(statistics.fmean(row["floor_dense_blind"] for row in rows), 6),
            "floor_strict_majority": round(statistics.fmean(row["floor_strict_majority"] for row in rows), 6),
            "floor_dense_majority": round(statistics.fmean(row["floor_dense_majority"] for row in rows), 6),
        }
    return out


def _wilson95(solved: int, attempts: int) -> tuple[float, float]:
    """The 95% Wilson score interval for a binomial rate, the interval the catalog reports."""
    if attempts == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    rate = solved / attempts
    denominator = 1 + z**2 / attempts
    centre = (rate + z**2 / (2 * attempts)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / attempts + z**2 / (4 * attempts**2)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def _calibration(records: list[dict], published: dict[str, float]) -> dict | None:
    """Our per-task pass rate against the rate the dataset published for the same task."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record["task_id"] in published:
            by_task[record["task_id"]].append(record)
    if not by_task:
        return None
    ours: list[float] = []
    theirs: list[float] = []
    inside = 0
    for task_id, rows in sorted(by_task.items()):
        rate = sum(round(row["strict"]) for row in rows) / len(rows)
        low, high = _wilson95(round(published[task_id] * PUBLISHED_ATTEMPTS), PUBLISHED_ATTEMPTS)
        ours.append(rate)
        theirs.append(published[task_id])
        inside += low <= rate <= high
    out = {
        "tasks": len(ours),
        "attempts_each": len(next(iter(by_task.values()))),
        "published_attempts_each": PUBLISHED_ATTEMPTS,
        "our_pooled_pass_rate": round(statistics.fmean(ours), 6),
        "published_pooled_pass_rate": round(statistics.fmean(theirs), 6),
        "tasks_inside_published_wilson95": inside,
        "share_inside_published_wilson95": round(inside / len(ours), 6),
        "our_never_solved": sum(1 for rate in ours if rate == 0),
        "published_never_solved": sum(1 for rate in theirs if rate == 0),
        "our_mixed_outcome": sum(1 for rate in ours if 0 < rate < 1),
        "published_mixed_outcome": sum(1 for rate in theirs if 0 < rate < 1),
    }
    if len(set(ours)) > 1 and len(set(theirs)) > 1:
        out["pearson_correlation"] = round(statistics.correlation(ours, theirs), 6)
    return out


def _spread(records: list[dict]) -> dict:
    """The within-task reward spread across seeds: what GRPO can actually learn from.

    Group-relative advantage is invariant to an affine rescale of the reward, so the
    absolute floor cannot change a gradient. A task whose samples all score alike can.
    """
    by_task: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_task[record["task_id"]].append(record)
    repeated = {task: rows for task, rows in by_task.items() if len(rows) > 1}
    if not repeated:
        return {"tasks_with_repeats": 0}
    dense_sd = [statistics.pstdev([row["dense"] for row in rows]) for rows in repeated.values()]
    strict_mixed = sum(1 for rows in repeated.values() if 0 < sum(row["strict"] for row in rows) < len(rows))
    return {
        "tasks_with_repeats": len(repeated),
        "mean_within_task_dense_sd": round(statistics.fmean(dense_sd), 6),
        "zero_spread_tasks": sum(1 for value in dense_sd if value < 1e-9),
        "zero_spread_share": round(sum(1 for value in dense_sd if value < 1e-9) / len(dense_sd), 6),
        "strict_mixed_outcome_tasks": strict_mixed,
        "strict_mixed_outcome_share": round(strict_mixed / len(repeated), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="directory holding tasks.jsonl")
    parser.add_argument("--split", default="eval", help="split to score, 'all', or a comma-separated list")
    parser.add_argument("--family", default=None, help="restrict to one family")
    parser.add_argument("--base_url", required=True, help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="score only the first N tasks of the split")
    parser.add_argument(
        "--measured_only", action="store_true", help="keep only tasks the catalog published a pass rate for"
    )
    parser.add_argument("--progress", type=Path, default=None, help="write {done,total} here as work completes")
    parser.add_argument("--out", type=Path, default=None, help="where to write the full result")
    parser.add_argument("--trajectories", type=Path, default=None, help="write every sampled answer here as JSONL")
    args = parser.parse_args()

    tasks = [json.loads(line) for line in (args.dataset / "tasks.jsonl").read_text().splitlines() if line.strip()]
    if args.split != "all":
        wanted = {name.strip() for name in args.split.split(",") if name.strip()}
        tasks = [task for task in tasks if task["split"] in wanted]
    if args.family:
        tasks = [task for task in tasks if task["family"] == args.family]
    if args.measured_only:
        tasks = [task for task in tasks if task.get("shipped_pass_rate") is not None]
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit(f"no tasks for split={args.split!r} family={args.family!r}")

    jobs = [(task, seed) for seed in range(args.seeds) for task in tasks]

    def run(job: tuple[dict, int]) -> dict:
        task, seed = job
        expected = json.loads(task["answer"])
        text, tokens, finish = _complete(args, task["prompt"], seed)
        score = score_answer(expected, text, task["family"])
        blind = score_answer(expected, degenerate_answer(task["family"]), task["family"])
        majority = score_answer(expected, majority_answer(expected, task["family"]), task["family"])
        return {
            "task_id": task["task_id"],
            "family": task["family"],
            "split": task["split"],
            "seed": seed,
            "strict": score.strict,
            "dense": score.dense,
            "parsed": score.parsed,
            "completion_tokens": tokens,
            "finish_reason": finish,
            "floor_strict_blind": blind.strict,
            "floor_dense_blind": blind.dense,
            "floor_strict_majority": majority.strict,
            "floor_dense_majority": majority.dense,
            "answer": text,
        }

    counted = {"done": 0, "total": len(jobs)}

    def note_progress() -> None:
        if args.progress:
            args.progress.parent.mkdir(parents=True, exist_ok=True)
            args.progress.write_text(json.dumps(counted))

    note_progress()
    records = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for record in pool.map(run, jobs):
            records.append(record)
            counted["done"] += 1
            note_progress()

    failed = [
        record
        for record in records
        if record["finish_reason"] and record["finish_reason"].startswith("request failed")
    ]
    if len(failed) == len(records):
        raise SystemExit(f"every request failed; first error: {failed[0]['finish_reason']}")

    result = {
        "model": args.model,
        "split": args.split,
        "family": args.family or "all",
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seeds": args.seeds,
        "tasks": len(tasks),
        "samples": len(records),
        "request_failures": len(failed),
        "per_seed": {
            str(seed): _aggregate([record for record in records if record["seed"] == seed])
            for seed in range(args.seeds)
        },
        "pooled": _aggregate(records),
        "reward_spread": _spread(records),
        "calibration": _calibration(
            records,
            {
                task["task_id"]: task["shipped_pass_rate"]
                for task in tasks
                if task.get("shipped_pass_rate") is not None
            },
        ),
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
