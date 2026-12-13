"""Serves the measurement wall from Modal, beside the data it reports.

    modal deploy ft_cyber_auth/dashboard.py

The page and its data come from one origin, so it polls its own endpoints for the
running job and for every finished run. Read-only: it starts nothing and writes nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "ft-cyber-auth-wall"
PROGRESS_DICT = "ft-cyber-auth-progress"
RESULTS_VOLUME = "ft-cyber-auth-results"
CACHE_VOLUME = "ft-cyber-auth-cache"
PAGE = Path(__file__).parent / "wall.html"
PREDICTION_JOBS = ("cedar_probe-8192", "heldout-8192", "eval-8192")
PREDICTIONS_PER_JOB = 5
TRACE_POINTS = 120

#: Published figures on this task, with no model of ours in them.
PUBLISHED = [
    {
        "label": "Inkling 2 Mini",
        "kind": "published",
        "scope": "all 1,000 tasks",
        "n": 1000,
        "strict": 0.433,
        "note": "8,192-token cap. The only clean single-budget published comparator.",
    },
    {
        "label": "Qwen3.8-27B",
        "kind": "published",
        "scope": "113 measured Cedar tasks",
        "n": 113,
        "strict": 0.1482,
        "note": "8 attempts per task, from the shipped difficulty measurement.",
    },
    {
        "label": "Majority class at shape",
        "kind": "floor",
        "scope": "all 1,000 tasks",
        "n": 1000,
        "strict": 0.135,
        "note": "No model. Answer the majority label at the right answer shape.",
    },
    {
        "label": "Blind constant",
        "kind": "floor",
        "scope": "all 1,000 tasks",
        "n": 1000,
        "strict": 0.090,
        "note": "No model. One fixed answer per family.",
    },
]
#: What each phase of the measurement was for, keyed by the prefix of its run id.
RUN_NOTES = {
    "all-": (
        "The base measurement. Every split at 8k, 16k and 32k, plus the spread pass that decides whether "
        "GRPO has a gradient to learn from. The headline pools the two OpenFGA halves, both held out of training."
    ),
    "budget-": (
        "The token-cap sweep. Cedar from 128 to 1,024 tokens, OpenFGA at 16 and 32, to measure how much of "
        "the model's output is slack rather than answer."
    ),
    "screen-": (
        "Screening the training split: eight samples per task at the config's own temperature, to find which "
        "tasks disagree with themselves and so carry a gradient."
    ),
    "calibration-20261202-222416": (
        "A misfire, kept for the record. The model name was set in a shell variable the container never saw, "
        "so this served Qwen3-4B rather than the Qwen3.8-27B it was meant to measure. It still stands as the "
        "4B's score on the 113 Cedar tasks the dataset published: 3.3% against the 27B's 14.8%."
    ),
    "calibration-": (
        "The control arm: the model the dataset itself measured, on the 113 Cedar tasks it published, at the "
        "same eight attempts. It says whether this harness reproduces someone else's number."
    ),
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]==0.115.12")
    .add_local_file(str(PAGE), remote_path="/root/wall.html")
)
app = modal.App(APP_NAME)
progress = modal.Dict.from_name(PROGRESS_DICT, create_if_missing=True)
results = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)
cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)


def _note_for(run_id: str) -> str:
    for prefix, note in RUN_NOTES.items():
        if run_id.startswith(prefix):
            return note
    return ""


def _shape_run(raw: dict) -> dict:
    """One stored result as the page wants it: jobs, a thinned GPU trace, and what the run was for."""
    jobs = []
    for name, score in raw.get("scores", {}).items():
        pooled = score["pooled"]["all"]
        strict = pooled.get("strict", pooled.get("accuracy", 0.0))
        dense = pooled.get("dense", strict)
        spread = score.get("reward_spread") or {}
        jobs.append(
            {
                "name": name,
                "split": score.get("split", name),
                "max_tokens": score.get("max_tokens", 0),
                "seeds": score.get("seeds", 1),
                "temperature": score.get("temperature", 0.0),
                "n": pooled.get("n", 0),
                "strict": strict,
                "dense": dense,
                "parsed": pooled.get("parsed", pooled.get("answered", 1.0)),
                "tokens": pooled.get("mean_completion_tokens", 0.0),
                "median_tokens": pooled.get("median_completion_tokens", pooled.get("mean_completion_tokens", 0.0)),
                "truncated": pooled.get("truncated", 0.0),
                "floor_majority": pooled.get("floor_strict_majority", pooled.get("majority_label_floor", 0.0)),
                "floor_blind": pooled.get("floor_strict_blind", pooled.get("majority_label_floor", 0.0)),
                "families": {
                    family: {
                        "n": value.get("n", 0),
                        "strict": value.get("strict", value.get("accuracy", 0.0)),
                        "dense": value.get("dense", value.get("accuracy", 0.0)),
                        "tokens": value.get("mean_completion_tokens", 0.0),
                        "floor_majority": value.get("floor_strict_majority", value.get("majority_label_floor", 0.0)),
                    }
                    for family, value in score["pooled"].items()
                    if family != "all"
                },
                "zero_spread": spread.get("zero_spread_share"),
                "mixed": spread.get("strict_mixed_outcome_share"),
                "spread_sd": spread.get("mean_within_task_dense_sd"),
                "calibration": score.get("calibration"),
            }
        )
    samples = raw.get("gpu_samples") or []
    step = max(1, len(samples) // TRACE_POINTS)
    first = samples[0]["at"] if samples else 0
    host = raw.get("host", {})
    return {
        "run_id": raw["run_id"],
        "model": raw["model"],
        "device": host.get("device") or host.get("gpu") or host.get("gpu_requested"),
        "vllm": host.get("vllm_version"),
        "server_ready": raw.get("server_ready_seconds"),
        "note": _note_for(raw["run_id"]),
        "jobs": jobs,
        "trace": [
            {
                "t": round(point["at"] - first, 1),
                "u": point.get("utilization_percent"),
                "m": point.get("memory_used_mib"),
                "w": point.get("power_watts"),
                "c": point.get("temperature_c"),
            }
            for point in samples[::step]
        ],
        "elapsed": round(samples[-1]["at"] - first, 1) if len(samples) > 1 else 0,
        "dataset_report": raw.get("dataset_report"),
    }


def _predictions(root: Path, answers: dict[str, str]) -> list[dict]:
    """A spread of hits and misses with the key beside them, read from the stored trajectories."""
    out: list[dict] = []
    for job in PREDICTION_JOBS:
        path = root / "trajectories" / f"{job}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        wrong = [row for row in rows if not round(row["strict"])]
        right = [row for row in rows if round(row["strict"])]
        seen: set[str] = set()
        for row in wrong[:3] + right[:2]:
            if row["task_id"] in seen or len(out) >= PREDICTIONS_PER_JOB * len(PREDICTION_JOBS):
                continue
            seen.add(row["task_id"])
            out.append(
                {
                    "job": job,
                    "family": row["family"],
                    "task": row["task_id"][-12:],
                    "strict": row["strict"],
                    "dense": round(row["dense"], 4),
                    "tokens": row["completion_tokens"],
                    "expected": answers.get(row["task_id"], "")[:420],
                    "predicted": (row["answer"] or "")[:420],
                }
            )
    return out


def _preview(answers: dict[str, str], tasks: Path) -> list[dict]:
    """One task per family and split, plus the hardest the dataset measured, for the task browser."""
    if not tasks.exists():
        return []
    rows = [json.loads(line) for line in tasks.read_text().splitlines() if line.strip()]
    picked, seen = [], set()
    for family in ("cedar_authorization", "openfga-check", "openfga-list-objects"):
        for split in ("train", "eval", "heldout", "cedar_probe"):
            for row in rows:
                if row["family"] != family or row["split"] != split or (family, split) in seen:
                    continue
                seen.add((family, split))
                picked.append(row)
                break
    measured = sorted((r for r in rows if r["shipped_pass_rate"] is not None), key=lambda r: r["shipped_pass_rate"])
    picked += [r for r in measured[:9] if r["task_id"] not in {p["task_id"] for p in picked}]
    return [
        {
            "task": row["task_id"],
            "family": row["family"],
            "split": row["split"],
            "group": row["group_id"],
            "scenario": row["source_scenario"],
            "difficulty": row["difficulty"],
            "pass_rate": row["shipped_pass_rate"],
            "prompt": row["prompt"][:1800],
            "prompt_chars": len(row["prompt"]),
            "answer": row["answer"][:600],
            "trivial_strict": row["trivial_strict"],
        }
        for row in picked
    ]


@app.function(
    image=image,
    volumes={"/results": results, "/cache": cache},
    min_containers=0,
    # The page polls /api/status every 3 s for as long as a tab is open, which is
    # faster than the scaledown window, so viewers keep a container alive. Without
    # these two the fan-out is one container per in-flight request and unbounded.
    max_containers=2,
    timeout=120,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app(label=APP_NAME)
def wall():
    """The page and its two read-only endpoints, on one origin so the page can poll itself."""

    async def send_json(send, payload: dict | list, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"application/json"), (b"cache-control", b"no-store")],
            }
        )
        await send({"type": "http.response.body", "body": body})

    def payload() -> dict:
        results.reload()
        cache.reload()
        runs = {}
        for stored in sorted(Path("/results").glob("*.json")):
            try:
                runs[stored.stem] = _shape_run(json.loads(stored.read_text()))
            except (json.JSONDecodeError, KeyError, OSError):
                continue
        answers, corpus = {}, None
        tasks = Path("/cache/run/data/tasks.jsonl")
        if tasks.exists():
            for line in tasks.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    answers[row["task_id"]] = row["answer"]
        report = Path("/cache/run/data/report.json")
        if report.exists():
            corpus = json.loads(report.read_text())
        return {
            "runs": runs,
            "published": PUBLISHED,
            "corpus": corpus,
            "predictions": _predictions(Path("/cache/run"), answers),
            "preview": _preview(answers, tasks),
        }

    def document() -> bytes:
        """The page with this request's data already in it, so a fresh load is a fresh report."""
        fragment = Path("/root/wall.html").read_text()
        fragment = fragment.replace('<meta name="claude:viewport-fit-sides" content="cover">\n', "", 1)
        head, rest = fragment.split('<div class="head">', 1)
        data = json.dumps(payload(), separators=(",", ":")).replace("<", "\\u003c")
        rest = rest.replace("__DATA__", data, 1)
        return (
            '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            + head
            + '</head>\n<body>\n<div class="head">'
            + rest
            + "\n</body>\n</html>\n"
        ).encode()

    async def serve(scope, receive, send) -> None:
        path = scope.get("path", "/")
        if path.startswith("/api/status"):
            live = {}
            for slot in ("status", "screen"):
                try:
                    live[slot] = progress[slot]
                except KeyError:
                    continue
            await send_json(send, live)
            return
        if path.startswith("/api/runs"):
            await send_json(send, payload())
            return
        body = document()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/html; charset=utf-8"), (b"cache-control", b"no-store")],
            }
        )
        await send({"type": "http.response.body", "body": body})

    return serve
