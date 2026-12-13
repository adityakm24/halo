"""Run k attempts per task with a served model (baseline eval / difficulty screening).

    python scripts/run_agent.py --tasks-root data/ultraterminal --dataset data/ultraterminal/halo/train.jsonl \
        --base-url http://localhost:8000/v1 --model google/gemma-4-26B-A4B-it --profile generic \
        --attempts 4 --concurrency 16 --backend modal --out data/screening/gemma4_base_k4.jsonl

Writes one JSON line per attempt (trajectory included). Summarise with screen_summary.py.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from halo_harbor.agent_loop import ModelConfig, dumps, run_episode
from halo_harbor.episode import EpisodeConfig
from halo_harbor.task import HarborTask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-root", required=True)
    ap.add_argument("--dataset", required=True, help="jsonl with task_id/task_path")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=None, help="defaults to $OPENROUTER_API_KEY for openrouter URLs, else EMPTY")
    ap.add_argument("--profile", default="generic")
    ap.add_argument("--backend", default="modal")
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--episode-timeout", type=float, default=1200.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-messages", action="store_true", help="drop trajectories from output")
    ap.add_argument("--reasoning-effort", default=None,
                    help="sent as the top-level reasoning_effort field (Halo's gemma4-reasoning-effort template)")
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="per-turn reasoning cap, sent as vLLM's thinking_token_budget (needs a reasoning parser)")
    ap.add_argument("--no-grade-on-timeout", action="store_true", help="old behaviour: time-out = reward 0, ungraded")
    ap.add_argument("--abort-infra-frac", type=float, default=0.2,
                    help="stop early if more than this share of the first --abort-after attempts are infra failures")
    ap.add_argument("--abort-after", type=int, default=30)
    ap.add_argument("--resume", action="store_true", help="skip (task, attempt) pairs already valid in --out")
    ap.add_argument("--deadline-min", type=float, default=None,
                    help="stop starting new attempts after this many minutes (protects GPU credit)")
    args = ap.parse_args()

    import os
    if args.api_key is None:
        args.api_key = os.environ.get("OPENROUTER_API_KEY", "EMPTY") if "openrouter" in args.base_url else "EMPTY"
    rows = [json.loads(l) for l in open(args.dataset)][: args.limit]
    extra = {}
    if args.reasoning_effort:
        extra["reasoning_effort"] = args.reasoning_effort
    if args.thinking_budget:
        extra["thinking_token_budget"] = args.thinking_budget
    extra = extra or None
    model = ModelConfig(base_url=args.base_url, model=args.model, api_key=args.api_key,
                        temperature=args.temperature, max_tokens=args.max_tokens, max_turns=args.max_turns,
                        extra_body=extra, grade_on_timeout=not args.no_grade_on_timeout)
    cfg = EpisodeConfig(profile=args.profile, backend=args.backend, episode_timeout_sec=args.episode_timeout)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    done: set[tuple[str, int]] = set()
    if args.resume and Path(args.out).is_file():
        for line in open(args.out):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("valid"):
                done.add((r["task_id"], int(r.get("attempt", 0))))
        print(f"resume: {len(done)} valid attempts already in {args.out}", flush=True)
    import time
    t_end = time.time() + args.deadline_min * 60 if args.deadline_min else None

    state = {"done": 0, "infra": 0, "abort": False}

    def job(row: dict, attempt: int) -> dict | None:
        if t_end and time.time() > t_end:
            return None  # deadline passed: skip without starting a sandbox
        if state["abort"]:
            return None  # sandbox provider looks broken: do not start more attempts
        task = HarborTask.load(Path(args.tasks_root) / row["task_path"], task_id=row["task_id"])
        rec = run_episode(task, model, cfg)
        rec["attempt"] = attempt
        if args.no_messages:
            rec.pop("messages", None)
        return rec

    with ThreadPoolExecutor(args.concurrency) as pool, open(args.out, "a") as fh:
        # attempt-major order: every task gets attempt 0 before any task gets attempt 1, so a deadline
        # cut leaves a balanced set (each task has the same number of attempts, give or take one)
        pairs = [(r, a) for a in range(args.attempts) for r in rows if (r["task_id"], a) not in done]
        print(f"attempts to run: {len(pairs)}", flush=True)
        futs = [pool.submit(job, r, a) for r, a in pairs]
        skipped = 0
        for f in as_completed(futs):
            try:
                rec = f.result()
            except Exception as e:  # never lose the whole run to one bad attempt
                print(f"attempt crashed: {type(e).__name__}: {e}", flush=True)
                continue
            if rec is None:
                skipped += 1
                continue
            state["done"] += 1
            state["infra"] += rec.get("stop_reason") in ("infra_error", "exception")
            if (not state["abort"] and state["done"] >= args.abort_after
                    and state["infra"] / state["done"] > args.abort_infra_frac):
                state["abort"] = True
                print(f"ABORT: {state['infra']}/{state['done']} attempts failed on infrastructure "
                      f"(> {args.abort_infra_frac:.0%}); not starting more attempts", flush=True)
            fh.write(dumps(rec) + "\n")
            fh.flush()
            print(rec["task_id"], rec["attempt"], rec.get("reward"), rec["stop_reason"], rec.get("tool_calls"),
                  flush=True)
        if skipped:
            why = "infra-failure abort" if state["abort"] else "deadline reached"
            print(f"{why}: {skipped} attempts not started (rerun with --resume to finish)", flush=True)
        if state["abort"]:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
