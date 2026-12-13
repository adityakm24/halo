"""Grader controls per task (our version of `openenv validate`'s semantic checks):

  oracle : run solution/solve.sh, grade  -> expect reward == 1 (max)
  noop   : grade an untouched sandbox     -> expect reward  < oracle
  replay : (--replay) oracle again        -> expect the same reward

    python scripts/validate_tasks.py --tasks-root data/ultraterminal --manifest data/ultraterminal/manifest.jsonl \
        --backend modal --concurrency 8 --out data/validation.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from halo_harbor.episode import EpisodeConfig, HarborEpisode
from halo_harbor.grader import run_solution
from halo_harbor.task import HarborTask


def _one(task: HarborTask, cfg: EpisodeConfig, with_solution: bool, errors: list) -> float | None:
    ep = HarborEpisode(task, cfg)
    try:
        ep.start()
        if with_solution:
            assert ep.sandbox is not None
            sol = run_solution(task, ep.sandbox)
            if not sol.ok:
                errors.append(f"solve.sh exit={sol.exit_code}: {(sol.stdout + sol.stderr)[-800:]}")
        g = ep.finish()
        if g.error:
            errors.append(("oracle: " if with_solution else "noop: ") + g.error)
        elif with_solution and g.reward is not None and g.reward < 1.0:  # why did the reference solution fail?
            errors.append(f"oracle graded {g.reward}: test.sh output: {(g.stdout + g.stderr)[-1200:]}")
        return g.reward
    finally:
        ep.close()


def validate(task_dir: Path, cfg: EpisodeConfig, replay: bool) -> dict:
    rec: dict = {"task_id": task_dir.name}
    try:
        task = HarborTask.load(task_dir)
        ok, why = task.runnable()
        if not ok:
            return rec | {"status": "skip", "reason": why}
        errors: list = []
        t0 = time.time()
        rec["oracle"] = _one(task, cfg, True, errors)
        rec["noop"] = _one(task, cfg, False, errors)
        if replay:
            rec["replay"] = _one(task, cfg, True, errors)
        rec["errors"] = errors
        rec["seconds"] = round(time.time() - t0, 1)
        passed = (rec["oracle"] is not None and rec["noop"] is not None and rec["oracle"] >= 1.0
                  and rec["noop"] < rec["oracle"] and (not replay or rec.get("replay") == rec["oracle"]))
        rec["status"] = "pass" if passed else "fail"
    except Exception as e:  # noqa: BLE001
        rec |= {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-root", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--backend", default="modal")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--out", default="validation.jsonl")
    ap.add_argument("--reuse", nargs="*", default=[],
                    help="earlier validation jsonl files: tasks already checked there are copied, not re-run "
                         "(later files win, e.g. a recheck)")
    args = ap.parse_args()
    root = Path(args.tasks_root)
    if args.manifest:
        ids = [json.loads(l)["task_id"] for l in open(args.manifest)]
        dirs = [root / "tasks" / i for i in ids]
    else:
        dirs = sorted(p.parent for p in root.rglob("task.toml"))
    cfg = EpisodeConfig(backend=args.backend)
    known: dict[str, dict] = {}
    for path in args.reuse:
        if Path(path).is_file():
            for line in open(path):
                rec = json.loads(line)
                known[rec["task_id"]] = rec
    todo = [d for d in dirs if d.name not in known]
    print(f"{len(dirs)} tasks: {len(dirs) - len(todo)} reused from earlier runs, {len(todo)} to check", flush=True)
    with ThreadPoolExecutor(args.concurrency) as pool, open(args.out, "w") as fh:
        for d in dirs:
            if d.name in known:
                fh.write(json.dumps(known[d.name] | {"reused": True}) + "\n")
        futs = [pool.submit(validate, d, cfg, args.replay) for d in todo]
        for f in as_completed(futs):
            rec = f.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(rec["task_id"], rec["status"], rec.get("oracle"), rec.get("noop"), rec.get("seconds"),
                  rec.get("reason", ""), (rec.get("errors") or [""])[0][:600], flush=True)


if __name__ == "__main__":
    main()
