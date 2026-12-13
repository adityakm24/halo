"""Check that per-episode Modal Sandboxes work for our Harbor environment.

    python scripts/modal_smoke.py                       # built-in fixture task
    python scripts/modal_smoke.py data/ultraterminal/tasks/<task_id> [more task dirs...]

For each task: oracle (reference solution) must score 1, no-op must score < oracle.
Prints timings (sandbox start = image pull + boot), which we need for sizing training.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from halo_harbor.episode import EpisodeConfig, HarborEpisode
from halo_harbor.grader import run_solution
from halo_harbor.task import HarborTask

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "hello-task"


def attempt(task: HarborTask, with_solution: bool) -> tuple[float | None, float, float, str | None]:
    ep = HarborEpisode(task, EpisodeConfig(backend="modal"))
    t0 = time.time()
    try:
        ep.start()
        t_start = time.time() - t0
        if with_solution:
            run_solution(task, ep.sandbox)
        g = ep.finish()
        return g.reward, t_start, time.time() - t0, g.error
    finally:
        ep.close()


def main() -> int:
    dirs = [Path(p) for p in sys.argv[1:]] or [FIXTURE]
    bad = 0
    for d in dirs:
        task = HarborTask.load(d)
        ok, why = task.runnable()
        if not ok:
            print(f"SKIP {task.task_id}: {why}")
            continue
        print(f"\n{task.task_id}  image={task.docker_image}  workdir={task.workdir}  verifier={task.verifier.mode}")
        o = attempt(task, True)
        n = attempt(task, False)
        print(f"  oracle reward={o[0]}  sandbox_start={o[1]:.1f}s  total={o[2]:.1f}s  err={o[3]}")
        print(f"  no-op  reward={n[0]}  sandbox_start={n[1]:.1f}s  total={n[2]:.1f}s  err={n[3]}")
        passed = o[0] is not None and n[0] is not None and o[0] >= 1.0 and n[0] < o[0]
        print("  PASS" if passed else "  FAIL")
        bad += not passed
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
