"""Harbor verifier semantics.

* shared mode (default): after the agent finishes, upload ``tests/`` to ``/tests``
  in the agent's sandbox and run ``bash /tests/test.sh`` in the task workdir.
* separate mode: start a fresh verifier sandbox (dedicated verifier image with tests
  baked in, or a fresh copy of the agent image + uploaded tests), copy declared
  ``[artifacts]`` across, run the tests there.

The test script must write ``/logs/verifier/reward.json`` (preferred) or
``/logs/verifier/reward.txt``. Reference: docs.harborframework.com/tasks/verifier
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .sandbox import Sandbox, SandboxError, SandboxSpec
from .task import HarborTask

REWARD_JSON = "/logs/verifier/reward.json"
REWARD_TXT = "/logs/verifier/reward.txt"


@dataclass
class GradeResult:
    reward: float | None  # None = could not grade (infra) -> episode invalid
    metrics: dict[str, float] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    error: str | None = None
    duration_sec: float = 0.0

    @property
    def valid(self) -> bool:
        return self.reward is not None


def parse_reward(json_bytes: bytes | None, txt_bytes: bytes | None) -> tuple[float | None, dict[str, float]]:
    """reward.json wins. Primary value: key ``reward`` if present, else the only
    value, else the mean of numeric values."""
    if json_bytes is not None:
        data = json.loads(json_bytes.decode("utf-8"))
        if isinstance(data, (int, float)):
            return float(data), {}
        metrics = {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
        if not metrics:
            return None, {}
        if "reward" in metrics:
            return metrics["reward"], metrics
        if len(metrics) == 1:
            return next(iter(metrics.values())), metrics
        return sum(metrics.values()) / len(metrics), metrics
    if txt_bytes is not None:
        text = txt_bytes.decode("utf-8").strip()
        if not text:
            return None, {}
        return float(text.split()[0]), {}
    return None, {}


def _run_tests(task: HarborTask, sb: Sandbox) -> GradeResult:
    t0 = time.time()
    sb.exec("mkdir -p /logs/verifier && rm -f /logs/verifier/reward.json /logs/verifier/reward.txt", timeout=60)
    res = sb.exec("bash /tests/test.sh", timeout=task.verifier.timeout_sec,
                  workdir=task.workdir, env=task.verifier.env)
    try:
        reward, metrics = parse_reward(sb.read_file(REWARD_JSON), sb.read_file(REWARD_TXT))
    except (ValueError, json.JSONDecodeError) as e:
        return GradeResult(None, {}, res.stdout[-4000:], res.stderr[-4000:], f"unparseable reward: {e}",
                           time.time() - t0)
    err = None
    if reward is None:
        err = "verifier timed out" if res.timed_out else "verifier wrote no reward file"
        diag = sb.exec("for f in /logs/verifier/*.json /logs/verifier/*.txt; do [ -f \"$f\" ] && "
                       "echo \"== $f\" && head -c 2000 \"$f\"; done; true", timeout=60)
        tail = (res.stdout[-1500:] + "\n" + res.stderr[-1500:]).strip()
        err += f" | test.sh exit={res.exit_code} | logs: {diag.stdout.strip()[:2000]} | output: {tail}"
    return GradeResult(reward, metrics, res.stdout[-4000:], res.stderr[-4000:], err, time.time() - t0)


def grade_task(task: HarborTask, agent_sandbox: Sandbox,
               sandbox_factory: Callable[[SandboxSpec], Sandbox] | None = None) -> GradeResult:
    """Grade the current state of ``agent_sandbox``. Never raises on infra faults;
    returns ``reward=None`` with ``error`` set instead."""
    try:
        if task.verifier.mode == "shared":
            agent_sandbox.upload_dir(task.tests_dir, "/tests")
            return _run_tests(task, agent_sandbox)

        if sandbox_factory is None:
            return GradeResult(None, error="separate verifier needs a sandbox_factory")
        image = task.verifier.docker_image or task.docker_image
        spec = SandboxSpec(image=image or "", workdir=task.workdir, network=task.verifier.network or task.network,
                           env=task.env)
        verifier_sb = sandbox_factory(spec)
        verifier_sb.start()
        try:
            if task.artifacts:
                verifier_sb.extract_tar(agent_sandbox.download_paths(task.artifacts))
            if not task.verifier.docker_image:
                verifier_sb.upload_dir(task.tests_dir, "/tests")
            return _run_tests(task, verifier_sb)
        finally:
            verifier_sb.close()
    except SandboxError as e:
        return GradeResult(None, error=f"sandbox error during grading: {e}")


def run_solution(task: HarborTask, sb: Sandbox, timeout: float = 1800.0) -> Any:
    """Upload ``solution/`` to ``/solution`` and run ``solve.sh`` (oracle control)."""
    sb.upload_dir(task.solution_dir, "/solution")
    return sb.exec("bash /solution/solve.sh", timeout=timeout, workdir=task.workdir, env=task.env)
