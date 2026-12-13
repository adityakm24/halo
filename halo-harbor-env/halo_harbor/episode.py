"""Halo-independent episode runner: one task attempt in one sandbox.

Used by the standalone agent loop (screening/eval) and by the Halo adapter.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .grader import GradeResult, grade_task
from .profiles import HarnessProfile, get_profile
from .sandbox import Sandbox, SandboxSpec, make_sandbox
from .task import HarborTask
from .tools import ToolExecutor, ToolResult


@dataclass
class EpisodeConfig:
    profile: str = "generic"
    backend: str = "modal"  # modal | docker | local
    backend_options: dict[str, Any] = field(default_factory=dict)
    bash_timeout: float = 120.0
    max_output_chars: int = 16_000
    episode_timeout_sec: float = 1800.0  # wall-clock budget for the agent phase
    respect_task_agent_timeout: bool = True  # use min(task agent timeout, episode_timeout_sec)
    force_network: str | None = None  # override task network ("none"/"public")


class HarborEpisode:
    def __init__(self, task: HarborTask, config: EpisodeConfig | None = None,
                 profile: HarnessProfile | None = None):
        self.task = task
        self.cfg = config or EpisodeConfig()
        self.profile = profile or get_profile(self.cfg.profile)
        self.sandbox: Sandbox | None = None
        self.executor: ToolExecutor | None = None
        self.started_at: float | None = None
        self.tool_calls = 0
        self.tool_errors = 0
        self.tool_counts: Counter[str] = Counter()
        self.infra_error: str | None = None
        self.grade: GradeResult | None = None
        self.workdir: str | None = task.workdir

    # -------------------------------------------------------------- lifecycle
    def _spec(self) -> SandboxSpec:
        t = self.task
        return SandboxSpec(image=t.docker_image or "", workdir=t.workdir, cpus=t.cpus, memory_mb=t.memory_mb,
                           network=self.cfg.force_network or t.network, allowed_hosts=t.allowed_hosts, env=t.env)

    def _factory(self, spec: SandboxSpec) -> Sandbox:
        return make_sandbox(self.cfg.backend, spec, **self.cfg.backend_options)

    def start(self) -> None:
        ok, why = self.task.runnable()
        if not ok:
            raise ValueError(f"task {self.task.task_id} not runnable: {why}")
        self.sandbox = self._factory(self._spec())
        self.sandbox.start()
        self.workdir = self.task.workdir
        if not self.workdir:  # use the image's WORKDIR (e.g. /testbed for SWE-smith images)
            res = self.sandbox.exec("pwd", timeout=30)
            self.workdir = res.stdout.strip() or "/"
            self.sandbox.spec.workdir = self.workdir
        self.executor = ToolExecutor(self.sandbox, self.workdir, self.cfg.bash_timeout,
                                     self.cfg.max_output_chars, env=self.task.env)
        self.started_at = time.time()

    @property
    def budget_sec(self) -> float:
        b = self.cfg.episode_timeout_sec
        if self.cfg.respect_task_agent_timeout and self.task.agent_timeout_sec:
            b = min(b, self.task.agent_timeout_sec)
        return b

    def time_left(self) -> float:
        if self.started_at is None:
            return self.budget_sec
        return self.budget_sec - (time.time() - self.started_at)

    @property
    def system_prompt(self) -> str:
        return self.profile.render_system_prompt(self.workdir)

    @property
    def user_prompt(self) -> str:
        return self.task.instruction

    def openai_tools(self) -> list[dict[str, Any]]:
        return self.profile.openai_tools()

    # ----------------------------------------------------------------- tools
    def run_tool_call(self, name: str, arguments: str | dict | None) -> tuple[str, ToolResult]:
        assert self.executor is not None, "episode not started"
        self.tool_calls += 1
        self.tool_counts[name] += 1
        result = self.profile.dispatch(self.executor, name, arguments)
        if result.is_error:
            self.tool_errors += 1
        if result.infra_error:
            self.infra_error = result.content
        return self.profile.format_observation(result), result

    # ----------------------------------------------------------------- grade
    def finish(self) -> GradeResult:
        if self.grade is not None:
            return self.grade
        if self.infra_error:
            self.grade = GradeResult(None, error=f"infra error during episode: {self.infra_error}")
        else:
            assert self.sandbox is not None
            self.grade = grade_task(self.task, self.sandbox, self._factory)
        return self.grade

    def metrics(self) -> dict[str, Any]:
        return {
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "tool_counts": dict(self.tool_counts),
            "agent_wall_sec": (time.time() - self.started_at) if self.started_at else 0.0,
        }

    def close(self) -> None:
        if self.sandbox is not None:
            self.sandbox.close()
            self.sandbox = None
