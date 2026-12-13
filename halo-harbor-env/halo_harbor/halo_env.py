"""Halo 1.3.0 adapter: ``environment_type: harbor``.

Importable only inside the Halo image. Written against the Halo source on the ``competition`` branch
(``halo/environments/{environment_base,protocols/native_tool_use,tasks/coding/swe}.py``) and modelled on the
built-in ``swe`` environment:

* subclass :class:`AsyncNativeToolUseEnvironment`, so Halo's own tool-call parsing, per-turn call cap, unproductive-turn
  nudges (empty / length-cut turns), tool accounting and tool-result messages are used unchanged;
* each episode owns one :class:`~halo_harbor.episode.HarborEpisode` (one sandbox from the task's ``docker_image``),
  bound to the tool handlers through a ``ContextVar`` so one env instance serves concurrent rollouts;
* the Harbor verifier runs (off the event loop) when the episode ends: on a final text answer, at ``max_turns``, or
  when the agent's time budget runs out; ``_grade_episode`` only reads the cached reward.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    SANDBOX_FAULT_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from .episode import EpisodeConfig, HarborEpisode
from .profiles import HarnessProfile, get_profile
from .task import HarborTask

logger = logging.getLogger(__name__)

_ACTIVE_EPISODE: ContextVar[HarborEpisode | None] = ContextVar("harbor_active_episode", default=None)
_KEY = "harbor_key"  # trajectory.info key -> episode registry (info stays picklable: no sandbox objects in it)
_keys = itertools.count()


def _tool_registry(profile: HarnessProfile) -> NativeToolRegistry:
    """One Halo NativeTool per profile binding; the handler dispatches to the active episode's sandbox."""
    registry = NativeToolRegistry()
    for binding in profile.tools:
        props = binding.parameters.get("properties", {})
        required = set(binding.parameters.get("required", []))
        params = [
            ToolParameter(name=n, type=spec.get("type"), description=spec.get("description", n), required=n in required)
            for n, spec in props.items()
        ]

        def make_handler(tool_name: str):
            async def handler(**kwargs: Any) -> str:
                ep = _ACTIVE_EPISODE.get()
                if ep is None or ep.executor is None:
                    raise SandboxInfraError("no live sandbox for this episode")
                obs, result = await asyncio.to_thread(ep.run_tool_call, tool_name, kwargs)
                if result.infra_error:
                    raise SandboxInfraError(result.content)
                return obs  # agent-side errors (bad path, non-unique edit, non-zero exit) are observations

            return handler

        registry.register(NativeTool(name=binding.name, description=binding.description, parameters=params,
                                     async_handler=make_handler(binding.name),
                                     input_schema=binding.parameters))
    return registry


class HarborEnvironment(AsyncNativeToolUseEnvironment):
    """Graded by the task's Harbor verifier (``tests/test.sh`` -> ``/logs/verifier/reward.{json,txt}``)."""

    DEFAULT_MAX_TURNS = 30
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0  # a tool call never pays by itself
    DEFAULT_TOOL_ERROR_PENALTY = 0.02
    SHAPING_COMPONENTS = ("efficiency", "length")

    def __init__(
        self,
        profile: str = "generic",
        sandbox_backend: str = "modal",
        sandbox_options: dict[str, Any] | None = None,
        tasks_root: str | None = None,
        bash_timeout: float = 120.0,
        max_tool_output_chars: int = 16_000,
        episode_timeout_sec: float = 1200.0,
        efficiency_weight: float = 0.1,
        efficiency_tool_budget: int = 30,
        length_weight: float = 0.2,
        length_token_budget: int = 65_536,
        grade_truncated: bool = True,
        grade_on_timeout: bool = True,
        length_on_solved_only: bool = False,
        **kwargs: Any,
    ):
        self.profile = get_profile(profile)
        self.ep_cfg = EpisodeConfig(profile=profile, backend=sandbox_backend,
                                    backend_options=dict(sandbox_options or {}), bash_timeout=bash_timeout,
                                    max_output_chars=max_tool_output_chars, episode_timeout_sec=episode_timeout_sec)
        self.tasks_root = Path(tasks_root or os.environ.get("HARBOR_TASKS_ROOT", "."))
        self.efficiency_weight = efficiency_weight
        self.efficiency_tool_budget = efficiency_tool_budget
        self.length_weight = length_weight
        self.length_token_budget = length_token_budget
        self.grade_truncated = grade_truncated
        self.grade_on_timeout = grade_on_timeout
        # With per-group advantage scaling, a length penalty inside an all-fail group would reward quitting early.
        self.length_on_solved_only = length_on_solved_only
        self._harbor_eps: dict[str, HarborEpisode] = {}
        # system_prompt=None: each episode sets its own (it names the task's working directory).
        super().__init__(tool_registry=_tool_registry(self.profile), system_prompt=None, **kwargs)

    # ------------------------------------------------------------------ episodes
    def _new_episode(self, context: dict[str, Any] | None) -> tuple[str, HarborEpisode]:
        ctx = context or {}
        task_path = ctx.get("task_path")
        if not task_path:
            raise ValueError("harbor rows need a 'task_path' column: list it in context_fields")
        path = Path(task_path)
        if not path.is_absolute():
            path = self.tasks_root / path
        task = HarborTask.load(path, task_id=ctx.get("task_id"))
        key = f"h{next(_keys)}"
        ep = HarborEpisode(task, self.ep_cfg, profile=self.profile)
        self._harbor_eps[key] = ep
        return key, ep

    def _trajectory_for(self, key: str, ep: HarborEpisode, prompt: Any, context: dict[str, Any] | None,
                        start_error: Exception | None) -> Trajectory:
        info = initial_tool_counters(self.tool_budgets)
        info.update({_KEY: key, "harbor_task_id": ep.task.task_id})
        traj = self._init_trajectory(ep.task.instruction, context, system_prompt=ep.system_prompt, extra_info=info)
        if start_error is not None:  # the first tool call raises SandboxInfraError -> Halo books an infra fault
            traj.info["harbor_start_error"] = f"{type(start_error).__name__}: {start_error}"
            logger.warning("harbor sandbox start failed for %s: %s", ep.task.task_id, start_error)
        return traj

    def _reset_single(self, prompt, context=None) -> Trajectory:
        key, ep = self._new_episode(context)
        err = None
        try:
            ep.start()
        except Exception as e:  # noqa: BLE001
            err = e
        return self._trajectory_for(key, ep, prompt, context, err)

    async def _reset_single_async(self, prompt, context=None) -> Trajectory:
        key, ep = self._new_episode(context)
        err = None
        try:
            await asyncio.to_thread(ep.start)
        except Exception as e:  # noqa: BLE001
            err = e
        return self._trajectory_for(key, ep, prompt, context, err)

    def _episode_of(self, trajectory: Trajectory) -> HarborEpisode | None:
        return self._harbor_eps.get(trajectory.info.get(_KEY, ""))

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            token = _ACTIVE_EPISODE.set(self._episode_of(trajectory))
            try:
                yield
            finally:
                _ACTIVE_EPISODE.reset(token)

    # ---------------------------------------------------------------------- step
    async def _step_single_async(self, trajectory, action, context=None) -> StepOutcome:
        outcome = await super()._step_single_async(trajectory, action, context)
        ep = self._episode_of(trajectory)
        if ep is None or SANDBOX_FAULT_KEY in trajectory.info:
            return outcome
        if not outcome.done and ep.time_left() <= 0:  # agent time budget spent: end the episode here
            trajectory.info["harbor_time_budget_exceeded"] = True
            if self.grade_on_timeout:  # run the tests anyway: a timed-out fix can be correct
                await asyncio.to_thread(self._grade_into, trajectory, ep)
            else:
                trajectory.info["harbor_reward"] = 0.0
                trajectory.info["harbor_metrics"] = ep.metrics()
            return StepOutcome(trajectory=trajectory, reward=outcome.reward, done=True, truncated=True,
                               info=outcome.info)
        # Grade now, off the event loop, if this step ends the episode (answer, or the max_turns cut that
        # _finalize_step applies right after this returns).
        if outcome.done or trajectory.num_turns >= self.max_turns:
            await asyncio.to_thread(self._grade_into, trajectory, ep)
        return outcome

    def _grade_into(self, trajectory: Trajectory, ep: HarborEpisode) -> None:
        if "harbor_reward" in trajectory.info:
            return
        g = ep.finish()
        trajectory.info["harbor_reward"] = g.reward
        trajectory.info["harbor_grade_error"] = g.error
        trajectory.info["harbor_grade_seconds"] = round(g.duration_sec, 1)
        trajectory.info["harbor_metrics"] = ep.metrics()

    # --------------------------------------------------------------------- grade
    def _harbor_invalid(self, trajectory: Trajectory, reason: str) -> EpisodeGrade:
        """Halo's invalid grade, plus one log line naming the task, so a dropped group can be traced."""
        ep = self._episode_of(trajectory)
        task_id = getattr(getattr(ep, "task", None), "task_id", None) or trajectory.info.get(_KEY, "?")
        logger.warning("harbor: invalid episode task=%s reason=%s", task_id, reason[-1500:].replace("\n", " | "))
        return self._invalid_grade(trajectory, reason)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if self.objective_term is None or SANDBOX_FAULT_KEY in trajectory.info:
            return EpisodeGrade(0.0)
        if not trajectory.info.get(COMPLETED_KEY) and not self.grade_truncated:
            return EpisodeGrade(0.0)
        if "harbor_reward" not in trajectory.info:  # e.g. the driver truncated the episode: grade here (blocking)
            ep = self._episode_of(trajectory)
            if ep is None or ep.sandbox is None:
                return self._harbor_invalid(trajectory, "harbor episode has no sandbox to grade")
            self._grade_into(trajectory, ep)
        reward = trajectory.info.get("harbor_reward")
        if reward is None:  # verifier infra failure: leave the GRPO group baseline instead of scoring 0
            return self._harbor_invalid(trajectory, f"harbor verifier: {trajectory.info.get('harbor_grade_error')}")
        objective = float(max(0.0, min(1.0, reward)))
        calls = int(trajectory.info.get("harbor_metrics", {}).get("tool_calls", 0))
        efficiency = 0.0
        if objective >= 1.0:
            efficiency = self.efficiency_weight * max(0.0, min(1.0, 1 - calls / self.efficiency_tool_budget))
        tokens = sum(len(m.token_ids or []) for m in trajectory.messages if m.role == "assistant")
        length = -self.length_weight * min(1.0, tokens / self.length_token_budget) if self.length_weight else 0.0
        if self.length_on_solved_only and objective < 1.0:
            length = 0.0
        return EpisodeGrade(objective, shaping={"efficiency": efficiency, "length": length})

    # ------------------------------------------------------------------- metrics
    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        out = dict(super().rollout_metrics(trajectory))
        m = trajectory.info.get("harbor_metrics", {})
        reward = trajectory.info.get("harbor_reward")
        if reward is not None:
            out[SOLVE_RATE_KEY] = 1.0 if reward >= 1.0 else 0.0
        out["harbor/tool_errors"] = float(m.get("tool_errors", 0))
        out["harbor/agent_wall_sec"] = float(m.get("agent_wall_sec", 0.0))
        out["harbor/grade_sec"] = float(trajectory.info.get("harbor_grade_seconds", 0.0))
        out["harbor/time_budget_exceeded"] = float(bool(trajectory.info.get("harbor_time_budget_exceeded")))
        out["harbor/sandbox_start_failed"] = float("harbor_start_error" in trajectory.info)
        return out

    # ------------------------------------------------------------------- cleanup
    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)  # cleanup() calls this before dropping the trajectory
        if trajectory is None:
            return
        ep = self._harbor_eps.pop(trajectory.info.get(_KEY, ""), None)
        if ep is None:
            return
        try:  # inside Halo's actor loop: terminate the sandbox off the event loop (Modal's call blocks)
            asyncio.get_running_loop().run_in_executor(None, ep.close)
        except RuntimeError:  # no running loop (sync driver / tests)
            ep.close()

    def close(self) -> None:
        for ep in self._harbor_eps.values():
            ep.close()
        self._harbor_eps.clear()
        super().close()
