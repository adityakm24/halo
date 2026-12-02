"""The GRPO environment for the authorization tasks: one turn, no tools, dense grade.

The whole task is the prompt and the answer is one JSON object, so the episode ends
on the first turn that carries content. `_grade_episode` scores it with
`ft_cyber_auth.reward`, which also owns the shipped metric, so the training signal
and the eval can never drift apart.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ft_cyber_auth.reward import FAMILIES, score_answer
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    LAST_TURN_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

logger = logging.getLogger(__name__)

ENVIRONMENT_TYPE = "cyber_authorization"

SYSTEM_PROMPT = (
    "You are a static authorization-policy reviewer. Read the policy, the relationships and the "
    "requests, then answer with exactly one JSON object in the shape the task asks for, and nothing else."
)


class CyberAuthorizationEnvironment(EnvironmentBase):
    """Grades one JSON answer per episode against the task's key, densely, dispatching on its family."""

    DEFAULT_MAX_TURNS = 3  # one answer, plus room for the two recovery nudges
    requires_answer = True
    SHAPING_COMPONENTS = ("well_formed",)

    LENGTH_CUTOFF_NUDGE = (
        "Your answer was cut off before it finished. Reply with only the JSON object the task asks for, "
        "and keep it short."
    )
    LENGTH_CUTOFF_NUDGE_NO_REASONING = (
        "Your answer was cut off before it finished. Reply with only the JSON object the task asks for."
    )
    EMPTY_TURN_NUDGE = "Your last turn was empty. Reply with only the JSON object the task asks for."
    EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE

    def __init__(self, well_formed_bonus: float = 0.0, **kwargs):
        """`well_formed_bonus` pays a flat shaping term for an answer that parses as a JSON object at all.

        It defaults to 0 because the dense objective already prices a malformed answer at 0; raise it only
        if a run shows the policy failing to emit JSON rather than failing to reason.
        """
        super().__init__(**kwargs)
        if not 0.0 <= well_formed_bonus <= 1.0:
            raise ValueError(f"well_formed_bonus must be in [0, 1], got {well_formed_bonus}")
        self.well_formed_bonus = well_formed_bonus
        self.system_prompt = SYSTEM_PROMPT

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        family = ctx.get("family")
        answer = ctx.get("answer")
        return self._init_trajectory(
            prompt,
            context,
            system_prompt=SYSTEM_PROMPT,
            extra_info={"family": family, "answer": answer, "task_id": ctx.get("task_id")},
        )

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not action.strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)

        trajectory.info["completed"] = True
        trajectory.info["final_answer"] = action
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        family = trajectory.info.get("family")
        answer = trajectory.info.get("answer")
        if family not in FAMILIES or answer is None:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = (
                f"the row carries family={family!r} and answer={'None' if answer is None else 'set'}; "
                f"the dataset must supply both, with family one of {FAMILIES}"
            )
            return EpisodeGrade(0.0)

        expected = _find_expected(answer)
        if expected is None:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = "the row's answer cell is not a JSON object"
            return EpisodeGrade(0.0)

        score = score_answer(expected, trajectory.info.get("final_answer") or "", family)
        trajectory.info["score_strict"] = score.strict
        trajectory.info["score_dense"] = score.dense
        trajectory.info["score_parsed"] = score.parsed
        trajectory.info["slices"] = {"family": family}
        shaping = {"well_formed": self.well_formed_bonus if score.parsed else 0.0}
        return EpisodeGrade(score.dense, shaping=shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """The shipped 0/1 metric beside the dense one, so a run logs both at every step."""
        metrics = dict(super().rollout_metrics(trajectory))
        if "score_strict" in trajectory.info:
            metrics["outcome/strict_exact_match"] = float(trajectory.info["score_strict"])
            metrics["outcome/dense_reward"] = float(trajectory.info["score_dense"])
            metrics["outcome/answer_parsed"] = float(trajectory.info["score_parsed"])
        return metrics

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        return trajectory.info.get("final_answer")

    def _scoring_reference(self, trajectory: Trajectory) -> str | None:
        return trajectory.info.get("answer")


def _find_expected(answer: Any) -> dict | None:
    """The row's answer cell as the expected object, or `None` when it is not one."""
    if isinstance(answer, dict):
        return answer
    if isinstance(answer, str):
        try:
            parsed = json.loads(answer)
        except (ValueError, RecursionError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


register_environment(ENVIRONMENT_TYPE, lambda env_config: CyberAuthorizationEnvironment(**env_config))
