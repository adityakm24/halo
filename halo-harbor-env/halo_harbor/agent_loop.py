"""Standalone agent loop against any OpenAI-compatible endpoint (vLLM, SGLang,
OpenRouter). Used for baseline evals, difficulty screening and smoke tests.

It mirrors what the Halo environment does during training (same profile, same
tools, same termination rules), so screening numbers are comparable.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import requests

from .episode import EpisodeConfig, HarborEpisode
from .task import HarborTask


@dataclass
class ModelConfig:
    base_url: str  # e.g. http://localhost:8000/v1
    model: str
    api_key: str = "EMPTY"
    temperature: float = 1.0
    max_tokens: int = 8192  # per turn
    max_turns: int = 30
    max_episode_tokens: int = 65_536  # generated tokens across the episode
    request_timeout: float = 600.0
    max_empty_turn_retries: int = 3  # Halo nudges and retries empty turns; mirror that here
    extra_body: dict[str, Any] | None = None  # e.g. reasoning_effort / thinking_token_budget
    grade_on_timeout: bool = True  # run the tests when the time budget ends (a timed-out fix may be correct)


def _chat(cfg: ModelConfig, messages: list[dict], tools: list[dict]) -> dict:
    body = {"model": cfg.model, "messages": messages, "tools": tools, "tool_choice": "auto",
            "temperature": cfg.temperature, "max_tokens": cfg.max_tokens}
    if cfg.extra_body:
        body.update(cfg.extra_body)
    r = requests.post(f"{cfg.base_url.rstrip('/')}/chat/completions", json=body, timeout=cfg.request_timeout,
                      headers={"Authorization": f"Bearer {cfg.api_key}"})
    r.raise_for_status()
    return r.json()


def run_episode(task: HarborTask, model: ModelConfig, ep_cfg: EpisodeConfig) -> dict[str, Any]:
    ep = HarborEpisode(task, ep_cfg)
    record: dict[str, Any] = {"task_id": task.task_id, "profile": ep.profile.name, "model": model.model}
    t0 = time.time()
    gen_tokens = 0
    stop_reason = "max_turns"
    messages: list[dict[str, Any]] = []
    empty_retries = 0
    reasoning: list[str] = []  # per assistant turn; kept out of `messages` (which are sent back to the server)
    EMPTY_NUDGE = "Your last reply was empty. Call a tool to continue, or give your final summary."
    CUT_NUDGE = ("Your last reply was cut off by the length limit. Continue, and keep each reply short: "
                 "call one tool at a time or give your final summary.")
    try:
        ep.start()
        messages = [{"role": "system", "content": ep.system_prompt}, {"role": "user", "content": ep.user_prompt}]
        tools = ep.openai_tools()
        for turn in range(model.max_turns):
            if ep.time_left() <= 0:
                stop_reason = "time_budget"
                break
            if gen_tokens >= model.max_episode_tokens:
                stop_reason = "token_budget"
                break
            resp = _chat(model, messages, tools)
            choice = resp["choices"][0]
            msg = choice["message"]
            gen_tokens += int((resp.get("usage") or {}).get("completion_tokens", 0))
            reasoning.append(msg.get("reasoning_content") or msg.get("reasoning") or "")
            assistant = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("tool_calls"):
                assistant["tool_calls"] = msg["tool_calls"]
            messages.append(assistant)
            calls = msg.get("tool_calls") or []
            if not calls:
                empty = not (msg.get("content") or "").strip()
                cut = choice.get("finish_reason") == "length"
                if (empty or cut) and empty_retries < model.max_empty_turn_retries:
                    empty_retries += 1
                    messages.append({"role": "user", "content": CUT_NUDGE if cut else EMPTY_NUDGE})
                    continue
                stop_reason = "length_cut" if cut else ("empty_reply" if empty else "no_tool_call")
                break
            for tc in calls:
                fn = tc.get("function", {})
                obs, res = ep.run_tool_call(fn.get("name", ""), fn.get("arguments"))
                messages.append({"role": "tool", "tool_call_id": tc.get("id"), "name": fn.get("name"),
                                 "content": obs})
                if res.infra_error:
                    stop_reason = "infra_error"
                    break
            if stop_reason == "infra_error":
                break
        if stop_reason == "time_budget" and not model.grade_on_timeout:
            grade_reward, grade_err = 0.0, "agent time budget exceeded"
            grade_metrics: dict[str, float] = {}
        else:
            g = ep.finish()
            grade_reward, grade_err, grade_metrics = g.reward, g.error, g.metrics
        record.update({"reward": grade_reward, "grade_error": grade_err, "grade_metrics": grade_metrics})
    except Exception as e:  # noqa: BLE001
        record.update({"reward": None, "grade_error": f"{type(e).__name__}: {e}"})
        stop_reason = "exception"
    finally:
        record.update(ep.metrics())
        ep.close()
    record.update({"stop_reason": stop_reason, "generated_tokens": gen_tokens, "empty_retries": empty_retries,
                   "workdir": ep.workdir,
                   "turns": sum(1 for m in messages if m["role"] == "assistant"),
                   "wall_sec": time.time() - t0, "messages": messages, "reasoning": reasoning,
                   "timed_out": stop_reason == "time_budget",
                   "reasoning_chars": sum(len(x) for x in reasoning)})
    record["valid"] = record.get("reward") is not None
    return record


def dumps(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False)
