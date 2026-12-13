"""Harness profiles: what the model sees (system prompt, tool names, argument
schemas, observation format). The task layer never changes between profiles."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from ..tools import ToolExecutor, ToolResult


@dataclass
class ToolBinding:
    name: str  # name the model sees
    description: str
    parameters: dict[str, Any]  # JSON schema (OpenAI function-calling format)
    impl: str  # one of: bash, read, write, edit
    arg_map: dict[str, str] = field(default_factory=dict)  # model arg -> impl kwarg

    def openai_schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclass
class HarnessProfile:
    name: str
    system_prompt: str  # may contain {workdir}
    tools: list[ToolBinding]

    def render_system_prompt(self, workdir: str | None) -> str:
        return self.system_prompt.replace("{workdir}", workdir or "/")

    def openai_tools(self) -> list[dict[str, Any]]:
        return [t.openai_schema() for t in self.tools]

    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]

    def dispatch(self, executor: ToolExecutor, name: str, arguments: str | dict | None) -> ToolResult:
        binding = next((t for t in self.tools if t.name == name), None)
        if binding is None:
            return ToolResult(f"error: unknown tool {name!r}; available: {', '.join(self.tool_names())}",
                              is_error=True)
        if isinstance(arguments, str):
            try:
                args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as e:
                return ToolResult(f"error: tool arguments are not valid JSON: {e}", is_error=True)
        else:
            args = dict(arguments or {})
        if not isinstance(args, dict):
            return ToolResult("error: tool arguments must be a JSON object", is_error=True)
        required = binding.parameters.get("required", [])
        missing = [r for r in required if r not in args]
        if missing:
            return ToolResult(f"error: missing required argument(s): {', '.join(missing)}", is_error=True)
        kwargs = {binding.arg_map.get(k, k): v for k, v in args.items()
                  if binding.arg_map.get(k, k) in _IMPL_ARGS[binding.impl]}
        fn: Callable[..., ToolResult] = getattr(executor, binding.impl)
        try:
            return fn(**kwargs)
        except TypeError as e:
            return ToolResult(f"error: bad arguments: {e}", is_error=True)

    def format_observation(self, result: ToolResult) -> str:
        return result.content


_IMPL_ARGS = {
    "bash": {"command", "timeout"},
    "read": {"path", "offset", "limit"},
    "write": {"path", "content"},
    "edit": {"path", "old_text", "new_text"},
}

_PROFILES: dict[str, Callable[[], HarnessProfile]] = {}


def register_profile(name: str, factory: Callable[[], HarnessProfile]) -> None:
    _PROFILES[name] = factory


def get_profile(name: str) -> HarnessProfile:
    if not _PROFILES:
        from . import generic, pi_like  # noqa: F401  (register built-ins)
    if name not in _PROFILES:
        raise ValueError(f"unknown harness profile {name!r}; known: {sorted(_PROFILES)}")
    return _PROFILES[name]()
