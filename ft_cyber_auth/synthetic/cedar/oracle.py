"""The Cedar engine as the only source of a label.

A generated task's answer key is whatever `@cedar-policy/cedar-wasm` says it is. No
model, and no logic of ours, ever writes one: `ft_cyber_auth/synthetic/gate.py` holds
this wiring to the 610 shipped answer keys before any generated row is trusted.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import TracebackType
from typing import Any

from ft_cyber_auth.synthetic.cedar.prompt import TaskText

#: Where to find the npm package, when `--cedar-wasm` is not passed.
CEDAR_WASM_ENV = "FT_CEDAR_WASM"
CEDAR_WASM_VERSION = "4.15.0"
_INSTALL_REMEDY = (
    f"Install it with `npm install @cedar-policy/cedar-wasm@{CEDAR_WASM_VERSION}` and pass the package "
    f"directory as --cedar-wasm, or set {CEDAR_WASM_ENV} to it."
)
_DRIVER = Path(__file__).parent / "cedar_authorize.cjs"
_CALL_TIMEOUT_SECONDS = 120


class OracleError(RuntimeError):
    """The engine could not answer a call, so the task it came from has no label."""


def resolve_cedar_wasm(hint: str | os.PathLike[str] | None = None) -> Path:
    """The `@cedar-policy/cedar-wasm` package directory. Raises when it is not there."""
    candidate = hint or os.environ.get(CEDAR_WASM_ENV)
    if not candidate:
        raise OracleError(f"the Cedar engine's location is unset. {_INSTALL_REMEDY}")
    package = Path(candidate).expanduser()
    # Accept either the package directory or a node_modules root holding it.
    if (package / "node_modules" / "@cedar-policy" / "cedar-wasm").is_dir():
        package = package / "node_modules" / "@cedar-policy" / "cedar-wasm"
    if not (package / "nodejs" / "cedar_wasm.js").is_file():
        raise OracleError(f"{package} does not hold nodejs/cedar_wasm.js. {_INSTALL_REMEDY}")
    return package


class CedarOracle:
    """One long-lived engine process, asked one task at a time.

    Used as a context manager, so a generation run pays node's start-up once:

        with CedarOracle(resolve_cedar_wasm(hint)) as oracle:
            expected = oracle.answer(task)
    """

    def __init__(self, package: Path, node: str = "node") -> None:
        self._package = package
        self._node = node
        self._process: subprocess.Popen[str] | None = None

    def __enter__(self) -> CedarOracle:
        self._process = subprocess.Popen(
            [self._node, str(_DRIVER), str(self._package)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        if process.stdin is not None:
            process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def answer(self, task: TaskText) -> dict[str, Any]:
        """The engine's answer key for one task, in the shape the shipped grader compares.

        Raises `OracleError` when the engine refuses the call, which means the task is
        malformed and must be discarded rather than labelled.
        """
        reply = self._exchange(
            {"id": 0, "policies": task.policies, "entities": task.entities, "requests": task.requests}
        )
        if not reply.get("ok"):
            raise OracleError(reply.get("error", "the engine gave no reason"))
        results = reply["results"]
        if [str(item["request"]) for item in results] != task.labels:
            raise OracleError("the engine's results do not follow the task's request order")
        return {"results": results}

    def _exchange(self, call: dict[str, Any]) -> dict[str, Any]:
        process = self._require_process()
        try:
            process.stdin.write(json.dumps(call, ensure_ascii=False) + "\n")  # type: ignore[union-attr]
            process.stdin.flush()  # type: ignore[union-attr]
            line = process.stdout.readline()  # type: ignore[union-attr]
        except (BrokenPipeError, ValueError) as error:
            raise OracleError(f"the engine process is gone: {error}") from error
        if not line:
            stderr = process.stderr.read() if process.stderr is not None else ""
            raise OracleError(f"the engine exited without answering. {stderr.strip() or _INSTALL_REMEDY}")
        return json.loads(line)

    def _require_process(self) -> subprocess.Popen[str]:
        if self._process is None:
            raise OracleError("the oracle is used outside its `with` block")
        return self._process
