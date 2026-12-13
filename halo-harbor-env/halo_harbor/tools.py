"""Tool implementations over a sandbox. Harness profiles map names/args onto these."""

from __future__ import annotations

import posixpath
from dataclasses import dataclass

from .sandbox import Sandbox, SandboxError


@dataclass
class ToolResult:
    content: str
    is_error: bool = False  # the agent's fault (bad path, non-unique edit, ...)
    infra_error: bool = False  # sandbox fault; the episode should be voided


def truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    return f"{text[:head]}\n\n[... {len(text) - limit} characters truncated ...]\n\n{text[-tail:]}"


class ToolExecutor:
    def __init__(self, sandbox: Sandbox, workdir: str | None, bash_timeout: float = 120.0,
                 max_output_chars: int = 16_000, env: dict[str, str] | None = None):
        self.sb = sandbox
        self.workdir = workdir or "/"
        self.bash_timeout = bash_timeout
        self.max_output_chars = max_output_chars
        self.env = env or {}

    def _abs(self, path: str) -> str:
        if not path:
            raise ValueError("empty path")
        return path if path.startswith("/") else posixpath.normpath(posixpath.join(self.workdir, path))

    # ---------------------------------------------------------------- bash
    def bash(self, command: str, timeout: float | None = None) -> ToolResult:
        t = min(float(timeout), self.bash_timeout) if timeout else self.bash_timeout
        try:
            res = self.sb.exec(command, timeout=t, env=self.env)
        except SandboxError as e:
            return ToolResult(f"sandbox error: {e}", infra_error=True)
        parts = []
        if res.stdout:
            parts.append(res.stdout)
        if res.stderr:
            parts.append(res.stderr)
        out = "\n".join(parts).rstrip() or "(no output)"
        if res.timed_out:
            return ToolResult(truncate(out, self.max_output_chars) + f"\n[timed out after {t:.0f}s]", is_error=True)
        if res.exit_code != 0:
            return ToolResult(truncate(out, self.max_output_chars) + f"\n[exit code {res.exit_code}]")
        return ToolResult(truncate(out, self.max_output_chars))

    # ---------------------------------------------------------------- files
    def read(self, path: str, offset: int | None = None, limit: int | None = None) -> ToolResult:
        try:
            p = self._abs(path)
            data = self.sb.read_file(p)
        except ValueError as e:
            return ToolResult(f"error: {e}", is_error=True)
        except SandboxError as e:
            return ToolResult(f"sandbox error: {e}", infra_error=True)
        if data is None:
            return ToolResult(f"error: file not found: {path}", is_error=True)
        text = data.decode("utf-8", errors="replace")
        if offset is not None or limit is not None:
            lines = text.splitlines(keepends=True)
            start = max(int(offset or 1) - 1, 0)
            end = start + int(limit) if limit else len(lines)
            text = "".join(lines[start:end])
        return ToolResult(truncate(text, self.max_output_chars))

    def write(self, path: str, content: str) -> ToolResult:
        try:
            p = self._abs(path)
            self.sb.write_file(p, content)
        except ValueError as e:
            return ToolResult(f"error: {e}", is_error=True)
        except SandboxError as e:
            return ToolResult(f"sandbox error: {e}", infra_error=True)
        return ToolResult(f"wrote {len(content.encode('utf-8'))} bytes to {path}")

    def edit(self, path: str, old_text: str, new_text: str) -> ToolResult:
        if not old_text:
            return ToolResult("error: old text must not be empty", is_error=True)
        try:
            p = self._abs(path)
            data = self.sb.read_file(p)
            if data is None:
                return ToolResult(f"error: file not found: {path}", is_error=True)
            text = data.decode("utf-8", errors="replace")
            count = text.count(old_text)
            if count == 0:
                return ToolResult("error: old text not found in file", is_error=True)
            if count > 1:
                return ToolResult(f"error: old text matches {count} times; make it unique", is_error=True)
            self.sb.write_file(p, text.replace(old_text, new_text, 1))
        except ValueError as e:
            return ToolResult(f"error: {e}", is_error=True)
        except SandboxError as e:
            return ToolResult(f"sandbox error: {e}", infra_error=True)
        return ToolResult(f"edited {path}")
