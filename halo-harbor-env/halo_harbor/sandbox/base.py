"""Backend-neutral sandbox interface.

Every backend only has to implement ``start``, ``exec`` and ``close``. File
transfer is implemented on top of ``exec`` with base64 so it works on any image
that has ``bash``, ``base64``, ``tar`` and ``mkdir`` (true for the UltraTerminal
images). Backends may override the file methods with faster native calls.
"""

from __future__ import annotations

import base64
import io
import shlex
import tarfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

_CHUNK = 16_000  # base64 chars per exec call; Modal caps ALL exec args at 64 KiB


class SandboxError(RuntimeError):
    """Infrastructure failure (not the agent's fault). Episodes that hit one are invalid."""


@dataclass
class SandboxSpec:
    image: str
    workdir: str | None = None
    cpus: float | None = None
    memory_mb: int | None = None
    network: str = "none"  # "none" | "public" | "allowlist"
    allowed_hosts: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    lifetime_sec: int = 4 * 3600


@dataclass
class ExecResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_sec: float = 0.0

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


_TIMEOUT_WRAPPER = (
    'if command -v timeout >/dev/null 2>&1; then exec timeout -k 5 "$1" bash -c "$2"; '
    'else exec bash -c "$2"; fi'
)


def timeout_argv(command: str, timeout: float) -> list[str]:
    """argv that runs ``command`` under coreutils ``timeout`` (if present).
    The command appears exactly once (as a positional arg), keeping argv small."""
    return ["bash", "-c", _TIMEOUT_WRAPPER, "_", str(max(1, int(timeout))), command]


def wrap_timeout(command: str, timeout: float) -> str:  # kept for compatibility
    t = max(1, int(timeout))
    return f"timeout -k 5 {t} bash -c {shlex.quote(command)}"


class Sandbox(ABC):
    def __init__(self, spec: SandboxSpec):
        self.spec = spec
        self.started = False

    # ------------------------------------------------------------- required
    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def exec(
        self,
        command: str,
        timeout: float = 120.0,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Run ``command`` with bash. Must not raise for non-zero exits; raise
        :class:`SandboxError` only for infrastructure faults."""

    @abstractmethod
    def close(self) -> None: ...

    # ------------------------------------------------------------- helpers
    def __enter__(self) -> "Sandbox":
        if not self.started:
            self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _checked(self, command: str, timeout: float = 120.0) -> ExecResult:
        res = self.exec(command, timeout=timeout)
        if not res.ok:
            raise SandboxError(
                f"sandbox command failed ({res.exit_code}): {command[:120]}... stderr={res.stderr[-500:]}"
            )
        return res

    def write_file(self, remote: str, content: bytes | str, mode: str | None = None) -> None:
        data = content.encode("utf-8") if isinstance(content, str) else content
        b64 = base64.b64encode(data).decode("ascii")
        tmp = f"/tmp/.hh_upload_{int(time.time() * 1e6)}.b64"
        q_remote, q_tmp = shlex.quote(remote), shlex.quote(tmp)
        self._checked(f"mkdir -p \"$(dirname {q_remote})\" && : > {q_tmp}")
        for i in range(0, len(b64), _CHUNK):
            self._checked(f"printf '%s' {shlex.quote(b64[i:i + _CHUNK])} >> {q_tmp}")
        self._checked(f"base64 -d {q_tmp} > {q_remote} && rm -f {q_tmp}")
        if mode:
            self._checked(f"chmod {mode} {q_remote}")

    def read_file(self, remote: str, max_bytes: int = 2_000_000) -> bytes | None:
        q = shlex.quote(remote)
        res = self.exec(f"if [ -f {q} ]; then head -c {int(max_bytes)} {q} | base64; else exit 3; fi")
        if res.exit_code == 3:
            return None
        if not res.ok:
            raise SandboxError(f"read_file failed for {remote}: {res.stderr[-300:]}")
        return base64.b64decode("".join(res.stdout.split()))

    def upload_dir(self, local: str | Path, remote: str) -> None:
        """Copy a local directory's contents to ``remote`` (created if missing)."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            local = Path(local)
            for p in sorted(local.rglob("*")):
                tar.add(p, arcname=str(p.relative_to(local)), recursive=False)
        tmp = f"/tmp/.hh_dir_{int(time.time() * 1e6)}.tgz"
        self.write_file(tmp, buf.getvalue())
        q_remote, q_tmp = shlex.quote(remote), shlex.quote(tmp)
        self._checked(f"mkdir -p {q_remote} && tar -xzf {q_tmp} -C {q_remote} && rm -f {q_tmp}")

    def download_paths(self, paths: list[str]) -> bytes:
        """Tar the given absolute paths (missing ones are skipped)."""
        quoted = " ".join(shlex.quote(p.lstrip("/")) for p in paths)
        res = self.exec(
            f"cd / && tar -czf - --ignore-failed-read {quoted} 2>/dev/null | base64", timeout=600
        )
        if res.exit_code not in (0, 1, 2):
            raise SandboxError(f"download_paths failed: {res.stderr[-300:]}")
        return base64.b64decode("".join(res.stdout.split()))

    def extract_tar(self, data: bytes) -> None:
        tmp = f"/tmp/.hh_art_{int(time.time() * 1e6)}.tgz"
        self.write_file(tmp, data)
        self._checked(f"tar -xzf {shlex.quote(tmp)} -C / && rm -f {shlex.quote(tmp)}", timeout=600)
