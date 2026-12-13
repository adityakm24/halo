"""Process-level test double. NOT a security boundary; for unit tests only.

Runs commands with bash in a temporary directory that stands in for the
container's root. Absolute paths under the mapped prefixes (``/app``,
``/tests``, ``/logs``, ``/solution``, ``/workspace`` and the task workdir) are
rewritten into that directory, in commands and in uploaded text files, so real
Harbor test scripts that write ``/logs/verifier/reward.txt`` work unprivileged.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .base import ExecResult, Sandbox, SandboxSpec

_DEFAULT_PREFIXES = ("/app", "/tests", "/logs", "/solution", "/workspace", "/testbed")


class LocalSandbox(Sandbox):
    def __init__(self, spec: SandboxSpec, prefixes: tuple[str, ...] = _DEFAULT_PREFIXES):
        super().__init__(spec)
        pref = set(prefixes)
        if spec.workdir:
            pref.add(spec.workdir.rstrip("/") or "/")
        self.prefixes = sorted(pref, key=len, reverse=True)
        self.root: Path | None = None

    # path mapping ---------------------------------------------------------
    def _map_text(self, text: str) -> str:
        assert self.root is not None
        for p in self.prefixes:
            text = re.sub(rf"(?<![\w/.]){re.escape(p)}(?=[/\s'\";)|&]|$)", str(self.root) + p, text)
        return text

    def _map_path(self, path: str) -> str:
        return self._map_text(path) if path.startswith("/") else path

    def start(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="hh_local_"))
        for p in self.prefixes:
            (self.root / p.lstrip("/")).mkdir(parents=True, exist_ok=True)
        (self.root / "tmp").mkdir(exist_ok=True)
        self.started = True

    def exec(self, command, timeout=120.0, workdir=None, env=None) -> ExecResult:
        assert self.root is not None
        wd = workdir or self.spec.workdir or "/app"
        cwd = self._map_path(wd)
        Path(cwd).mkdir(parents=True, exist_ok=True)
        full_env = {**os.environ, **self.spec.env, **(env or {}), "TMPDIR": str(self.root / "tmp")}
        cmd = self._map_text(command).replace("/tmp/.hh_", str(self.root / "tmp") + "/.hh_")
        t0 = time.time()
        try:
            res = subprocess.run(["bash", "-c", cmd], cwd=cwd, env=full_env, capture_output=True,
                                 text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired as e:
            out = e.stdout if isinstance(e.stdout, str) else ""
            return ExecResult(None, out or "", "", True, time.time() - t0)
        return ExecResult(res.returncode, res.stdout, res.stderr, False, time.time() - t0)

    # native file ops (faster, and remaps text content of uploaded dirs) -----
    def write_file(self, remote, content, mode=None) -> None:
        target = Path(self._map_path(remote).replace("/tmp/", str(self.root / "tmp") + "/", 1)
                      if remote.startswith("/tmp/") else self._map_path(remote))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode() if isinstance(content, str) else content)
        if mode:
            target.chmod(int(mode, 8))

    def read_file(self, remote, max_bytes=2_000_000):
        target = Path(self._map_path(remote))
        if not target.is_file():
            return None
        return target.read_bytes()[:max_bytes]

    def upload_dir(self, local, remote) -> None:
        dest = Path(self._map_path(remote))
        dest.mkdir(parents=True, exist_ok=True)
        for src in Path(local).rglob("*"):
            out = dest / src.relative_to(local)
            if src.is_dir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            data = src.read_bytes()
            try:
                data = self._map_text(data.decode("utf-8")).encode("utf-8")
            except UnicodeDecodeError:
                pass
            out.write_bytes(data)
            out.chmod(src.stat().st_mode)

    def close(self) -> None:
        if self.root and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
        self.root = None
