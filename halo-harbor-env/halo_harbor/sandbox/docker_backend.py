"""Local Docker backend (debugging, or a GPU node with a Docker daemon)."""

from __future__ import annotations

import shlex
import subprocess
import time

from .base import ExecResult, Sandbox, SandboxError, SandboxSpec, timeout_argv


class DockerSandbox(Sandbox):
    def __init__(self, spec: SandboxSpec, docker: str = "docker", pull: bool = True):
        super().__init__(spec)
        self.docker = docker
        self.pull = pull
        self.container: str | None = None

    def start(self) -> None:
        cmd = [self.docker, "run", "-d", "--rm", "--init"]
        if self.spec.network == "none":
            cmd += ["--network", "none"]
        if self.spec.cpus:
            cmd += ["--cpus", str(self.spec.cpus)]
        if self.spec.memory_mb:
            cmd += ["--memory", f"{int(self.spec.memory_mb)}m"]
        for k, v in self.spec.env.items():
            cmd += ["-e", f"{k}={v}"]
        if self.spec.workdir:
            cmd += ["-w", self.spec.workdir]
        cmd += [self.spec.image, "sleep", "infinity"]
        if self.pull:
            subprocess.run([self.docker, "pull", "-q", self.spec.image], capture_output=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise SandboxError(f"docker run failed: {res.stderr.strip()}")
        self.container = res.stdout.strip()
        self.started = True

    def exec(self, command, timeout=120.0, workdir=None, env=None) -> ExecResult:
        if not self.container:
            raise SandboxError("sandbox not started")
        cmd = [self.docker, "exec"]
        wd = workdir or self.spec.workdir
        if wd:
            cmd += ["-w", wd]
        for k, v in (env or {}).items():
            cmd += ["-e", f"{k}={v}"]
        cmd += [self.container, *timeout_argv(command, timeout)]
        t0 = time.time()
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout + 30)
        except subprocess.TimeoutExpired as e:
            return ExecResult(None, (e.stdout or "") if isinstance(e.stdout, str) else "", "", True, time.time() - t0)
        timed_out = res.returncode in (124, 137) and (time.time() - t0) >= timeout - 1
        return ExecResult(res.returncode, res.stdout, res.stderr, timed_out, time.time() - t0)

    def close(self) -> None:
        if self.container:
            subprocess.run([self.docker, "rm", "-f", self.container], capture_output=True)
            self.container = None
