"""Modal Sandbox backend: one gVisor sandbox per episode from the task's image.

Requires ``pip install modal`` and Modal credentials (MODAL_TOKEN_ID /
MODAL_TOKEN_SECRET or ~/.modal.toml).

VERIFY (Day 2): Modal SDK details used here -- ``modal.App.lookup``,
``modal.Image.from_registry``, ``modal.Sandbox.create(..., block_network=...)``,
``Sandbox.exec(...).wait()/.stdout.read()/.returncode`` -- against the installed
modal version. Pre-pull heavy images once (``modal.Image.from_registry`` caches).
"""

from __future__ import annotations

import os
import shlex
import threading
import time

from .base import ExecResult, Sandbox, SandboxError, SandboxSpec, timeout_argv


# One App lookup and one Image object per process: looking the app up on every sandbox start
# hits Modal's "App create rate limit" (RESOURCE_EXHAUSTED) as soon as sandboxes start in parallel.
_LOCK = threading.Lock()
_APPS: dict[str, object] = {}
_IMAGES: dict[str, object] = {}


def _app(modal, name: str):
    with _LOCK:
        if name not in _APPS:
            _APPS[name] = modal.App.lookup(name, create_if_missing=True)
        return _APPS[name]


def _image(modal, ref: str):
    with _LOCK:
        if ref not in _IMAGES:
            _IMAGES[ref] = modal.Image.from_registry(ref)
        return _IMAGES[ref]


class ModalSandbox(Sandbox):
    # Cost note: Modal bills a sandbox for max(reserved, used) CPU and memory, at ~3x Function prices, and
    # `cpu` counts PHYSICAL cores (1 core = 2 vCPU). The old 2-core / 4 GiB floor cost ~$0.38/h per sandbox.
    # We now reserve little and let the sandbox burst: a Go build still gets the CPU it needs, but an idle
    # sandbox (the model is thinking) costs only the small reservation. Override with env vars
    # HARBOR_SANDBOX_CPU / HARBOR_SANDBOX_MEMORY_MB (or the constructor args).
    def __init__(self, spec: SandboxSpec, app_name: str = "halo-harbor", region: str | None = None,
                 cpu: float | None = None, memory_mb: int | None = None):
        super().__init__(spec)
        # HARBOR_MODAL_APP overrides the app name (e.g. "darshan-halo-harbor" in a shared/borrowed workspace)
        self.app_name = os.environ.get("HARBOR_MODAL_APP") or app_name
        self.region = region
        self.cpu = float(cpu if cpu is not None else os.environ.get("HARBOR_SANDBOX_CPU", 0.5))
        self.memory_mb = int(memory_mb if memory_mb is not None else os.environ.get("HARBOR_SANDBOX_MEMORY_MB", 1024))
        self.sb = None

    def start(self) -> None:
        try:
            import modal  # noqa: PLC0415
        except ImportError as e:  # pragma: no cover
            raise SandboxError("modal backend needs `pip install modal`") from e
        try:
            app = _app(modal, self.app_name)
            image = _image(modal, self.spec.image)
            kwargs = dict(
                app=app,
                image=image,
                timeout=int(self.spec.lifetime_sec),
                block_network=self.spec.network == "none",
            )
            # reservation = our (small) setting; the task's own cpus/memory_mb is only an upper hint, never a floor
            kwargs["cpu"] = self.cpu
            kwargs["memory"] = self.memory_mb
            if self.region:
                kwargs["region"] = self.region
            self.sb = modal.Sandbox.create("sleep", "infinity", **kwargs)
        except Exception as e:  # noqa: BLE001
            raise SandboxError(f"modal sandbox create failed for {self.spec.image}: {type(e).__name__}: {e!r}") from e
        self.started = True
        if self.spec.workdir:  # like `docker run -w`: make sure the task workdir exists
            res = self.exec(f"mkdir -p {shlex.quote(self.spec.workdir)}", timeout=60, workdir="/")
            if not res.ok:
                raise SandboxError(f"could not create workdir {self.spec.workdir}: {res.stderr[-300:]}")

    def exec(self, command, timeout=120.0, workdir=None, env=None) -> ExecResult:
        if self.sb is None:
            raise SandboxError("sandbox not started")
        prefix = ""
        merged_env = {**self.spec.env, **(env or {})}
        if merged_env:
            prefix += " ".join(f"export {k}={shlex.quote(v)};" for k, v in merged_env.items()) + " "
        wd = workdir or self.spec.workdir
        if wd:
            prefix += f"cd {shlex.quote(wd)} && "
        t0 = time.time()
        try:
            argv = timeout_argv(prefix + command, timeout)
            try:  # bytes mode: tool/test output is not always valid UTF-8 (Modal's text mode raises on it)
                proc = self.sb.exec(*argv, timeout=int(timeout) + 30, text=False)
                binary = True
            except TypeError:  # older SDK without `text=`
                proc = self.sb.exec(*argv, timeout=int(timeout) + 30)
                binary = False
            proc.wait()
            out, err, rc = proc.stdout.read(), proc.stderr.read(), proc.returncode
            if binary:
                out = out.decode("utf-8", errors="replace") if isinstance(out, (bytes, bytearray)) else out
                err = err.decode("utf-8", errors="replace") if isinstance(err, (bytes, bytearray)) else err
        except Exception as e:  # noqa: BLE001
            raise SandboxError(f"modal exec failed: {type(e).__name__}: {e!r}") from e
        dur = time.time() - t0
        timed_out = rc in (124, 137) and dur >= timeout - 1
        return ExecResult(rc, out or "", err or "", timed_out, dur)

    def close(self) -> None:
        if self.sb is not None:
            try:
                self.sb.terminate()
            except Exception:  # noqa: BLE001
                pass
            self.sb = None
