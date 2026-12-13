from __future__ import annotations

from typing import Any, Callable

from .base import Sandbox, SandboxSpec

_REGISTRY: dict[str, Callable[..., Sandbox]] = {}


def register_backend(name: str, ctor: Callable[..., Sandbox]) -> None:
    _REGISTRY[name] = ctor


def make_sandbox(backend: str, spec: SandboxSpec, **options: Any) -> Sandbox:
    """Create (not start) a sandbox. Backends: ``modal``, ``docker``, ``local``."""
    if backend not in _REGISTRY:
        if backend == "modal":
            from .modal_backend import ModalSandbox

            register_backend("modal", ModalSandbox)
        elif backend == "docker":
            from .docker_backend import DockerSandbox

            register_backend("docker", DockerSandbox)
        elif backend == "local":
            from .local_backend import LocalSandbox

            register_backend("local", LocalSandbox)
        else:
            raise ValueError(f"unknown sandbox backend {backend!r}")
    return _REGISTRY[backend](spec, **options)
