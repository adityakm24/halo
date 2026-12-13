"""Sandbox backends: one container per episode, started from the task's image."""

from .base import ExecResult, Sandbox, SandboxError, SandboxSpec
from .factory import make_sandbox, register_backend

__all__ = ["ExecResult", "Sandbox", "SandboxError", "SandboxSpec", "make_sandbox", "register_backend"]
