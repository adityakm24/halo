"""Load a Harbor task folder (task.toml schema 1.x).

Reference: https://docs.harborframework.com/tasks/configuration
Layout::

    my-task/
      instruction.md
      task.toml
      environment/   (Dockerfile or other spec; optional when docker_image is set)
      solution/solve.sh
      tests/test.sh  (writes /logs/verifier/reward.txt or reward.json)
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # Python 3.11+
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]


class TaskLoadError(ValueError):
    """The folder is not a Harbor task this package can run."""


_TEMPLATE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _resolve_templates(env: dict[str, Any]) -> dict[str, str]:
    """Resolve ``${VAR}`` and ``${VAR:-default}`` from the host environment."""

    def sub(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        value = os.environ.get(name)
        if value is None:
            return default if default is not None else ""
        return value

    return {str(k): _TEMPLATE.sub(sub, str(v)) for k, v in (env or {}).items()}


# Harbor network modes -> sandbox network policy understood by our backends.
_NETWORK = {"no-network": "none", "public": "public", "allowlist": "allowlist"}


@dataclass
class VerifierConfig:
    timeout_sec: float = 600.0
    mode: str = "shared"  # "shared" | "separate"
    docker_image: str | None = None  # dedicated verifier image (tests baked in)
    env: dict[str, str] = field(default_factory=dict)
    user: str | None = None
    network: str | None = None  # override for the verify phase


@dataclass
class HarborTask:
    task_id: str
    root: Path
    instruction: str
    docker_image: str | None
    workdir: str | None
    agent_timeout_sec: float | None
    cpus: float | None
    memory_mb: int | None
    network: str  # "none" | "public" | "allowlist"
    allowed_hosts: list[str]
    env: dict[str, str]
    verifier: VerifierConfig
    artifacts: list[str]
    raw: dict[str, Any]

    # ----------------------------------------------------------------- paths
    @property
    def tests_dir(self) -> Path:
        return self.root / "tests"

    @property
    def solution_dir(self) -> Path:
        return self.root / "solution"

    @property
    def environment_dir(self) -> Path:
        return self.root / "environment"

    @property
    def has_dockerfile(self) -> bool:
        return (self.environment_dir / "Dockerfile").is_file()

    @property
    def has_verifier_build(self) -> bool:
        return (self.tests_dir / "Dockerfile").is_file() or (
            self.tests_dir / "docker-compose.yaml"
        ).is_file()

    # ------------------------------------------------------------ validation
    def runnable(self) -> tuple[bool, str]:
        """Whether our backends can run this task without building images."""
        if not self.docker_image:
            return False, "no docker_image (would need an image build)"
        if not (self.tests_dir / "test.sh").is_file() and not (
            self.verifier.mode == "separate" and self.verifier.docker_image
        ):
            return False, "missing tests/test.sh"
        if self.verifier.mode == "separate" and not self.verifier.docker_image and self.has_verifier_build:
            return False, "separate verifier needs an image build from tests/"
        return True, "ok"

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        task_id: str | None = None,
        docker_image_override: str | None = None,
    ) -> "HarborTask":
        root = Path(path).resolve()
        toml_path = root / "task.toml"
        instr_path = root / "instruction.md"
        if not toml_path.is_file():
            raise TaskLoadError(f"{root}: missing task.toml")
        with toml_path.open("rb") as fh:
            raw = tomllib.load(fh)
        if "steps" in raw or (root / "steps").is_dir():
            raise TaskLoadError(f"{root}: multi-step tasks are not supported")
        if not instr_path.is_file():
            raise TaskLoadError(f"{root}: missing instruction.md")
        instruction = instr_path.read_text(encoding="utf-8").strip()

        env_cfg = raw.get("environment", {}) or {}
        agent_cfg = raw.get("agent", {}) or {}
        ver_cfg = raw.get("verifier", {}) or {}
        ver_env_cfg = ver_cfg.get("environment")

        mode = ver_cfg.get("environment_mode")
        if mode is None:
            mode = "separate" if ver_env_cfg is not None else "shared"
        if mode not in ("shared", "separate"):
            raise TaskLoadError(f"{root}: unknown verifier.environment_mode {mode!r}")

        ver_net = ver_cfg.get("network_mode")
        verifier = VerifierConfig(
            timeout_sec=float(ver_cfg.get("timeout_sec", 600.0)),
            mode=mode,
            docker_image=(ver_env_cfg or {}).get("docker_image"),
            env=_resolve_templates(ver_cfg.get("env", {})),
            user=ver_cfg.get("user"),
            network=_NETWORK.get(ver_net) if ver_net else None,
        )

        network_mode = env_cfg.get("network_mode")
        if network_mode is None and "allow_internet" in env_cfg:  # deprecated field
            network_mode = "public" if env_cfg["allow_internet"] else "no-network"
        network_mode = network_mode or "public"
        if network_mode not in _NETWORK:
            raise TaskLoadError(f"{root}: unknown network_mode {network_mode!r}")

        artifacts: list[str] = []
        for item in raw.get("artifacts", []) or []:
            artifacts.append(item if isinstance(item, str) else str(item.get("source")))

        timeout = agent_cfg.get("timeout_sec")
        return cls(
            task_id=task_id or root.name,
            root=root,
            instruction=instruction,
            docker_image=docker_image_override or env_cfg.get("docker_image"),
            workdir=env_cfg.get("workdir"),
            agent_timeout_sec=float(timeout) if timeout is not None else None,
            cpus=env_cfg.get("cpus"),
            memory_mb=env_cfg.get("memory_mb"),
            network=_NETWORK[network_mode],
            allowed_hosts=list(env_cfg.get("allowed_hosts") or []),
            env=_resolve_templates(env_cfg.get("env", {})),
            verifier=verifier,
            artifacts=artifacts,
            raw=raw,
        )
