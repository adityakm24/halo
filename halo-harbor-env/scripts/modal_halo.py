"""Run a command inside the OFFICIAL Halo 1.3.0 image on Modal (CPU only by default).

    modal run scripts/modal_halo.py                                   # adapter self-test (fixture)
    modal run scripts/modal_halo.py --cmd "python -u scripts/halo_adapter_selftest.py --real data/e2e/tasks/<id>"

The first run pulls the Halo image (large, one-time; Modal caches it). This package is mounted at
/root/halo-harbor-env; Halo itself is the image's /workspace install. data/ is the `halo-harbor-data` volume.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

PKG = Path(__file__).resolve().parents[1]
REMOTE = "/root/halo-harbor-env"
HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
DOTENV = PKG.parent / ".env"


def _dotenv() -> dict[str, str]:
    env: dict[str, str] = {}
    if DOTENV.is_file():
        for line in DOTENV.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.split(" #", 1)[0].strip().strip('"').strip("'")
                if v:
                    env[k.strip()] = v
    return env


app = modal.App("halo-harbor-halo")
volume = modal.Volume.from_name("halo-harbor-data", create_if_missing=True)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .pip_install("modal", "truststore", "tomli")
    .add_local_dir(PKG, REMOTE, ignore=["data", "data/**", ".git", "**/__pycache__", ".pytest_cache", "*.egg-info"])
)


@app.function(image=image, volumes={f"{REMOTE}/data": volume}, secrets=[modal.Secret.from_dict(_dotenv())],
              timeout=3 * 3600, cpu=4.0, memory=16384)
def run(cmd: str) -> int:
    env = dict(os.environ, PYTHONPATH=f"{REMOTE}:/workspace", PYTHONUNBUFFERED="1")
    print(f"$ {cmd}", flush=True)
    try:
        return subprocess.run(["bash", "-lc", f"cd {REMOTE} && {cmd}"], env=env).returncode
    finally:
        volume.commit()


@app.local_entrypoint()
def main(cmd: str = "python -u scripts/halo_adapter_selftest.py") -> None:
    rc = run.remote(cmd)
    print(f"\nexit code: {rc}")
