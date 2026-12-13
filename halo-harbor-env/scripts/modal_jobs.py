"""Run any halo-harbor-env command INSIDE Modal (not on the laptop).

Why: on the corporate network, Modal Sandbox `exec` from the laptop times out (the direct
gRPC connection to the sandbox worker is blocked). Inside a Modal container that traffic stays
within Modal, so sandboxes work and everything is faster.

Usage (from the halo-harbor-env folder, with the `halo` venv active):

    modal run scripts/modal_jobs.py                                   # fixture smoke test
    modal run scripts/modal_jobs.py --cmd "bash scripts/e2e_openrouter.sh google/gemma-4-26b-a4b-it"
    modal run scripts/modal_jobs.py --cmd "python -u scripts/modal_debug.py <image-ref>"

Outputs written under data/ land on the Modal Volume `halo-harbor-data`. Copy them back with:

    modal volume get halo-harbor-data e2e data/ --force

Secrets: keys from the project .env (one folder above halo-harbor-env) are sent to the
container as environment variables via a Modal Secret built at launch time.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

PKG = Path(__file__).resolve().parents[1]  # halo-harbor-env
REMOTE = "/root/halo-harbor-env"
DOTENV = PKG.parent / ".env"


def _dotenv() -> dict[str, str]:
    env: dict[str, str] = {}
    if DOTENV.is_file():
        for line in DOTENV.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.split(" #", 1)[0].strip().strip('"').strip("'")
            if v and not k.strip().startswith("MODAL_"):  # Modal tokens are for HF Jobs, not Modal containers
                env[k.strip()] = v
    return env


app = modal.App("halo-harbor-jobs")
volume = modal.Volume.from_name("halo-harbor-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "git-lfs", "curl")
    .pip_install("requests", "truststore", "tomli", "datasets", "huggingface_hub", "modal", "pytest")
    .add_local_dir(PKG, REMOTE, ignore=["data", "data/**", ".git", "**/__pycache__", ".pytest_cache", "*.egg-info"])
)


@app.function(
    image=image,
    volumes={f"{REMOTE}/data": volume},
    secrets=[modal.Secret.from_dict(_dotenv())],
    timeout=6 * 3600,
    cpu=4.0,
    memory=8192,
)
def run(cmd: str) -> int:
    env = dict(os.environ, PYTHONPATH=REMOTE, PYTHONUNBUFFERED="1")
    print(f"$ {cmd}", flush=True)
    try:
        proc = subprocess.run(["bash", "-lc", f"cd {REMOTE} && {cmd}"], env=env)
        return proc.returncode
    finally:
        volume.commit()  # persist data/ outputs


@app.local_entrypoint()
def main(cmd: str = "python -u scripts/modal_smoke.py") -> None:
    rc = run.remote(cmd)
    print(f"\nexit code: {rc}")
    print("copy results back:  modal volume get halo-harbor-data <subdir> data/ --force")
