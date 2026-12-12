"""Halo 1.3.0 LoRA SFT of Mistral-7B-Instruct-v0.3 on Modal.

    modal run modal_train.py::inspect --cmd "ls scripts/training"     # any shell command, CPU, Halo image
    modal run modal_train.py --max-steps 5                             # smoke run on one H100
    modal run modal_train.py                                           # full run

Halo is the image's /workspace install. The volume `mistral-cyber-auth` is mounted at /vol:
/vol/data/sft.jsonl (from prep_sft.py), /vol/adapters/<run>/ (output), /vol/hf (model cache).
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
CONFIG = "configs/mistral7b-cyber-auth-sft.yaml"

app = modal.App("mistral-cyber-auth-train")
volume = modal.Volume.from_name("mistral-cyber-auth", create_if_missing=True)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE / "configs", "/root/configs")
)
common = dict(image=image, volumes={"/vol": volume})


def _sh(cmd: str) -> int:
    print(f"$ {cmd}", flush=True)
    try:
        return subprocess.run(["bash", "-lc", f"cd /workspace && {cmd}"]).returncode
    finally:
        volume.commit()


@app.function(**common, timeout=3600, cpu=4.0, memory=16384)
def shell(cmd: str) -> int:
    return _sh(cmd)


@app.function(**common, timeout=4 * 3600, gpu="H100", cpu=8.0, memory=65536)
def train(run_name: str, max_steps: int, config: str = CONFIG, script: str = "scripts/training/sft.py") -> int:
    out = f"/vol/adapters/{run_name}"
    overrides = f"--output_dir={out}" + (f" --max_steps={max_steps}" if max_steps > 0 else "")
    rc = _sh(f"python -u {script} /root/{config} {overrides} 2>&1 | tee /vol/logs/{run_name}.log; "
             f"exit ${{PIPESTATUS[0]}}")
    return rc


@app.local_entrypoint()
def main(max_steps: int = 0, name: str = "", config: str = CONFIG, script: str = "scripts/training/sft.py") -> None:
    run_name = name or ("smoke" if max_steps > 0 else "sft") + time.strftime("-%Y%m%d-%H%M%S")
    shell.remote("mkdir -p /vol/logs /vol/adapters")
    rc = train.remote(run_name, max_steps, config, script)
    print(f"\nrun {run_name}: exit code {rc}; adapter at /vol/adapters/{run_name}")


@app.local_entrypoint()
def spawn_train(max_steps: int = 0, name: str = "", config: str = CONFIG, script: str = "scripts/training/sft.py") -> None:
    """Spawn training fully asynchronously on Modal so local network blips never cancel the H100 job."""
    run_name = name or ("smoke" if max_steps > 0 else "sft") + time.strftime("-%Y%m%d-%H%M%S")
    shell.remote("mkdir -p /vol/logs /vol/adapters")
    call = train.spawn(run_name, max_steps, config, script)
    print(f"\nSPAWNED run={run_name} call_id={call.object_id} adapter=/vol/adapters/{run_name}", flush=True)


@app.local_entrypoint()
def inspect(cmd: str = "ls") -> None:
    print(f"\nexit code: {shell.remote(cmd)}")
