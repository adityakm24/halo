"""Runs Halo's training scripts on Modal, on the image Halo publishes.

    modal run ft_cyber_auth/modal_training.py::check          # does the image pull and import?
    modal run ft_cyber_auth/modal_training.py --stage sft

The dataset and the checkpoints live on the same volume the measurement runs use, so a
trained adapter is scored by the same harness that measured the base model.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HALO_IMAGE = os.environ.get("FT_HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper")
GPU = os.environ.get("FT_TRAIN_GPU", "H100")
REPO = "/workspace"
STAGES = {
    "sft": ("scripts/training/sft.py", "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft.yaml"),
    "sft_balanced": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-balanced.yaml",
    ),
    "sft_v2": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v2.yaml",
    ),
    "sft_v3": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v3.yaml",
    ),
    "sft_v4": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v4.yaml",
    ),
    "sft_v5": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v5.yaml",
    ),
    "sft_v6": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v6.yaml",
    ),
    "sft_v7": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v7.yaml",
    ),
    "sft_disjoint": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-disjoint.yaml",
    ),
    "sft_disjoint_matched": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-disjoint-matched.yaml",
    ),
    "offline_grpo": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo.yaml",
    ),
    "offline_grpo_v2": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v2.yaml",
    ),
    "offline_grpo_v3": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v3.yaml",
    ),
    "offline_grpo_v4": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v4.yaml",
    ),
    "offline_grpo_v5": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v5.yaml",
    ),
    "offline_grpo_v6": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v6.yaml",
    ),
}
#: Where the merged SFT checkpoint lands, which the GRPO config trains from.
MERGED = "/cache/models/sft-merged"

image = (
    modal.Image.from_registry(HALO_IMAGE, add_python=None)
    .env(
        {
            # The measurement runs already cached the weights here, so training re-downloads nothing.
            "HF_HOME": "/cache/hf",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            # Container-local: a Modal volume cannot host the Unix socket a dataset
            # worker pool binds, which fails as OSError 95 once the pool is large enough.
            "TMPDIR": "/tmp",
        }
    )
    .add_local_dir(
        str(Path(__file__).parent.parent),
        remote_path=REPO,
        ignore=[
            "__pycache__",
            "*.pyc",
            ".git",
            ".pytest_cache",
            ".ruff_cache",
            ".venv",
            "checkpoints",
            "wandb",
        ],
    )
)
app = modal.App("ft-cyber-auth-training")
cache = modal.Volume.from_name("ft-cyber-auth-cache", create_if_missing=True)


@app.function(image=image, timeout=20 * 60, volumes={"/cache": cache})
def check() -> dict:
    """Proves the published image pulls and carries the stack, before any GPU is billed for it."""
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, transformers, trl, peft; "
            "print(torch.__version__, transformers.__version__, trl.__version__, peft.__version__)",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    dataset = Path("/cache/run/data/sft.jsonl")
    found = {
        "image": HALO_IMAGE,
        "python": sys.version.split()[0],
        "versions": probe.stdout.strip() or probe.stderr.strip()[-400:],
        "repo_present": Path(REPO, "scripts/training/sft.py").exists(),
        "config_present": Path(REPO, STAGES["sft"][1]).exists(),
        "sft_rows": sum(1 for _ in dataset.open()) if dataset.exists() else 0,
    }
    print(json.dumps(found, indent=2), flush=True)
    return found


@app.function(image=image, gpu=GPU, timeout=30 * 60, volumes={"/cache": cache}, cpu=8.0, memory=65536)
def merge(adapter: str, output: str = MERGED) -> dict:
    """Folds a LoRA adapter into its base, so the next stage trains from the policy that sampled."""
    log = Path(f"/cache/logs/merge-{time.strftime('%Y%m%d-%H%M%S')}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        adapter,
        "--output_dir",
        output,
    ]
    with log.open("w") as handle:
        completed = subprocess.run(command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, check=False)
    tail = log.read_text()[-3000:]
    cache.commit()
    if completed.returncode != 0:
        print(tail, flush=True)
        raise RuntimeError(f"merge exited with {completed.returncode}; its log is above")
    produced = Path(output)
    return {"output": output, "files": sorted(p.name for p in produced.glob("*"))[:20], "tail": tail[-800:]}


# 45 minutes: the real arms took 188 and 230 seconds, so this is 11x headroom and still bounded.
@app.function(image=image, gpu=GPU, timeout=60 * 60, volumes={"/cache": cache}, cpu=8.0, memory=65536)
def train(stage: str, overrides: list[str]) -> dict:
    """Runs one training stage and returns what it wrote, with the tail of its log on failure."""
    script, config = STAGES[stage]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = Path(f"/cache/logs/{stage}-{stamp}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    # Its own directory per run: Halo refuses to write over a previous one, and keeping them
    # apart means a smoke run never blocks the real one.
    output = f"/cache/checkpoints/{stage}-{stamp}"
    command = ["python", script, config, f"--output_dir={output}", *overrides]
    started = time.monotonic()
    with log.open("w") as handle:
        completed = subprocess.run(command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, check=False)
    seconds = round(time.monotonic() - started, 1)
    tail = log.read_text()[-4000:]
    cache.commit()
    if completed.returncode != 0:
        print(tail, flush=True)
        raise RuntimeError(f"{stage} exited with {completed.returncode} after {seconds}s; its log is above")
    produced = Path(output)
    return {
        "stage": stage,
        "seconds": seconds,
        "output_dir": output,
        "command": " ".join(command),
        "written": sorted(str(p.relative_to(produced)) for p in produced.rglob("*") if p.is_file())[:40],
        "tail": tail[-1500:],
    }


@app.local_entrypoint()
def main(stage: str = "sft", steps: int = 0, epochs: float = 0.0, lr: float = 0.0) -> None:
    overrides = [f"--max_steps={steps}"] if steps else []
    if epochs:
        overrides.append(f"--num_train_epochs={epochs}")
    if lr:
        overrides.append(f"--learning_rate={lr}")
    result = train.remote(stage, overrides)
    print(f"{result['stage']} finished in {result['seconds']}s -> {result['output_dir']}")
    for name in result["written"]:
        print(f"  {name}")
