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
    "sft_perfamily": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-perfamily.yaml",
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
    "offline_grpo_v7": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v7.yaml",
    ),
    "sft_v8": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v8.yaml",
    ),
    "offline_grpo_v8": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v8.yaml",
    ),
    "sft_v9": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v9.yaml",
    ),
    "offline_grpo_v9": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v9.yaml",
    ),
    "offline_grpo_v10": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v10.yaml",
    ),
    "sft_v11": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v11.yaml",
    ),
    "offline_grpo_v11": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v11.yaml",
    ),
    "offline_grpo_v12": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v12.yaml",
    ),
    "sft_v13": (
        "scripts/training/sft.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v13.yaml",
    ),
    "offline_grpo_v13": (
        "scripts/training/grpo/offline.py",
        "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v13.yaml",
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
def merge(adapter: str, output: str = MERGED, hf_token: str = "") -> dict:
    """Folds a LoRA adapter into its base, so the next stage trains from the policy that sampled."""
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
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
@app.function(image=image, timeout=40 * 60, volumes={"/cache": cache}, cpu=8.0, memory=131072)
def soup(first: str, second: str, weight: float = 0.5, output: str = "") -> dict:
    """Weight-space average of two merged models: `weight` on the first, the rest on the second.

    No GPU: averaging parameters is memory-bound rather than compute-bound, so this runs on CPU for
    a fraction of the cost of the training it combines.
    """
    import torch  # noqa: PLC0415 - present only inside the image
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must sit in [0, 1]; got {weight}")
    destination = output or f"/cache/models/soup-{Path(first).name}-{Path(second).name}-{int(weight * 100)}"
    started = time.monotonic()
    head = AutoModelForCausalLM.from_pretrained(first, dtype=torch.bfloat16, device_map="cpu")
    tail = AutoModelForCausalLM.from_pretrained(second, dtype=torch.bfloat16, device_map="cpu")
    mixed = tail.state_dict()
    differing = []
    with torch.no_grad():
        for name, tensor in head.state_dict().items():
            if name not in mixed or mixed[name].shape != tensor.shape:
                differing.append(name)
                continue
            mixed[name] = (tensor.float() * weight + mixed[name].float() * (1.0 - weight)).to(torch.bfloat16)
    if differing:
        raise RuntimeError(f"{len(differing)} parameters do not line up, first: {differing[:3]}")
    head.load_state_dict(mixed)
    head.save_pretrained(destination, safe_serialization=True)
    AutoTokenizer.from_pretrained(second).save_pretrained(destination)
    cache.commit()
    return {
        "output": destination,
        "weight_on_first": weight,
        "parameters": len(mixed),
        "seconds": round(time.monotonic() - started, 1),
    }


@app.function(image=image, gpu=GPU, timeout=60 * 60, volumes={"/cache": cache}, cpu=8.0, memory=65536)
def train(stage: str, overrides: list[str], hf_token: str = "") -> dict:
    """Runs one training stage and returns what it wrote, with the tail of its log on failure."""
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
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


@app.function(image=image, gpu=GPU, timeout=15 * 60, volumes={"/cache": cache}, cpu=8.0, memory=65536)
def dryrun_retrain(hf_token: str = "") -> dict:
    """Gauntlet Step 7 2-step clean-checkout smoke test (zero /cache paths in training)."""
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    import yaml
    from huggingface_hub import hf_hub_download

    out = Path("/tmp/gauntlet_step7_dryrun")
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "configs").mkdir(parents=True, exist_ok=True)
    sft_p = hf_hub_download("adityakm24/cyber-auth-halo-dataset", "train/sft_balanced_v9.jsonl", repo_type="dataset")
    grpo1_p = hf_hub_download("adityakm24/cyber-auth-halo-dataset", "train/offline_grpo_v10.jsonl", repo_type="dataset")
    grpo2_p = hf_hub_download("adityakm24/cyber-auth-halo-dataset", "train/offline_grpo_v12.jsonl", repo_type="dataset")
    (out / "data/sft.jsonl").write_text("\n".join(Path(sft_p).read_text().splitlines()[:32]) + "\n")
    (out / "data/grpo1.jsonl").write_text("\n".join(Path(grpo1_p).read_text().splitlines()[:16]) + "\n")
    (out / "data/grpo2.jsonl").write_text("\n".join(Path(grpo2_p).read_text().splitlines()[:16]) + "\n")

    sft_cfg = yaml.safe_load((Path(REPO) / "ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v9.yaml").read_text())
    sft_cfg.update(
        dataset=[str(out / "data/sft.jsonl")],
        output_dir=str(out / "ckpt_sft"),
        max_steps=2,
        eval_strategy="no",
        report_to="none",
    )
    (out / "configs/sft.yaml").write_text(yaml.safe_dump(sft_cfg, sort_keys=False))

    grpo1_cfg = yaml.safe_load((Path(REPO) / "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v10.yaml").read_text())
    grpo1_cfg.update(
        model_name_or_path=str(out / "sft_merged"),
        dataset=[str(out / "data/grpo1.jsonl")],
        output_dir=str(out / "ckpt_grpo1"),
        max_steps=2,
        eval_strategy="no",
        report_to="none",
    )
    (out / "configs/grpo1.yaml").write_text(yaml.safe_dump(grpo1_cfg, sort_keys=False))

    grpo2_cfg = yaml.safe_load((Path(REPO) / "ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v12.yaml").read_text())
    grpo2_cfg.update(
        model_name_or_path=str(out / "grpo1_merged"),
        dataset=[str(out / "data/grpo2.jsonl")],
        output_dir=str(out / "ckpt_grpo2"),
        max_steps=2,
        eval_strategy="no",
        report_to="none",
    )
    (out / "configs/grpo2.yaml").write_text(yaml.safe_dump(grpo2_cfg, sort_keys=False))

    t0 = time.monotonic()
    for label, cmd in [
        ("sft_2step", ["python", "scripts/training/sft.py", str(out / "configs/sft.yaml")]),
        (
            "merge_sft",
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                f"{out}/ckpt_sft/checkpoint-2",
                "--output_dir",
                f"{out}/sft_merged",
            ],
        ),
        ("grpo1_2step", ["python", "scripts/training/grpo/offline.py", str(out / "configs/grpo1.yaml")]),
        (
            "merge_grpo1",
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                f"{out}/ckpt_grpo1/checkpoint-2",
                "--output_dir",
                f"{out}/grpo1_merged",
            ],
        ),
        ("grpo2_2step", ["python", "scripts/training/grpo/offline.py", str(out / "configs/grpo2.yaml")]),
        (
            "merge_final",
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                f"{out}/ckpt_grpo2/checkpoint-2",
                "--output_dir",
                f"{out}/final",
            ],
        ),
    ]:
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False)
        if r.returncode != 0:
            raise RuntimeError(f"{label} failed ({r.returncode}):\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    res = {
        "passed": True,
        "seconds": round(time.monotonic() - t0, 1),
        "final_files": sorted(p.name for p in (out / "final").glob("*"))[:12],
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def blend(first: str, second: str, weight: float = 0.5, output: str = "") -> None:
    """Souping as its own entry point, so it never has to ride on a training stage."""
    print(json.dumps(soup.remote(first, second, weight, output), indent=2))


@app.local_entrypoint()
def main(stage: str = "sft", steps: int = 0, epochs: float = 0.0, lr: float = 0.0) -> None:
    overrides = [f"--max_steps={steps}"] if steps else []
    if epochs:
        overrides.append(f"--num_train_epochs={epochs}")
    if lr:
        overrides.append(f"--learning_rate={lr}")
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.exists():
            tok = tok_path.read_text().strip()
    result = train.remote(stage, overrides, tok)
    print(f"{result['stage']} finished in {result['seconds']}s -> {result['output_dir']}")
    for name in result["written"]:
        print(f"  {name}")
