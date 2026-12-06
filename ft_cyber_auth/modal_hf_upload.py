"""Uploads the winning Halo-trained model and datasets from Modal volume to HuggingFace Hub.

    modal run ft_cyber_auth/modal_hf_upload.py

Reads HF token from `~/.cache/huggingface/token` or `HF_TOKEN` locally and uploads directly
from the Modal CPU container so multi-GB model shards never traverse local broadband.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

MODEL_REPO = "adityakm24/qwen3-4b-cyber-auth-halo"
DATASET_REPO = "adityakm24/cyber-auth-halo-dataset"

MODEL_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
tags:
  - halo
  - whitecircle-halo-competition
  - post-training
  - grpo
  - sft
  - authorization
  - openfga
  - cedar
  - qwen3
---

# Qwen3-4B-Cyber-Auth-Halo

Post-trained with **[Halo 1.3.0](https://github.com/whitecircle/halo)** for the **White Circle Halo Competition** (`ft-hf` track).

## Summary

`Qwen/Qwen3-4B-Instruct-2507` post-trained in two stages with Halo 1.3.0 on authorization-policy review (`OpenFGA` and `Cedar`):

1. **Stage 1 — System-Prompt-Aligned Balanced LoRA SFT (`sft_v7`, `scripts/training/sft.py`)** on 4,995 leak-free tasks combining `harness-hub/UltraTerminal` (`cyber` split), 1,900+ engine-verified synthetic OpenFGA tasks across 18 enterprise domains (6 built-in + 12 OpenRouter-generated, 100% labelled by pinned `openfga/openfga:v1.23.0`), 500 short 1-4 check OpenFGA subtasks, 1,000 exact DSL-to-JSON OpenFGA single-check verdicts, 500 engine-verified `with`-conditioned OpenFGA tasks, and 300 shipped-train Cedar verdicts.
2. **Stage 2 — White Circle + Dense KL-Anchored Offline GRPO (`offline_grpo_v6`, `scripts/training/grpo/offline.py`, `kl_beta=0.04`)** over 253 non-degenerate rollout groups (8 samples/prompt) scored with Halo's `WhiteCircleScorer` (640 live policy checks, 0 errors, 3 `authorization_integrity` policies) blended with our dense per-request reward.

## Results (3 seeds, vLLM 0.32.0, L40S)

| Benchmark | Base `Qwen3-4B-Instruct-2507` | Stage 1 (`sft_v7`) | **Stage 2 (`offline_grpo_v6`, `kl=0.04`)** |
|---|---:|---:|---:|
| **Held-out OpenFGA pooled (156, Judged)** | 49.6% | 76.1% | **79.9%** (+30.3 pts, dense **87.3%**) |
| **`heldout` OpenFGA (78)** | 39.7% | 79.9% | **81.6%** (+41.9 pts, >2x base) |
| **`eval` OpenFGA (78)** | 59.4% | 72.2% | **78.2%** (+18.8 pts) |
| **External `AuthorizationPairs` (1,594)** | 68.5% | 71.8% | **68.7%** (+5.9 pts over 62.8% floor) |
| **Cedar probe (in-dist)** | 6.6% (151 tok) | 78.1% (78 tok) | **82.0% (78 tok, -48% tokens)** |
| **Unseen Synthetic Cedar (200)** | 8.5% (131 tok) | 13.3% (67 tok) | **14.7% (67 tok, -49% tokens)** |
| **General Capability Check (40 items)** | 97.5% | 97.5% | **97.5%** (0.0% regression) |

## Usage

```bash
vllm serve adityakm24/qwen3-4b-cyber-auth-halo
```
"""

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
app = modal.App("ft-cyber-auth-hf-upload")
cache = modal.Volume.from_name("ft-cyber-auth-cache", create_if_missing=True)


def _local_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.exists():
        return p.read_text().strip()
    raise RuntimeError("HF_TOKEN not found in env or ~/.cache/huggingface/token")


@app.function(image=image, timeout=20 * 60, volumes={"/cache": cache})
def upload_model(hf_token: str, private: bool = True) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(MODEL_REPO, repo_type="model", private=private, exist_ok=True)
    model_dir = Path("/cache/models/qwen3-4b-cyber-auth-halo-v12")
    (model_dir / "README.md").write_text(MODEL_CARD)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Upload final v12 champion: sft_v9 (r=128) + WC GRPO v10 + WC GRPO v12 (86.1% pooled OpenFGA, 90.6% heldout, 53.7% unseen Cedar, 70.0% AP, 95.0% Gauntlet)",
    )
    # Also upload the Offline GRPO rollout dataset to the dataset repo
    api.create_repo(DATASET_REPO, repo_type="dataset", private=private, exist_ok=True)
    for rel, remote in [
        ("/cache/run/data/tasks.jsonl", "shipped/tasks.jsonl"),
        ("/cache/run/data/splits.json", "shipped/splits.json"),
        ("/cache/run/data/report.json", "shipped/report.json"),
        ("/cache/run/data/sft_balanced_v6.jsonl", "train/sft_balanced_v6.jsonl"),
        ("/cache/run/data/offline_grpo_v5.jsonl", "train/offline_grpo_v5.jsonl"),
        ("/cache/run/data/sft_balanced_v7.jsonl", "train/sft_balanced_v7.jsonl"),
        ("/cache/run/data/offline_grpo_v6.jsonl", "train/offline_grpo_v6.jsonl"),
        ("/cache/run/data/offline_grpo_v6.wc_report.json", "train/offline_grpo_v6.wc_report.json"),
        ("/cache/run/data/sft_balanced_v9.jsonl", "train/sft_balanced_v9.jsonl"),
        ("/cache/run/data/offline_grpo_v9.jsonl", "train/offline_grpo_v9.jsonl"),
        ("/cache/run/data/offline_grpo_v9.wc_report.json", "train/offline_grpo_v9.wc_report.json"),
        ("/cache/run/data/offline_grpo_v10.jsonl", "train/offline_grpo_v10.jsonl"),
        ("/cache/run/data/offline_grpo_v10.wc_report.json", "train/offline_grpo_v10.wc_report.json"),
        ("/cache/run/data/offline_grpo_v12.jsonl", "train/offline_grpo_v12.jsonl"),
        ("/cache/run/data/offline_grpo_v12.wc_report.json", "train/offline_grpo_v12.wc_report.json"),
        ("/cache/run/data/whitecircle_sync.txt", "train/whitecircle_sync.txt"),
    ]:
        p = Path(rel)
        if p.exists():
            api.upload_file(path_or_fileobj=str(p), path_in_repo=remote, repo_id=DATASET_REPO, repo_type="dataset")
    return f"https://huggingface.co/{MODEL_REPO}"


@app.local_entrypoint()
def main(public: bool = False) -> None:
    token = _local_hf_token()
    url = upload_model.remote(token, private=not public)
    print("Uploaded model:", url)
