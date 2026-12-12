#!/usr/bin/env python3
"""CPU-only Modal job to publish merged Mistral-7B v27-champion & derived datasets to public HuggingFace repos.

Prerequisites:
  Create a Modal secret named `hf-token` on profile `halosas3` containing key `HF_TOKEN` (HF Write token):
    modal --profile halosas3 secret create hf-token HF_TOKEN=hf_...

Usage:
  python -c "import sys, truststore; truststore.inject_into_ssl(); from modal.__main__ import main; \
    sys.argv = ['modal', '--profile', 'halosas3', 'run', 'people/narayanasastry-rvds/mistral7b/modal_publish_hf.py']; main()"
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import modal

app = modal.App("mistral7b-publish-hf")
vol = modal.Volume.from_name("mistral-cyber-auth")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.26.0", "hf_transfer>=0.1.8")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

MODEL_CARD = """---
license: apache-2.0
base_model: mistralai/Mistral-7B-Instruct-v0.3
datasets:
- adityakm24/cyber-auth-halo-dataset
language:
- en
tags:
- halo
- cyber-authorization
- openfga
- cedar
- policy-evaluation
- post-training
- grpo
- model-soup
- mistral
pipeline_tag: text-generation
---

# Mistral-7B-Cyber-Auth (`v27-champion`)

Standalone merged `bfloat16` post-trained checkpoint of [`mistralai/Mistral-7B-Instruct-v0.3`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) for single-turn static authorization policy evaluation (**OpenFGA** & **Cedar**), developed by Team MenInBlack for the White Circle **Halo Competition (`ft-mistral` track)** using Halo `1.3.0`.

## Verified Benchmark Results

Every shipped and unseen-Cedar figure is strict exact match scored by the unmodified upstream `UltraTerminal` `grading.py` (`bf150529…`). External `AuthorizationPairs` (`Egbertjing/authorizationpairs`, `1,794` items) is strictly report-only (zero leakage, never trained on or tuned against).

| Benchmark (`n`) | Base `Mistral-7B-Instruct-v0.3` | **`v27-champion` (Greedy `T=0.0`)** | **`v27-champion` (3-Seed `T=0.7, top_p=0.95`)** | Gain vs Base |
|---|---:|---:|---:|---:|
| **Held-Out OpenFGA (`156`, union-find disjoint)** | 51.30% | **84.62%** (`84.6%` eval / `84.6%` heldout) | **83.55% ± 0.98%** | **+33.3 pts** |
| **`cedar_probe` (`61`)** | 0.00% (`196t`) | **91.80%** (`100t`, `-48.7%` tok) | **91.80% ± 1.64%** | **+91.8 pts** |
| **Unseen Disjoint Cedar (`200`, domain-disjoint)** | 4.50% (`166t`) | **91.50%** (`96.2%` dense, `89t`, `-46.4%` tok) | **90.00% ± 1.32%** (`20.0×` base) | **+87.0 pts (`20.3×`)** |
| **External `AP-native` (`1,594`, third-party)** | 71.46% *(Bal 62.7%)* | **65.43%** *(Cedar `73.9%`, Bal `68.0%`)* | **64.93% ± 0.39%** | **+5.3 pts Bal Acc** |
| **External `AP-language` (`200`, third-party)** | 75.50% | **88.50%** *(AUC `0.938`)* | **87.33% ± 1.04%** | **+13.0 pts** |
| **General Capability (`40`, GK/math/logic/tool)** | 77.50% | **87.50%** | **87.50% ± 2.50%** | **+10.0 pts** |
| **6-Benchmark Average** | 46.80% | **84.89%** | **84.19% ± 0.50%** | **+38.09 pts** |

- **Format & Efficiency (`0` tool calls, single-turn):** `100.0%` first-pass valid canonical JSON, `0.0%` truncation across all splits and seeds; **`-45.4%` raw output tokens** (`112.1 -> 61.2` tok/task across the `417` structured tasks) and **`-86.9%` (`7.6×` lower) tokens per solved task** (`525.2 -> 68.8`; **`37.9×` lower** on Unseen Cedar: `3,679.6 -> 97.1` tok/solve).

## Training Data & Zero-Leakage Guarantee

- **Primary engine-verified dataset:** [`adityakm24/cyber-auth-halo-dataset`](https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset) (`openfga/openfga:v1.23.0` and `@cedar-policy/cedar-wasm@4.15.0` deterministic engine labels — zero LLM-generated labels).
- **Zero leakage:** `0` exact SHA-256 prompt collisions against held-out OpenFGA (`156`), `cedar_probe` (`61`), domain-disjoint Unseen Cedar (`200`), and `Egbertjing/authorizationpairs` (`1,794`).

## Usage (vLLM / Transformers)

Note: `Mistral-7B-Instruct-v0.3` has no native `system` chat role; fold system instructions into the start of the first `user` turn (`f"{system_prompt}\\n\\n{user_prompt}"`).

```python
from vllm import LLM, SamplingParams

llm = LLM(model="{model_repo}", dtype="bfloat16", max_model_len=8192)
params = SamplingParams(temperature=0.0, max_tokens=1024)
outputs = llm.chat([[{"role": "user", "content": prompt}]], sampling_params=params)
```
"""

DATASET_CARD = """---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- halo
- cyber-authorization
- openfga
- cedar
- grpo
- cot-rft
---

# Mistral-7B Cyber-Auth Derived Training Splits (Halo 1.3.0)

Derived SFT, Offline Frontier-GRPO, and Chain-of-Thought RFT training splits generated strictly from the engine-verified training pool of [`adityakm24/cyber-auth-halo-dataset`](https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset) for our `Mistral-7B-Instruct-v0.3` post-training campaign (`ft-mistral` track).

## Zero-Leakage Guarantee
- **`0` SHA-256 prompt overlaps** against held-out OpenFGA (`156`), `cedar_probe` (`61`), and domain-disjoint `synthetic_cedar_matched` (`200`).
- **Zero external eval leakage:** `Egbertjing/authorizationpairs` (`1,794`) was never touched during training, rollout sampling, or trace filtering.

## Files Included
- `data/sft_v26_unpacked.jsonl` — Unpacked Stage-1 SFT dataset (`11,200` rows: `sft_v21` + `605` fresh engine-verified `reward >= 0.9999` OpenFGA tasks).
- `data/offline_grpo_v27_frontier.jsonl` — Pure on-policy `G=12` Frontier GRPO groups (`857` non-degenerate groups: `485` OpenFGA, `350` Cedar, `22` Verdict).
- `data/sft_v29_verdict_pure.jsonl` — Isolated `2,950` single-token balanced verdict rows from `sft_v21.jsonl` (batch-token-averaging calibration fix).
- `data/cot_rft_mistral_self.jsonl` — `2,420` self-sampled `Mistral-7B` CoT RFT traces (`G=6` filtered by deterministic engine labels).
- `data/cot_rft_qwen3_concise.jsonl` — `2,282` concise 4–6 bullet (`~185`-token) CoT traces filtered by deterministic engine labels (`v32` concise CoT).
- `data/cot_grpo_v31_v29_frontier.jsonl` — `172` hardest on-policy Frontier GRPO groups from `v29-s180`.
"""

DATASET_FILES = [
    "sft_v26_unpacked.jsonl",
    "offline_grpo_v27_frontier.jsonl",
    "sft_v29_verdict_pure.jsonl",
    "cot_rft_mistral_self.jsonl",
    "cot_rft_qwen3_concise.jsonl",
    "cot_grpo_v31_v29_frontier.jsonl",
]


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-token")],
    cpu=4,
    memory=8192,
    timeout=1800,
)
def publish(
    model_repo_name: str = "mistral7b-cyber-auth-v27-champion",
    dataset_repo_name: str = "mistral7b-cyber-auth-halo-data",
    also_upload_v29: bool = False,
    namespace: str = "",
) -> dict:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in Modal secret `hf-token`.")

    api = HfApi(token=token)
    who = api.whoami()
    owner = namespace.strip() or who["name"]
    model_repo = f"{owner}/{model_repo_name}"
    dataset_repo = f"{owner}/{dataset_repo_name}"

    print(f"Authenticated as: {who['name']} -> publishing to {model_repo} and {dataset_repo}")

    # 1. Create & upload v27-champion merged model (public)
    api.create_repo(repo_id=model_repo, repo_type="model", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        card_path = Path(tmp) / "README.md"
        card_path.write_text(MODEL_CARD.replace("{model_repo}", model_repo))
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=model_repo,
            repo_type="model",
            commit_message="Add model card for Mistral-7B v27-champion",
        )
    api.upload_folder(
        folder_path="/vol/models/mistral7b-cyber-auth-v27-champion",
        repo_id=model_repo,
        repo_type="model",
        commit_message="Upload merged bf16 weights for mistral7b-cyber-auth-v27-champion",
    )
    print(f"Uploaded model: https://huggingface.co/{model_repo}")

    v29_url = None
    if also_upload_v29:
        v29_repo = f"{owner}/mistral7b-cyber-auth-v29-verdict"
        api.create_repo(repo_id=v29_repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path="/vol/models/mistral7b-v29-s180-merged",
            repo_id=v29_repo,
            repo_type="model",
            commit_message="Upload merged bf16 weights for mistral7b-v29-s180-merged",
        )
        v29_url = f"https://huggingface.co/{v29_repo}"
        print(f"Uploaded v29 model: {v29_url}")

    # 2. Create & upload derived zero-leakage datasets (public)
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        dcard_path = Path(tmp) / "README.md"
        dcard_path.write_text(DATASET_CARD)
        api.upload_file(
            path_or_fileobj=str(dcard_path),
            path_in_repo="README.md",
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message="Add dataset card for Mistral-7B derived splits",
        )
    uploaded_data = []
    for fname in DATASET_FILES:
        src = Path("/vol/data") / fname
        if src.exists():
            api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=f"data/{fname}",
                repo_id=dataset_repo,
                repo_type="dataset",
                commit_message=f"Upload derived split data/{fname}",
            )
            uploaded_data.append(f"data/{fname}")
    print(f"Uploaded dataset: https://huggingface.co/datasets/{dataset_repo} ({len(uploaded_data)} files)")

    return {
        "model_url": f"https://huggingface.co/{model_repo}",
        "dataset_url": f"https://huggingface.co/datasets/{dataset_repo}",
        "v29_url": v29_url,
        "dataset_files": uploaded_data,
    }


@app.local_entrypoint()
def main(
    model_repo_name: str = "mistral7b-cyber-auth-v27-champion",
    dataset_repo_name: str = "mistral7b-cyber-auth-halo-data",
    also_upload_v29: bool = False,
    namespace: str = "",
):
    res = publish.remote(
        model_repo_name=model_repo_name,
        dataset_repo_name=dataset_repo_name,
        also_upload_v29=also_upload_v29,
        namespace=namespace,
    )
    print("PUBLISHED:", res)
