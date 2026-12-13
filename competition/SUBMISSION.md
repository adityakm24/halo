# Submission — `ft-mistral` (`Mistral-7B-Instruct-v0.3`)

## Track

- Track: `ft-mistral`
- Model: `mistralai/Mistral-7B-Instruct-v0.3`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`
- Team lead: `@adityakm24` (Team MenInBlack; `ft-mistral` lead: `@narayanasastry-rvds`)
- Branch of the public fork that holds the final code: `ft-mistral`

## What changed and why

We post-trained `mistralai/Mistral-7B-Instruct-v0.3` using Halo 1.3.0 (`scripts/training/sft.py` and `scripts/training/grpo/offline.py`) for single-turn static authorization-policy verification across OpenFGA and Cedar. No files inside `halo/` were modified; all training, data preparation, model souping, and evaluation code lives self-contained under `ft_mistral_cyber_auth/`. Because `Mistral-7B-Instruct-v0.3` has no system role, `prompting.py` folds the system prompt into the first user turn identically across training and inference. Combining high-rank LoRA SFT (`r=128, alpha=256`, all 7 linear projections, unpacked per-example gradient weighting to resolve the 85.2%-Cedar vs 13.1%-OpenFGA output-token imbalance), pure on-policy strict-anchored hybrid offline GRPO (DAPO, KL-regularized), and CPU weight-space model souping produced `mistral7b-cyber-auth-v27-champion` with zero overlap against any evaluation split (`0` SHA-256 prompt collisions).

## Result

Headline metric: **pooled held-out union-find-disjoint OpenFGA strict exact-match accuracy (`n=156`, 3 seeds at `T=0.7, top_p=0.95`)** rises from **`0.512821`** (Base) to **`0.835470`** (`+32.26 pts`; greedy `T=0.0`: **`0.846154`**, `+33.33 pts`), while **domain-disjoint unseen Cedar (`n=200`)** rises **`20.0×`–`20.3×`** from **`0.045000`** to **`0.900000`** (3-seed) / **`0.915000`** (greedy). All training ran on `1× H100` (Modal); evaluations ran on dedicated ephemeral `1× L40S` vLLM containers (`max_model_len=8192`, `max_tokens=1024`, unmodified `upstream/grading.py`).

- `unseen_cedar` (`n=200`, 3 seeds `T=0.7`): `0.045000` -> **`0.900000`** (`20.0×` Base; greedy `T=0.0`: **`0.915000`**, `20.3×` Base)
- `pooled_openfga` (`n=156`, 3 seeds `T=0.7`): `0.512821` -> **`0.835470`** (greedy `T=0.0`: **`0.846154`**)
- `cedar_probe` (`n=61`, 3 seeds `T=0.7` & greedy `T=0.0`): `0.000000` -> **`0.918033`**
- `authorizationpairs_language` (`n=200`, third-party OOD): `0.755000` -> **`0.873333`** (3-seed) / **`0.885000`** (greedy)
- `authorizationpairs_native_raw` (`n=1594`, third-party OOD): `0.714555` -> `0.649310` (3-seed) / `0.654329` (greedy) *(Base rubber-stamps ALLOW `87.7%` of the time; `v27-champion` beats Base in Balanced Accuracy on every slice and raises `AP-Cedar` `0.695652 -> 0.739130`)*
- `general_capability_40` (`n=40`, GK/math/logic/JSON): `0.775000` -> **`0.875000`** (`+10.0 pts`, zero forgetting)
- `6-benchmark unweighted average`: `0.467063` -> **`0.841858`** (3-seed) / **`0.848919`** (greedy, `+38.19 pts`)

## How to reproduce

```bash
HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=sastry182003/mistral7b-cyber-auth-v27-champion bash ft_mistral_cyber_auth/reproduce.sh
```

Requires `1` GPU (`H100` or `L40S`) serving `mistralai/Mistral-7B-Instruct-v0.3` (baseline) or `sastry182003/mistral7b-cyber-auth-v27-champion` (trained) via vLLM (`--dtype bfloat16 --max-model-len 8192 --port 8000`). Installs nothing, requires no tokens, downloads public evaluation splits outside the repo tree, and finishes in ~`4` minutes.

## Public Artifacts (HuggingFace)

- Writeup (public HF Space): `https://huggingface.co/spaces/sastry182003/mistral7b-cyber-auth-writeup`
- Model: `https://huggingface.co/sastry182003/mistral7b-cyber-auth-v27-champion`
- Derived Dataset: `https://huggingface.co/datasets/sastry182003/mistral7b-cyber-auth-halo-data`
- X Post: `https://x.com/sastry182003/status/2131936171127435699`

## What it builds on

- `https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3`
- `https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset` (100% engine-verified via `openfga/openfga:v1.23.0` and `@cedar-policy/cedar-wasm@4.15.0`)
- `https://huggingface.co/datasets/Egbertjing/authorizationpairs` (strictly report-only third-party OOD evaluation)
- `https://github.com/whitecircle/halo`

## Limits

Covers single-turn static authorization policy review (OpenFGA + Cedar) only; does not cover multi-turn agentic coding environments. `openfga-check` (`0.8030` greedy) still lags `openfga-list-objects` (`0.8778` greedy) on boolean composition tasks. Raw accuracy on `AuthorizationPairs` native (`0.6543` greedy) sits below Base (`0.7146`) due to Base's `87.7%` ALLOW prior bias despite `v27-champion` winning Balanced Accuracy across every slice. Free-form prose CoT helps `Mistral-7B-Instruct-v0.3` less than 2025 reasoning-native models.

## Acknowledgment

- Rules read and accepted by: `@narayanasastry-rvds`, 2026-12-12
