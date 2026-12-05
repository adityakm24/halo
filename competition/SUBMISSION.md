# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: `modal`, `openrouter`, `lovable`, `white-circle`
- Team lead: @adityakm24
- Branch of the public fork that holds the final code: `ft-cyber-auth`

## What changed and why

`Qwen/Qwen3-4B-Instruct-2507` is post-trained with Halo 1.3.0 on authorization-policy review (`OpenFGA` and `Cedar`), starting from `harness-hub/UltraTerminal` (`cyber` split: 610 Cedar and 390 OpenFGA tasks). All code lives in `ft_cyber_auth/`; nothing in `halo/` changes.

The submitted checkpoint is produced by a clean two-stage Halo pipeline (`bash ft_cyber_auth/retrain.sh`):
1. **Stage 1 (`sft_v7`, `scripts/training/sft.py`):** System-prompt-aligned per-family balanced LoRA SFT over 4,995 leak-free tasks combining the shipped training split (30% empty `openfga-list-objects`, strict 50% Cedar allow), 1,900+ engine-verified synthetic OpenFGA tasks across 18 enterprise domains (6 built-in + 12 OpenRouter-generated, 100% labelled by pinned `openfga/openfga:v1.23.0`), 500 short 1–4 check OpenFGA subtasks, 1,000 exact DSL-to-JSON OpenFGA single-check verdicts, 500 engine-verified `with`-conditioned OpenFGA tasks, and 300 shipped-train Cedar verdicts.
2. **Stage 2 (`offline_grpo_v6`, `scripts/training/grpo/offline.py`, `kl_beta=0.04`):** KL-anchored Offline GRPO over 253 non-degenerate 8-sample rollout groups scored by our dense per-request reward (`ft_cyber_auth/reward.py`) blended with Halo's official `WhiteCircleScorer` across 3 synced `authorization_integrity` policies (640 live policy checks, 0 errors).

## Result

Strict canonical-JSON exact match (unmodified upstream `grading.py`), 3 seeds, temperature 0.7, vLLM 0.32.0 on 1×L40S, plus external `AuthorizationPairs` (1,594 native items with both OpenFGA and Cedar prompts rendered, 1 seed, temp 0) and a 40-item general-capability check (Gauntlet Step 4).

| Arm | Held-out OpenFGA pooled (156) | `heldout` (78) | `eval` (78) | `cedar_probe` (61) | Unseen synth Cedar (200) | `AuthorizationPairs` (1,594) | Gauntlet Step 4 (40) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-4B-Instruct-2507` | 49.6% | 39.7% | 59.4% | 6.6% (151t) | 8.5% (131t) | 68.5% | 97.5% |
| Prior submitted (`offline_grpo_v2`) | 64.3% | 60.7% | 68.0% | 70.5% (78t) | 11.5% (69t) | 72.0%* | 95.0% |
| `sft_v6` + `offline_grpo_v5` (merged) | 75.4% | 76.1% | 74.8% | 80.3% (78t) | 12.5% (68t) | **74.7%** | 97.5% |
| Stage 1 (`sft_v7`) | 76.1% | 79.9% | 72.2% | 78.1% (78t) | 13.3% (67t) | 71.8% | 97.5% |
| **Stage 2 (`offline_grpo_v6`, `kl=0.04`) — submitted (standalone merged)** | **79.7%** *(79.9% adpt)* | **81.2%** | **78.2%** | **82.0% (78t)** | **13.8% (67t)** | **69.6%** | **97.5%** |
| Floor (constant / majority) | 31.4% | — | — | 0.0% | 6.0% | 62.8% | — |

*\*Prior `offline_grpo_v2` ran before fixing a `transfer.py` bug where the 46 Cedar rows received an empty body.*

- **Held-out OpenFGA:** `49.6% -> 79.7%` standalone merged (`+30.1 pts`, `+60.8%` relative; `79.9%` adapter; dense `61.5% -> 87.4%`). `heldout` rises `39.7% -> 81.2%` (>2x base).
- **Cedar token efficiency:** `150.8 -> 78.2` tokens in distribution (`-48%`, accuracy `6.6% -> 82.0%`) and `131.0 -> 67.4` tokens unseen (`-49%`, accuracy `8.5% -> 13.8%`; our disjoint-Cedar `v8` ablation lifts unseen Cedar to `46.0%` strict / `82.8%` dense).
- **General capability:** `97.5% -> 97.5%` (0.0% regression; 100% on general knowledge, math, and tool use).

## How to reproduce

- **Evaluate:** `HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=adityakm24/qwen3-4b-cyber-auth-halo bash ft_cyber_auth/reproduce.sh`
- **Retrain from clean checkout:** `bash ft_cyber_auth/retrain.sh`
- **Model:** `https://huggingface.co/adityakm24/qwen3-4b-cyber-auth-halo`
- **Datasets:** `https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset`
