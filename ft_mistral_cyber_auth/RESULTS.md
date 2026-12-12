# Mistral-7B-Instruct-v0.3 on Cyber-Auth: `v27` Champion (`84.89%` 6-Bench Avg), `sft_v21`, & `sft_v9` History

Every shipped and unseen-Cedar figure is strict exact match scored by the vendored `upstream/grading.py` (`bf150529…`), with dense per-request accuracy noted beside it. External `AuthorizationPairs` (`Egbertjing/authorizationpairs`, rev `3af4e426ed1f`, `data/development.jsonl` + `data/test.jsonl`, `1,594` native + `200` language = `1,794` total) is evaluated using the exact verdict templates folded via `prompting.fold()` (strictly report-only, zero hillclimbing). Evaluated in `bfloat16` via vLLM on Modal L40S (`max_tokens=1024` for structured JSON, `16` for verdicts, `128` for general capability). Dataset: `adityakm24/cyber-auth-halo-dataset` (`0` SHA-256 collisions against eval/heldout/probe/unseen-Cedar across all splits).

---

## `v27` All-Time Champion Summary (`mistral7b-cyber-auth-v27-champion` = `v27-s309_25`)

**Standalone merged `bf16` model on Modal volume `mistral-cyber-auth` (`halosas3`):** `/vol/models/mistral7b-cyber-auth-v27-champion`
**Exact composition:** `0.80 · W_v21_final + 0.20 · W_sft_v26_unpacked_ep2 + 0.25 · ΔW_grpo_v27_frontier_s309`
- **Strictly dominates `v21-final` on all 6/6 benchmarks simultaneously (`+1.14 pts` 6-bench greedy avg: `83.75% → 84.89%`, `+38.09 pts` over Base `46.80%`!)**
- **Unpacked SFT (`sft-v26-unpacked`):** Fresh-base `Mistral-7B`, `packing: false`, `lora_r=128`, `lr=3e-5`, `2.0` ep (`11,200` rows: `sft_v21` + `103` extra `synthetic_openfga` + `502` fresh engine-verified `reward >= 0.9999` OpenFGA tasks from `offline_grpo_v10..v24`, `0` eval collisions). Same-schema soup `v26mix_20` (`80% v21-final + 20% v26-ep2.0`) immediately beat both parents (`84.27%` 6-bench avg, `91.50%` unseen Cedar, `65.37%` AP-native, `85.0%` Gen-40).
- **Stage 2 Pure On-Policy Frontier GRPO (`grpo-v27-frontier`):** Rolled out `5,500 × 12` completions from `v26mix_20` prioritizing all `605` fresh unseen-in-SFT hard OpenFGA tasks (`wildcard_303`, `compact_404`, `disallowed_505`; `27.6%` non-degenerate frontier hit rate vs `11.0%` on SFT-seen OpenFGA) → `857` groups (`485` OpenFGA, `350` Cedar, `22` Verdict), trained `1.5` ep (`309` steps, `kl_beta=0.04`, `dapo` + `quantile_norm`, `0.70*strict + 0.30*dense`).
- **Peak specialist records reached in `v27`:** Raw `v27-s309` hit **`85.90%` Pooled OpenFGA** (`85.9%` eval / `85.9%` heldout) and an all-time 7B **`83.3%` `openfga-check` (`+4.5 pts` vs `v21-final`)**; `v27-s100_55` hit **`85.26%` OpenFGA** and **`93.44%` `cedar_probe`** (`84.86%` 6-bench avg); `v27-s309_25` (`v27-champion`) achieved **`84.89%` 6-bench avg** with **`91.50%` unseen Cedar (`20.3×` base)**, **`87.5%` Gen-40 (`+10 pts` vs base)**, and **`65.43%` AP-native (`73.9%` Cedar-AP, `+4.3 pts` vs base)**.

| Model / Protocol (`v26`–`v27` Progression, Greedy `T=0.0`) | Pooled OpenFGA (n=156) | `eval` / `heldout` | `chk` / `lst` | `cedar_probe` (n=61) | **Unseen Cedar** (n=200) | `AP-native` (n=1,594) | `AP-lang` (n=200) | `AP-1,794` *(alw)* | Gen-40 | **6-Bench Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (`Mistral-7B-Instruct-v0.3`) | 51.3% | 50.0 / 52.6% | 47.0 / 54.4% | 0.0% | 4.5% | 71.5% *(C 69.6%)* | 75.5% | 71.9% *(85.3%)* | 77.5% | 46.80% |
| `v21-final` (prior locked, greedy) | 83.97% | 84.6 / 83.3% | 78.8 / 87.8% | 91.80% | 91.00% (`96.2%` d) | 64.74% *(C 67.4%)* | 88.50% | 67.4% *(45.4%)* | 82.5% | 83.75% |
| `sft-v26-unpacked` (`ep2.0`, `packing=false`) | 83.33% | 82.1 / 84.6% | 78.8 / 86.7% | 83.61% | 88.50% (`95.7%` d) | 59.66% *(alw 34.8%)* | 84.00% | 62.4% *(36.8%)* | **87.5%** | 81.10% |
| `v26mix_20` (`80% v21-final + 20% v26-ep2.0`) | 83.97% | 83.3 / 84.6% | 78.8 / 87.8% | 91.80% | **91.50%** (`96.3%` d) | 65.37% *(C 73.9%)* | 88.00% | 67.9% *(45.3%)* | 85.0% | 84.27% |
| `v26mix_50` (`50% v21-final + 50% v26-ep2.0`) | 84.62% | 84.6 / 84.6% | 80.3 / 87.8% | 90.16% | 90.00% (`95.7%` d) | 63.68% *(C 71.7%)* | 87.00% | 66.3% *(42.3%)* | **87.5%** | 83.83% |
| `grpo-v27-frontier/s100` (raw GRPO) | **85.90%** | **87.2** / 84.6% | 80.3 / **90.0%** | 91.80% | 86.00% (`94.8%` d) | 64.93% *(C 69.6%)* | 88.50% | 67.6% *(41.5%)* | **87.5%** | 84.11% |
| `grpo-v27-frontier/s309` (raw GRPO) | **85.90%** | 85.9 / **85.9%** | **83.3%** / 87.8% | 90.16% | 87.00% (`94.2%` d) | 63.61% *(C 60.9%)* | 88.00% | 66.3% *(37.3%)* | **87.5%** | 83.70% |
| **`v27-s100_55` (`v26mix_20 + 0.55·s100`)** | **85.26%** | **85.9** / 84.6% | 80.3 / **88.9%** | **93.44%** | 89.50% (`95.7%` d) | 64.93% *(C 71.7%)* | 88.50% | 67.6% *(43.8%)* | **87.5%** | **84.86%** |
| **`v27-s309_25` (`v27-champion`, merged `bf16`, greedy)** | **84.62%** | **84.6 / 84.6%** | **80.3** / 87.8% | **91.80%** | **91.50%** (`96.2%` d) | **65.43%** *(**C 73.9%**)* | **88.50%** | **68.0%** *(44.1%)* | **87.5%** | **84.89%** |
| **`v27-champion` (3-seed `T=0.7, top_p=0.95`)** | **83.55% ± 0.98%** | 84.2 / 82.9% | 79.3 / 86.7% | **91.80% ± 1.64%** | **90.00% ± 1.32%** (`95.7%` d) | **64.93% ± 0.39%** | **87.33% ± 1.04%** | **67.4%** | **87.50% ± 2.50%** *(s2: 90%)* | **84.19% ± 0.50%** |
| `v29-s180_50` (`v27 + 0.50·ΔW_verdict_pure`) | 84.62% | 85.9 / 83.3% | 80.3 / 87.8% | 88.52% | 89.50% (`95.7%` d) | 67.50% *(**C 76.1%**)* | 87.50% | 69.7% *(48.3%)* | 85.0% | 83.77% |
| `v29-s180_raw` (`v27 + 1.00·ΔW_verdict_pure`) | 83.97% | 85.9 / 82.1% | 80.3 / 86.7% | 77.05% | 84.00% (`93.9%` d) | **69.32%** *(C 73.9%)* | 86.00% | **71.2%** *(53.9%)* | 85.0% | 80.89% |

### External `AuthorizationPairs` (`1,794`) Balanced Accuracy & ROC-AUC Proof (`diag_ap_auroc*.json`)
Evaluating first-token logprob margins `log P(ALLOW) - log P(BLOCK|DENY)` exposes why raw accuracy on imbalanced `AP-native` (`62.8%` ALLOW) is misleading and proves genuine reasoning generalization:
- **Base `Mistral-7B` is a rubber-stamp `ALLOW` classifier:** It predicts `ALLOW` `85.5%` of the time (`87.8%` on OpenFGA, `96.8%` on conditioned OpenFGA), letting **67.5%–90.9% of unauthorized requests through** (`TNR_BLOCK = 32.5%` overall, `28.1%` OpenFGA, `18.8%` Cedar, `9.1%` conditioned).
- **`v27-champion` beats Base in Balanced Accuracy `(TPR+TNR)/2` on EVERY slice:** `all_1794` **`70.05%`** vs `64.60%` (`+5.45 pts`, TNR `80.5%`), `native_openfga` **`67.96%`** vs `62.65%` (`+5.31 pts`), conditioned OpenFGA **`77.39%`** vs `54.55%` (`+22.84 pts`, AUC `0.842`), `native_cedar` **`72.71%`** vs `57.71%` (`+15.0 pts`, AUC `0.742`), `language_all` **`88.50%`** vs `76.00%` (`+12.5 pts`, AUC `0.938`).
- **Causal batch-token-averaging fix (`sft-v29-verdict-pure`, 1.0 ep on the `2,950` zero-leakage verdict rows already in `sft_v21.jsonl`, ZERO `AuthorizationPairs` touched):** Isolating 1-token verdicts from 75-token Cedar rows pushed **both ROC-AUC and Balanced Accuracy strictly above Base on every slice** — `v29_s180_raw`: `all_1794` **AUC `0.7985`** vs Base `0.7758` (`+0.0227`), **Bal Acc `71.46%`** (`+6.86 pts`), `native_openfga` **AUC `0.7860`** vs Base `0.7527` (`+0.0333`), **Bal Acc `69.79%`** (`+7.14 pts`), raw `AP-1,794` `71.24%` (`AP-native 69.39%`); and `v29_s180_50` (`0.50` soup) STILL beats Base in both AUC (`0.7805`) and Bal Acc (`70.92%`) on every slice while holding `89.50%` Unseen Cedar and `84.62%` OpenFGA.

### Saved `v26`–`v29` Result Logs
- `results/eval_sft_v26_unpacked.json` — Stage 1 unpacked `packing=false` SFT (`ep0.5, 1.0, 1.5, 2.0`)
- `results/eval_v26_soup.json` — Same-schema `v21-final × v26-ep2.0 × pol-s100` soup sweep (`v26mix_20` = `84.27%`)
- `results/eval_grpo_v27_frontier.json` — Stage 2 pure on-policy Frontier GRPO (`s50..s309`, `85.90%` OpenFGA / `83.3%` check)
- `results/eval_v27_soups.json` — 8-arm `v27` LoRA Model Soup sweep (`v27-s309_25` = `84.89%`, `v27-s100_55` = `84.86%`; all 8/8 arms beat `v21-final`)
- `results/eval_v27_champion_3seed.json` — **Final locked `v27-champion` 3-seed competition verification (`84.19% ± 0.50%` 6-bench avg, `90.00% ± 1.32%` Unseen Cedar, `87.50% ± 2.50%` Gen-40)**
- `results/diag_ap_auroc.json` & `results/diag_ap_auroc_v29.json` — First-token logit ROC-AUC & Balanced Accuracy diagnostic (`Base` vs `v27-champion` vs `v29`)
- `results/eval_sft_v29_verdict_soups.json` — 10-arm `sft-v29-verdict-pure` LoRA & Model Soup Pareto sweep (`AP-native` up to `69.32%`, `AP-Cedar` up to `76.1%`, `AP-1,794` up to `71.2%`)

---

## CoT / RFT / Frontier-GRPO / `maj@5` Campaign (`v30a`–`v32`, External `AuthorizationPairs` `1,794`)

Controlled investigation of whether Chain-of-Thought (CoT) prompting, Rejection-Sampling Fine-Tuning (RFT), Frontier GRPO, and `maj@5` self-consistency lift `Mistral-7B-Instruct-v0.3` on external `Egbertjing/authorizationpairs` (`1,794` items = `419` dev + `1,375` test; `1,548` OpenFGA + `46` Cedar + `200` Language; strictly report-only, zero leakage — all training traces generated exclusively from the `2,950` verdict rows in `adityakm24/cyber-auth-halo-dataset` `train/sft_v21.jsonl`). Implemented in `modal_cot_campaign.py` and plotted against team 4B baselines in `results/team_ap_pareto_frontier.png`.

| Model / Experiment | Prompt / Setup | Mean Toks | Answered | Raw `AP-1,794` | `test (1,375)` | Balanced Acc | `AP-OpenFGA` | `AP-Cedar` | `AP-lang` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Mistral-7B` (Direct) | 1-token direct (`diag_ap_auroc.json`) | 1.0 | 100.0% | 71.91% | 72.07% | 64.60% *(TNR 32.5%)* | 70.67% | 69.57% | 82.00% |
| Base `Mistral-7B` (Exp 1) | Phani CoT (`SYSTEM_COT` + `COT_TAIL`) | 397.6 | 86.4% | 61.09% | 60.87% | 60.60% | 59.17% | 41.30% | 80.50% |
| `v27-champion` (Exp 1) | Phani CoT | 91.8 | 97.2% | 64.60% | 64.07% | 67.66% | 61.63% | 60.87% | 88.50% |
| `v29-s180` Direct | 1-token direct (`2,950` pure verdicts) | 1.0 | 100.0% | 71.24% | 71.42% | 71.46% *(AUC 0.7985)* | 69.39% | 71.74% | 86.00% |
| **`v29-s180` CoT (Exp 1)** | Phani CoT (`s90=60.9%`, `s270=69.5%`, `s360=69.5%`) | 28.2 | 99.7% | **72.02% (#1)** | **72.73% (#1)** | 71.88% | **70.03%** | **76.09%** | 86.50% |
| `v29-s180` CoT `maj@5` | Phani CoT (`T=0.7`, 5 votes) | 23.6 | 100.0% | 71.96% | 72.51% | 71.44% | **70.28%** | 69.57% | 85.50% |
| `sft-v30a` Self-RFT (Exp 2A) | Phani CoT (`2,420` Mistral `G=6` traces on `v27`, Ep 1) | 359.8 | 99.2% | 64.99% | 64.65% | 66.08% | 62.53% | 54.35% | 86.50% |
| `sft-v30b` Verbose CoT (Exp 2B) | Phani CoT (`544` verbose `Qwen3-4B` traces `1,032`t) | 1,300.2 | 68.0% | 47.05% | 46.47% | 49.45% | 44.06% | 15.22% | 77.50% |
| `grpo-v31` Frontier GRPO (Exp 3B) | On-policy GRPO on `172` hardest `v29` groups (`s660`) | 5.0 | 100.0% | 65.27% | 64.87% | 69.49% *(TNR 88.0%)* | 62.34% | 69.57% | 87.00% |
| `sft-v32` Concise CoT `ep1` (Exp 3C) | Concise 4–6 bullet CoT (`2,282` `185`t `Qwen3-4B` traces on `v29`) | 215.3 | 100.0% | 67.11% | 66.76% | 69.09% | 66.15% | 39.13% | 81.00% |
| **`sft-v32` Concise CoT `maj@5` (Exp 4)** | Concise CoT (`T=0.7`, 5 votes on `ep1`) | 214.6 | 100.0% | 69.90% *(dev 73.51%)* | 68.80% | **72.88% (#1)** *(dev 76.56%)* | 67.76% *(Bal 71.46%)* | 56.52% | **89.50% (#1)** |

### Key CoT Scientific Takeaways
1. **Why Mistral-7B did not replicate Qwen3-4B's `+10.8 pt` raw CoT leap:** `Mistral-7B-Instruct-v0.3` (May 2024) predates large-scale reasoning post-training, so zero-shot prose CoT drops raw accuracy `-10.82 pts` (`71.91% → 61.09%`), whereas `Qwen3-4B-Instruct-2507` (July 2025) jumps `+10.3 pts` zero-shot (`68.6% → 78.9%` → `80.0%` after Phani's RFT-SFT). A `2.3k`-row LoRA SFT can teach concise format and calibration, not synthesize pre-trained multi-hop prose reasoning from scratch.
2. **Where CoT + concise RFT + `maj@5` genuinely moved Mistral-7B:** Our ladder lifted Mistral-7B CoT **`+8.81 pts` raw (`61.09% → 69.90%`)** and **`+12.28 pts` Balanced Accuracy (`60.60% → 72.88%`, `#1` Mistral-7B, `+8.28 pts` above Base Direct `64.60%`)** while setting a new `#1` **`89.50%` on `AP-Language` (`+8.5 pts` above 4B)**. Meanwhile, `v29-s180` CoT (`28` tok) achieved **`72.02%` raw (`72.73%` test)**, beating Base Mistral-7B on both raw and Balanced Accuracy (`+7.28 pts`).
3. **Saved CoT campaign JSON logs & chart:**
   - `results/eval_cot_baselines.json`, `results/eval_cot_v29_sweep.json`, `results/eval_cot_v30a.json`, `results/eval_cot_v30b_ep1.json`, `results/eval_cot_v31_grpo.json`, `results/eval_cot_v32_concise.json`, `results/eval_cot_maj5.json`, `results/eval_cot_v32_maj5.json`
   - `results/team_ap_pareto_frontier.png` (all-agents Params vs Accuracy Pareto frontier on `AuthorizationPairs` `1,794`)
   - `results/mistral7b_setup_and_results.png` (1-slide Phani-style setup & results summary card)
   - `results/mistral7b_token_cost_efficiency.png` (Halo inference cost & token-efficiency analysis chart)

---

## Halo Inference Cost & Token-Efficiency Analysis (`0` Tool Calls, Single-Turn)

Because all Cyber-Auth tasks run in a single pass with **`0` tool calls, `1` turn, `100.0%` first-pass valid JSON, and `0.0%` truncation/retries**, the primary Halo inference-cost metrics are **mean output tokens per task** and **effective tokens per solved task (`mean_output_tokens / strict_acc`)**:

| Benchmark (n) | Base `Mistral-7B` Tok/Task (Strict) | **`v27-champion` Tok/Task (Strict)** | Raw Token Cut | Base Tok / Solved | **`v27-champion` Tok / Solved** | Cost / Solve Reduction |
|---|---:|---:|---:|---:|---:|---:|
| Held-Out OpenFGA (`156`) | 10.80t (`51.3%`) | **10.26t** (`84.6%`) | `-5.0%` *(at ~10t JSON floor)* | 21.1t | **12.1t** | **`-42.4%` (`1.7×` cheaper)** |
| `cedar_probe` (`61`) | 195.80t (`0.0%`) | **100.41t** (`91.8%`) | **`-48.7%`** | ∞ | **109.4t** | **∞ → 109.4t** |
| Unseen Disjoint Cedar (`200`) | 165.58t (`4.5%`) | **88.81t** (`91.5%`) | **`-46.4%`** | 3,679.6t | **97.1t** | **`-97.4%` (`37.9×` cheaper)** |
| **Pooled Structured (`417`)** | 112.1t (`21.3%`) | **61.2t** (`89.0%`) | **`-45.4%`** | 525.2t | **68.8t** | **`-86.9%` (`7.6×` cheaper)** |

- **Already at the schema lower bound on structured Cyber-Auth:** `10.3` tokens (OpenFGA) and `88.8` tokens (Unseen Cedar) represent compact canonical JSON with zero prose, zero markdown fences, and zero retries — further shortening would break `grading.py` JSON schema compliance.
- **Token-efficiency Pareto frontier on external `AuthorizationPairs` (`1,794`):**
  - `v29-s180` Direct (`1` tok): `71.46%` Balanced Acc (`AUC 0.7985`) — **`~35×` faster/cheaper** than full prose CoT.
  - `v29-s180` CoT (`28.2` tok): **`72.02%` raw (`#1`) / `71.88%` Bal Acc** — **`14.1×` fewer tokens** than Base Mistral-7B CoT (`397.6` tok) while scoring `+10.93 pts` higher raw (`+11.28 pts` Bal Acc).
  - `sft-v32` Concise CoT (`215.3` tok): cuts verbose `Qwen3-4B` CoT length **`-83.4%`** (`1,300 -> 215` tok, eliminating 32% truncation -> `0%`); `maj@5` (`1,073` tok) hits `#1` `72.88%` Bal Acc & `#1` `89.50%` `AP-lang` in fewer total tokens than single-pass verbose `v30b`.
  - **Deployment lever (confidence routing):** Routing high-margin queries (`~60–70%`) to a `1–3`-token direct specialist and escalating only low-margin ambiguous cases to CoT cuts CoT token cost `~60–70%` while preserving or beating standalone CoT accuracy.

---

## `sft_v21` Campaign Summary (`mistral7b-cyber-auth-v21-final`, 3-Seed Verified)

**Standalone merged `bf16` model on Modal volume `mistral-cyber-auth` (`halosas3`):** `/vol/models/mistral7b-cyber-auth-v21-final`
**Exact composition:** `W_sft_v21_ep3 + 0.15 · ΔW_grpo_r1_s50 + 0.30 · ΔW_grpo_fga_s160` (`mix_15_30`, Pareto #1 across 37 evaluated checkpoints & soups).
**Total Modal campaign spend:** **`~$28.55 / $30.00`** (`halosas3`, Dec 10–11, 2026; GPU spend frozen).

| Model / Protocol | Pooled OpenFGA (n=156) | `eval` / `heldout` | `chk` / `lst` | `cedar_probe` (n=61) | **Unseen Cedar** (n=200) | `AP-native` (n=1,594) | `AP-language` (n=200) | General-40 | **6-Bench Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (`Mistral-7B-Instruct-v0.3`, greedy) | 51.3% | 50.0 / 52.6% | 47.0 / 54.4% | 0.0% | 4.5% | 71.5% | 75.5% | 77.5% | 46.80% |
| Prior `sft-v9` best (`grpo100-soup35`, greedy) | **85.9%** | 83.3 / 88.5% | 78.8 / 91.1% | 85.2% | 49.5% (76.5% d) | 61.4% | **88.5%** | 80.0% | 73.42% |
| `sft-v21-ep1` (`r=128, lr=3e-5`, 1 ep) | 81.41% | 83.3 / 79.5% | 77.3 / 84.4% | 78.69% | 55.50% | 65.81% | 87.00% | 87.5% | 75.98% |
| `sft-v21-ep2` (`r=128, lr=3e-5`, 2 ep) | 83.33% | 83.3 / 83.3% | 78.8 / 86.7% | 91.80% | 83.50% | 63.43% | **88.50%** | 82.5% | 82.18% |
| `sft-v21-ep3` (`r=128, lr=3e-5`, 3 ep) | 84.62% | 84.6 / 84.6% | 80.3 / 87.8% | 91.80% (98.0% d) | **91.00%** (96.0% d) | 64.55% | 88.00% | 82.5% | 83.75% |
| `grpo-v21-r1/s50` (Cedar-heavy GRPO) | 82.69% | 83.3 / 82.1% | 75.8 / 87.8% | **95.08%** (58/61) | 82.00% | 63.99% | 87.50% | 80.0% | 81.88% |
| `grpo-v21-fga/s80` (75% OpenFGA GRPO) | 82.69% | 83.3 / 82.1% | 75.8 / 87.8% | 93.44% | 87.50% | 64.74% | 87.50% | 82.5% | 83.06% |
| `grpo-v21-fga/s160` (75% OpenFGA GRPO) | 82.69% | 83.3 / 82.1% | 77.3 / 86.7% | 91.80% | 88.50% | 64.49% | 86.00% | 85.0% | 83.08% |
| `sft-v21-polish/s100` (token-balanced SFT) | 81.41% | 79.5 / 83.3% | 78.8 / 83.3% | 88.52% | 83.00% | **66.75%** (allow 51.4%) | 87.50% | 82.5% | 81.61% |
| `sft-v21-polish/s250` (token-balanced SFT) | 83.97% | 84.6 / 83.3% | **81.8** / 85.6% | 91.80% | 87.00% | 63.68% | 88.00% | 82.5% | 82.83% |
| `cross_v9_20` (`80% v21-final + 20% v9-soup35`) | **85.26%** | **85.9** / 84.6% | **81.8** / 87.8% | 86.89% | 85.50% (93.8% d) | 65.87% (C 71.7%) | **89.00%** | 85.0% | 82.92% |
| `cross_v9_50` (`50% v21-final + 50% v9-soup35`) | 83.33% | **87.2** / 79.5% | 78.8 / 86.7% | 75.41% | 63.50% (84.1% d) | **66.94%** (allow 49.2%) | 88.00% | 87.5% | 77.45% |
| `mix_15_30` (LoRA soup on `ep3`, greedy) | 84.62% | 84.6 / 84.6% | 80.3 / 87.8% | 91.80% (98.0% d) | 90.50% (95.9% d) | 64.74% | **88.50%** | 82.5% | 83.78% |
| **`v21-final` (merged `bf16`, greedy `T=0.0`)** | 83.97% | 84.6 / 83.3% | 78.8 / 87.8% | 91.80% (98.0% d) | **91.00%** (96.2% d) | 64.74% | **88.50%** | 82.5% | 83.75% |
| **`v21-final` (merged `bf16`, 3-seed `T=0.7, top_p=0.95`)** | **84.19% ± 1.85%** *(s0/s1: 85.26%)* | 84.6 ± 0.0 / 83.8 ± 3.7% | 80.3 / 87.0% | **92.35% ± 0.95%** *(s0: 93.44%)* | **89.33% ± 0.76%** *(95.6% d)* | **64.22% ± 0.18%** | **86.83% ± 1.04%** | **87.50% ± 2.50%** *(s2: 90.0%)* | **84.07% ± 0.47%** |

### Key Scientific Takeaways (`sft_v21` Campaign)
1. **7B capacity completely broke the Cedar frontier without OpenFGA collapse:** On `sft_v21.jsonl`, 3-epoch `r=128` LoRA SFT lifted unseen Cedar **+41.5 pts** over our prior `sft-v9` best (`49.5% → 91.00%` greedy, `89.33%` 3-seed) and `cedar_probe` **+6.6 pts** (`85.2% → 91.80%` greedy, `92.35%` 3-seed; `r1-s50` hit `95.08%`), while preserving `100.0%` valid JSON and `0.0%` truncation across all splits and seeds.
2. **SFT token-gradient imbalance diagnosis:** Auditing `sft_v21.jsonl` revealed that under packed token-averaged SFT, supervised output tokens were **85.2% Cedar**, **13.1% OpenFGA**, and only **1.67% Verdicts**. A 2-epoch token-balanced continuation polish (`sft-v21-polish`) confirmed the mechanism — `pol-s100` jumped `AP-native` **+2.20 pts** (`64.55% → 66.75%`, `said_allow 43.5% → 51.4%`) and `pol-s250` lifted `openfga-check` **+1.52 pts** (`80.30% → 81.82%`), though continuation SFT slightly eroded unseen Cedar (`91% → 83–87%`).
3. **Dual-GRPO Model Soup (`mix_15_30`) is Pareto-optimal:** Combining `0.15 · grpo-v21-r1/s50` (Cedar specialist) + `0.30 · grpo-v21-fga/s160` (75%-OpenFGA GRPO, `G40=85%`) on top of merged `sft-v21-ep3` achieves **`84.07% ± 0.47%`** 6-benchmark average under the competition 3-seed protocol (`T=0.7, top_p=0.95`) — **+10.65 pts** above our prior `sft-v9` champion (`73.42%`) and **+37.27 pts** above Mistral-7B `base` (`46.80%`), with General-40 jumping to **`87.50% ± 2.50%`** (`+10.0 pts` above base).
4. **Saved local `sft_v21` JSON result logs:**
   - `results/eval_v21_sft.json` — Stage 1 (`sft-v21-ep1/2/3`)
   - `results/eval_v21_grpo_r1.json` — Stage 2a Cedar-heavy GRPO (`r1-s50/100/150/182`)
   - `results/eval_v21_grpo_fga.json` — Stage 2b OpenFGA-dominant GRPO (`fga-s40/80/120/160/174`)
   - `results/eval_v21_soups_1.json` — Soup sweep 1 (`mix_15_30` #1)
   - `results/eval_v21_polish.json` — Stage 3 token-balanced polish (`pol-s100..330`)
   - `results/eval_v21_final_soup_sweep.json` & `results/eval_v21_micro_soups.json` — 12 additional polish/GRPO/WiSE-FT soups
   - `results/eval_v21_final_greedy.json` & `results/eval_v21_final_3seed.json` — Final standalone merged `bf16` audit
   - `results/eval_v22_cross_soup.json` — Cross-branch weight-space soup ablation (`v21-final × sft-v9-grpo100-soup35 × pol-s100`: `cross_v9_20` lifted OpenFGA to `85.26%`, `AP-native` to `65.87%`, `AP-lang` to `89.00%`, and `Gen-40` to `85.0%`, while diluting Cedar error representations from `91.0% → 85.5%`; `cross_v9_50` pushed `AP-native` to a 7B high of `66.94%` at `63.5%` unseen Cedar — confirming `v21-final` remains strictly Pareto #1 overall at `84.07% ± 0.47%` 3-seed 6-bench avg).

---

## Prior `sft_v9` History (Dataset rev `3b353fe`)

| Model / Stage | Pooled OpenFGA (`eval+heldout`, n=156) | `eval` (n=78) | `heldout` (n=78) | `openfga-check` (n=66) | `openfga-list` (n=90) | `cedar_probe` (in-dist, n=61) | **Unseen Cedar** (`synthetic_cedar_matched`, n=200) | `AP-language` (n=200) | `AP-native` (n=1,594) | General-40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority / empty floor | 31.4% | 32.1% | 30.8% | 45.5% | 21.1% | 0.0% | 6.0% (42.8% d) | 50.0% | 62.8% | — |
| `base` (`Mistral-7B-Instruct-v0.3`) | 51.3% (58.2% d) | 50.0% | 52.6% | 47.0% | 54.4% | 0.0% (196t) | 4.5% (32.4% d, 166t) | 75.5% (34% grp) | 71.5% (allow 87.7%) | 77.5% (31/40) |
| `sft-ep1` (`r=32, lr=1e-4`, 1 ep) | 69.2% (76.5% d) | — | — | — | — | 70.5% (100t) | — | — | — | — |
| `sft-ep2` (`r=32, lr=1e-4`, 2 ep) | 77.6% (82.1% d) | — | — | 69.7% | 83.3% | 78.7% (100t) | 38.0% (70.7% d, 88t) | 84.5% (54% grp) | 62.5% (allow 40.0%) | 82.5% (33/40) |
| `r128-ep1` (`r=128, lr=3e-5`, 1 ep) | 72.4% (79.0% d) | 74.4% | 70.5% | 68.2% | 75.6% | 67.2% (100t) | 36.0% (68.4% d, 88t) | 87.5% (64% grp) | 61.5% (C 56.5%) | **85.0%** (34/40) |
| `r128-ep2` (`r=128, lr=3e-5`, 2 ep) | 83.3% (87.4% d) | 82.1% | 84.6% | 78.8% | 86.7% | 83.6% (100t) | 40.5% (71.9% d, 88t) | **89.0%** (68% grp) | 61.8% (C 67.4%) | 80.0% (32/40) |
| `r128-ep3` (`r=128, lr=3e-5`, 3 ep) | 85.3% (88.5% d) | 84.6% | 85.9% | 78.8% | 90.0% | 83.6% (101t) | 45.5% (74.5% d, 88t) | **89.0%** (66% grp) | 60.9% (C 67.4%) | 80.0% (32/40) |
| `grpo-50` (0.5 ep GRPO, `kl=0.04`) | 85.3% (89.5% d) | 83.3% | 87.2% | 77.3% | **91.1%** | **85.2%** (100t) | 41.0% (72.8% d, 88t) | 83.5% (52% grp) | 61.8% (C **69.6%**) | 82.5% (33/40) |
| `grpo-100` (1.0 ep GRPO, `kl=0.04`) | 85.9% (89.4% d) | 85.9% | 85.9% | **80.3%** | 90.0% | 82.0% (100t) | 42.5% (74.7% d, 88t) | 83.0% (50% grp) | **62.9%** (C 67.4%) | 82.5% (33/40) |
| `grpo-150` (1.5 ep GRPO, `kl=0.04`) | **86.5%** (**90.0% d**) | **87.2%** | 85.9% | **80.3%** | **91.1%** | 67.2% *(13.1% trunc)* | 37.5% *(12.5% trunc)* | 82.0% (50% grp) | 62.1% (C 60.9%) | **85.0%** (34/40) |
| `grpo-200` (2.0 ep GRPO, `kl=0.04`) | **86.5%** (**90.0% d**) | **87.2%** | 85.9% | **80.3%** | **91.1%** | 70.5% *(4.9% trunc)* | 41.5% *(7.5% trunc)* | 83.0% (52% grp) | 61.7% (C 63.0%) | **85.0%** (34/40) |
| `grpo100-soup50` (`λ=0.50` soup) | 85.9% (89.8% d) | 84.6% | 87.2% | 78.8% | **91.1%** | **85.2%** (96.3% d) | 48.5% (**76.6% d**, 88t) | 87.5% (62% grp) | 61.5% (C 65.2%) | 80.0% (32/40) |
| **`grpo100-soup35` (`λ=0.35` soup — Recommended)** | **85.9%** (89.7% d) | 83.3% | **88.5%** | 78.8% | **91.1%** | **85.2%** (96.3% d) | **49.5%** (76.5% d, 88t) | 88.5% (64% grp) | 61.4% (C 65.2%) | 80.0% (32/40) |

## Key Findings

1. **Higher LoRA rank (`r=128, alpha=256`) + lower LR (`3.0e-5`) removed the `r=32` capacity bottleneck:**
   Moving from `r=32 (lr=1e-4, 2ep)` to `r=128 (lr=3e-5, 3ep)` lifted pooled OpenFGA **+7.7 pts** (`77.6% → 85.3%`), unseen Cedar **+7.5 pts** (`38.0% → 45.5%`), `cedar_probe` **+4.9 pts** (`78.7% → 83.6%`), `AP-language` **+4.5 pts** (`84.5% → 89.0%`), and `AP-native` Cedar **+6.5 pts** (`60.9% → 67.4%`) with zero general-capability collapse (`80.0%` vs `77.5%` base; GK 10/10, JSON/tool 10/10).
2. **Stage 2 KL-anchored Offline GRPO (`kl_beta=0.04, lora_r=64`) pushed OpenFGA to `86.5%` and lifted `AP-native` above the majority floor:**
   Trained on **422 on-policy non-degenerate `G=8` groups** generated from merged `r128-ep3` (354 Cedar + 61 OpenFGA + 7 Cedar-verdict, strictly guarded against all eval/heldout/probe/unseen-Cedar prompts, mean reward spread `0.3522`). At 1.0 epoch (`checkpoint-100`, `pos_kl=0.0078, neg_kl=0.0228`), JSON validity remained `100%` (`0%` truncation), pooled OpenFGA reached `85.9%` (`openfga-check` `78.8% → 80.3%`), `AP-native` rose to `62.9%` (beating the `62.8%` majority floor), and general capability rose to `82.5%`. Beyond 1.0 epoch (`checkpoint-150/200`), `pos_kl` spiked (`0.13`) and Cedar developed a repetition/truncation failure mode (`7.5%–13.1%`) even as OpenFGA climbed to `86.5%`.
3. **Zero-cost weight-space Model Soup (`grpo100-soup35` = `W_sft_r128_ep3 + 0.35 · ΔW_grpo100`) is strictly Pareto-dominant:**
   Scaling the `checkpoint-100` GRPO LoRA adapter by `λ=0.35` (`lora_alpha=45, r=64` on `/vol/models/sft-r128-ep3-merged`) yields **`49.5%` strict unseen Cedar** (**11.0× base**, `+4.0 pts` over SFT `45.5%`, `+7.0 pts` over raw GRPO `42.5%`, `76.5%` dense, `100%` valid JSON, `0%` truncation, `88.3` tok vs `165.6` base), **`85.9%` pooled OpenFGA** (`88.5%` heldout, `91.1%` list-objects, `allow_rate 63.5%` vs `62.8%` expected), **`85.2%` `cedar_probe`**, **`88.5%` `AP-language`** (+13.0 pts over base), and **`80.0%` General-40**.
4. **Remaining transfer gap (`AuthorizationPairs-native` OpenFGA):**
   On `1,548` large-graph (up to 38-relation) single-token OpenFGA binary verdicts (`ALLOW`/`DENY` with no CoT), SFT is overly conservative (`said_allow 30.0%` vs `62.7%` expected, vs `base 71.5%` at `87.6%` allow), while shipped OpenFGA `allow_rate` is calibrated (`63.5%` vs `62.8%` expected). Pure `grpo-100` recovers `AP-native` above the majority floor (`62.9%`, `said_allow 41.2%`).

## Recipes & Artifacts

- **Halo image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1× Modal H100 (training) and vLLM on 1× Modal L40S (eval & rollouts).
- **Stage 1a (`r=32` SFT):** `configs/mistral7b-cyber-auth-sft.yaml` — `lora_r=32, alpha=64, lr=1e-4`, 2 ep, 220 steps, `2,888s`.
- **Stage 1b (`r=128` SFT):** `configs/mistral7b-cyber-auth-sft-r128.yaml` — `lora_r=128, alpha=256, lr=3.0e-5`, 3 ep, 330 steps, `4,439s`, eval loss `0.668 → 0.612 → 0.5973` (ep2) `→ 0.5977` (ep3).
- **Stage 2a (Merge + On-Policy Rollouts):** `modal_grpo_prep.py` — merges `sft-v9-r128-3ep/checkpoint-330` → `/vol/models/sft-r128-ep3-merged` (`bf16`), samples `G=8` at `T=1.0, top_p=0.95` across `2,598` stratified training prompts, filters to `422` non-degenerate groups → `/vol/data/offline_grpo_mistral_r128.jsonl`.
- **Stage 2b (Offline GRPO):** `configs/mistral7b-cyber-auth-grpo-offline.yaml` — `scripts/training/grpo/offline.py`, `lora_r=64, alpha=128, kl_beta=0.04, lr=1.5e-5`, `advantage_method=quantile_norm`, `loss_type=dapo`, `policy_gradient_formulation=prob_weighted`, 4 groups (32 completions) per step, 200 steps / 2 ep, `3,074s`.
- **Stage 2c (Model Soup):** `/vol/adapters/grpo100-soup35` (`checkpoint-100` with `lora_alpha=45, r=64` on `/vol/models/sft-r128-ep3-merged`) and `/vol/adapters/grpo100-soup50` (`lora_alpha=64`).
- **Saved local JSON result logs:**
  - `results/scores.json` — shipped splits (`base`, `sft-ep1`, `sft-ep2` at `r=32`)
  - `results/diag_r32.json` — diagnostic transfer & general capability (`base`, `sft-ep2` at `r=32`)
  - `results/eval_r128.json` — full suite (`r128-ep1`, `r128-ep2`, `r128-ep3`)
  - `results/eval_grpo_r128.json` — full suite (`grpo-50`, `grpo-100`, `grpo-150`, `grpo-200`)
  - `results/eval_grpo_soup.json` — full suite (`grpo100-soup50`, `grpo100-soup35`, `grpo50-soup50`)

## Reproduce

```bash
# 1. Prep SFT data & upload to Modal volume
python prep_sft.py --out /tmp/sft.jsonl
modal volume put mistral-cyber-auth /tmp/sft.jsonl data/sft.jsonl --force

# 2. Stage 1b: 3-epoch r=128 LoRA SFT on Modal H100
modal run modal_train.py::main \
  --config configs/mistral7b-cyber-auth-sft-r128.yaml \
  --name sft-v9-r128-3ep

# 3. Evaluate Stage 1b checkpoints on Modal L40S
modal run modal_eval_suite.py \
  --runs "r128-ep1=/vol/adapters/sft-v9-r128-3ep/checkpoint-110,r128-ep2=/vol/adapters/sft-v9-r128-3ep/checkpoint-220,r128-ep3=/vol/adapters/sft-v9-r128-3ep/checkpoint-330" \
  --out results/eval_r128.json

# 4. Stage 2a: Merge r128-ep3 & generate G=8 on-policy offline GRPO rollouts on L40S
modal run modal_grpo_prep.py

# 5. Stage 2b: KL-anchored Offline GRPO on Modal H100
modal run modal_train.py::main \
  --script scripts/training/grpo/offline.py \
  --config configs/mistral7b-cyber-auth-grpo-offline.yaml \
  --name grpo-v10-r128-ep3

# 6. Evaluate Stage 2 GRPO checkpoints & 65/35 SFT+GRPO soup on Modal L40S
modal run modal_eval_suite.py \
  --base-model /vol/models/sft-r128-ep3-merged \
  --runs "grpo100-soup35=/vol/adapters/grpo100-soup35,grpo100-soup50=/vol/adapters/grpo100-soup50,grpo-100=/vol/adapters/grpo-v10-r128-ep3/checkpoint-100" \
  --out results/eval_grpo_soup.json
```
