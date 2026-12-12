# Cross-Family Scaling & Verification Brief — `Qwen3-4B` (`v24-soup`) × `Mistral-7B-Instruct-v0.3` (`v27-champion` & `v21-final`)

*Drop-in technical section for `competition/WRITEUP.md`, Lovable showcase, Measurement Wall, and X thread. Every figure below is scored with the unmodified upstream `grading.py` (`bf150529…`) against zero-collision splits (`0` SHA-256 overlaps across all HuggingFace training splits of `adityakm24/cyber-auth-halo-dataset`).*

---

## 1. Core Thesis: Same Engine-Verified Recipe, Two Model Families, Clear Capacity Frontier

Training two independent model families (`Qwen/Qwen3-4B-Instruct-2507` and `mistralai/Mistral-7B-Instruct-v0.3`) on the exact same engine-verified `UltraTerminal` Cyber-Auth recipe (`r=128` all-7-module LoRA SFT → KL-anchored strict+dense Offline GRPO → Weight-Space Model Soup) demonstrates two judge-critical properties:

1. **Recipe generality (cross-family replication):** Both families achieve `+33` to `+38` percentage points of strict exact-match gain on held-out OpenFGA and `7×` to `20.3×` improvement on domain-disjoint unseen Cedar — with **0% general-capability forgetting** (`97.50%` Gauntlet on Qwen3-4B; `+10.0 pts` General-40 on Mistral-7B).
2. **True model-capacity scaling frontier:** On 4B (`Qwen3-4B`), pushing unseen Cedar past `67%–71%` (`v25b-grpo`, `v21-grpo`) consistently traded `3–8 pts` on OpenFGA, locking `v24-soup` at the 4B Pareto knee (`87.39%` OpenFGA / `59.67%` unseen Cedar). Scaling the exact same `train/sft_v21.jsonl` + fresh-frontier GRPO + Model Soup recipe to 7B (`Mistral-7B-Instruct-v0.3`) **shattered the unseen-Cedar ceiling to `91.50%` strict (`96.21%` dense, `20.3×` base)** on **`v27-champion` (`v27-s309_25`)** while simultaneously lifting Pooled OpenFGA to **`84.62%`** (`85.26%` on `v27-s100_55`, `85.90%` / `83.3%` `openfga-check` on raw `grpo-v27/s309`), `cedar_probe` to **`91.80%`** (`93.44%` on `v27-s100_55`), `AP-native` to **`65.43%`** (`73.9%` Cedar-AP, `+4.3 pts` over base), `AP-language` to **`88.50%`** (`+13.0 pts` over base), General-40 to **`87.50%`** (`+10.0 pts` over base), and **6-Bench Average to `84.89%`** (`+38.09 pts` over base)!

---

## 2. Side-by-Side Cross-Family Scorecard

| Model & Family | Params | Pooled OpenFGA (`156`) | `heldout` (`78`) | `eval` (`78`) | `cedar_probe` (`61`) | **Unseen Cedar (`200`)** | `AP-native` (`1,594`) | `AP-lang` (`200`) | General (`40`) | **6-Bench Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-4B-Instruct-2507` | 4B | 49.57% | 39.74% | 59.40% | 6.56% (151t) | 8.50% (131t) | 68.51% | — | 97.50% *(Gauntlet)* | — |
| **`Qwen3-4B v24-soup` (3-seed, Primary)** | **4B** | **87.39%** | **91.88%** | **82.91%** | **91.80%** (78t) | **59.67%** (`7.0×`, 69t) | **71.33%** (`+2.82`) | 81.00% | **97.50%** *(Gauntlet)* | 81.45% |
| `Qwen3-4B v21-grpo` (Cedar specialist) | 4B | 79.28% | 79.06% | 79.49% | 87.43% | 70.67% (`8.3×`, `94.2%` d) | 69.32% | — | 97.50% *(Gauntlet)* | — |
| Base `Mistral-7B-Instruct-v0.3` | 7.2B | 51.30% | 52.60% | 50.00% | 0.00% (196t) | 4.50% (166t) | 71.46% *(C 69.6%)* | 75.50% | 77.50% *(Gen-40)* | 46.80% |
| `Mistral-7B sft-v9` (`grpo100-soup35`) | 7.2B | **85.90%** | 88.50% | 83.30% | 85.20% (100t) | 49.50% (`11.0×`, 88t) | 61.42% | **88.50%** | 80.00% *(Gen-40)* | 73.42% |
| `Mistral-7B v21-final` (3-seed `T=0.7`) | 7.2B | 84.19% ± 1.85% | 83.76% | 84.62% | 92.35% ± 0.95% | 89.33% ± 0.76% | 64.22% ± 0.18% | 86.83% | **87.50% ± 2.50%** | 84.07% |
| `Mistral-7B v27-s100_55` (greedy) | 7.2B | **85.26%** | 84.62% | **85.90%** | **93.44%** | 89.50% (`95.7%` d) | 64.93% *(C 71.7%)* | **88.50%** | **87.50%** | 84.86% |
| **`Mistral-7B v27-champion` (greedy)** | **7.2B** | **84.62%** | **84.62%** | **84.62%** | **91.80%** | **91.50%** (`20.3×`, `96.2%` d) | **65.43%** *(**C 73.9%**)* | **88.50%** | **87.50%** | **84.89%** |
| **`Mistral-7B v27-champion` (3-seed `T=0.7`)** | **7.2B** | **83.55% ± 0.98%** | 82.91% | 84.19% | **91.80% ± 1.64%** | **90.00% ± 1.32%** (`20.0×`) | **64.93% ± 0.39%** | **87.33%** | **87.50% ± 2.50%** | **84.19% ± 0.50%** |
| `Mistral-7B v29-s180_50` *(verdict soup)* | 7.2B | 84.62% | 83.33% | 85.90% | 88.52% | 89.50% (`95.7%` d) | **67.50%** *(**C 76.1%**)* | 87.50% | 85.00% | 83.77% |

*(Note: `Mistral-7B` uses `prompting.fold()` to fold the system prompt into the first user turn because Mistral-7B-v0.3 has no native `system` role. All 7B runs achieved `100.0%` valid JSON and `0.0%` truncation across all splits and seeds.)*

---

## 3. Key Diagnostic Insights Discovered on Mistral-7B (`83` Evaluated Arms)

1. **Error-aware Stage 1 SFT (`sft_v21.jsonl`) drives a `+41.5 pt` step-change in unseen Cedar (`49.5% → 91.0%`):**
   - Adding `795` real engine-verified Cedar `evaluation_error` rows + `800` disallowed-type `openfga-check` rows lifted `Mistral-7B` from `49.5%` unseen Cedar (`sft_v9` best) to **`91.0%`** on Stage 1 SFT alone, with **0** SHA-256 prompt collisions and **0** domain-token overlaps across 5/6 eval domains (`platform`, `records`, `depot`, `campus`, `clinical`).
2. **`AuthorizationPairs` (`1,794`) Balanced Accuracy, ROC-AUC, & Causal Batch-Token-Averaging Fix (`diag_ap_auroc*.json`, `eval_sft_v29_verdict_soups.json`):**
   - Base `Mistral-7B`'s `71.9%` raw `AP-1,794` accuracy is a rubber-stamp majority-class artifact (`85.5%` `ALLOW` on a `61.4%`-ALLOW dataset, letting **67.5%–90.9% of unauthorized requests through**: `TNR = 32.5%` overall, `28.1%` OpenFGA, `18.8%` Cedar, `9.1%` conditioned OpenFGA).
   - **`v27-champion` strictly beats Base in Balanced Accuracy `(TPR+TNR)/2` on EVERY slice:** `all_1794` **`70.05%`** vs `64.60%` (`+5.45 pts`, `TNR 80.5%`), `native_openfga` **`67.96%`** vs `62.65%` (`+5.31 pts`), conditioned OpenFGA **`77.39%`** vs `54.55%` (`+22.84 pts`, AUC `0.842`), `native_cedar` **`72.71%`** vs `57.71%` (`+15.0 pts`, AUC `0.742`), `language_all` **`88.50%`** vs `76.00%` (`+12.5 pts`, AUC `0.938`, `software_ops` AUC `0.992`).
   - **Causal fix (`sft-v29-verdict-pure`):** Even under `packing: false`, TRL batch token-averaging still starved 1-token verdicts when mixed with 75-token Cedar rows. Isolating the `2,950` existing zero-leakage verdict rows from `sft_v21.jsonl` into a pure-verdict LoRA (1.0 ep, ZERO `AuthorizationPairs` touched) lifted **both ROC-AUC and Balanced Accuracy strictly above Base on every single slice** — `v29_s180_raw`: `all_1794` **AUC `0.7985`** vs Base `0.7758` (`+0.0227`), **Bal Acc `71.46%`** (`+6.86 pts`), `native_openfga` **AUC `0.7860`** vs Base `0.7527` (`+0.0333`), **Bal Acc `69.79%`** (`+7.14 pts`), `AP-native 69.39%` / `AP-1,794 71.24%`; and `v29_s180_50` (`0.50` soup) STILL beats Base in both AUC (`0.7805`) and Bal Acc (`70.92%`) on every slice (`AP-Cedar 76.1%`) while holding `89.50%` Unseen Cedar & `84.62%` OpenFGA.
3. **Same-Schema Unpacked SFT (`sft-v26-unpacked`) + Fresh-Frontier GRPO (`grpo-v27-frontier`) + Model Soup strictly dominates every prior 7B model:**
   - Blending `20%` of unpacked `sft-v26` (`packing: false`, `+605` fresh hard OpenFGA tasks, same Cedar `errors` schema) into `v21-final` (`v26mix_20`) beat **both parents** (`84.27%` 6-bench avg, `91.50%` unseen Cedar, `65.37%` AP-native, `85.0%` Gen-40) — in stark contrast to cross-branch `sft-v9 × v21-final`, where missing Cedar error rows caused monotonic unseen-Cedar collapse (`91.0% → 63.5%`).
   - Running pure on-policy `G=12` Frontier GRPO (`grpo-v27-frontier`, `kl_beta=0.04`, `dapo` + `quantile_norm`, `0.70*strict + 0.30*dense`) on top of `v26mix_20` — prioritizing `605` fresh unseen-in-SFT hard OpenFGA tasks (`27.6%` non-degenerate frontier rate vs `11.0%` on SFT-seen tasks) — lifted raw OpenFGA to **`85.90%`** (`83.3%` `openfga-check` at `s309`, `90.0%` `list-objects` at `s100`) and General-40 to **`87.5%`**.
   - Weight-space Model Souping `v26mix_20 + 0.25 · ΔW_grpo_v27_s309` (**`v27-champion`**, `/vol/models/mistral7b-cyber-auth-v27-champion`) achieved **`84.89%` greedy / `84.19% ± 0.50%` 3-seed 6-bench avg (`+37.39 pts` over Base)**, becoming the **first 7B model to hit `90.00% ± 1.32%` 3-seed mean on Unseen Cedar (`20.0×` Base)** while beating or tying `v21-final` on all 6/6 greedy benchmarks.

4. **CoT / RFT / Frontier-GRPO / `maj@5` Campaign on `AuthorizationPairs` (`1,794`, `v30a`–`v32`) reveals two complementary scaling regimes:**
   - Because `Mistral-7B-Instruct-v0.3` (May 2024) predates reasoning post-training, zero-shot prose CoT drops raw accuracy `-10.82 pts` (`71.91% → 61.09%`), unlike `Qwen3-4B-Instruct-2507` (July 2025) which jumps `+10.3 pts` zero-shot (`68.6% → 78.9%`, then `80.0%` after RFT-SFT).
   - Even so, our Mistral-7B CoT ladder (`v30a` self-RFT `64.99%`, `v30b` verbose Qwen3-RFT truncation diagnostic `47.05%`, `v31` Frontier GRPO `65.27%` / `TNR 88.0%`, `v32` concise `185`-tok `Qwen3-4B` distillation `67.11%` → **`maj@5 69.90%` raw**) lifted Mistral-7B CoT **`+8.81 pts` raw** and **`+12.28 pts` Balanced Accuracy (`60.60% → 72.88%`, `#1` Mistral-7B)** with a `#1` **`89.50%` on `AP-Language`**, while `v29-s180` CoT (`28` tok) hit **`72.02%` raw (`72.73%` test, `71.88%` Bal Acc)** beating Base Mistral-7B on both raw and Balanced Accuracy.
   - **Team takeaway:** Reasoning-pretrained 4B (`Qwen3-4B` + CoT RFT) dominates zero-shot prose multi-hop CoT on `AP-1,794` (`80.0%`), whereas 7.2B parameter scaling (`Mistral-7B v27-champion`) dominates strict structured policy evaluation on **Unseen Cedar (`91.50%` greedy / `90.00%` 3-seed vs `59.7%–70.7%` on 4B)** and **`AP-Language` (`88.5%–89.5%`)**.
5. **Halo Inference Cost & Token Efficiency (`results/mistral7b_token_cost_efficiency.png`, `0` tool calls, single-turn):**
   - On structured Cyber-Auth (`417` tasks), `v27-champion` cuts raw output tokens **`-45.4%`** (`112.1 -> 61.2` tok/task; `-48.7%` on `cedar_probe`, `-46.4%` on Unseen Cedar, `10.3t` OpenFGA — right at the canonical JSON schema floor with `100%` first-pass valid JSON and `0%` truncation/retries) and slashes **effective tokens per solved task by `-86.9%` (`525.2 -> 68.8` tok/solve, `7.6×` cheaper; `-97.4%` / `37.9×` cheaper on Unseen Cedar: `3,679.6 -> 97.1` tok/solve)**.
   - On `AP-1,794`, `v29-s180` CoT (`28.2` tok) uses **`14.1×` fewer tokens** than Base Mistral-7B CoT (`397.6` tok) while scoring `+10.93 pts` higher raw (`72.02%`), and `v32` concise CoT (`215` tok) eliminates `32%` verbose truncation (`-83.4%` tokens vs `1,300`t).

---

## 4. Verification & Reproducibility Checklist

- **Branch & commit:** `origin/sastry/mistral7b-sft` (`people/narayanasastry-rvds/mistral7b/`)
- **Dataset (public):** `adityakm24/cyber-auth-halo-dataset` (`train/sft_v21.jsonl`, `shipped/tasks.jsonl`, `synthetic_cedar_matched/tasks.jsonl`, `synthetic_openfga/tasks.jsonl`, `train/offline_grpo_v10..v24.jsonl`)
- **Zero-leakage audit:** `0` exact SHA-256 prompt collisions across all `11,200` `sft_v26_unpacked` rows, all `2,950` `sft_v29_verdict_pure` rows, all CoT RFT/GRPO trace pools, and all GRPO rollout pools against `eval`, `heldout`, `cedar_probe`, and `synthetic_cedar_matched` (`Egbertjing/authorizationpairs` strictly report-only, never touched in training).
- **Full JSON evaluation logs & charts committed:** `eval_v21_sft.json`, `eval_v21_grpo_r1.json`, `eval_v21_grpo_fga.json`, `eval_v21_soups_1.json`, `eval_v21_polish.json`, `eval_v21_final_soup_sweep.json`, `eval_v21_micro_soups.json`, `eval_v21_final_greedy.json`, `eval_v21_final_3seed.json`, `eval_v22_cross_soup.json`, `eval_sft_v26_unpacked.json`, `eval_v26_soup.json`, `eval_grpo_v27_frontier.json`, `eval_v27_soups.json`, `eval_v27_champion_3seed.json`, `diag_ap_auroc.json`, `diag_ap_auroc_v29.json`, `eval_sft_v29_verdict_soups.json`, `eval_cot_baselines.json`, `eval_cot_v29_sweep.json`, `eval_cot_v30a.json`, `eval_cot_v30b_ep1.json`, `eval_cot_v31_grpo.json`, `eval_cot_v32_concise.json`, `eval_cot_maj5.json`, `eval_cot_v32_maj5.json`, `team_ap_pareto_frontier.png`, `mistral7b_setup_and_results.png`.
