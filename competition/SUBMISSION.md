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

The submitted checkpoint is produced by a clean five-stage Halo pipeline (`bash ft_cyber_auth/retrain.sh`):
1. **Stage 1 (`sft_v9`, `scripts/training/sft.py`, `lora_r=128, lora_alpha=256`):** System-prompt-aligned per-family balanced LoRA SFT over 7,795 leak-free tasks combining the shipped training split (30% empty `openfga-list-objects`, strict 50% Cedar allow), 3,100+ engine-verified synthetic OpenFGA tasks across 18 enterprise domains (including 1,200 wildcard-enabled `user:*` check + list-objects tasks, 100% labelled by pinned `openfga/openfga:v1.23.0`), 450 domain-disjoint synthetic Cedar tasks across 12 OpenRouter domains (`@cedar-policy/cedar-wasm@4.15.0`, 610/610 gate passed), 1,600 exact DSL-to-JSON OpenFGA verdicts, 800 `with`-conditioned OpenFGA tasks, and 550 Cedar verdicts.
2. **Stage 2 (`offline_grpo_v10`, `scripts/training/grpo/offline.py`, `lora_r=64, kl_beta=0.04`):** KL-anchored Offline GRPO over 269 high-signal non-degenerate rollout groups scored by our dense per-request reward (`ft_cyber_auth/reward.py`) blended with Halo's official `WhiteCircleScorer` across 3 synced `authorization_integrity` policies (160 live paced policy checks, 0 errors, 0.0% violation rate).
3. **Stage 3 (`offline_grpo_v12`, `scripts/training/grpo/offline.py`, `lora_r=64, kl_beta=0.05, lr=3e-6`):** Second-round KL-anchored Offline GRPO over 520 non-degenerate groups (409 disjoint Cedar + 91 wildcard OpenFGA + 20 JSON/conditioned verdicts, 160/160 live White Circle checks, 0 errors, 0.0% flagged).
4. **Stage 4 (`offline_grpo_v15`, `scripts/training/grpo/offline.py`, `lora_r=64, kl_beta=0.06, lr=2.5e-6`):** Strict-anchored frontier Offline GRPO (`0.65 * strict + 0.35 * dense`) over 907 on-policy frontier groups sampled from `v12` (817 Cedar + 90 OpenFGA, 400 strict-win groups), lifting `cedar_probe` to 90.7% and unseen Cedar to 54.0% with zero regression.
5. **Stage 5 (`offline_grpo_v16`, `scripts/training/grpo/offline.py`, `lora_r=64, kl_beta=0.05, lr=3e-6`):** OpenFGA-focused strict-anchored frontier Offline GRPO over 440 on-policy frontier groups sampled from `v15` across all 3,834 leak-free OpenFGA tasks (160 `openfga-check` + 80 `openfga-list-objects`, 224/240 with strict wins) plus 200 strict-win Cedar anchors.

## Result

Strict canonical-JSON exact match (unmodified upstream `grading.py`), 3 seeds, temperature 0.7, vLLM 0.32.0 on 1×L40S, plus external `AuthorizationPairs` (1,594 native items with both OpenFGA and Cedar prompts rendered, 1 seed, temp 0) and a 40-item general-capability check (Gauntlet Step 4).

| Arm | Held-out OpenFGA pooled (156) | `heldout` (78) | `eval` (78) | `cedar_probe` (61) | Unseen synth Cedar (200) | `AuthorizationPairs` (1,594) | Gauntlet Step 4 (40) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-4B-Instruct-2507` | 49.6% | 39.7% | 59.4% | 6.6% (151t) | 8.5% (131t) | 68.5% | 97.5% |
| Prior submitted (`offline_grpo_v2`) | 64.3% | 60.7% | 68.0% | 70.5% (78t) | 11.5% (69t) | 72.0%* | 95.0% |
| `sft_v6` + `offline_grpo_v5` (merged) | 75.4% | 76.1% | 74.8% | 80.3% (78t) | 12.5% (68t) | **74.7%** | 97.5% |
| Stage 1 (`sft_v7`) | 76.1% | 79.9% | 72.2% | 78.1% (78t) | 13.3% (67t) | 71.8% | 97.5% |
| Prior `offline_grpo_v6` (merged) | 79.7% | 81.2% | 78.2% | 82.0% (78t) | 13.8% (67t) | 69.6% | 97.5% |
| Stage 1 (`sft_v9`, `r=128`, merged) | 81.2% | 84.6% | 77.8% | 88.0% (78t) | 50.3% (69t) | 69.8% | 97.5% |
| Stage 2 (`offline_grpo_v9`, `kl=0.03`, 182 groups) | 84.4% | 88.9% | 79.9% | 88.0% (78t) | 51.0% (69t) | 69.6% | 97.5% |
| Stage 2 (`offline_grpo_v10`, `kl=0.04`, 269 groups, merged) | 85.3% | 88.5% | 82.1% | 88.0% (78t) | 53.0% (69t) | 69.7% | 97.5% |
| Stage 3 (`offline_grpo_v12`, `kl=0.05`, 520 groups, pure dense) | 86.1% | 90.6% | 81.6% | 88.5% (78t) | 53.7% (69t) | 70.0% | 95.0% |
| Stage 4 (`offline_grpo_v15`, `kl=0.06`, 907 strict-anchored groups) | 86.1% | 90.6% | 81.6% | 90.7% (78t) | 54.0% (69t) | 70.2% | 95.0% |
| Stage 5 (`offline_grpo_v16`, `kl=0.05`, 440 OpenFGA+Cedar strict-anchored) | 87.0% | 91.5% | 82.5% | 91.8% (78t) | 54.7% (69t) | 70.0% | 95.0% |
| Stage 6 (`offline_grpo_v17`, `kl=0.05`, 582 compact-OpenFGA+disjoint-Cedar strict-anchored) | 87.0% | 91.5% | 82.5% | 91.3% (78t) | 55.5% (69t) | 70.0% | 95.0% |
| Stage 7 (`offline_grpo_v18`, `kl=0.05`, 637 disallowed-type OpenFGA+Cedar+IF) | 87.0% | 91.9% | 82.1% | 92.4% (78t) | 57.3% (69t) | 70.3% | 95.0% |
| Stage 8 (`offline_grpo_v19`, `kl=0.05`, 590 pure on-policy frontier groups) | 87.0% | 91.0% | 82.9% | 92.4% (78t) | 57.7% (69t) | 70.3% | 97.5% |
| Specialist Branch B (`sft_v21` + `v21-grpo`, +795 Cedar `evaluation_error` rows) | 79.3% | 79.1% | 79.5% | 87.4% (78t) | **70.7% (70t)** | 69.3% | 97.5% |
| Branch Merge + OpenFGA GRPO (`v23-grpo`, `lr=8e-6`, `kl=0.03`) | 84.6% | 87.6% | 81.6% | 88.5% (78t) | 66.7% (69t) | **71.3%** | 97.5% |
| `soup-v19-v23-75-25` (75% `v19` + 25% `v23`) | 87.0% | **91.9%** | 82.1% | **93.4% (78t)** | 59.7% (69t) | 70.6% | 97.5% |
| `v24-grpo` (on-policy polish on `soup-v19-v23-75-25`) | **87.6%** | 91.5% | **83.8%** | 90.2% (78t) | 59.3% (69t) | **71.3%** | 95.0% |
| **`v24-soup` (`50/50` soup of `v24` + `soup-v19-v23-75-25`) — submitted (merged)** | **87.4%** | **91.9%** | **82.9%** | **91.8% (78t)** | **59.7% (69t)** | **71.3%** | **97.5%** |
| Floor (constant / majority) | 31.4% | — | — | 0.0% | 6.0% | 62.8% | — |

*\*Prior `offline_grpo_v2` ran before fixing a `transfer.py` bug where the 46 Cedar rows received an empty body.*

- **Held-out OpenFGA:** `49.6% -> 87.4%` standalone merged (`+37.8 pts`, `+76.3%` relative; dense `61.5% -> 91.6%`). `heldout` rises `39.7% -> 91.9%` (`2.31×` base) and `eval` rises `59.4% -> 82.9%`.
- **Cedar accuracy & token efficiency:** `150.8 -> 78.0` tokens in distribution (`-48%`, accuracy `6.6% -> 91.8%`, `99.0%` dense) and `131.0 -> 69.0` tokens unseen (`-47%`, domain-disjoint accuracy rises **7.02×** from `8.5% -> 59.7%` strict / `88.9%` dense; standalone `v21` specialist reaches **70.7% / 8.31×** base).
- **External `AuthorizationPairs` & general capability:** `68.5% -> 71.3%` (**+2.8 pts over base**, `+8.5 pts` over floor; `81.0%` transfer-language), and **`97.5%`** on Gauntlet Step 4 (**0.0% drop vs base**: `100%` on GK, math, and tool use; `90%` IF).

### Two arms, and they optimise opposite things

Everything above is the **fast arm**: one direct answer, 8 tokens on OpenFGA and 78 on Cedar, which
is what the submitted checkpoint is and what the judged metric scores. A second, **accurate arm**
exists and is reported here rather than folded in, because it wins a different contest at about 35
times the inference cost.

On `AuthorizationPairs`, chain-of-thought over the **stock base model** scores 80.55% native and
95.50% language, **82.22% pooled over all 1,794 rows with no fitting of any kind**. Routing between
that and the submitted checkpoint does better still: the two agree on only 74.9% of native rows, with
an oracle ceiling of 90.0%, so a single threshold on the checkpoint's ALLOW-vs-BLOCK margin, fitted
on the published development half and read on the test half, gives **81.60% native against 80.11%
for reasoning alone, and 83.64% pooled**.

| arm | AuthorizationPairs | OpenFGA tokens | wall clock, 1,594 items |
|---|---|---|---|
| submitted checkpoint, direct | 71.3% | 8 | 16s |
| base model + chain-of-thought | **82.2%** (all 1,794, unfitted) | hundreds | 569s |
| routed pair | **83.6%** (test halves) | hundreds | 358s |

### Reasoning spent only where the cheap model is unsure

The routed pair does not need to reason about every task. The checkpoint answers first in 8 tokens,
and only rows whose ALLOW-vs-BLOCK margin sits near the decision boundary are escalated to the
reasoning model. Both the boundary and the share escalated are chosen on the published 299-row
development half and read on the 940-row test half, so nothing below is fitted to what it reports.

| share escalated | native accuracy | compute, against reasoning on everything |
|---|---|---|
| 0% — checkpoint alone | 74.79% | 3% |
| 30% | 79.26% | 33% |
| **60% — chosen on development** | **81.60%** | **63%** |
| 100% — reasoning on everything | 80.11% | 103% |

**Reasoning on everything is both dearer and worse.** At the operating point the development half
picks, the system is 1.5 points more accurate than reasoning on every row while spending 37% less
compute, because the reasoning model is wrong on rows the checkpoint gets right: escalating those
too throws away correct answers. The curve is monotone in cost and non-monotone in accuracy, and the
peak sits well inside it.

That is the shape the competition asks for — the same or better performance for fewer tokens and
less compute, measured on a corpus we did not write and reproducible from one command.

Three things have to be said plainly about that.

**The gain is prompting, not our training.** The base model does this; our fine-tune cannot. Asked
to reason, the submitted checkpoint answers 1,594 items in 24 seconds — the SFT trained the habit
out. Reasoning is worth roughly ten points on this corpus and our training removed our access to it,
which is a cost of the recipe and is not visible in any in-domain number.

**Our training still contributes, and only through the route.** The +1.5 points the routed pair adds
over reasoning alone is the checkpoint earning its place: it is right on 117 native rows the reasoner
misses. That is the honest size of what the fine-tune adds on this corpus.

**The routing rule is fitted and it overfits.** Two thresholds on 299 development rows score 86.29%
there and 81.60% on the test half. The test figure is the one to believe.

The judged metric is unaffected: held-out OpenFGA is 87.4% for the submitted checkpoint, direct, in 8
tokens.

## What the remaining errors are, and what they are not

The judged split is **fully determined by its prompts**. A deterministic parser plus the real
OpenFGA engine — `dsl.py` reading the prompt text, `openfga/openfga:v1.23.0` deciding, no model
anywhere — scores **156/156** on it: 66/66 on `openfga-check` and 90/90 on `openfga-list-objects`.
That is reported as a bound, never as a result: it is a parser and a third-party binary, not a
post-trained model, and presenting it as a score would misrepresent the work. It is the same engine
build (`d67ba7b1…`) the corpus's own fixtures come from, and it reproduced all 1,548 OpenFGA labels
of AuthorizationPairs.

What it buys is a reading of the residual. Our 87.4% is the model **emulating** that parser and
engine, so the missing points are emulation failures with a known-correct answer beside each one,
not task difficulty.

### The failures are set operators, not traversal or size

Over the 156 tasks at one seed, 16 are wrong — 11 of 66 `openfga-check` (16.7%) against 5 of 90
`list-objects` (5.6%). Scanning the **model block only** (the instruction preamble names every
operator, so scanning whole prompts reports every feature in every task and says nothing):

| feature in the model | failures / tasks carrying it | rate |
|---|---|---|
| intersection (`and`) | 4 / 13 | **30.8%** |
| exclusion (`but not`) | 8 / 28 | **28.6%** |
| union (`or`) | 7 / 27 | 25.9% |
| typed wildcard | 6 / 27 | 22.2% |
| tuple-to-userset (`X from Y`) | 2 / 29 | **6.9%** |
| userset in a type restriction | 0 / 10 | 0.0% |

Against a 16.7% baseline, every set operator runs high and multi-hop traversal runs at a third of
it. **Boolean composition is the weakness; traversal depth is a strength.** The failing tasks are
also no larger than the passing ones — median 4 `define`s and 2 types against 4 and 3 — and the
per-decision error direction is 8 over-permissive to 5 over-strict, so neither scale nor a label
prior explains them. 13 tasks carry an intersection, so that cell is four failures; what makes the
pattern worth acting on is that all three set operators move together while traversal moves hard the
other way.

The targeted intervention this implies is `check` data heavy in `and` and `but not` and their
combinations — not more data at external scale, which we already match, and not more balancing.

### The Cedar drift across stages, and a claim we withdraw

An earlier revision of this file said every arm in the `v19 → v24-soup` lineage answers BLOCK on all
46 Cedar items of AuthorizationPairs, and attributed a 37-point collapse to the stages after
Stage-1 SFT. **That was wrong, and the error was ours.** The 46/46 figure came from three arms
measured on 3 December — `sft_balanced` checkpoints that are not in this lineage — and was never
measured on the submitted model. Scored directly, `v24-soup` does not collapse: it answers ALLOW on
**30 of 46** and scores **60.87%**.

What the stages actually do, every arm scored through the same renderer, 1 seed:

| on AuthorizationPairs | Stage-1 SFT | first offline GRPO | `v24-soup` |
|---|---:|---:|---:|
| Cedar (46) — said ALLOW | 73.91% | 76.09% | 65.22% |
| Cedar accuracy | **73.91%** | 71.74% | 60.87% |
| OpenFGA (1,548) | 67.38% | 68.93% | **71.25%** |
| language (200) | 79.50% | 81.50% | 81.00% |

So the lineage trades about **13 points of external Cedar for about 4 points of external OpenFGA**.
That is a real direction and a much smaller one than we claimed. On 46 items, 13 points is six tasks,
and we would not rest anything on it without a wider Cedar set.

### Weight-space blending does not recover it

Souping the pre-collapse Stage-1 SFT back into the champion, at 5%, 15%, 30% and 50%, moves external
Cedar by at most **one task** (28/46 to 29/46) and costs **0.85 to 1.28 points** of the judged
metric. Measured against the correct baseline the blends are neutral at best:

| Stage-1 weight | OpenFGA | Cedar | pooled native | judged metric |
|---|---:|---:|---:|---:|
| 0% — `v24-soup` | 71.25% | 60.87% | 70.95% | **87.39%** |
| 5% | **71.51%** | 63.04% | **71.27%** | not measured |
| 15% | 71.19% | 63.04% | 70.95% | not measured |
| 30% | 71.12% | 63.04% | 70.89% | 86.54% |
| 50% | 70.48% | 60.87% | 70.20% | 86.11% |

The experiment is reported because it was run and because its premise was false, not because it
produced a better model. It did not.

### Why more generated data cannot move the judged metric

Four data interventions were tried against the held-out failures and each was refuted by measurement
before or after it was built.

| hypothesis | what the measurement said |
|---|---|
| the tasks are bigger than training | failures carry a median 4 `define`s and 2 types; passes 4 and 3 |
| a label prior | per-decision errors split 8 over-permissive to 5 over-strict |
| the model has not seen the operators | `sft_v21` carries an intersection in **75%** of its 3,342 check rows against **20%** in the eval |
| multi-hop traversal is the weakness | traversal fails **6.9%** against a 16.7% baseline — it is the strongest feature |

The last attempt was hard-negative mining: generate a pool, keep what the model gets wrong, train on
that. The pool was 700 engine-labelled `openfga-check` tasks, 50.01% true, zero engine refusals.
**The champion scores 95.43% on it — 32 failures in 700, against 16.7% on the real held-out checks.**

So our generator is about **3.7× easier** than the corpus it imitates, and it is easier in a way we
cannot see: among the pool's own failures the operator shares are indistinguishable from the pool at
large (intersection 94% against 97%, exclusion 88% against 93%), and the failures carry *fewer*
definitions than the successes (median 34 against 41). Nothing in the generated distribution
separates hard from easy.

That bounds what synthesis can do here. Matching the external corpus on size, operator coverage and
label balance — all of which we do — does not reproduce whatever makes the shipped held-out tasks
hard. More generated data, of any shape we know how to ask for, will not move the judged metric.

## How to reproduce

- **Evaluate:** `HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=adityakm24/qwen3-4b-cyber-auth-halo bash ft_cyber_auth/reproduce.sh`
- **Retrain from clean checkout:** `bash ft_cyber_auth/retrain.sh`
- **Model:** `https://huggingface.co/adityakm24/qwen3-4b-cyber-auth-halo`
- **Datasets:** `https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset`

## Published

| What | Where |
|---|---|
| Writeup | <https://halo-ft-hf-cyber-auth-writeup.lovable.app> (Lovable, open without sign-in) |
| Writeup, mirror | <https://huggingface.co/spaces/adityakm24/qwen3-4b-cyber-auth-writeup> (static HuggingFace Space) |
| Model | <https://huggingface.co/adityakm24/qwen3-4b-cyber-auth-halo> |
| Datasets | <https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset> |
| Code | <https://github.com/adityakm24/halo/tree/ft-cyber-auth> |

The writeup carries the team lead, a `Platforms used` section naming what ran on each partner
platform and how much, and the three findings that cut against this submission. It also links the
team's other three tracks, each of which has its own writeup and its own manifest.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

The participant confirms:

- They were accepted to the Halo Competition and have read the [Competition Terms](https://whitecircle.com/halo/competition/terms.md) and the README of this branch.
- They know the cutoff: **Dec 13, 11:59 PM PT (Dec 14, 07:59 AM UTC)**. The final code has to be in the public fork before it, and nothing pushed later counts, on GitHub or on HuggingFace. (The copy of `AGENTS.md` at this branch's `base_commit` still states the earlier Dec 10 CET date; the current `competition` branch carries the extension.)
- They installed the `halo-competition` App on the private copy under "Only select repositories", and know the App copies the pushed branches of the private copy about every 30 minutes and sends no reply.
- They know the submission is the final code in the public fork with `competition/submission.yaml` and `competition/SUBMISSION.md` filled in, and that public code and a public writeup are conditions for a prize.
- On a team: the team is the owner of the private copy and its collaborators, four people at most, and everyone who has committed to the copy since `base_commit` counts toward the four. This team is four: `@adityakm24`, `@binga`, `@narayanasastry-rvds`, `@DarshanAdiga`.

- Rules read and accepted by: **@adityakm24, 2026-12-13** (team lead, confirmed all five statements above)
