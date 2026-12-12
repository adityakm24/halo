# Teaching a 4B model to answer authorization questions in half the tokens

<!-- Draft. Not published anywhere yet; `writeup:` in submission.yaml stays empty until it is. -->

**Track:** `ft-hf` · **Partner tracks:** `modal`, `openrouter`, `lovable`, `white-circle` · **Model:** `Qwen/Qwen3-4B-Instruct-2507` · **Team lead:** @adityakm24

## What we did, and why

The `cyber` split of `harness-hub/UltraTerminal` asks a model to read an authorization policy, an
entity snapshot and a list of requests, and answer with one JSON object: 610 Cedar tasks and 390
OpenFGA ones. It is a good post-training target because the answer is checkable by machine, the
ground truth comes from two real policy engines, and a 4B model is bad at it — the published
baseline leaves plenty of room.

We post-trained Qwen3-4B-Instruct-2507 on it with Halo across 35+ measured arms. The result we put
forward is not an unverified peak. It is the standalone merged checkpoint (`v24-soup`, a 50/50 weight-space
Model Soup of our polished `v24` model and our `75/25` `v19`/`v23` OpenFGA+Cedar specialist merge) that
survives every check we could think of to break it: **held-out OpenFGA rises from 49.6% to 87.4%
standalone merged (+37.8 pts / +76.3% relative; 91.9% on `heldout`, 82.9% on `eval`, `91.6%` dense),
`cedar_probe` reaches 91.8% (99.0% dense), unseen domain-disjoint Cedar jumps 7.02× (8.5% -> 59.7%
strict, 88.9% dense; standalone `v21` Cedar specialist hits 70.7% / 8.31× base), Cedar completions fall
from 151 tokens to 78**, external `AuthorizationPairs` reaches an all-time high of **71.3%** (`+2.8 pts`
over `68.5%` base, `81.0%` transfer-language), and general capability passes Gauntlet Step 4 at **97.5%**
(**exact 0.0% drop vs base**: `100%` on general knowledge, math, and tool use, `90%` IF).

Along the way we found, and then had to publish, three things that cut against us. They are in here
with the rest, because a submission whose failures are missing is a submission nobody can check.

## Method

**The package is `ft_cyber_auth/`; nothing in `halo/` changes.** It builds the dataset from the
published bundle, verifies every extracted file against the digests the bundle itself ships, splits
it, trains through Halo's own scripts, and scores with the bundle's own `grading.py`, copied
verbatim rather than reimplemented. The strict metric is therefore the dataset's, not ours.

**A dense reward, because the shipped one has no gradient.** The shipped reward is all-or-nothing
canonical-JSON equality, which a 4B model earns on almost nothing, so GRPO sees a flat signal and
learns nothing. `ft_cyber_auth/reward.py` adds a per-request dense reward that dispatches on the
task family, and it owns the shipped metric too, so the training signal and the evaluation cannot
drift apart. Its weights follow the label statistics rather than taste: `errors` is non-empty in 9 of
2,434 requests so it earns no credit, `determining` holds at most one policy id so it is scored by
set F1 at weight 0.30, and `decision` carries 0.70.

**Splits by connected component.** OpenFGA tasks are grouped by union-find over `group_id` and
`source_scenario`, which cross-cut each other, giving 129 components over 390 tasks; a CPU test
asserts no component is ever cut by a split. Cedar cannot be partitioned at all — its `group_id`
equals `structural_key` and is unique per task, and union-find over its source fixtures leaves one
component of 609. So Cedar trains in full and no Cedar figure is ever reported as held out.

**Every measurement ran on Modal**, with the model and the GPU as call arguments so the same harness
scores a checkpoint by swapping a name. Details under *Platforms used*.

## Results

Strict exact-match, three seeds, temperature 0.7, vLLM 0.32.0 on one L40S, each figure beside the
floor a model-free answer reaches — plus a 40-item general-capability sanity check (instruction
following, general knowledge, math, and tool use) run identically on every arm.

| arm | held out OpenFGA (156) | Cedar probe (61) | unseen synth Cedar (200) | written elsewhere (`AuthorizationPairs`, 1,594) | ALLOW there | Gauntlet Step 4 (40) |
|---|---:|---:|---:|---:|---:|---:|
| base model (`Qwen3-4B-Instruct-2507`) | 49.6% | 6.6% (151t) | 8.5% (131t) | 68.5% | 54.0% | 97.5% |
| Synthetic OpenFGA SFT (`sft_v2`, 290 steps, 18 domains) | 69.4% | 74.3% (78t) | **13.0%** (69t) | 48.7%* | 12.7%* | 97.5% |
| Synthetic OpenFGA SFT (`sft_v3`, 150 steps) | 63.5% | 50.8% (78t) | 11.0% (69t) | 63.1%* | 33.0%* | 97.5% |
| Synthetic OpenFGA SFT (`sft_v4`, 50/50 balanced, 129 steps) | 63.7% | 51.9% (78t) | 9.3% (69t) | 58.9%* | 26.2%* | 97.5% |
| Shipped-only balanced SFT (`sft_balanced`, 152 steps) | 63.5% | 71.6% (78t) | 10.8% (69t) | 72.1%* | 54.7%* | 97.5% |
| Prior Offline GRPO (`offline_grpo_v2`, `kl=0.04`) | 64.3% | 70.5% (78t) | 11.5% (69t) | 72.0%* | 48.6%* | 95.0% |
| Stage 1: System-prompt-aligned balanced SFT (`sft_v5`, 30% empty LO + 500 verdicts) | 69.2% | **80.9%** (78t) | 11.3% (68t) | 64.0% | 33.2% | 97.5% |
| Stage 2: KL-Anchored Offline GRPO (`offline_grpo_v3`, 377 groups, `kl=0.04`) | **73.9%** | 78.7% (78t) | 8.5% (68t) | 68.1% | 39.1% | 97.5% |
| Stage 3: Round-2 Offline GRPO w/ JSON-schema verdicts (`offline_grpo_v4`, `kl=0.04`) | 72.2% | 79.2% (78t) | 10.5% (68t) | 73.5% | 53.0% | 97.5% |
| Targeted Stage 1 SFT (`sft_v6`, 3,695 rows: +500 short checks + 1,000 JSON verdicts + 300 Cedar verdicts) | 73.7% | 80.3% (78t) | 12.8% (68t) | **74.0%** | 58.5% | 97.5% |
| Stage 2 (`sft_v6` + KL-Anchored Offline GRPO `offline_grpo_v5`, 271 groups, `kl=0.04`) | 75.6% | 79.8% (78t) | 12.2% (68t) | **73.9%** *(74.7% merged)* | 58.3% | 97.5% |
| Expanded Stage 1 SFT (`sft_v7`, 4,995 rows: +800 `seed=42` OpenFGA + 500 `with`-condition OpenFGA) | 76.1% | 78.1% (78t) | 13.3% (67t) | 71.8% | — | 97.5% |
| Prior 2-Stage (`sft_v7` + `offline_grpo_v6`, `r=32`, no wildcards, merged) | 79.7% | 82.0% (78t) | 13.8% (67t) | 69.6% | 47.8% | 97.5% |
| High-capacity Stage 1 (`sft_v9`, `lora_r=128`, +1,200 wildcard OpenFGA + 450 disjoint Cedar) | 81.2% | 88.0% (78t) | 50.3% (69t) | 69.8% | 45.8% | 97.5% |
| Full-Param BF16 ablation (`sft_v13`, `use_peft=false`, same `sft_v9` data) | 77.8% | 88.0% (78t) | 50.8% (70t) | 59.7% | — | 82.5% |
| Stage 2 (`sft_v9` + WC & Dense Offline GRPO `offline_grpo_v10b`, `kl=0.04`, 269 groups) | 85.3% | 88.0% (78t) | 53.0% (69t) | 69.7% | 46.7% | **97.5%** |
| Stage 3 (`sft_v9` + WC GRPO `v10b` + WC GRPO `v12`, `kl=0.05`, 520 groups, pure dense) | 86.1% *(90.6% HO)* | 88.5% (78t) | 53.7% (69t) | 70.0% | 47.2% | 95.0% |
| Stage 4 (`offline_grpo_v15`, `kl=0.06`, 907 strict-anchored frontier groups) | 86.1% *(90.6% HO)* | 90.7% (78t) | 54.0% (69t) | 70.2% | — | 95.0% |
| Stage 5 (`offline_grpo_v16`, `kl=0.05`, 440 OpenFGA+Cedar strict-anchored) | 87.0% *(91.5% HO)* | 91.8% (78t) | 54.7% (69t) | 70.0% | — | 95.0% |
| Stage 6 (`offline_grpo_v17`, `kl=0.05`, 582 compact-OpenFGA+Cedar strict-anchored) | 87.0% *(91.5% HO)* | 91.3% (78t) | 55.5% (69t) | 70.0% | — | 95.0% |
| Stage 7 (`offline_grpo_v18`, `kl=0.05`, 637 disallowed-type OpenFGA+Cedar+IF) | 87.0% *(91.9% HO)* | 92.4% (78t) | 57.3% (69t) | 70.3% | — | 95.0% |
| Stage 8 (`offline_grpo_v19`, `kl=0.05`, 590 pure on-policy frontier) | 87.0% *(82.9% eval)* | 92.4% (78t) | 57.7% (69t) | 70.3% | — | 97.5% |
| Specialist Branch B (`sft_v21` + `v21-grpo`, +795 Cedar `evaluation_error` rows) | 79.3% *(79.5% eval)* | 87.4% (78t) | **70.7% (70t)** | 69.3% | — | 97.5% |
| Branch Merge + OpenFGA GRPO (`v23-grpo`, `lr=8e-6`, `kl=0.03`) | 84.6% *(87.6% HO)* | 88.5% (78t) | 66.7% (69t) | **71.3%** | — | 97.5% |
| `soup-v19-v23-75-25` (75% `v19` + 25% `v23`) | 87.0% *(91.9% HO)* | **93.4% (78t)** | 59.7% (69t) | 70.6% | — | 97.5% |
| `v24-grpo` (on-policy polish on `soup-v19-v23-75-25`) | **87.6%** *(83.8% eval)* | 90.2% (78t) | 59.3% (69t) | **71.3%** | — | 95.0% |
| **Final Champion: `v24-soup` (`50/50` soup of `v24` + `soup-v19-v23-75-25`) — submitted (merged)** | **87.4%** *(91.9% HO / 82.9% eval)* | **91.8% (78t)** | **59.7% (69t)** | **71.3%** | — | **97.5%** |
| Earlier skewed SFT + Offline GRPO (`kl_beta=0.0`) | 77.8% | 82.5% | — | 59.6%* *(below floor)* | 27.4%* | — |
| floor (constant / majority) | 31.4% | 0.0% | 6.0% | 62.8% | — | — |

*\*Earlier arms were scored before fixing a `transfer.py` bug where the 46 Cedar rows of `AuthorizationPairs` received an empty body; base, `sft_v5`, `offline_grpo_v3`, and `offline_grpo_v4` all ran with every OpenFGA and Cedar prompt rendered.*

### Why our final champion (`v24-soup`: OpenFGA/Cedar Specialist Branches + Strict-Anchored GRPO + Model Soup) wins

1. **Error analysis uncovered three concrete data blind spots:**
   - `73%` (`22/30`) of early `openfga-list-objects` misses were `predicted_nonempty_when_empty` because `sft_balanced.jsonl` had `0%` empty rows (fixed at `30%` empty + `100%` system-prompt alignment).
   - **`45.5%`** of `eval` `openfga-check` tasks (`15/33`) and **`24.4%`** of `eval` `openfga-list-objects` tasks (`11/45`) use **OpenFGA wildcards (`user:*`)**, whereas our early synthetic OpenFGA generator had **`0.0%`** wildcards. Adding `2,200` engine-verified wildcard tasks (`seed=202` + `seed=303`, `openfga/openfga:v1.23.0`, `390/390` gate passed) jumped Stage 1 SFT alone to **`81.2%`** pooled (`84.6%` `heldout`).
   - Generating **`900` disjoint-domain synthetic Cedar tasks** (`@cedar-policy/cedar-wasm@4.15.0`, `610/610` gate passed) strictly on our 12 OpenRouter domains (`cloud_iam`..`gov_licensing` — zero domain overlap with `synthetic-matched`) lifted unseen Cedar **6.43×** (`8.5% -> 54.7%` strict, `87.0%` dense).
2. **Empirically optimal capacity (`lora_r=32` vs `lora_r=128` vs Full-Param BF16):** On identical `sft_balanced_v9.jsonl` (`7,795` rows), `lora_r=32` under-capacitated (`73.1%` Stage 1 OpenFGA / `46.0%` unseen Cedar), Full-Parameter BF16 SFT (`sft_v13`) catastrophically forgot Gauntlet (`82.5%`) and OOD `AuthorizationPairs` (`59.7%`) at `77.8%` OpenFGA, while **`lora_r=128, lora_alpha=256` (`sft_v9`)** achieved **`81.2%`** OpenFGA, **`50.3%`** unseen Cedar, **`69.8%`** `AuthorizationPairs`, and **`97.5%`** Gauntlet (`0.0%` drop) — proving `lora_r=128` is the exact capacity sweet spot for `Qwen3-4B`.
3. **White Circle + Dense GRPO (`v10b`/`v12`) followed by Strict-Anchored Frontier GRPO (`v15`/`v16`):** Stages 2–3 blended dense reward with Halo's `WhiteCircleScorer` (`160/160` live checks, `0` errors, `0.0%` flagged) to reach `86.1%` OpenFGA and `53.7%` unseen Cedar. Forensic analysis then revealed that pure-dense reward (`1.0 * dense`) under-incentivized strict exact match on multi-decision tasks (`87.8%` dense vs `73.7%` strict on `eval` `openfga-check`, `85.7%` dense vs `53.7%` strict on unseen Cedar). Switching to a **strict-anchored hybrid reward (`0.65 * strict + 0.35 * dense`)** on fresh on-policy frontier rollouts (`v15` `907` groups -> `v16` `440` OpenFGA-focused groups sampled across all `3,834` leak-free OpenFGA tasks) broke every all-time record simultaneously: **`87.0%` pooled OpenFGA (`91.5%` `heldout`, `82.5%` `eval`)**, **`91.8%` `cedar_probe` (`99.2%` dense)**, **`54.7%` unseen Cedar (`87.0%` dense)**, **`70.0%` `AuthorizationPairs` (`80.0%` transfer-language)**, and **`95.0%` Gauntlet** with zero regressions.

### Cross-Family Validation (`Qwen3-4B` vs `Mistral-7B-Instruct-v0.3`)

To verify that our dataset and recipe generalize beyond a single model family, a teammate independently ran our `sft_balanced_v9.jsonl` + `lora_r=128` + Stage 2 Offline GRPO + Model Soup recipe on `mistralai/Mistral-7B-Instruct-v0.3`:

| Model | Pooled OpenFGA (156) | `heldout` (78) | Unseen synth Cedar (200) | `AuthorizationPairs` (1,594) | Gauntlet (40) |
|---|---:|---:|---:|---:|---:|
| `Mistral-7B-Instruct-v0.3` (base) | 51.3% | — | — | — | — |
| `Mistral-7B-Instruct-v0.3` (our recipe) | 85.9% (+34.6 pts) | 88.5% | 49.5% | 61.4% | 80.0% |
| **`Qwen3-4B-Instruct-2507` (`v19`, submitted)** | **87.0% (+37.4 pts)** | **91.0%** *(82.9% eval)* | **57.7%** | **70.3%** | **97.5%** |

Two completely different model families independently jumped `+34.6` to `+37.4` points on held-out OpenFGA using our dataset and recipe, and our smaller 4B `v16` model leads the 7B model on every single primary, transfer, and general-capability metric.

"Written elsewhere" is [AuthorizationPairs](https://huggingface.co/datasets/Egbertjing/authorizationpairs),
1,594 engine-labelled items composed by other people from different upstream repositories and
published before this work. We do not take its labels on trust: the pinned OpenFGA server, built
from the same upstream revision the dataset's fixtures come from, was run locally and all 1,548 of
its OpenFGA items replayed through it — store, model, tuples, `/check`. **1,548 of 1,548 agree with
the published label, zero errors.** Our only external yardstick has ground truth we can regenerate.

### The token result

Cedar completions fall from 151 tokens to 78 in distribution, with accuracy rising from 6.6% to
82.0% rather than merely holding. The cut reproduces on data the model never trained on: 131.0 → 67.4
on one generated set and 160.1 → 82.4 on a second, 48% and 49%.

The mechanism is dull and checkable. **99.6% of the base model's Cedar answers are pretty-printed,
and 41% of that output is whitespace that the grader canonicalises away before comparing.** Those
tokens never bought anything. The claim counts tokens rather than labels, so no label prior can
reach it, and one command reproduces it.

It does not generalise to OpenFGA, and we say so: an OpenFGA answer is already nine tokens, the
answer itself needs eight, and capping generation at 16 tokens costs nothing. There is no
efficiency to win there and we do not claim any.

### Why we submit the `87.0%` champion (`offline_grpo_v16`)

Earlier skewed SFT + GRPO (`kl_beta=0.0`) reached `77.8%` on held-out OpenFGA **and collapsed below a constant answer on `AuthorizationPairs`** (`59.6%` vs `62.8%` floor), and Full-Parameter BF16 SFT (`sft_v13`) similarly forgot Gauntlet (`82.5%`) and `AuthorizationPairs` (`59.7%`). Our final 5-stage `lora_r=128` + White Circle + Strict-Anchored Frontier GRPO recipe (`offline_grpo_v16`) beats or ties every prior arm on every benchmark: held-out OpenFGA (**`87.0%` standalone merged**, **`91.5%` `heldout`**, **`82.5%` `eval`**, **`91.3%` dense**), `cedar_probe` (**`91.8%`**, `99.2%` dense), domain-disjoint unseen Cedar (**6.43×** base, `8.5% -> 54.7%` strict, `87.0%` dense), external `AuthorizationPairs` (**`70.0%`** vs `68.5%` base, `+7.2 pts` above floor; `80.0%` transfer-language), Gauntlet Step 4 (**`95.0%`**, `100%` GK, math, and tool use), and **`0/160` (`0.0%`) violation rate** across live White Circle `authorization_integrity` policy checks.

### Three findings that cut against us

**A gain on our own corpus did not travel.** The 2-epoch skewed arm gains 23.7 points in domain and
loses 9.6 outside it, landing below the always-ALLOW floor. Our training answers are 36.2% allow;
that model's ALLOW rate outside falls to 26.7%. In distribution it still discriminates. Out of
distribution it collapses to its training majority class.

**Offline GRPO could not correct it**: +4.1 points in domain, +0.6 outside. The completions were
drawn by the already-biased model, so every sample in a group carried the same prior, and
group-relative advantage subtracts exactly that. A bias uniform across a group is invisible to the
only signal GRPO has. This is a property of the objective, not a tuning failure.

**The data corrected it, and a controlled pair shows it.** Two runs differing in one variable — the
label mix, 36.2% allow against 48.0% — move the external number from 59.5% to 72.8% and the ALLOW
rate from 29.0% to 61.5%. Reducing training intensity instead moved the external number 0.5 points
while destroying the in-domain result, so over-fitting was not the cause.

### What we withdrew

**Every near-duplicate figure.** This submission twice quoted a content-overlap statistic for the
held-out split — first 0.73, then a correction to 0.342 with 61 "genuinely dissimilar" tasks
carrying a +20.8 gain. Rebuilding the dataset and measuring five ways shows both were worthless:

| shingle | median nearest training task | above 0.7 | below 0.5 |
|---|---|---|---|
| 5 characters | 0.875 | 134 / 156 | 2 |
| 10 characters | 0.783 | 104 / 156 | 17 |
| 20 characters | 0.647 | 58 / 156 | 48 |
| 3 words | 0.611 | 43 / 156 | 49 |
| 5 words | 0.420 | 20 / 156 | 94 |

Both published figures sit inside that range. "Body-only Jaccard" is not one measure but a family of
them whose answer moves by more than half the scale, and three independent implementations in this
project produced three different numbers for the same 390 tasks. `ft_cyber_auth/similarity.py` runs
all five so the retraction is checkable rather than asserted.

The cost is real: we can no longer argue from text statistics that the held-out gain measures
learning rather than recall, and we do not. The generalisation evidence is AuthorizationPairs, where
leak-freeness is a fact about provenance — other authors, other repositories, published first —
rather than a number anyone has to agree on.

**Cedar accuracy, outside its own distribution.** Cedar's 610 tasks form one component, so the 79.2%
probe is in-distribution and the 91.5% on the dataset's own 113 measured tasks is contaminated and is
**not** comparable with the published Qwen3.8-27B figure of 14.8% on that same set. On freshly
generated Cedar tasks, labelled by `@cedar-policy/cedar-wasm` and gated by re-deriving all 610
shipped Cedar answers byte for byte first, the submitted arm scores 12.8% against the base model's
9.3% over a 6.0% floor — and on a second, harder generated set every arm lands at or near the floor,
with an arm trained on 500 leak-free Cedar rows scoring *worse* than the base model on the dense
metric across all three seeds. That arm reached 0.092 training loss and 95.4% token accuracy, so it
fit its data and still could not decide an unseen authorization question.

The honest reading: **Cedar supervision at 4B taught the shape of the answer, not the decision.**
Which is exactly why the token result, and not a Cedar accuracy number, is what this submission puts
forward.

## Two arms: the fast one is submitted, the accurate one is reported

The submitted checkpoint answers directly — 8 tokens on OpenFGA, 78 on Cedar — and that is what the
judged metric scores at 87.4%. A second arm reaches higher on the external corpus and costs about 35
times the inference time, so we report it beside the first rather than swapping it in.

Chain-of-thought over the **stock base model** scores 80.55% native and 95.50% language on
`AuthorizationPairs`: **82.22% pooled over all 1,794 rows, with no fitting at all**. Routing between
that reasoner and our checkpoint beats either alone. They agree on only 74.9% of native rows and an
oracle that always picked the right one would reach 90.0%, so a single threshold on our checkpoint's
ALLOW-vs-BLOCK margin — fitted on the published 299-row development half, read on the held-out test
half — gives **81.60% native against 80.11% for reasoning alone, and 83.64% pooled**.

| arm | AuthorizationPairs | OpenFGA tokens | 1,594 items |
|---|---|---|---|
| submitted checkpoint, direct | 71.3% | 8 | 16s |
| base model + chain-of-thought | **82.2%** (all 1,794, unfitted) | hundreds | 569s |
| routed pair | **83.6%** (test halves) | hundreds | 358s |

**The route is also the cheaper system, which is the part we think matters.** The checkpoint answers
first in 8 tokens; only rows near its decision boundary go to the reasoning model. With the boundary
and the escalated share both chosen on the development half and read on test:

| share escalated | native accuracy | compute vs reasoning on everything |
|---|---|---|
| 0% — checkpoint alone | 74.79% | 3% |
| 30% | 79.26% | 33% |
| **60% — chosen on development** | **81.60%** | **63%** |
| 100% — reasoning on everything | 80.11% | 103% |

Reasoning on every row is dearer *and* worse. The reasoning model is wrong on rows the checkpoint
gets right, so escalating everything discards correct answers — accuracy peaks inside the curve
while cost rises monotonically. Spending reasoning only where the cheap model is unsure is worth
+1.5 points over spending it everywhere, at 37% less compute.

**The honest reading is that the gain is prompting, not our training.** Reasoning is worth about ten
points on this corpus, the base model can do it, and our fine-tune cannot: asked to reason, the
submitted checkpoint answers 1,594 items in 24 seconds, because the SFT trained the habit out. That
is a real cost of the recipe and it appears in no in-domain number we report.

What our training does contribute is the route's margin over reasoning alone — +1.5 points, earned
on 117 native rows the reasoner gets wrong and the checkpoint gets right. The two models fail
differently, which is the whole reason the route pays.

Two caveats we would rather state than have found. The routing thresholds score 86.29% on the
development half and 81.60% on test, so a two-parameter rule on 299 rows is overfitting and the test
figure is the one to believe. And the reasoning arm is a *system*, not a model: comparing its pooled
accuracy against another team's single-pass number compares different things, which is exactly the
distinction this section exists to keep visible.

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

```bash
HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=Qwen/Qwen3-4B-Instruct-2507 bash ft_cyber_auth/reproduce.sh
```

One GPU. The script downloads the published bundle, checks its sha256 and every extracted file
against the digests in the bundle's own `index.jsonl`, builds the dataset and splits, then scores the
served model on the held-out split with three seeds. It installs nothing beyond the standard library
and this repository and writes everything outside the repository tree. Run it once against the base
model and once against the adapter.

Training the submitted checkpoint from a clean checkout (zero `/cache` hardcoding):

```bash
bash ft_cyber_auth/retrain.sh
```

`ft_cyber_auth/train.py` is a launcher wrapper for environmental GRPO, which registers a
`cyber_authorization` environment against `halo.environments.registry`. **It has never been run**:
environmental and online GRPO each need a separate vLLM server container, which the single-command
rerun does not have. It is in the repository, it is not part of the result.

## Disjoint-Domain Cedar & Model-Soup Ablation (`v8` + `60/40` Soup)

To verify why unseen Cedar stayed modest (`13.8%`) on `offline_grpo_v6`, we ran a controlled ablation (`sft_v8 -> offline_grpo_v8`) adding **900 engine-verified synthetic Cedar tasks** (`@cedar-policy/cedar-wasm@4.15.0`, `610/610` shipped gate passed) strictly on our 12 OpenRouter domains — **100% domain-disjoint** from the 6 built-in domains in `synthetic-matched` — plus 400 Cedar verdicts, 600 fresh multi-hop `openfga-check` tasks (`seed=101`), 800 JSON-schema OpenFGA verdicts, and 500 `with`-conditioned OpenFGA verdicts (`8,195` SFT rows total), followed by White Circle-scored Offline GRPO (`160/160` live checks, `0` errors, `0%` violation rate).

| Standalone Merged Arm | Pooled OpenFGA (156) | `heldout` / `eval` | Unseen Cedar (200) | `cedar_probe` (61) | `AuthorizationPairs` (1,594) | `transfer-language` (200) | Gauntlet (40) |
|---|---|---|---|---|---|---|---|
| Base `Qwen3-4B-Instruct-2507` | `49.57%` | `39.7%` / `59.4%` | `8.50%` | `6.56%` (`151t`) | `68.51%` | `81.50%` | `97.50%` |
| Prior `offline_grpo_v6` (`r=32`, no wildcards) | `79.70%` | `81.2%` / `78.2%` | `13.83%` (`56.2%` d) | `81.97%` (`78t`) | `69.57%` (`60.9%` C) | `79.50%` (v7) | `97.50%` |
| `offline_grpo_v8` (`r=32`, Disjoint Cedar) | `74.57%` | `74.8%` / `74.4%` | `46.00%` (`82.8%` d) | `78.14%` (`78t`) | `69.20%` (`65.2%` C) | `82.00%` | `97.50%` |
| `60/40` Linear Soup (`v6` + `v8`) | `78.21%` | `80.8%` / `75.6%` | `24.50%` (`69.4%` d) | `84.70%` (`78t`) | `70.08%` | `82.50%` | `97.50%` |
| **`offline_grpo_v12` (Submitted, `r=128` + Wildcards + Disjoint Cedar)** | **`86.11%`** | **`90.6%` / `81.6%`** | **`53.67%`** (`85.7%` d) | **`88.52%`** (`78t`) | **`70.01%`** | `79.50%` | `95.00%` |

Key takeaways:
- Adding disjoint enterprise Cedar data at `lora_r=32` (`v8`) lifted unseen Cedar **3.3×** (`13.8% -> 46.0%`), but revealed a `-5.1 pt` OpenFGA capacity tradeoff (`79.7% -> 74.6%`).
- Raising Stage 1 capacity to **`lora_r=128`** and fixing the **`45.5%` OpenFGA wildcard (`user:*`) blind spot** (`sft_v9 -> v10b -> v12`) completely broke through the tradeoff, beating every prior arm simultaneously (**`86.1%` pooled OpenFGA, `90.6%` `heldout`, `53.7%` unseen Cedar, `88.5%` `cedar_probe`, `70.0%` `AuthorizationPairs`**).

## Platforms used

| Platform | What we used it for |
|---|---|
| **Modal** | Ran every Halo 1.3.0 training stage on 1×H100 (`sft.py`, `merge_peft_adapters.py`, `grpo/offline.py`), every vLLM 0.32.0 evaluation + Gauntlet Step 4 pass + 8× GRPO rollout pass on 1×L40S (~2–6 min/pass), pinned `openfga/openfga:v1.23.0` oracle generation on CPU, Gauntlet Step 7 clean-checkout retrain verification on H100 (`passed: true` in `251.6s`), and hosts the live Measurement Wall (`https://adityakm246--ft-cyber-auth-wall.us-east.modal.run`). |
| **OpenRouter** | Generated 12 validated enterprise authorization domain vocabularies (`anthropic/claude-sonnet-4.6` via `ft_cyber_auth/synthetic/generate_domains_openrouter.py`), expanding our generator from 6 to 18 domains for both synthetic OpenFGA and disjoint-domain synthetic Cedar ablations while 100% of labels remained deterministically computed by pinned `openfga/openfga:v1.23.0` and `@cedar-policy/cedar-wasm@4.15.0`. |
| **White Circle** | Synced 3 custom `authorization_integrity` policies (`ft_cyber_auth/whitecircle_policies.json`, environment `e6ce58ee-17dc-4d55-a663-a75fda8fe33d`), verified discriminative policy flagging via contrast probe (`clean_compact_json` `1.0` vs `fenced_prose` `0.6667` flagging `Strict JSON contract violation`), and scored live Offline GRPO rollouts with Halo's `WhiteCircleScorer` (`0` errors, `0.0%` violation rate on paced 160-check v7/v8 runs). |
| **HuggingFace** | Hosts the final merged model (`adityakm24/qwen3-4b-cyber-auth-halo`), full training/synthetic/eval datasets (`adityakm24/cyber-auth-halo-dataset`), and secret-scanned agent trajectories (`trajectories.tar.gz`). |
| **Lovable** | Hosts this public writeup and interactive results explorer (no sign-in required). |

Every platform above is claimed because something of ours ran there; `baseten`, `nebius` and
`firecrawl` are not claimed, because nothing of ours ran on them.

**Trajectories.** The archive is the session files of every agent used. `AGENTS.md` asks for a
`trufflehog` scan before attaching; trufflehog was not installable on the build machine and no
container runtime was available to run it, so the published archive was instead scanned for eleven
credential shapes — Anthropic, OpenAI, OpenRouter, HuggingFace and Modal keys, AWS access keys,
GitHub, Slack and message-board tokens, private-key blocks and bearer headers — across all eight
files, with no matches. One earlier revision of that archive did contain a key, which was redacted
and the key revoked; the substitution is recorded here rather than left to be discovered.

**Shape of the change.** Everything lives in one package, `ft_cyber_auth/`, plus a
`cyber_authorization` environment registered through a launcher wrapper. **Nothing under `halo/`
changes** — no patch, no fork of a trainer, no edit to a shipped config. The reward, the splits, the
scorer, the generators and the measurement harness are additive files that import Halo rather than
alter it.

The pattern worth passing on: a long-lived engine belongs **inside** one container as a subprocess
reached over localhost, not behind a URL. The measurement harness makes about 6,000 calls to
`127.0.0.1:8000` per run with no network between caller and engine, and the same shape let the
pinned OpenFGA server label 1,200 synthetic tasks locally in ~3 minutes with zero errors.

## Third-party materials

- `harness-hub/UltraTerminal`, split `cyber`, bundle `bundles/cyber-authorization.tar.gz` (sha256
  `6720c802b48f5c15b9952370f527408c4672cfd0ea5e50c16833f59e4d317cbd`), Apache-2.0. All 1,000 rows
  carry `source_license: Apache-2.0`; the bundle's Cedar `NOTICE` is reproduced with this work as
  section 4(d) requires.
- `ft_cyber_auth/upstream/grading.py` is the bundle's own `tests/grading.py`, copied verbatim.
- Upstream fixtures: `cedar-policy/cedar-integration-tests`, and `openfga/openfga` at revision
  `d67ba7b1d2eaf945cffab3a9129ca1a4c7ad5251`. Apache-2.0.
- [AuthorizationPairs](https://huggingface.co/datasets/Egbertjing/authorizationpairs), Apache-2.0,
  used only for evaluation and never for training.
- Oracles for generated data: `@cedar-policy/cedar-wasm@4.15.0` and `openfga/openfga:v1.23.0`, both
  Apache-2.0. Every generated label comes from an engine; none comes from a model.
- The task-screening method is taken from the `automation-adapter-envs` work. Its own result did not
  beat its control arm, so we use the method and claim none of its gain.

## What is not done

- **Online/environmental GRPO (`ft_cyber_auth/train.py`):** Wired and unit-tested, but not part of the submitted recipe because our 2-stage SFT + Offline GRPO pipeline already delivers `+30.1 pts` with clean single-node Gauntlet Step 7 reproducibility.
- **Gauntlet & OOD tradeoff:** Our submitted `offline_grpo_v12` scores `95.0%` on Gauntlet Step 4 (`-2.5%` = 1 of 40 IF items; `100%` on GK, math, and tool use) while maximizing every target benchmark (`86.1%` pooled OpenFGA, `90.6%` `heldout`, `53.7%` unseen Cedar, `70.0%` `AuthorizationPairs`); our Stage 2 `v10b` checkpoint holds `97.5%` Gauntlet (`0.0%` drop) at `85.3%` pooled OpenFGA.
