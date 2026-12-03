# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none yet
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `ft-cyber-auth`

## What changed and why

Qwen3-4B is post-trained on the 1,000 authorization-policy tasks of `harness-hub/UltraTerminal`,
split `cyber`: 610 Cedar tasks and 390 OpenFGA ones. Each task is a policy, an entity snapshot and a
list of requests, all as prompt text, and the answer is one JSON object. The work is a new package,
`ft_cyber_auth/`, plus a `cyber_authorization` environment registered through a launcher wrapper;
nothing in `halo/` changes.

The submitted checkpoint is a LoRA SFT adapter trained on a label-balanced build of that corpus.
Offline GRPO on top of an SFT arm was also trained and measured, and the Result section says why it
is reported rather than handed in. Online and async GRPO both need a separate vLLM server container,
which the judges' single-command rerun does not have, so neither is part of the submission.

The reason it needs new code is the reward. The shipped reward is all-or-nothing canonical-JSON
equality, which a 4B model earns on almost nothing, so GRPO sees no gradient. `ft_cyber_auth/reward.py`
adds a dense reward that dispatches on the task's `family`, because the three families have three
different answer schemas, and it owns the shipped metric too, so the training signal and the eval
cannot drift apart. It is the reward the offline GRPO arm trained against and the second metric every
figure below is reported with.

The base checkpoint is the instruction-tuned `Qwen3-4B-Instruct-2507`, which is also Halo's own 4B
reference for environmental GRPO. That choice makes the headline smaller on purpose. A base,
non-instruction-tuned checkpoint would not reliably emit one JSON object on request, so a large part
of any measured gain would be the model learning to format rather than to reason, and format
compliance is what gauntlet step 2 strips out when the judges write fresh items. Starting
from a model that already answers in JSON means more of the delta has to come from the policy
reasoning itself. It also leaves real slack in the token claim, since instruction-tuned models are
verbose by default.

## Result

Trained. The judged metric is strict exact-match on the 156 OpenFGA tasks held out of training,
scored by the bundle's own `grading.py`, three seeds, temperature 0.7, served on vLLM 0.32.0 on one
L40S. What we submit is a LoRA SFT adapter trained on label-balanced data. Offline GRPO was also run
and scores 15 points higher on the judged metric; it is reported here and is not what we hand in,
for the reason the last two columns give.

| arm | held out (156) | Cedar probe | generated Cedar (200) | written elsewhere (1,594) | ALLOW there |
|---|---|---|---|---|---|
| base model | 50.0% | 7.1% | 9.3% | 68.6% | 55.1% |
| SFT 1 epoch, skewed labels | 56.0% | 21.3% | — | 59.5% | 29.0% |
| SFT 1 epoch, balanced | 57.3% | 31.1% | — | 72.8% | 61.5% |
| **SFT 2 epochs, balanced — submitted** | **62.8%** | **79.2%** | **12.8%** | **73.8%** | **63.3%** |
| SFT 2 epochs, skewed | 73.7% | 77.6% | — | 59.0% | 26.7% |
| + offline GRPO on that arm | 77.8% | 82.5% | — | 59.6% | 27.4% |
| floor a model-free answer reaches | 31.4% | 0.0% | 6.0% | 62.8% | — |

"Written elsewhere" is [AuthorizationPairs](https://huggingface.co/datasets/Egbertjing/authorizationpairs),
1,594 engine-labelled items composed by other people from different upstream repositories. Four
results come out of that table.

**The token claim, which the label bias cannot touch.** Cedar completions fall from 150 tokens to 78
while in-distribution Cedar accuracy rises from 7.1% to 79.2%. On freshly generated Cedar items the
same checkpoint goes from 131.4 tokens to 68.3, a 48% cut, with accuracy rising as well. 99.6% of the
base model's Cedar answers are pretty-printed and 41% of that output is whitespace the grader
canonicalises away before comparing, so those tokens bought nothing. The claim counts tokens rather
than labels, so no label prior can reach it, and one command reproduces it.

**A gain on our own corpus did not travel.** The 2-epoch skewed arm gains 23.7 points in domain and
loses 9.6 on the corpus written elsewhere, landing *below* the always-ALLOW floor there. Our training
answers are 36.2% allow and that model's ALLOW rate outside falls to 26.7%. In distribution it still
discriminates; out of distribution it collapses to its training majority class.

**Offline GRPO could not correct it:** +4.1 points in domain, +0.6 outside. Its completions were
drawn by the already-biased model, so every sample in a group carried the same prior, and
group-relative advantage subtracts exactly that. A bias uniform across a group is invisible to the
only signal GRPO has.

**The data corrected it, and a controlled pair shows it.** Two runs differing in one variable, the
label mix at 36.2% allow against 48.0%, move the external number from 59.5% to 72.8% and the ALLOW
rate from 29.0% to 61.5%. Reducing training intensity instead — 1 epoch, half the rate, skewed labels
— moved the external number 0.5 points while destroying the in-domain result, so over-fitting was not
the cause.

**Why the 62.8% arm is submitted and not the 77.8% one.** Both held-out figures are leak-free by
construction, so either is a legitimate headline. The GRPO arm is the better one and scores below a
constant answer on a corpus someone else wrote. We hand in the checkpoint that learned the task
rather than the one that scores best on our own split, and publish both rows so the trade is
checkable rather than hidden. Switching the judged arm is a one-line change to the manifest.

### What the external corpus is, and what it is not

**Its labels are not taken on trust: we re-derived all of them.** The pinned OpenFGA server,
`v1.23.0`, built from `d67ba7b1d2eaf945cffab3a9129ca1a4c7ad5251` — the same upstream revision this
dataset's own fixtures come from — was run on localhost and every one of the corpus's 1,548 OpenFGA
items was replayed through it: create the store, write the authorization model, write the stored
tuples, ask `/check`. **1,548 of 1,548 decided, 0 errors, 100% agreement with the published label.**
So the corpus we use as our only external yardstick has ground truth we can reproduce ourselves, and
the transfer figures are measured against labels verified rather than assumed.

Measured over all 1,594 engine-labelled rows: 1,548 come from `openfga/sample-stores` and 46 from
`cedar-examples`, and every one is `request_kind: "check"`. So the "written elsewhere" column is 97%
an OpenFGA measurement, there is no external `list-objects` item anywhere in it, and **Cedar has no
external yardstick at all** — which is why the generated-Cedar column exists.

It is also an order of magnitude larger per task than ours: median 7 type definitions, 38 relation
definitions and 18 stored tuples, against 3, 4 and 4 in the shipped corpus. Conditioned relations
(`with`) appear in 10.6% of its models and in 27.2% of its rows, and in none of ours. On its 46 Cedar
items every arm in the table answers BLOCK 46 times out of 46, so aggregate label balancing fixed the
OpenFGA side of the bias and left the Cedar side untouched; per-family balancing is the obvious next
arm and is not run.

### Two corrections to what an earlier version of this file claimed

**We withdraw every near-duplicate figure, including the one that replaced the first one.** This
file previously said the median held-out task's nearest training task sits at 0.73, then corrected
that to 0.342 with 61 genuinely dissimilar tasks carrying a +20.8 gain. Rebuilding the dataset and
measuring it five ways shows why both numbers were worthless: the statistic is dominated by the
shingle granularity, not by the corpus. Nearest training task over the 156 held-out OpenFGA tasks,
body-only in every row, with the family's shared prefix stripped (it is 57–58% of an OpenFGA prompt):

| shingle | median | above 0.7 | below 0.5 |
|---|---|---|---|
| 5 characters | 0.875 | 134 / 156 | 2 |
| 10 characters | 0.783 | 104 / 156 | 17 |
| 20 characters | 0.647 | 58 / 156 | 48 |
| 3 words | 0.611 | 43 / 156 | 49 |
| 5 words | 0.420 | 20 / 156 | 94 |

Both published figures sit inside that range, and so does any figure anyone else computes, which is
the point. "Body-only Jaccard" is not one measure: it is a family of them whose answer moves by more
than half the scale, and three independent implementations of it in this project produced three
different numbers for the same corpus. **No claim about contamination in this submission rests on
it.** The +20.8-point gain on "genuinely dissimilar" tasks is withdrawn with the rest; at 5-character
shingles only 2 of 156 tasks qualify, so the subset it was computed over is an artifact of a choice
nobody pinned.

What this costs us is the argument that the held-out OpenFGA gain measures learning rather than
recall. We are not making that argument from text statistics any more.

**What replaces it does not depend on any similarity measure.** The 1,594 engine-labelled items of
AuthorizationPairs were composed by other people, from different upstream repositories, and
published before this work; leak-freeness there is a fact about provenance, not a number anyone has
to agree on. The submitted arm scores 73.8% on them against a 62.8% floor, and the base model 68.6%.
That is the generalisation evidence this submission stands on, and the held-out OpenFGA figure is
reported as what it is: a number on tasks from components disjoint from training, drawn from the
same 390-task corpus and sharing its templates.

**The leak-free Cedar number is the generated one, and it is a null.** Cedar's 610 tasks form a
single connected component of 609, so the 79.2% probe is in-distribution, and 91.5% on the dataset's
own 113 measured tasks is contaminated and is **not** comparable with the published Qwen3.8-27B
figure of 14.8% on that same set. On 200 freshly generated Cedar tasks whose median similarity to the
shipped corpus is 0.204, the submitted arm scores 12.8% against the base model's 9.3%, over a 6.0%
majority floor — and that 3.5-point gain **does not replicate**. See below.

### The gain on generated Cedar does not survive a harder set

A second generated pair tests whether leak-free *training* data moves the leak-free number, which the
3.5 points above cannot answer: the submitted arm learned Cedar from a corpus whose held-out half it
had largely seen, so the gain is equally consistent with "hard at 4B" and with "SFT on near-duplicates
teaches recall". The pair draws its 500 training and 200 eval tasks from **disjoint domains**, so the
eval shares no vocabulary with the training half — nearest-training-task similarity 0.237 median,
0.251 at worst, on the generator's own measure. Its tasks carry 2–5 policies and 3–6
requests against the shipped corpus's 1–2 and 3–4, so it is also harder. A third arm was trained on
its 500 leak-free rows with the submitted arm's recipe, and all three were scored on the same 200:

| | strict | dense | tokens |
|---|---|---|---|
| base model | 1.33% | 49.4% | 160.1 |
| submitted arm, trained on the shipped corpus | 2.33% | 49.5% | 82.4 |
| arm trained on 500 leak-free Cedar tasks | 1.00% | 45.7% | 84.8 |
| floor a majority answer reaches | 2.00% | 46.8% | — |

**Every arm sits at or below the floor.** At 200 tasks a point is two tasks, the per-seed spread
overlaps completely, and the leak-free-trained arm is the worst of the three. Training on leak-free
Cedar did not move leak-free Cedar. The arm is not broken: it reaches a training loss of 0.092 and
95.4% token accuracy with an eval loss of 0.122, so it fits its own data well and still cannot decide
an authorization question it has not seen.

So the honest reading of every Cedar accuracy figure in this submission is that it is
in-distribution, and that Cedar SFT at 4B taught the shape of the answer rather than the decision.
Strict exact-match demands every request in a 3–6 request answer be right at once, and nothing here
clears a constant.

**What does replicate is the token claim**, on data no arm trained on: 160.1 tokens to 82.4, a 49%
cut, against 131.4 to 68.3 and 48% on the first generated set and 150 to 78 in distribution. Both
trained arms halve their output, including the one that learned from a different corpus, with a 100%
parse rate and nothing truncated at any budget. That is the Cedar result this submission stands on.

### Why the dense reward is weighted as it is

The weights follow the label statistics, measured over all 2,434 Cedar requests:

- `errors` is non-empty in 9 of 2,434 requests, 0.37%. Paying positive credit for an empty list would
  pay for a constant, so `errors` carries no weight; getting it wrong multiplies the request's score
  by 0.85 instead.
- `determining` holds at most one policy id, never more, so it is a three-way choice at most. It is
  scored by set F1, with empty against empty counted as agreement, at weight 0.30.
- `decision` is deny in 1,640 of 2,434 requests, 67.4%, and carries weight 0.70.

A constant `deny / [] / []` answer therefore scores 0.586 dense. That floor is a property of the
labels, not of the weighting: at decision 0.5 / determining 0.45 / errors 0.05 the same constant
still scores about 0.56. We publish the floor and leave the reward unshifted, because GRPO standardises
advantage within the group of samples for one prompt, so any affine rescale of the reward leaves
every gradient identical. What does matter is within-prompt spread, which `drop_degenerate_groups`
masks out and which the scorer measures directly as `reward_spread`.

## How to reproduce

```bash
HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=Qwen/Qwen3-4B-Instruct-2507 bash ft_cyber_auth/reproduce.sh
```

One GPU, measured on H100. The script downloads the published bundle, checks its sha256 and every
extracted file against the digests in the bundle's own `index.jsonl`, builds the dataset and splits,
then scores the served model on the held-out split with three seeds. It installs nothing beyond the
standard library and this repository, and writes everything under `$HALO_FT_OUT`, outside the
repository tree. Run it once against the base model and once against the checkpoint.

Training the submitted checkpoint, after the dataset is built. This is Halo's own SFT script on
Halo's published image, single GPU, LoRA:

```bash
python scripts/training/sft.py ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-balanced.yaml
```

`ft_cyber_auth/train.py` is a launcher wrapper for environmental GRPO: it imports
`ft_cyber_auth.environment`, which registers a `cyber_authorization` environment against
`halo.environments.registry`, and then calls Halo's `scripts/training/grpo/environmental`. It is in
the repository and **it has never been run**. Environmental and online GRPO both need a separate
vLLM server container, which the judges' single-command rerun does not have, so the environment is
written and unexercised; `ft_cyber_auth/configs/qwen3-4b-cyber-auth-lora.yaml` is its config and is
not the submitted recipe. The measurement harness does not touch Halo either: `score.py` posts to an
OpenAI-compatible endpoint and grades with the bundle's own `grading.py`, importing nothing from
`halo/`. What runs on Halo is the training.

## The splits, and the one thing that cannot be split

The eval is held-out OpenFGA tasks, grouped by connected component of `group_id` and
`source_scenario`. Those two keys cross-cut each other: 18 of 132 scenarios span more than one
`group_id`, and 3 `group_id`s span more than one scenario, so neither alone keeps related tasks
together. Union-find over both gives 129 components over 390 tasks, the largest holding 14, and a
CPU test asserts that no component is ever cut by a split. 100 of the 147 `group_id`s span the check
and list-objects families, so a scenario's check task always travels with its list-objects siblings.

Cedar cannot be partitioned. Its `group_id` equals `structural_key` and is unique per task, 610 ids
for 610 tasks, so grouping by it is the same as grouping by `task_id`, which is the leak the dataset
card warns about. Union-find over its `source_group` fixtures gives two components: one of 609 tasks
and one singleton. So Cedar trains in full, and no Cedar number is ever reported as held out. A
`cedar_probe` slice of 61 tasks is kept for an in-distribution diagnostic, labelled as such.

Split sizes: train 783 (549 Cedar, 234 OpenFGA), eval 78, held out 78, `cedar_probe` 61.

### What the Cedar numbers can and cannot carry

Cedar is in training, so its figures are in-distribution and are labelled that way everywhere. They
are not a second, independent confirmation of anything, and we do not present them as one. The point
cuts both ways and the unhelpful direction is the one worth stating: a model that has memorised Cedar
answers would show flat Cedar accuracy whether or not its reasoning had degraded, so contaminated
accuracy can hide a regression as readily as it can fake a gain.

So the quality guarantee rests on two things that Cedar cannot weaken: the held-out OpenFGA
components, which no training scenario touches, and gauntlet step 4, the judges' own fixed check on
instruction following, general knowledge, math and tool use, run on the base model and on ours. That
second one we neither control nor can contaminate, which is exactly why it is the right backstop.
Cedar is reported as in-distribution evidence and nothing more.

## What it builds on

- `harness-hub/UltraTerminal`, split `cyber`, and its bundle `bundles/cyber-authorization.tar.gz`
  (sha256 `6720c802b48f5c15b9952370f527408c4672cfd0ea5e50c16833f59e4d317cbd`).
  `harness-hub/agent-tasks` resolves to the same repository, and that is the path `reproduce.sh`
  fetches the bundle through. Apache-2.0. The dataset as a whole is labelled `mixed-per-task`, so the
  split-level evidence matters: `LICENSES.md` names this one explicitly, "Cyber authorization:
  Apache-2.0 source fixtures from Cedar and OpenFGA"; all 1,000 of its rows carry
  `source_license: Apache-2.0`; and the three licence files the bundle ships are all Apache-2.0. The
  bundle's Cedar `NOTICE` is reproduced with this work, as section 4(d) requires.
- `ft_cyber_auth/upstream/grading.py` is the bundle's own `tests/grading.py`, copied verbatim and not
  reimplemented, so our strict metric is the dataset's. All 1,000 tasks ship a byte-identical copy,
  sha256 `bf150529ff01d35841cbb0dafef914615060e929251a1556f78accb00907f0fc`.
- Upstream fixtures: `cedar-policy/cedar-integration-tests` (Cedar) and `openfga/openfga` at revision
  `d67ba7b1d2eaf945cffab3a9129ca1a4c7ad5251`, file `assets/tests/consolidated_1_1_tests.yaml`
  (OpenFGA). Apache-2.0.
- The task-screening method (score candidate tasks against the model you intend to train, and keep
  the ones whose attempts disagree) is taken from the `automation-adapter-envs` work. Its own
  result did not beat its control arm, so we use the method and do not claim its gain.

## Limits

- **The general-capability check is not run.** Gauntlet step 4 is the backstop this submission leans
  on in "What the Cedar numbers can and cannot carry", and we have not measured it ourselves, so a
  regression in instruction following, knowledge, math or tool use outside authorization is not ruled
  out. It is the cheapest thing left undone.
- **The checkpoint is not published.** `finetune.checkpoint` is empty: the adapter lives on a Modal
  volume and has not been pushed to the Hub.
- **No Cedar accuracy claim survives a leak-free measurement.** Both generated sets are ours, answered
  by `@cedar-policy/cedar-wasm@4.15.0` and gated by re-deriving all 610 shipped Cedar answers and
  re-rendering all 1,000 shipped prompts byte for byte first, and a third party wrote neither. They
  are 200 items each, so the 3.5-point move on the first is 7 tasks and the second is a null at the
  floor. Cedar here is a token-efficiency result and an in-distribution accuracy result, nothing more.
- The two generated sets are not on one scale: the first mimics the shipped shape at 1-2 policies and
  3-4 requests, the second draws 2-5 and 3-6. Strict exact-match compounds over requests, so the base
  model scores 9.3% on one and 1.3% on the other. Neither number should be read against the other.
- The leak-free-trained arm is 500 Cedar-only rows against the submitted arm's 1,040 mixed ones, so
  that comparison is directional, not controlled. What it rules out is the optimistic reading, not
  every reading.
- The corpus written elsewhere is 97% OpenFGA and entirely `check`, so it constrains neither the
  `list-objects` family nor Cedar. Transfer and leak-free Cedar are two different measurements and
  neither substitutes for the other.
- Label balancing was aggregate, not per family, and the external Cedar items show what that cost:
  every arm answers BLOCK on all 46 of them. The fix moved OpenFGA and left Cedar's deny prior intact,
  so the headline arm is only half corrected.
- The OpenFGA tasks are native upstream test cases from a public repository at a known revision, so
  they may sit in pretraining data. The Cedar tasks are newly composed pairings of public fixtures.
  We publish our own exact and near-duplicate overlap numbers and do not rely on the card, which
  states that its exclusions do not establish semantic non-overlap with other benchmarks.
- The dataset's quality bar is `historical-openenv-authorization-controls`, with
  `nine_point_qualified` false and `training_admissible` and `usage` both null: not marked
  inadmissible, and not positively reviewed either.
- The shipped per-task difficulty measurement covers 113 of the 610 Cedar tasks and none of the 390
  OpenFGA ones, so we measure task screening against Qwen3-4B ourselves.
- The base checkpoint is instruction-tuned, for the reasons under "What changed and why". Numbers here
  are therefore not comparable with a run that starts from a base checkpoint and picks up its
  formatting gain as well.
- Cedar carries plenty of trainable signal in distribution — 7.1% to 79.2% on the probe — and none of
  it is demonstrably transferable: 12.8% on one generated set and 2.3% at a 2.0% floor on a harder
  one. The gap between 79.2% and those two is the honest size of what Cedar training bought, and the
  honest size is zero outside the distribution it trained on.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
