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

Qwen3-4B is post-trained with async GRPO on the 1,000 authorization-policy tasks of
`harness-hub/UltraTerminal`, split `cyber`: 610 Cedar tasks and 390 OpenFGA ones. Each task is a
policy, an entity snapshot and a list of requests, all as prompt text, and the answer is one JSON
object. The work is a new package, `ft_cyber_auth/`, plus a `cyber_authorization` environment
registered through a launcher wrapper; nothing in `halo/` changes.

The reason it needs new code is the reward. The shipped reward is all-or-nothing canonical-JSON
equality, which a 4B model earns on almost nothing, so GRPO sees no gradient. `ft_cyber_auth/reward.py`
adds a dense reward that dispatches on the task's `family`, because the three families have three
different answer schemas, and it owns the shipped metric too, so the training signal and the eval
cannot drift apart.

The base checkpoint is the instruction-tuned `Qwen3-4B-Instruct-2507`, which is also Halo's own 4B
reference for environmental GRPO. That choice makes the headline smaller on purpose. A base,
non-instruction-tuned checkpoint would not reliably emit one JSON object on request, so a large part
of any measured gain would be the model learning to format rather than to reason, and format
compliance is what gauntlet step 2 strips out when the judges write fresh items. Starting
from a model that already answers in JSON means more of the delta has to come from the policy
reasoning itself. It also leaves real slack in the token claim, since instruction-tuned models are
verbose by default.

## Result

The base model is measured and nothing is trained yet. Qwen3-4B-Instruct-2507 as published, served on
vLLM 0.32.0 on one L40S, three seeds, scored by the bundle's own `grading.py`:

| Measurement | n | Strict | Floor | Above floor | Dense | Tokens |
|---|---|---|---|---|---|---|
| OpenFGA held out of training | 468 | 50.0% | 31.4% | +18.6 | 61.5% | 9 |
| the heldout half alone | 234 | 39.3% | 34.6% | +4.7 | 53.3% | 9 |
| the eval half alone | 234 | 60.7% | 28.2% | +32.5 | 69.8% | 9 |
| Cedar probe, in-distribution | 183 | 7.1% | 0.0% | +7.1 | 70.5% | 150 |
| the 113 Cedar tasks the dataset measured | 904 | 3.3% | 0.0% | +3.3 | 70.5% | 152 |

The headline pools the two OpenFGA splits because both are held out of training: every connected
component in each is disjoint from the training split, so pooling costs no leak-freedom, doubles the
sample to 156 tasks and removes the choice of which half to quote. That choice turned out to matter
more than the splitting method anticipated. The two halves carry the same family counts and score 21
points apart, over floors that themselves differ by 6 points, because `splits.py` places components
largest-first by quota and stratifies nothing else. Both halves are published above for that reason.

Three facts about the base model shape what can be claimed.

It writes almost nothing. Nine tokens per OpenFGA answer, 150 per Cedar answer, and the budget curve is flat:
8,192, 16,384 and 32,768 give 39.3%, 39.3% and 38.9% on the heldout half with no truncation anywhere.
Capping OpenFGA at 16 tokens still returns 39.7%. A claim of the "same accuracy for fewer tokens" kind
therefore has no room on OpenFGA at all, and on Cedar it is bounded by the 90 tokens the answer itself
needs against the 150 the model emits.

It is barely above guessing on the half that matters most. The heldout half's 39.3% stands 4.7 points
over a majority-class answer. The pooled figure is healthier at 18.6 points, and both are published.

It disagrees with itself too rarely to learn from. At temperature 1.0 with eight samples per task, 57%
of Cedar tasks and 86% of OpenFGA tasks return eight identical dense scores. GRPO standardises
advantage within the group, so those groups carry no gradient at all and `drop_degenerate_groups`
discards them. Screening tasks on non-zero spread is therefore a requirement of the training run, not
an optimisation of it.

Reference policies, over all 1,000 tasks, on the shipped metric and on the dense one:

| Policy | Strict | Dense |
|---|---|---|
| Blind constant answer, one per family | 9.0% | 51.6% |
| Majority class at the correct answer shape | 13.5% | 52.8% |

Per family, the same two policies, strict: Cedar 0.0% and 0.0%; OpenFGA check 0.0% and 32.1%;
OpenFGA list-objects 36.0% and 36.0%. The list-objects figure is not a quirk of our scoring: 90 of
its 250 answer keys are the empty list, so `{"objects":[]}` is right 36% of the time.

Published numbers on the same task: Inkling 2 Mini solves 433 of 1,000 at an 8,192-token cap, the
only clean single-budget comparator. The dataset's own difficulty measurement puts Qwen3.8-27B at
14.8% over the 113 Cedar tasks it covers, from eight attempts each; our 4B scores 3.3% on that same
set under the same eight-attempt protocol, solving 6 of the 113 at least once against the 27B's 45.
The dataset card's 842 of 1,000 is a cumulative figure from retrying capped responses at successively
larger budgets, so it is not a point on a budget curve and is not used as one.

Both metrics are reported for every figure we publish, and each is published beside its floor.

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

Training, after the dataset is built:

```bash
torchrun --nproc_per_node=1 ft_cyber_auth/train.py ft_cyber_auth/configs/qwen3-4b-cyber-auth-lora.yaml
```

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
components, which are leak-free by construction, and gauntlet step 4, the judges' own fixed check on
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

- No model number yet. The corpus, the splits, the floors and the reward are measured; the model is not.
- Cedar accuracy can only ever be an in-distribution diagnostic here, for the reason above. A
  leak-free Cedar eval needs freshly composed items, which needs `@cedar-policy/cedar-wasm` on the
  build machine to compute their answers, and that is not built yet.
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
- Whether Cedar carries enough trainable signal at 4B is an open question. The
  dataset's own measurement has a 27B failing 68 of its 113 Cedar tasks outright, and a 4B will have a
  smaller mixed-outcome share than that, not a larger one. The screening pass against Qwen3-4B decides
  it, and a very low share would be an argument for training on OpenFGA alone on grounds of signal
  availability.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
