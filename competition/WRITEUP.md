# Teaching a 4B model to answer authorization questions in half the tokens

<!-- Draft. Not published anywhere yet; `writeup:` in submission.yaml stays empty until it is. -->

**Track:** `ft-hf` · **Model:** `Qwen/Qwen3-4B-Instruct-2507` · **Team lead:** <!-- @github-handle -->

## What we did, and why

The `cyber` split of `harness-hub/UltraTerminal` asks a model to read an authorization policy, an
entity snapshot and a list of requests, and answer with one JSON object: 610 Cedar tasks and 390
OpenFGA ones. It is a good post-training target because the answer is checkable by machine, the
ground truth comes from two real policy engines, and a 4B model is bad at it — the published
baseline leaves plenty of room.

We post-trained Qwen3-4B-Instruct-2507 on it with Halo and measured six arms. The result we put
forward is not the largest number we produced. It is the one that survives every check we could
think of to break it: **Cedar answers fall from 150 tokens to 78 while accuracy rises**, and that
48% cut reproduces on four independent evaluation sets, including two composed after the fact by
someone who had not seen the model.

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
floor a model-free answer reaches.

| arm | held out (156) | Cedar probe | written elsewhere (1,594) | ALLOW there |
|---|---|---|---|---|
| base model | 50.0% | 7.1% | 68.6% | 55.1% |
| SFT 1 epoch, skewed labels | 56.0% | 21.3% | 59.5% | 29.0% |
| SFT 1 epoch, balanced | 57.3% | 31.1% | 72.8% | 61.5% |
| **SFT 2 epochs, balanced — submitted** | **62.8%** | **79.2%** | **73.8%** | **63.3%** |
| SFT 2 epochs, skewed | 73.7% | 77.6% | 59.0% | 26.7% |
| + offline GRPO on that arm | 77.8% | 82.5% | 59.6% | 27.4% |
| floor | 31.4% | 0.0% | 62.8% | — |

"Written elsewhere" is [AuthorizationPairs](https://huggingface.co/datasets/Egbertjing/authorizationpairs),
1,594 engine-labelled items composed by other people from different upstream repositories and
published before this work. We do not take its labels on trust: the pinned OpenFGA server, built
from the same upstream revision the dataset's fixtures come from, was run locally and all 1,548 of
its OpenFGA items replayed through it — store, model, tuples, `/check`. **1,548 of 1,548 agree with
the published label, zero errors.** Our only external yardstick has ground truth we can regenerate.

### The token result

Cedar completions fall from 150 tokens to 78 in distribution, with accuracy rising from 7.1% to
79.2% rather than merely holding. The cut reproduces on data the model never trained on: 131.4 → 68.3
on one generated set and 160.1 → 82.4 on a second, 48% and 49%.

The mechanism is dull and checkable. **99.6% of the base model's Cedar answers are pretty-printed,
and 41% of that output is whitespace that the grader canonicalises away before comparing.** Those
tokens never bought anything. The claim counts tokens rather than labels, so no label prior can
reach it, and one command reproduces it.

It does not generalise to OpenFGA, and we say so: an OpenFGA answer is already nine tokens, the
answer itself needs eight, and capping generation at 16 tokens costs nothing. There is no
efficiency to win there and we do not claim any.

### Why we submit the 62.8% arm and not the 77.8% one

Both held-out numbers are legitimate. The offline GRPO arm is 15 points better on the judged metric
**and scores below a constant answer on a corpus someone else wrote** — 59.6% against a 62.8% floor.
We hand in the arm that generalises and publish both rows, because the trade is the interesting part
and hiding it would make the headline worth less, not more.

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

## How to reproduce

```bash
HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=Qwen/Qwen3-4B-Instruct-2507 bash ft_cyber_auth/reproduce.sh
```

One GPU. The script downloads the published bundle, checks its sha256 and every extracted file
against the digests in the bundle's own `index.jsonl`, builds the dataset and splits, then scores the
served model on the held-out split with three seeds. It installs nothing beyond the standard library
and this repository and writes everything outside the repository tree. Run it once against the base
model and once against the adapter.

Training the submitted checkpoint:

```bash
python scripts/training/sft.py ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-balanced.yaml
```

`ft_cyber_auth/train.py` is a launcher wrapper for environmental GRPO, which registers a
`cyber_authorization` environment against `halo.environments.registry`. **It has never been run**:
environmental and online GRPO each need a separate vLLM server container, which the single-command
rerun does not have. It is in the repository, it is not part of the result.

## Platforms used

**Modal** ran every measurement in this submission and served its dashboard.

One function builds the dataset from the published bundle, verifies it against the shipped digests,
serves the model with the vLLM version this repository pins, and scores every split at every token
budget — with the model, the GPU and the adapter as per-run arguments, so the same harness scores a
checkpoint by swapping a name. A second, CPU-only function serves a live wall: it reads finished runs
from a Modal Volume and the running job from a Modal Dict, so the page polls its own origin and needs
nothing pushed into it. Training ran the Halo image from Amazon ECR Public on one H100; measurement
ran on an L40S, because token counts and accuracy do not depend on the card.

The pattern worth passing on: a long-lived engine belongs **inside** one container as a subprocess
reached over localhost, not behind a URL. The measurement harness makes about 6,000 calls to
`127.0.0.1:8000` per run with no network between caller and engine, and the same shape later let the
OpenFGA server label generated tasks in a CPU container for cents.

Costs were small and worth stating plainly: a training arm was 230 seconds of H100, and a full
scoring pass over 200 tasks at three seeds was about two minutes on an L40S.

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

The judges' general-capability check is not run, so a regression outside authorization is not ruled
out. The adapter is not published to the Hub. Label balancing was aggregate rather than per family,
and the external corpus shows what that cost: on its 46 Cedar items every arm answers BLOCK 46 times
out of 46, so the deny prior was corrected on OpenFGA and left standing on Cedar.
