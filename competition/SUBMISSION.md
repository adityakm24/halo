# Inkling 2 Mini Base on cyber authorization

**Track:** `ft-inkling` · **Branch:** `ft-inkling` · **Team:** MenInBlack

> **Draft, prepared for @binga to review and finish.** The code, the recipe and every
> number below are Phani's, taken from their own files in PR 7 of the team's working
> repository and from the summary they posted for the team submission. Nothing here was
> measured or estimated by anyone else. `writeup`, `finetune.post` and `final_review`
> are deliberately empty: they are Phani's to fill.

## What was done

Inkling 2 Mini Base is the pretrained checkpoint behind Inkling 2 Mini, released on
11 December 2026 under Apache-2.0, with 26.4B total and 5.4B active parameters. It had
never been post-trained for anything.

One epoch of LoRA SFT in Halo 1.3.0, on all 7,795 rows of `sft_balanced_v9`, whose verdict labels come
from the Cedar and OpenFGA engines rather than from any model, teaches it to decide
authorization requests. The reported checkpoint is the **half-epoch** one, chosen on dev.

## Result

Evaluated on all 1,794 items of `Egbertjing/authorizationpairs`, which the model never
trained on. Checkpoints are chosen on dev (419 items) and test (1,375) is reported.

| | test | dev | all | said ALLOW | test AUC |
|---|---|---|---|---|---|
| base, plain format | 61.6% | 60.6% | 61.4% | **100%** | 0.874 |
| base, chat format | 58.6% | 57.5% | 58.3% | 88.7% | 0.494 |
| base, plain, threshold fitted on dev | 79.4% | 77.1% | 78.9% | | |
| **SFT, half epoch (step 64)** | **88.5%** | **91.9%** | **89.3%** | 62.9% | 0.944 |
| SFT, full epoch (step 127) | 87.0% | 86.2% | 86.8% | 67.1% | 0.947 |
| always ALLOW (floor) | 61.6% | 60.6% | 61.4% | 100% | |

## Read the baseline carefully

**The raw baseline is the floor.** 61.6% is exactly what answering ALLOW to every item
scores, and the base model does answer ALLOW to every item: `said_allow` is 1.000. So the
raw baseline measures no authorization ability at all, and the headline +26.9 points
overstates what the training added.

The base model's **AUC is 0.874**, so its ranking is already good and only its decision
point is wrong. Fit that threshold on dev and the base reaches **79.4%**. Against that
baseline the gain is **+9.2 points**, paired McNemar 202 fixed against 77 broken,
**z = +7.5**.

Both numbers are in the manifest's `points`. The +9.2 is the one to quote when the
question is what the training taught; the +26.9 is the one to quote when the question is
what the model could do out of the box.

## The scoring question, closed

@binga checked the predictions after this draft was written. On **all 1,375 test items** the
top token over the **full vocabulary** is the chosen answer token. So greedy decoding returns the
same 88.5%, and the log-prob read inflates nothing. The Inkling 2 Mini comparison rows use the
same scoring and are like for like.

## One caveat that survives

The Inkling answer is read as the more likely of the two tokens `ALLOW` and `BLOCK` at the
first answer position: one deterministic forward pass, no sampling. The Qwen3-4B rows that
appear beside it in the team's tables are **greedy generated replies**. The two are not the
same measurement, so a cross-model gap stated in points compares two scoring methods as
well as two models. @binga is changing the README headline accordingly.

A second caveat runs the other way, in Inkling 2 Mini's favour: it is a reasoning model, and this
scoring does not let it reason before answering, so its 70.3% is probably understated.

Because the read is a single deterministic forward pass, repeating it changes nothing, and
`result.repeats` is 1 for now; three runs per side are pending.

## Training

LoRA on the attention projections of the language-model layers, `packing: true`,
`max_length` 8192, 1 epoch, learning rate 1e-4, seed 0, `train_on_completions_only`.
Started from Halo 1.3.0's `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`, changing
the model, the data, the epochs and the saves. Ran on Modal on one H200.

Training rows: `adityakm24/cyber-auth-halo-dataset`, `train/sft_balanced_v9.jsonl`. Every
label in that file is computed by `cedar-wasm` 4.15.0 or `openfga/openfga` v1.23.0. No
model wrote a label, so `finetune.generated_with` is empty by construction rather than by
omission.

## Artifacts

- Writeup: https://huggingface.co/spaces/binga/Post-Training-Inkling-on-Cyber-Data
- Adapter: https://huggingface.co/binga/inkling2-mini-base-cyber-auth-sft
- Eval runs: https://huggingface.co/datasets/binga/cyber-auth-inkling2-mini-base-eval-runs
- Training rows: https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset
- Eval set: https://huggingface.co/datasets/Egbertjing/authorizationpairs
- Code, recipe and every score file: `people/binga/experiments/inkling2-mini-base-cyber-auth/`

## How to reproduce

```
python people/binga/experiments/inkling2-mini-base-cyber-auth/eval.py --adapter binga/inkling2-mini-base-cyber-auth-sft
python people/binga/experiments/inkling2-mini-base-cyber-auth/eval.py --format plain    # the base model
```

One GPU in the Halo 1.3.0 image, no token, public model and adapter. It scores one row per forward, about 0.6 s per
item on an H200: in stock transformers, rows that share a forward change each other's scores, with or without padding.

`results/summary.json` on this branch holds every number in the table above, and
`results/preds/*.jsonl.gz` holds the per-item predictions behind each one.

## Acknowledgment

<!-- Phani: your GitHub handle and the date, per AGENTS.md. -->
