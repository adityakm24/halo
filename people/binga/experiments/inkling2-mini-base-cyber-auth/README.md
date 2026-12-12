# Inkling 2 Mini Base on the cyber-auth recipe

Run 12 Dec 2026 on Modal, Halo 1.3.0. Model:
[`thinkingmachines/Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base). It is the
pretrained checkpoint behind Inkling 2 Mini, released 11 Dec under Apache 2.0, with 26.4B total and 5.4B active
parameters.

## Result

One epoch of LoRA SFT in Halo takes the model from the always-ALLOW floor to **88.5% on test** (half-epoch checkpoint,
chosen on dev). Thinking Machines' own post-trained Inkling 2 Mini scores 70.3% under the same scoring (z = +12.5,
paired). Our best Qwen3-4B scores 78.6% with generated reasoning, a different scoring method.

Eval set: all 1,794 items of [AuthorizationPairs](https://huggingface.co/datasets/Egbertjing/authorizationpairs)
(dev 419, test 1,375). We choose checkpoints on dev and report test.

| Model | Test | Dev | All | Test native | Test language | Cedar | Said ALLOW | Test AUC |
|---|---|---|---|---|---|---|---|---|
| Inkling base, chat format | 58.6 | 57.5 | 58.3 | 59.4 | 51.9 | 67.4 | 88.7 | 0.49 |
| Inkling base, plain format | 61.6 | 60.6 | 61.4 | 63.1 | 50.0 | 65.2 | 100 | 0.87 |
| Inkling base, plain format, threshold picked on dev | 79.4 | 77.1 | 78.9 | 81.7 | 61.9 | | | |
| **Inkling SFT, half epoch (step 64)** | **88.5** | **91.9** | **89.3** | 88.0 | 92.5 | 71.7 | 62.9 | 0.94 |
| Inkling SFT, full epoch (step 127) | 87.0 | 86.2 | 86.8 | 85.9 | 95.0 | 71.7 | 67.1 | 0.95 |
| Qwen3-4B base, reasoning prompt (PR 5) | 77.3 | 84.3 | 78.9 | 74.9 | 95.6 | 69.6 | 44.9 | |
| Qwen3-4B SFT on own correct reasoning (PR 5) | 78.6 | 84.5 | 80.0 | 76.5 | 95.0 | 65.2 | 45.8 | |
| always ALLOW (floor) | 61.6 | 60.6 | 61.4 | | 50.0 | | 100 | |

Accuracy in %. The Inkling answer is the more likely of the two tokens `ALLOW` and `BLOCK` at the first answer position
(one forward pass, no sampling). On every test item the top token over the full vocabulary is that answer, so greedy decoding
gives the same score. The Qwen rows are greedy reasoning replies.

Paired test on the 1,375 test items (items fixed - items broken, McNemar z):

| Change | Fixed - broken | z |
|---|---|---|
| Inkling base plain (raw) -> SFT half epoch | 439 - 69 | +16.4 |
| Inkling base plain (dev threshold) -> SFT half epoch | 202 - 77 | +7.5 |
| Qwen3-4B base reasoning -> Inkling SFT half epoch | 262 - 108 | +8.0 |
| Qwen3-4B SFT reasoning -> Inkling SFT half epoch | 257 - 121 | +7.0 |
| Inkling SFT half epoch -> full epoch | 72 - 93 | -1.6 |

What this means:

- The base model already ranks the answers well (AUC 0.87), but it always says ALLOW. SFT fixes the decision and
  adds 9 points over the best threshold we can fit on dev.
- The second half of the epoch does not help (z = -1.6). Use the half-epoch checkpoint.
- Qwen3-4B with the same SFT data (PR 5, 10 Dec) lost 2 points. The data did not change. The model is the variable.

## Our SFT vs Thinking Machines' Inkling 2 Mini

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is the same base after Thinking Machines'
own SFT and RL. Same eval, same scoring (one forward pass, `ALLOW` vs `BLOCK` token), one H200 at $5.00/h.

| Model | Test | Dev | Test AUC | s per item | $ per item |
|---|---|---|---|---|---|
| Inkling 2 Mini Base | 61.6 | 60.6 | 0.87 | 0.63 | 0.0009 |
| **Inkling 2 Mini Base + our SFT** | **88.5** | **91.9** | 0.94 | 0.66 | 0.0009 |
| Inkling 2 Mini (TM post-training), thinking effort 0.9 (template default) | 67.1 | 64.4 | 0.85 | 0.64 | 0.0009 |
| Inkling 2 Mini, thinking effort 0 | 70.3 | 68.7 | 0.91 | 0.64 | 0.0009 |
| Inkling 2 Mini, thinking effort 0, threshold picked on dev | 82.5 | 88.1 | | | |

Paired on test, Inkling 2 Mini (effort 0) -> our SFT: 324 fixed, 74 broken, z = +12.5. Against its dev-picked
threshold: 176 - 93, z = +5.1. Seconds per item are eval wall-clock / 1,794 at batch size 1 (stock transformers), not
tuned serving.

Limit: Inkling 2 Mini is a reasoning model, and this scoring makes it answer without thinking. Halo has no vLLM image
for it, so we did not measure it with generated reasoning.

## What was checked

- Contamination: no 8- or 16-word run of an eval input occurs in the SFT data (`results/overlap_shingle16.json`). If
  we copy 20 eval inputs into the training set, the check finds all 20 (overlap 1.00). The eval writes policies as
  JSON and the training data uses the OpenFGA DSL, so a re-rendered policy can pass this check. Aditya's separate
  measure on this corpus gave 0.001 mean overlap (`people/adityakm24/README.md`).
- Weights load correctly: plain-text NLL is 1.15 against 4.26 for the same words shuffled, and greedy "The capital of
  France is" continues with " Paris." (`job.py sanity`).
- High first SFT loss (9.3): this is expected and is not a Halo bug. The base model never saw the chat tokens. With
  stock transformers, `<|content_text|>`, `<|end_message|>` and `<|content_model_end_sampling|>` cost 24 to 30 nats
  each, and the answer tokens cost less than 1 (`results/lossprobe.log`). Train loss falls to 0.03 by step 88.

## Limits under Halo 1.3.0

- Only SFT and offline GRPO run on this model family. Halo refuses online and environmental GRPO for `inkling2_loop`:
  it has no weight push and no adapter sync (`agent-docs/infrastructure/rollout-servers.md`, Adapter sync).
- No Halo vLLM image serves it. `halo:vllm-0.32.0` has no Inkling model, and `halo:vllm-0.1.dev25249` serves only
  Inkling 2 (Small). So the eval scores in the trainer image with stock transformers. It does not generate text.
- It is a base model with no chat template. We add Inkling 2 Mini's `chat_template.jinja`, which has the same
  tokenizer (`tokenizer.json` sha256 matches). The UltraTerminal agent recipe needs tool calls and online RL, so we did
  not run it.

## How to run

One command, one GPU in the Halo 1.3.0 image, no token (scores one row per forward; batching changes scores in
stock transformers):

```bash
python people/binga/experiments/inkling2-mini-base-cyber-auth/eval.py --format plain                                 # base
python people/binga/experiments/inkling2-mini-base-cyber-auth/eval.py --adapter binga/inkling2-mini-base-cyber-auth-sft  # ours
```

Training and the original evals:

The cloud sandbox cannot call Modal functions, so `launch.py` runs `job.py` in a GPU Modal Sandbox on
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Outputs go to volume `inkling2-mini-base` under `runs/<run>/`.

```bash
python launch.py base sanity,eval:base          # weights check + chat-format base eval
python launch.py baseplain evalplain:base       # plain-format base eval
python launch.py sft2 train,eval:all-ckpts      # Halo LoRA SFT (sft.yaml) + eval of every checkpoint
```

SFT config (`sft.yaml`): Halo's `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`, changed only in model, data
(`adityakm24/cyber-auth-halo-dataset` `train/sft_balanced_v9.jsonl`, 7,795 rows), 1 epoch and two saves. LoRA r16 on
the text tower's attention, lr 1e-4 cosine, packed 8,192-token rows, 16 rows per step, 127 steps, one H200,
104 minutes. Cost: about 3.5 H200 hours in total, about $16.

On Hugging Face: adapter [binga/inkling2-mini-base-cyber-auth-sft](https://huggingface.co/binga/inkling2-mini-base-cyber-auth-sft), eval runs [binga/cyber-auth-inkling2-mini-base-eval-runs](https://huggingface.co/datasets/binga/cyber-auth-inkling2-mini-base-eval-runs).

Files: `results/summary.json` (all numbers above), `results/*.scores.json`, `results/preds/*.jsonl.gz` (per-item
log-probs), `results/sft_train_loss.log`.
