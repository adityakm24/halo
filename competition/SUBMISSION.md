# Harbor agent tasks as a Halo RL environment, and what post-training Gemma 4 26B-A4B on them did not do

**Track:** `ft-gemma` · **Base model:** `google/gemma-4-26B-A4B-it` · **Base commit:** `e4048dd7`

## What this is

`halo-harbor-env` runs **Harbor-format agent tasks** — UltraTerminal, Terminal-Bench, SWE-smith and
SWE-Gym conversions — as a Halo RL environment (`environment_type: harbor`), and carries the tooling
around it: task download and validation, baseline evaluation, difficulty screening, rejection-sampling
SFT data generation, and one-command launchers for HuggingFace Jobs and Modal.

It needs **zero lines changed under `halo/`**. That is verified, not asserted: diffing this branch
against its base commit over `halo/` returns nothing. 219 of 246 candidate tasks validate end to end,
and the Halo adapter passes its own 13-case self-test.

The environment is the contribution. The post-training results on top of it are reported as measured,
which means mostly as nulls.

## The headline, and why it is a null

Rejection-sampling SFT on the base model's own successful episodes moved held-out task success from
**0.400 to 0.436** graded, over 45 tasks × 4 attempts per side.

That difference does not survive its own error bars:

| | base | SFT | delta | 95% CI | verdict |
|---|---|---|---|---|---|
| graded | 0.400 | 0.436 | +3.9 pts | [−2.2, +10.6] | spans zero |
| strict (time-outs = 0) | 0.344 | 0.344 | +0.0 pts | [−6.1, +6.1] | spans zero |

Paired per-task bootstrap, 10,000 resamples. The base model's own **seed spread is 8.8 points**
across its four attempts (0.356 to 0.444) — larger than the effect being measured — and **61 of 180
episodes hit the 600 s wall-clock timeout on each side**. At 45 tasks this evaluation cannot resolve a
4-point difference, and we do not claim it does.

Two **online GRPO** runs moved nothing either: 0.344 → 0.333 and 0.344 → 0.281 strict. Those were
measured at 2 seeds, below this manifest's own repeats floor, so they are reported as `points` and are
not the headline. Run 3 was stopped at 9 steps and never evaluated; its checkpoint 5 is published
unevaluated and labelled as such.

## What did move

Three things, and the largest of them is not post-training at all.

**A 2,048-token reasoning cap.** On the base model, capping reasoning cut generated tokens per episode
from 14,388 to 12,539 — about 13% — with no solve-rate cost (0.427 → 0.467, +4 points, CI spans zero). Capping to 1,024 cut
tokens to 11,254. This is an inference-time setting, free to apply, and it is the clearest efficiency
win in this submission.

**Fewer unsupported success claims.** Over the SFT evaluation, episodes where the agent declared
success its own tests did not support fell from **52 to 41**, a 21% reduction. A coding agent that
stops claiming victory it cannot back is more useful than one that solves marginally more tasks.

**And a direction worth stating plainly: SFT did not make the agent cheaper.** Tool calls per episode
rose 16.8 → 20.8 and generated tokens 12,239 → 13,162. It became more thorough, not leaner. Anyone
reading this hoping for a token-efficiency result from fine-tuning should read the cap ablation
instead.

## Reproducing it

```bash
# Train (1x H200, 16.8 min after model load; all downloads public)
torchrun --nproc_per_node=1 scripts/training/sft.py \
    halo-harbor-env/configs/gemma4-26b-a4b-harbor-sft-submission.yaml

# Score base and adapter on the 45 held-out tasks
SEEDS=4 THINKING_CAP=2048 bash halo-harbor-env/scripts/eval_heldout.sh \
    DarshanAdiga/gemma4-26b-a4b-harbor-sft-lora
```

The eval script pulls the task pack from the public dataset, serves the base model under vLLM with the
adapter as a LoRA on the same server, plays every task `SEEDS` times, and grades each episode with the
task's own tests in a fresh sandbox. Both sides are scored in one job against one server.

## Artifacts

`competition/artifacts/` holds 43 files, ~16 MB gzipped, with `INDEX.md` mapping each file to the
number it backs and `SHA256SUMS` covering all of them. Every headline figure in the manifest was
**recomputed from the raw episode JSONL**, not copied from a log — 0.4000 and 0.4358 over 180 episodes
per side, with both confidence intervals reproducing from `eval/sft4/*.jsonl.gz`.

The run logs (`*.log`, force-added past Halo's `*.log` gitignore) are included too.

## Published

| | |
|---|---|
| Adapter | `DarshanAdiga/gemma4-26b-a4b-harbor-sft-lora` |
| SFT data | `datasets/DarshanAdiga/halo-ftgemma-sft-rows` (606 rows, 551 after length filtering) |
| Task pack | `datasets/DarshanAdiga/halo-harbor-ut2-pack` |
| Run records | `datasets/DarshanAdiga/halo-ftgemma-runs` (episodes + trajectories) |
| Writeup | `spaces/DarshanAdiga/halo-gemma-adg` |

Trajectories were scrubbed before publishing: 327 images removed, e-mails, names and paths redacted.
`detect-secrets` and key regexes found no real credentials; `trufflehog` v3.100.1 reported 0 verified
findings over the unpacked trajectories and over `competition/artifacts`.

## Reward-hacking audit

Against each task's real test inventory: 38 of 176 collected solves wrote to the repo's own test files, and 51 solved without running the tests. Both groups were excluded from the SFT data.

X post: https://x.com/adigadarshan/status/2132022581876375882

## Platforms used

- **Modal** — about **$75**, **~3,300 agent episodes**: one CPU sandbox per episode, built from the task's
  own image (GRPO rollouts, collection, evaluation, difficulty screening), plus early GPU screening.
- **OpenRouter** — **under $5**: end-to-end tests of the environment with hosted Gemma 4 26B-A4B.
- **White Circle** — **5 safety policies created** for the agent's tool-use transcripts. Scoring the
  trajectories through them was blocked by the per-second rate limit, so **no scores are reported**.

GPU training and evals ran on HuggingFace Jobs (about **$220**) on teammate-provided credit. HF Jobs is not a
partner track, so it is listed as execution only and claimed for nothing.

## Team

Team lead **@adityakm24**; this track's work is **Darshan Adiga**'s (`@AdigaDarshan` on GitHub,
`DarshanAdiga` on HuggingFace). The team is `@adityakm24`, `@binga`, `@narayanasastry-rvds`,
`@AdigaDarshan` — four, the cap. Sibling tracks from the same team: `ft-hf` (Qwen3-4B), `ft-mistral`
(Mistral-7B), `ft-inkling` (Inkling 2 Mini Base), each on its own branch with its own manifest.

## Acknowledgment

- Accepted to the Halo Competition; the Competition Terms and the `competition` branch README have
  been read.
- The cutoff is **Dec 13, 11:59 PM PT (Dec 14, 07:59 UTC)**. Final code must be in the public fork
  before it, and nothing pushed later counts, on GitHub or on HuggingFace. (The `AGENTS.md` checked in
  at this branch's base commit still says Dec 10 CET; it moved on Dec 6, and the date above is
  current — `README.md:28`, `README.md:68`, `AGENTS.md:37`, `AGENTS.md:218`.)
- The GitHub App is installed on the private copy under "Only select repositories"; it polls about
  every 30 minutes and what counts is when it first sees a commit.
- The submission is the public fork with `competition/submission.yaml` and this file filled in. Public
  code and a public writeup are conditions of any prize.
- The team is at most four people, named above.

- Rules read and accepted by: **@AdigaDarshan, 2026-12-13**
