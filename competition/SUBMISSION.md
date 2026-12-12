# Gemma-4-26B-A4B as a multi-turn terminal coding agent

**Track:** `ft-gemma` · **Branch:** `ft-gemma` · **Team:** MenInBlack

> **Empty scaffold for @DarshanAdiga.** Cut from `competition`, so `competition/` and
> `base_commit` are already right. **Every number is yours. Nothing is filled in on your
> behalf and nothing is guessed.** Replace this whole file when you write yours.

---

# Checklist

Each line is a thing a judge checks. Tick it or say why it does not apply.

## A. The seven that decide whether you are judged at all

| # | Item | Rule |
|---|---|---|
| 1 | Branch pushed to **both** `adityakm24/halo-private` and `adityakm24/halo` | `AGENTS.md:213` item 5; the App record comes from the private copy (`:58`) |
| 2 | `competition/submission.yaml` filled | `AGENTS.md:213` item 5 |
| 3 | `competition/SUBMISSION.md` written, naming this branch | `AGENTS.md:213` item 5 |
| 4 | Model **public** on HuggingFace, card names the White Circle Halo Competition | `AGENTS.md:136` — **a private model is judged as missing** |
| 5 | Training dataset **public** on HuggingFace | same |
| 6 | Public writeup, names the team lead, has a "Platforms used" section | `AGENTS.md:211` item 3 |
| 7 | X post address in `finetune.post` | post-training track |

Then `final_review: true`, which `AGENTS.md:82` says to set **only on your own word**, not
the lead's and not mine.

## B. Fields to fill, in the order they bite

`track` and `base_commit` are done. The rest:

```
title            one line, what you did
description      a short paragraph. Say plainly if the result is negative.
run.command      ONE command that reproduces your headline. Minutes, not hours.
run.config       the config it reads
run.gpus         1 to 8, one node
run.hardware     H100 | H200 | B200 | B300 | RTX 6000 PRO   (you are ranked per type)
run.minutes      how long that command takes
result.metric    e.g. "held-out task solve rate"
result.unit      e.g. "fraction of tasks solved"
result.baseline  the number WITHOUT your change
result.value     the same WITH it
result.repeats   AT LEAST 3 per side
result.seed      the training seed
result.conditions everything that fixes the measurement
result.points    every other measured pair, one line each
finetune.checkpoint    public HF repo
finetune.recipe        the Halo config you trained with
finetune.command       the training command you ran
finetune.dataset       public HF dataset
finetune.dataset_code  path of the code that built it
finetune.generated_with  models that generated data, "<service>: <model>", [] if none
finetune.eval_command  ONE command that scores a model. Judges run it on the base AND yours, 3 seeds.
finetune.eval_data     where the eval data is
builds_on        anyone else's work you reused. Your halo-harbor-env builds on Harbor: say so.
partner.used     which platforms, and what ran there
notes / limitations    where the caveats go
```

## C. Six things specific to your line

**1. A negative result is a legitimate entry, so report it as the headline.**
Base 34.4% to GRPO 33.3%, diff −1.1 points, CI [−5.6, +3.3]. Put those in `baseline` and
`value` and say in `description` that post-training did not move it. `AGENTS.md:78` says
never round in your favour; a confidence interval spanning zero reported as a win is the
clearest way to lose a judge's trust. If your pending rejection-sampling SFT lands positive
before the cutoff, that becomes the headline instead and the GRPO rows move to `points`.

**2. Your environment is probably the stronger contribution. Say so.**
`halo-harbor-env`, Harbor to Halo, **0 lines changed in `halo/`**, shared as `v0.3.0-beta`.
`AGENTS.md:181` scores how small and modular a change is and whether it could merge into
Halo. A self-contained package touching nothing under `halo/` is exactly the shape they
reward. Put it in `title` and `description`, not buried in `notes`.

**3. The reasoning cap is an inference-time result, so keep it out of `result`.**
`result.baseline` and `result.value` are the base model and your post-trained model. A
2,048-token cap cutting tokens 14% (CI [−3,423, −663]) with solve rate unchanged is not
post-training, so it belongs in `points` and `notes`. It is a real finding and two other
lines on this team measured the same shape, so it is worth the writeup — just not the
headline field of a post-training track.

**4. The 41% wall-clock timeouts need to be in `limitations`, in your own words.**
An eval where 41% of episodes hit the limit partly measured server load. You already know
this and have moved to grading at cut-off. Say it before a judge finds it. It also explains
why a 1.1-point difference was never resolvable, which protects the negative result from
reading as a weak experiment.

**5. The test-file-writing audit belongs in the submission, not just the report.**
38 of 176 collected solves wrote to the repo's own test files and you excluded them; 51
solved without running tests. That is reward-hacking detection with numbers, and judges
look for exactly this. One short section.

**6. `repeats` is at least 3 and you currently have 2 seeds.**
45 tasks x 2 seeds. The manifest wants 3 per side. Your held-out eval at 4 seeds is pending;
if it lands, use it.

## D. Before anything becomes public

**Scan for credentials.** `AGENTS.md:106`. This is not hypothetical: our own
`trajectories.tar.gz` on a **public** HuggingFace dataset carried a live API key in full,
ten times, across two of eight files, because raw session logs had captured a key pasted
into a chat weeks earlier. Found only by scanning before the fork went public, and the key
still had to be revoked, because the pre-redaction revision stays on the Hub and keeps
serving the old bytes. Your trajectories and sandbox logs are exactly this shape.

Decompress archives and scan inside them. Scan at least: `sk-ant-`, `hf_`, `AKIA`,
`gh[pousr]_`, OpenRouter `v1-<64 hex>`, bearer headers, `BEGIN ... PRIVATE KEY`.

**Check sizes.** `AGENTS.md:103` — a file over 10 MB is left out of the App's copy, and the
files a submission changes stay under 100 MB together, history included. A large file
committed and later deleted still counts. Link checkpoints and datasets, do not commit them.

## E. Measurement notes from our line, so you do not rediscover them

- Sampling at temperature 0.7 moved **one unchanged model 2.6 to 5.1 points** between seeds
  on a single split. Greedy removed nearly all of it: 155 of 156 tasks had zero spread over
  three seeds.
- A residual survives even greedy. Our own reproduce command, run twice from a clean clone,
  gave **0.8782** and **0.8803** against **0.8718** from the harness that fills our manifest.
  Matching the serving flags did not close it. Both clean-clone runs came in **above** the
  harness, so the drift was one-sided. We report the lowest of the three.
- Verify the reproduce command from a **clean clone**, not your working tree. Ours sampled
  at 0.7 while the manifest reported greedy, so it would not have reproduced its own number.
  We only found that by running it the way a judge will.

## F. Deadline

**Dec 13, 11:59 PM PT = Dec 14, 07:59 UTC.** `AGENTS.md:217`: what counts is when the App
**first sees** the commit, and it polls about every 30 minutes. Nothing pushed after the
cutoff counts, on GitHub or on HuggingFace. Push early; you can keep editing.

## Acknowledgment

<!-- Darshan: your GitHub handle and the date, per AGENTS.md:42. -->
