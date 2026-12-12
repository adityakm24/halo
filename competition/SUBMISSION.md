# Mistral-7B on cyber authorization

**Track:** `ft-mistral` · **Branch:** `ft-mistral` · **Team:** MenInBlack

> **Empty scaffold for @narayanasastry-rvds.** Branch cut from `competition` so the
> `competition/` folder and `base_commit` are already correct and nobody has to build
> plumbing on the last day. **Every number below is yours to supply. Nothing has been
> filled in on your behalf, and nothing has been guessed.**

## Why this branch exists

The team's working repository is not a copy of Halo: it has no `halo/` package, no
`competition/` folder and no shared ancestor with `competition`, so `sastry/mistral7b-sft`
cannot be pushed to the fork as a submission branch. The content copies across fine
(70 files, 2.5 MB). This branch is the destination.

## What to put here

1. **Your code**, as one self-contained folder. `people/narayanasastry-rvds/mistral7b/`
   keeps your own layout and makes authorship obvious.
2. **`competition/submission.yaml`** — `track` and `base_commit` are already set. Fill
   `result.baseline`, `result.value`, `result.repeats`, `result.conditions`, `points`,
   `run`, `finetune` and `builds_on`.
3. **This file**, rewritten: what you did, what you measured, how to reproduce.
4. **`competition/artifacts/`** — the run documents behind each number.
5. **Acknowledgment** at the bottom: your GitHub handle and the date.

## Three things worth knowing before you start

**Your model is still private, and that is the one blocker only you can clear.**
`AGENTS.md:136` judges a private model or dataset as **missing**, so the track would be
scored without your checkpoint.

**Push to both repositories.** `AGENTS.md:213` item 5 wants the public fork to match the
private copy, and the App's first-seen record comes from the private copy's pushed
branches (`AGENTS.md:58`). Pushing only to the fork leaves no priority record.

**Scan before you publish.** `AGENTS.md:106` asks for a credential scan. This is not
hypothetical: our own `trajectories.tar.gz`, on a *public* HuggingFace dataset, carried a
live API key in full, ten times, across two of eight files, because raw session logs had
captured a key pasted into a chat weeks earlier. It was found only by scanning before the
fork went public, and the key still had to be revoked, because the pre-redaction revision
stays on the Hub and keeps serving the old bytes. Eval logs and trajectories are exactly
where this bites, and those are what you are about to publish.

## Reporting a greedy number

Measured on our own line, so treat it as the error bar to assume rather than a rule:

- Sampling at temperature 0.7 moves **one unchanged model 2.6 to 5.1 points** between
  seeds on a single split.
- Greedy removes nearly all of that: 155 of 156 tasks show zero spread across three seeds.
- A residual of about one task survives. Running our own submitted reproduce command from
  a clean clone twice gave **0.8782** and **0.8803** against **0.8718** from the harness
  that fills the manifest. Matching the serving flags did not close it.
- Both clean-clone runs came in **above** the harness, so the drift was one-sided in our
  data. We report the lowest of the three, which is why nothing is rounded in our favour
  (`AGENTS.md:78`) and a judge rerunning it should see the same or slightly better.

## Acknowledgment

<!-- Sastry: your GitHub handle and the date, per AGENTS.md. -->
