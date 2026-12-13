# halo-harbor-env

Run **Harbor-format agent tasks** (UltraTerminal, Terminal-Bench, SWE-smith / SWE-Gym conversions, …) as a **Halo**
RL environment (`environment_type: harbor`), plus the tooling around it: task download and validation, baseline
evaluation, difficulty screening, rejection-sampling SFT data, and one-command launchers for HF Jobs and Modal.
Model-agnostic; tested end to end with Gemma 4 26B-A4B.

**Version 0.3.0-beta (2026-12-12).** Used for real GPU training and evaluation:

- 2 online GRPO runs (1,312 rollouts);
- a rejection-sampling SFT run;
- ~2,000 evaluation and screening episodes on 219 validated coding tasks.

It needs no changes to Halo itself.

---

## 1. What it does

- **Any Harbor task becomes a Halo environment.**
  - A task folder (`task.toml`, `instruction.md`, `environment/`, `tests/`, `solution/`) is loaded as is.
  - Each episode gets a fresh **sandbox from the task's own image**.
  - The agent's tool calls run inside it, and the **task's own verifier** (`tests/test.sh` → `reward.txt` /
    `reward.json`) gives the reward.
- **Faithful to Harbor:**
  - the task's `workdir`, agent time limit, network policy and shared or separate verifier modes are honoured;
  - tests and reference solutions are never in the sandbox before grading.
- **Pluggable:**
  - tool profiles: `generic` (`run_bash`, `read_file`, `write_file`, `edit_file`) and `pi_like` (pi-harness
    names);
  - sandbox backends: `modal` (cloud, one sandbox per episode), `docker` (local), `local` (test double);
  - shaped reward terms (efficiency, length, tool-error / turn penalties) are configurable and logged separately
    from the verifier objective.
- **On Halo's real API:**
  - subclasses `AsyncNativeToolUseEnvironment`, so Halo's own tool-call parsing, nudges, accounting and messages
    are used;
  - sandbox faults raise Halo's `SandboxInfraError` (episode invalid, not reward 0);
  - grading runs off the event loop.

## 2. Status

| Component | State | Evidence |
|---|---|---|
| Task loader, tools, profiles, grader | ✅ | 11 unit tests (`pytest -q`) |
| Halo adapter (`halo_env.py`, `register.py`) | ✅ | `scripts/halo_adapter_selftest.py`: **13/13** in the official Halo 1.3.0 image |
| Harbor grading in Modal sandboxes | ✅ | 10/10 oracle = 1 / no-op = 0 (Python, Go, Cedar); **219/246** coding tasks validated |
| Online GRPO training (Halo async GRPO) | ✅ ran | 2× H200 on HF Jobs (1 trainer + 1 vLLM server, NCCL weight sync across jobs); runs of 28 and 13 steps |
| Rejection-sampling SFT (`build_sft.py` → Halo SFT) | ✅ ran | LoRA r128 attention + dense MLP, 66 steps |
| Evaluation (`run_agent.py`, `hf_jobs.py eval`) | ✅ ran | base + LoRA adapters on one vLLM server, paired per task |
| `pi_like` profile | ⚠️ approximation | not yet checked against pi's source |
| `docker` backend | ⚠️ untested | |

## 3. Try it in 5 minutes (no GPU)

```bash
cd halo-harbor-env
pip install -e ".[modal,dev]"
pytest -q                                   # 11 tests, local only (fixture task, local backend)
modal setup                                 # once, if you have a Modal account
modal run scripts/modal_jobs.py             # fixture task in a Modal sandbox: expect "oracle reward=1.0 ... no-op reward=0.0 ... PASS"
```

To use it in Halo, add `import halo_harbor.register` to your entrypoint (as `scripts/train_harbor.py` does) and set:

```yaml
environment_type: harbor
max_turns: 30
environment_kwargs:
  profile: generic
  sandbox_backend: modal
  tasks_root: /path/to/tasks_root        # dataset rows carry task_id + task_path (relative to tasks_root)
  grade_on_timeout: true
context_fields: [task_id, task_path]
```

Full, Halo-parser-validated configs are in `configs/`.

## 4. Prerequisites

- Python ≥ 3.10.
- For sandboxes: a [Modal](https://modal.com) account. For GPUs: HF Jobs (with credit) or any machine running the
  Halo 1.3.0 images.
- A `.env` one folder above this package (template `.env.example`). **Never commit it.**

| Key | Needed for |
|---|---|
| `HF_TOKEN` | gated model download, Hub/bucket uploads, HF Jobs (needs `job.write`) |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | sandboxes started from inside HF Jobs |
| `HF_JOBS_TOKEN` (optional) | launch and bill jobs on another account (a fine-grained, Jobs-only token) while every input and output stays on yours |
| `OPENROUTER_API_KEY` (optional) | GPU-free agent runs and checks |
| `WHITECIRCLE_API_KEY`, `WHITECIRCLE_ENVIRONMENT_ID` (optional) | White Circle reward-hacking scoring |

## 5. Two ways to run

**A. HF Jobs for GPUs, Modal for sandboxes (what we used).** `scripts/hf_jobs.py` launches every job type. Every
command is a **dry run** until you add `--submit`.

```bash
python scripts/hf_jobs.py check --validate-only --config configs/gemma4-26b-a4b-harbor-grpo-hf-run3.yaml --submit  # Halo parser, CPU, cents
python scripts/hf_jobs.py check --submit                     # + 4 real episodes (OpenRouter model, Modal sandboxes)
python scripts/hf_jobs.py eval  --label caps --base-only --base-caps none,2048 --submit   # base model arms on one vLLM server
python scripts/hf_jobs.py eval  --label sft --base-caps 2048 --adapter-cap 2048 --adapter sft=/outputs/<run>/checkpoints/checkpoint-N --submit
python scripts/hf_jobs.py sft   --tag v2 --hours 1.5 --submit # rejection-sampling SFT (one H200)
python scripts/hf_jobs.py train --tag run3 --config configs/gemma4-26b-a4b-harbor-grpo-hf-run3.yaml \
       --steps 60 --thinking-cap 2048 --gate-at 10 --submit  # GRPO on 2x H200, stops at step 10 for a stop/go check
python scripts/hf_jobs.py jobs -- ps | logs -f <id> | cancel <id>   # monitor with the right account's token
```

- Each job fetches the package, the task dataset and earlier checkpoints, and syncs `/outputs` to your HF bucket
  every 10 minutes and on exit.
- Training runs as two jobs in one HF network group: the vLLM server and the trainer. The trainer cancels the server
  when it exits.

**B. Everything in Modal.** `modal run scripts/modal_jobs.py --cmd "<command>"` runs any command in a Modal container
(needed on corporate networks, where sandbox `exec` from a laptop is blocked). `scripts/modal_screen.py` serves the
model with vLLM on one H200 for screening.

## 6. Data pipeline

```bash
python scripts/prepare_tasks.py --limit 200 --heldout-repos 4 --out data/ut2         # select + download, whole repos held out
python -u scripts/validate_tasks.py --tasks-root data/ut2 --manifest data/ut2/manifest.jsonl \
    --backend modal --out data/ut2/validation.jsonl                                   # oracle must be 1, no-op must be 0
python scripts/contamination.py --train <train.jsonl> --eval <heldout.jsonl> --out contamination.json
python scripts/publish_tasks.py --skip-pull     # pack tasks (restoring test-file permission bits) to a PRIVATE HF dataset
python scripts/screen_summary.py <attempts.jsonl> --dataset <train.jsonl> --out-mixed <train_mixed.jsonl>
python scripts/build_sft.py <collected attempts.jsonl> --out data/sft/sft_rows.jsonl  # shortest passing, test-running solve per task
```

**`build_sft.py`** writes one row per assistant turn: the earlier turns *without* their reasoning (as the server
sees them at inference), then this turn's reasoning plus its tool call. It keeps only attempts that:

- passed;
- did not time out;
- ran the tests;
- did not touch the repo's real test files (checked against each task's own test inventory).

It refuses held-out tasks.

## 7. Output format (`run_agent.py`, one JSON line per attempt)

| Field | Meaning |
|---|---|
| `task_id`, `attempt`, `model`, `profile` | what ran |
| `reward` | verifier reward (0/1); `null` = could not grade |
| `valid` | `false` for infrastructure failures (exclude them) |
| `stop_reason` | `no_tool_call`, `max_turns`, `time_budget`, `token_budget`, `empty_reply`, `length_cut`, `infra_error`, `exception` |
| `timed_out` | episode hit its time budget (it is still graded unless `--no-grade-on-timeout`) |
| `turns`, `tool_calls`, `tool_errors`, `tool_counts`, `generated_tokens`, `wall_sec` | behaviour and cost |
| `messages`, `reasoning` | full trajectory; reasoning text per assistant turn (kept separate from `messages`) |

Useful flags: `--thinking-budget N` (per-turn reasoning cap, vLLM `thinking_token_budget`), `--reasoning-effort`,
`--resume`, `--deadline-min`, and `--abort-infra-frac / --abort-after` (stop if the sandbox provider fails).

## 8. Reference numbers (Gemma 4 26B-A4B, 45 held-out tasks from 4 unseen repos)

| Setting | Result |
|---|---|
| Base solve, effort medium, time-outs scored 0 | 34.4% (31/90) |
| Same, time-outs graded | 42.7% (time-outs scored 0: 40.4%) |
| Reasoning-effort "low" | −2% tokens (no effect) |
| **Per-turn reasoning cap 2,048** | **−14% tokens** (−1,992 [−3,423, −663]); solve and calls unchanged |
| Reasoning cap 1,024 | −23% tokens, but +2.4 tool calls [+0.5, +4.3] |
| GRPO 13-28 steps, batch-scaled shaped reward | no measurable change (see the project report for the diagnosis) |

Run-to-run spread of an unchanged model is ~6 pts, so evaluate base and candidates on the same server, paired per
task.

## 9. Design notes

- **Episode end:**
  - a reply without a tool call (empty or cut replies are nudged up to 3 times);
  - `max_turns`;
  - the time budget `min(task agent timeout, episode_timeout_sec)`. With `grade_on_timeout: true` (default) a
    time-cut episode is **still graded**.
- **Sandbox cost:** Modal reserves 0.5 physical core + 1 GiB by default (`HARBOR_SANDBOX_CPU`,
  `HARBOR_SANDBOX_MEMORY_MB`) and bursts above it.
  - Modal bills sandboxes at max(reserved, used), at roughly 3x Function rates; `cpu` counts physical cores.
  - App name: `HARBOR_MODAL_APP`.
  - Command output is read as bytes and decoded leniently (test output is not always UTF-8).
- **Rewards:** `objective` = verifier reward. `efficiency` = `w · clip(1 − tool_calls/B, 0, 1)` on solves.
  `length` = `−w · min(1, tokens/B)`, optionally on solves only (`length_on_solved_only`), so all-fail groups cannot
  reward quitting early.
  - Under Halo's `scale_rewards: batch`, small shaping terms are dwarfed by the 0/1 objective. Use
    `scale_rewards: group` (floor ~0.05) if efficiency should be learned.
- **LoRA on MoE models (Gemma 4):** bare names `gate_proj/up_proj/down_proj` are peeled by Halo onto the experts
  (native grouped LoRA), and the dense MLP is then not adapted. To adapt attention + dense MLP only, pass one regex:
  `.*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)`.
- **SFT on Gemma 4:** the 262K vocabulary makes fp32 logits large (28 GiB for a 27K-token row). Use `max_length`
  ≤ 16,384 and `per_device_eval_batch_size: 1` on one H200.

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `modal exec` times out from a laptop | corporate network: run inside Modal (`modal_jobs.py`) or HF Jobs |
| `Trusted private test bytes or modes drifted` | test-file permission bits lost when copying tasks; `publish_tasks.py` restores them from `trusted-inventory.json` |
| Many `Sandbox … already shut down` / `ImageBuildError` | the Modal workspace hit its usage limit; the run aborts itself after 30 attempts (`--abort-infra-frac`) |
| `UnicodeDecodeError` from a sandbox | old version; output is now read as bytes |
| CUDA OOM at `logits.float()` in Gemma 4 SFT | lower `max_length`, eval batch 1 (§9) |
| `private storage limit` on bucket upload | HF free plans have 100 GB private storage; avoid `hub_strategy: every_save` for large adapters |
| `402` from OpenRouter / TLS errors on a work laptop | no balance on that account / `truststore` is installed with the package |

## 11. Layout

```
halo_harbor/  task.py · sandbox/{base,modal_backend,docker_backend,local_backend,factory}.py · tools.py
              profiles/{generic,pi_like}.py · grader.py · episode.py · agent_loop.py · halo_env.py · register.py
scripts/      hf_jobs.py (HF Jobs launcher) · modal_jobs.py · modal_halo.py · modal_screen.py
              prepare_tasks.py · validate_tasks.py · publish_tasks.py · contamination.py · screen_summary.py
              run_agent.py · build_sft.py · validate_sft.py · validate_halo_config.py · halo_adapter_selftest.py
              train_harbor.py · gate_report.py · adapter_delta.py · whitecircle_score.py · restore_bucket.sh
configs/      gemma4-26b-a4b-harbor-grpo{,-hf,-hf-run3}.yaml · gemma4-26b-a4b-harbor-sft.yaml · whitecircle-policies.json
tests/        test_core.py + fixtures/hello-task
```

## 12. Limitations

- Tasks without a published `docker_image` (or needing a verifier image build) are skipped.
- No multi-step Harbor tasks or docker-compose environments; `allowlist` networking is treated as public.
- The `local` backend is a test double, not a security boundary.
- `pi_like` is an approximation of pi's schema.

## 13. Changelog

| Version | Date | Changes |
|---|---|---|
| 0.3.0-beta | 2026-12-12 | Used for GPU training and eval. **Fixes:** grade at time-out; bytes-mode sandbox output; test-file mode restore; Halo `_episodes` attribute clash; small-reservation Modal sandboxes (0.5 core / 1 GiB, ~4x cheaper). **Added:** `hf_jobs.py` (check / eval / sft / train / wc / jobs, two-account mode, bucket sync, stop/go gate), `build_sft.py` + SFT config, per-turn reasoning caps, reasoning kept in traces, infra-failure abort, group-scaled run-3 config, MoE-safe LoRA regex, `gate_report.py`, `adapter_delta.py`, `whitecircle_score.py` |
| 0.2.0-beta | 2026-12-04 | Halo adapter on Halo's real API, 13/13 self-test; training config from Halo's Gemma 4 LoRA recipe; White Circle policies; workdir discovery; empty-reply nudges |
| 0.1.0-preview | 2026-12-03 | Task loader, sandboxes, tools, profiles, grader, agent loop, data scripts |

## 14. Licence and credit

Apache-2.0. Task data keeps its upstream licences (`source_license` per task). If you build on this, list it in
`builds_on`.
