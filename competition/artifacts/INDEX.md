# ft-gemma artifacts: the logs behind every reported number

The `.gz` files are gzipped JSONL, one episode per line. Fields: `task_id`, `reward`, `valid`, `timed_out`,
`tool_calls`, `generated_tokens`, `turns`, `messages`, `reasoning`. `SHA256SUMS` covers every file.

| Result (report section) | Files |
|---|---|
| **Manifest headline:** SFT eval, base vs SFT, cap 2,048, 45 × 4 (8.1) | `eval/sft4/base-cap2048.jsonl.gz`, `eval/sft4/sft.jsonl.gz`, `eval/sft4/*.log`, `eval/sft4.log` |
| GRPO runs 1-2 vs base, final eval 12-07, strict (1.1, 8.1, 8.3, 9.1) | `eval/final/{base,run1,run2}.jsonl.gz`, `eval/final/summary.txt`, `eval/final.log` |
| Thinking-cap sweep: none / 2,048 / 1,024 (8.2, 8.6) | `eval/caps/base-{nocap,cap2048,cap1024}.jsonl.gz`, `eval/caps/summary.txt`, `eval/caps.log` |
| Reasoning effort low vs medium (8.6) | `eval/effort.log` |
| Earlier evals (run 1 first look; SFT 1-seed attempt) | `eval/run1/`, `eval/sft/` (the SFT 1-seed attempt is invalid: sandbox outage, not reported) |
| SFT training data (5.3, 6.2) | `sft/sft_rows.jsonl.gz` (606 rows) |
| SFT collection (5.1) | `collect/base-cap2048.log.gz`; the 696 episodes (10.8 MB gzipped) are in `datasets/DarshanAdiga/halo-ftgemma-runs` |
| Training logs: GRPO runs 1-3 and SFT (6.2, 9.1, run 3) | `train/trainer.log.gz` (run 1), `train/run2.log.gz`, `train/run3.log.gz`, `train/sft_v2.log.gz` |
| GRPO rollouts behind the advantage-mass and run-3 analyses (6.3, 9.5) | `datasets/DarshanAdiga/halo-ftgemma-runs`, `train/run{1,2,3}_completions/` |

`vllm.log` files are left out (serving noise, no result numbers).

**Credential scan:** no HF, OpenRouter, GitHub, AWS or Modal token patterns. The only hits are upstream public test
fixtures: oauthlib's RFC example tokens and a test RSA key in an oauthlib test file.
