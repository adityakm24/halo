# Run evidence

Every number in `competition/submission.yaml` comes from one of these documents. Each is the
measurement harness's own output: the model or adapter it served, the GPU it ran on, the vLLM
build, every job's per-seed scores and the floors beside them. Nothing here is hand-written.

Regenerate any of them with `ft_cyber_auth/modal_measurement.py --phase <phase>`; the phase is the
prefix of the file name.

| file | model or adapter | jobs | device |
|---|---|---|---|
| `cot-20261212-120324.json` | `soup-v24-s75-50-50` | cot-greedy, cot-greedy-language | NVIDIA L40S, 620.7 |
| `cot-base-20261212-121930.json` | `Qwen/Qwen3-4B-Instruct-2507` | base-cot-language, base-cot-native | NVIDIA L40S, 620.7 |
| `failures-20261212-130910.json` | `soup-v24-s75-50-50` | fail-eval, fail-heldout | NVIDIA L40S, 620.7 |
| `failures-20261212-131218.json` | `soup-v24-s75-50-50` | fail-eval, fail-heldout | NVIDIA L40S, 620.7 |
| `failures-20261212-131553.json` | `soup-v24-s75-50-50` | fail-eval, fail-heldout | NVIDIA L40S, 620.7 |
| `greedy-20261212-153738.json` | `soup-v24-s75-50-50` | greedy-cedar_probe, greedy-eval, greedy-heldout | NVIDIA L40S, 620.7 |
| `greedy-20261212-154519.json` | `Qwen/Qwen3-4B-Instruct-2507` | greedy-cedar_probe, greedy-eval, greedy-heldout | NVIDIA L40S, 620.7 |
| `margin-20261212-114006.json` | `soup-v24-s75-50-50` | margin-language, margin-native | NVIDIA L40S, 620.7 |
| `mine-20261212-152250.json` | `soup-v24-s75-50-50` | mine-pool | NVIDIA L40S, 620.7 |
| `native-format-20261212-120124.json` | `soup-v24-s75-50-50` | native-format | NVIDIA L40S, 620.7 |
| `trained-20261212-144748.json` | `soup-stage1-v24-50` | cedar_probe-8192, eval-8192, heldout-16384, heldout-32768, heldout-8192, published-113 | NVIDIA L40S, 620.7 |
| `trained-20261212-145240.json` | `soup-stage1-v24-30` | cedar_probe-8192, eval-8192, heldout-16384, heldout-32768, heldout-8192, published-113 | NVIDIA L40S, 620.7 |
| `trained-20261212-150011.json` | `soup-stage1-v24-15` | cedar_probe-8192, eval-8192, heldout-16384, heldout-32768, heldout-8192, published-113 | NVIDIA L40S, 620.7 |
| `transfer-20261212-133100.json` | `sft_perfamily-20261212-074547` | transfer-language, transfer-native | NVIDIA L40S, 620.7 |
| `transfer-20261212-135816.json` | `sft-v19-surgical` | transfer-language, transfer-native | NVIDIA L40S, 620.7 |
| `transfer-20261212-140212.json` | `offline-grpo-v19` | transfer-language, transfer-native | NVIDIA L40S, 620.7 |
| `transfer-20261212-144446.json` | `soup-stage1-v24-50` | transfer-language, transfer-native | NVIDIA L40S, 620.7 |
| `transfer-20261212-144940.json` | `soup-stage1-v24-30` | transfer-language, transfer-native | NVIDIA L40S, 620.7 |
| `transfer-20261212-145439.json` | `soup-stage1-v24-15` | transfer-language, transfer-native | NVIDIA L40S, 620.7 |
| `transfer-20261212-150008.json` | `soup-stage1-v24-05` | transfer-language, transfer-native | NVIDIA L40S, 620.7 |
| `transfer-20261212-150413.json` | `soup-v24-s75-50-50` | transfer-language, transfer-native | NVIDIA L40S, 620.7 |
| `vote-20261212-120753.json` | `soup-v24-s75-50-50` | trained-vote5 | NVIDIA L40S, 620.7 |
| `vote-20261212-120817.json` | `qwen3-4b-cyber-auth-halo-v25b` | trained-vote5 | NVIDIA L40S, 620.7 |
