# Engine-Verified Synthetic Datasets (`ft_cyber_auth`)

All synthetic tasks here are **100% engine-labelled** (zero model-generated labels) and **100% leak-free** with respect to `heldout`, `eval`, `synthetic-matched`, and `AuthorizationPairs`:

| File | Rows | Engine & Gate | Description |
|---|---:|---|---|
| `synth_cedar_900_openrouter_domains.jsonl.gz` | 900 | `@cedar-policy/cedar-wasm@4.15.0` (`610/610` gate passed) | Disjoint-domain Cedar tasks strictly on our 12 OpenRouter domains (`cloud_iam`..`gov_licensing`), 0 domain overlap with `synthetic-matched` (`campus`..`treasury`). |
| `synth_openfga_1200_wc_mixed_seed202.jsonl.gz` | 1,200 | `openfga/openfga:v1.23.0` (`390/390` gate passed) | Wildcard-enabled (`user:*`, `wildcard_share=0.55`) mixed `openfga-check` (660, 50.0% true) + `openfga-list-objects` (540, 35.0% empty) across all 18 domains. |
| `synth_openfga_1000_wc_check_seed303.jsonl.gz` | 1,000 | `openfga/openfga:v1.23.0` (`390/390` gate passed) | Wildcard-enabled (`user:*`, `wildcard_share=0.60`) `openfga-check`-only tasks (exact 50.0% true) across all 18 domains. |
| `synth_openfga_800_seed42.jsonl.gz` | 800 | `openfga/openfga:v1.23.0` (`390/390` gate passed) | Multi-hop `openfga-check` tasks (`seed=42`, 50.0% true). |
| `synth_openfga_600_seed101.jsonl.gz` | 600 | `openfga/openfga:v1.23.0` (`390/390` gate passed) | Multi-hop `openfga-check` tasks (`seed=101`, 50.0% true). |
| `synth_openfga_conditioned_500_seed100.jsonl.gz` | 500 | `openfga/openfga:v1.23.0` (`0` errors) | Engine-verified OpenFGA 1.1 `with`-conditioned single-check verdicts across 5 CEL condition families. |
| `synth_openfga_conditioned_500_seed101.jsonl.gz` | 500 | `openfga/openfga:v1.23.0` (`0` errors) | Second independent seed of `with`-conditioned OpenFGA 1.1 verdicts. |

Full assembled SFT and Offline GRPO splits (`sft_balanced_v6/v7/v9.jsonl`, `offline_grpo_v5/v6/v9/v10.jsonl`, `trajectories.tar.gz`) are hosted at `https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset`.
