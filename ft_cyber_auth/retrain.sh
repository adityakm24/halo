#!/bin/sh
# Clean-checkout Gauntlet Step 7 retrain script for ft-hf (Qwen/Qwen3-4B-Instruct-2507).
#
# Runs the full two-stage Halo 1.3.0 pipeline (Stage 1 LoRA SFT -> PEFT merge -> Stage 2
# KL-anchored Offline GRPO -> final merge) with zero Modal /cache hardcoding.
# Halo does not accept --dataset as a CLI override, so this renders temp YAMLs under $OUT.
#
#   bash ft_cyber_auth/retrain.sh

set -eu

OUT="${HALO_FT_OUT:-${TMPDIR:-/tmp}/ft_cyber_auth_retrain}"
SFT_CONFIG="${HALO_SFT_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v9.yaml}"
GRPO_CONFIG="${HALO_GRPO_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v10.yaml}"
SFT_DATASET_URL="${HALO_SFT_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/sft_balanced_v9.jsonl}"
GRPO_DATASET_URL="${HALO_GRPO_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/offline_grpo_v10.jsonl}"

mkdir -p "$OUT/data" "$OUT/configs" "$OUT/checkpoints" "$OUT/models"

[ -f "$OUT/data/sft.jsonl" ] || curl -fsSL -o "$OUT/data/sft.jsonl" "$SFT_DATASET_URL"
[ -f "$OUT/data/offline_grpo.jsonl" ] || curl -fsSL -o "$OUT/data/offline_grpo.jsonl" "$GRPO_DATASET_URL"

python - "$SFT_CONFIG" "$OUT/configs/sft.yaml" "$OUT/data/sft.jsonl" "$OUT/checkpoints/sft" <<'PY'
import sys, yaml
src, dst, data_path, out_dir = sys.argv[1:]
cfg = yaml.safe_load(open(src))
cfg["dataset"] = [data_path]
cfg["output_dir"] = out_dir
cfg["report_to"] = "none"
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
PY

python scripts/training/sft.py "$OUT/configs/sft.yaml"

SFT_CKPT="$(ls -d "$OUT/checkpoints/sft"/checkpoint-* | sort -V | tail -n 1)"

python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$SFT_CKPT" \
    --output_dir "$OUT/models/sft-merged"

python - "$GRPO_CONFIG" "$OUT/configs/grpo.yaml" "$OUT/models/sft-merged" "$OUT/data/offline_grpo.jsonl" "$OUT/checkpoints/offline-grpo" <<'PY'
import sys, yaml
src, dst, model_path, data_path, out_dir = sys.argv[1:]
cfg = yaml.safe_load(open(src))
cfg["model_name_or_path"] = model_path
cfg["dataset"] = [data_path]
cfg["output_dir"] = out_dir
cfg["report_to"] = "none"
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
PY

python scripts/training/grpo/offline.py "$OUT/configs/grpo.yaml"

GRPO_CKPT="$(ls -d "$OUT/checkpoints/offline-grpo"/checkpoint-* | sort -V | tail -n 1)"

python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$GRPO_CKPT" \
    --output_dir "$OUT/models/final"

echo "Retrained merged checkpoint at $OUT/models/final" >&2
