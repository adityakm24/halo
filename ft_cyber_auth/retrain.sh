#!/bin/sh
# Clean-checkout Gauntlet Step 7 retrain script for ft-hf (Qwen/Qwen3-4B-Instruct-2507).
#
# Runs the full two-stage Halo 1.3.0 pipeline (Stage 1 LoRA SFT -> PEFT merge -> Stage 2
# KL-anchored Offline GRPO -> final merge) with zero Modal /cache hardcoding.
# Writes all intermediate files under $HALO_FT_OUT (default: /tmp/ft_cyber_auth_retrain).
#
#   bash ft_cyber_auth/retrain.sh

set -eu

OUT="${HALO_FT_OUT:-${TMPDIR:-/tmp}/ft_cyber_auth_retrain}"
SFT_CONFIG="${HALO_SFT_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v7.yaml}"
GRPO_CONFIG="${HALO_GRPO_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v6.yaml}"
SFT_DATASET_URL="${HALO_SFT_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/sft_balanced_v7.jsonl}"
GRPO_DATASET_URL="${HALO_GRPO_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/offline_grpo_v6.jsonl}"

mkdir -p "$OUT/data" "$OUT/checkpoints" "$OUT/models"

[ -f "$OUT/data/sft.jsonl" ] || curl -fsSL -o "$OUT/data/sft.jsonl" "$SFT_DATASET_URL"
[ -f "$OUT/data/offline_grpo.jsonl" ] || curl -fsSL -o "$OUT/data/offline_grpo.jsonl" "$GRPO_DATASET_URL"

python scripts/training/sft.py "$SFT_CONFIG" \
    --dataset "[\"$OUT/data/sft.jsonl\"]" \
    --output_dir "$OUT/checkpoints/sft" \
    --report_to none

SFT_CKPT="$(ls -d "$OUT/checkpoints/sft"/checkpoint-* | sort -V | tail -n 1)"

python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$SFT_CKPT" \
    --output_dir "$OUT/models/sft-merged"

python scripts/training/grpo/offline.py "$GRPO_CONFIG" \
    --model_name_or_path "$OUT/models/sft-merged" \
    --dataset "[\"$OUT/data/offline_grpo.jsonl\"]" \
    --output_dir "$OUT/checkpoints/offline-grpo" \
    --report_to none

GRPO_CKPT="$(ls -d "$OUT/checkpoints/offline-grpo"/checkpoint-* | sort -V | tail -n 1)"

python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$GRPO_CKPT" \
    --output_dir "$OUT/models/final"

echo "Retrained merged checkpoint at $OUT/models/final" >&2
