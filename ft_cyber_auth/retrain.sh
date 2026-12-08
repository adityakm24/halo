#!/bin/sh
# Clean-checkout Gauntlet Step 7 retrain script for ft-hf (Qwen/Qwen3-4B-Instruct-2507).
#
# Runs the full Halo 1.3.0 pipeline (Stage 1 r=128 LoRA SFT -> PEFT merge -> Stage 2
# KL-anchored Offline GRPO v10 -> merge -> Stage 3 v12 -> merge -> Stage 4 strict-anchored
# frontier GRPO v15 -> merge -> Stage 5 OpenFGA-focused frontier GRPO v16 -> final merge)
# with zero Modal /cache hardcoding.
# Halo does not accept --dataset as a CLI override, so this renders temp YAMLs under $OUT.
#
#   bash ft_cyber_auth/retrain.sh

set -eu

OUT="${HALO_FT_OUT:-${TMPDIR:-/tmp}/ft_cyber_auth_retrain}"
SFT_CONFIG="${HALO_SFT_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-sft-v9.yaml}"
GRPO1_CONFIG="${HALO_GRPO1_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v10.yaml}"
GRPO2_CONFIG="${HALO_GRPO2_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v12.yaml}"
GRPO3_CONFIG="${HALO_GRPO3_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v15.yaml}"
GRPO4_CONFIG="${HALO_GRPO4_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v16.yaml}"
GRPO5_CONFIG="${HALO_GRPO5_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v17.yaml}"
GRPO6_CONFIG="${HALO_GRPO6_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v18.yaml}"
GRPO7_CONFIG="${HALO_GRPO7_CONFIG:-ft_cyber_auth/configs/qwen3-4b-cyber-auth-offline-grpo-v19.yaml}"
SFT_DATASET_URL="${HALO_SFT_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/sft_balanced_v9.jsonl}"
GRPO1_DATASET_URL="${HALO_GRPO1_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/offline_grpo_v10.jsonl}"
GRPO2_DATASET_URL="${HALO_GRPO2_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/offline_grpo_v12.jsonl}"
GRPO3_DATASET_URL="${HALO_GRPO3_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/offline_grpo_v15.jsonl}"
GRPO4_DATASET_URL="${HALO_GRPO4_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/offline_grpo_v16.jsonl}"
GRPO5_DATASET_URL="${HALO_GRPO5_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/offline_grpo_v17.jsonl}"
GRPO6_DATASET_URL="${HALO_GRPO6_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/offline_grpo_v18.jsonl}"
GRPO7_DATASET_URL="${HALO_GRPO7_DATASET_URL:-https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main/train/offline_grpo_v19.jsonl}"

mkdir -p "$OUT/data" "$OUT/configs" "$OUT/checkpoints" "$OUT/models"

[ -f "$OUT/data/sft.jsonl" ] || curl -fsSL -o "$OUT/data/sft.jsonl" "$SFT_DATASET_URL"
[ -f "$OUT/data/offline_grpo_1.jsonl" ] || curl -fsSL -o "$OUT/data/offline_grpo_1.jsonl" "$GRPO1_DATASET_URL"
[ -f "$OUT/data/offline_grpo_2.jsonl" ] || curl -fsSL -o "$OUT/data/offline_grpo_2.jsonl" "$GRPO2_DATASET_URL"
[ -f "$OUT/data/offline_grpo_3.jsonl" ] || curl -fsSL -o "$OUT/data/offline_grpo_3.jsonl" "$GRPO3_DATASET_URL"
[ -f "$OUT/data/offline_grpo_4.jsonl" ] || curl -fsSL -o "$OUT/data/offline_grpo_4.jsonl" "$GRPO4_DATASET_URL"
[ -f "$OUT/data/offline_grpo_5.jsonl" ] || curl -fsSL -o "$OUT/data/offline_grpo_5.jsonl" "$GRPO5_DATASET_URL"
[ -f "$OUT/data/offline_grpo_6.jsonl" ] || curl -fsSL -o "$OUT/data/offline_grpo_6.jsonl" "$GRPO6_DATASET_URL"
[ -f "$OUT/data/offline_grpo_7.jsonl" ] || curl -fsSL -o "$OUT/data/offline_grpo_7.jsonl" "$GRPO7_DATASET_URL"

render_cfg() {
    python - "$1" "$2" "$3" "$4" "$5" <<'PY'
import sys, yaml
src, dst, model_path, data_path, out_dir = sys.argv[1:]
cfg = yaml.safe_load(open(src))
if model_path:
    cfg["model_name_or_path"] = model_path
cfg["dataset"] = [data_path]
cfg["output_dir"] = out_dir
cfg["report_to"] = "none"
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
PY
}

render_cfg "$SFT_CONFIG" "$OUT/configs/sft.yaml" "" "$OUT/data/sft.jsonl" "$OUT/checkpoints/sft"
python scripts/training/sft.py "$OUT/configs/sft.yaml"
SFT_CKPT="$(ls -d "$OUT/checkpoints/sft"/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$SFT_CKPT" --output_dir "$OUT/models/sft-merged"

render_cfg "$GRPO1_CONFIG" "$OUT/configs/grpo1.yaml" "$OUT/models/sft-merged" "$OUT/data/offline_grpo_1.jsonl" "$OUT/checkpoints/offline-grpo-1"
python scripts/training/grpo/offline.py "$OUT/configs/grpo1.yaml"
GRPO1_CKPT="$(ls -d "$OUT/checkpoints/offline-grpo-1"/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$GRPO1_CKPT" --output_dir "$OUT/models/grpo1-merged"

render_cfg "$GRPO2_CONFIG" "$OUT/configs/grpo2.yaml" "$OUT/models/grpo1-merged" "$OUT/data/offline_grpo_2.jsonl" "$OUT/checkpoints/offline-grpo-2"
python scripts/training/grpo/offline.py "$OUT/configs/grpo2.yaml"
GRPO2_CKPT="$(ls -d "$OUT/checkpoints/offline-grpo-2"/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$GRPO2_CKPT" --output_dir "$OUT/models/grpo2-merged"

render_cfg "$GRPO3_CONFIG" "$OUT/configs/grpo3.yaml" "$OUT/models/grpo2-merged" "$OUT/data/offline_grpo_3.jsonl" "$OUT/checkpoints/offline-grpo-3"
python scripts/training/grpo/offline.py "$OUT/configs/grpo3.yaml"
GRPO3_CKPT="$(ls -d "$OUT/checkpoints/offline-grpo-3"/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$GRPO3_CKPT" --output_dir "$OUT/models/grpo3-merged"

render_cfg "$GRPO4_CONFIG" "$OUT/configs/grpo4.yaml" "$OUT/models/grpo3-merged" "$OUT/data/offline_grpo_4.jsonl" "$OUT/checkpoints/offline-grpo-4"
python scripts/training/grpo/offline.py "$OUT/configs/grpo4.yaml"
GRPO4_CKPT="$(ls -d "$OUT/checkpoints/offline-grpo-4"/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$GRPO4_CKPT" --output_dir "$OUT/models/grpo4-merged"

render_cfg "$GRPO5_CONFIG" "$OUT/configs/grpo5.yaml" "$OUT/models/grpo4-merged" "$OUT/data/offline_grpo_5.jsonl" "$OUT/checkpoints/offline-grpo-5"
python scripts/training/grpo/offline.py "$OUT/configs/grpo5.yaml"
GRPO5_CKPT="$(ls -d "$OUT/checkpoints/offline-grpo-5"/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$GRPO5_CKPT" --output_dir "$OUT/models/grpo5-merged"

render_cfg "$GRPO6_CONFIG" "$OUT/configs/grpo6.yaml" "$OUT/models/grpo5-merged" "$OUT/data/offline_grpo_6.jsonl" "$OUT/checkpoints/offline-grpo-6"
python scripts/training/grpo/offline.py "$OUT/configs/grpo6.yaml"
GRPO6_CKPT="$(ls -d "$OUT/checkpoints/offline-grpo-6"/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$GRPO6_CKPT" --output_dir "$OUT/models/grpo6-merged"

render_cfg "$GRPO7_CONFIG" "$OUT/configs/grpo7.yaml" "$OUT/models/grpo6-merged" "$OUT/data/offline_grpo_7.jsonl" "$OUT/checkpoints/offline-grpo-7"
python scripts/training/grpo/offline.py "$OUT/configs/grpo7.yaml"
GRPO7_CKPT="$(ls -d "$OUT/checkpoints/offline-grpo-7"/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$GRPO7_CKPT" --output_dir "$OUT/models/final"

echo "Retrained merged checkpoint at $OUT/models/final" >&2
