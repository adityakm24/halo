#!/bin/sh
# Reproduces the ft-mistral (Mistral-7B-Instruct-v0.3 Cyber-Auth) evaluation from a clean checkout.
#
# Installs nothing (Python stdlib + vendored upstream/grading.py only), requires no tokens,
# and writes all downloads and outputs outside the repository tree under $HALO_FT_OUT.
#
# Usage:
#   # 1. Serve base or trained model with vLLM on one GPU:
#   vllm serve <model-or-hf-repo> --dtype bfloat16 --max-model-len 8192 --port 8000
#
#   # 2. Run this reproduce script (defaults: greedy T=0, 1 seed; set HALO_EVAL_SEEDS=3 for 3-seed):
#   HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=<served-model> \
#       bash ft_mistral_cyber_auth/reproduce.sh

set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${HALO_FT_OUT:-${TMPDIR:-/tmp}/ft_mistral_cyber_auth}"
MAX_TOKENS="${HALO_EVAL_MAX_TOKENS:-1024}"
TEMPERATURE="${HALO_EVAL_TEMPERATURE:-0.7}"
SEEDS="${HALO_EVAL_SEEDS:-3}"
WORKERS="${HALO_EVAL_WORKERS:-32}"

DS_BASE="https://huggingface.co/datasets/adityakm24/cyber-auth-halo-dataset/resolve/main"

if [ -z "${HALO_EVAL_URL:-}" ] || [ -z "${HALO_EVAL_MODEL:-}" ]; then
    echo "Set HALO_EVAL_URL and HALO_EVAL_MODEL to an OpenAI-compatible endpoint and served model name." >&2
    echo "Example: HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=mistralai/Mistral-7B-Instruct-v0.3" >&2
    exit 2
fi

mkdir -p "$OUT/data"
[ -f "$OUT/data/shipped_tasks.jsonl" ] || curl -fsSL -o "$OUT/data/shipped_tasks.jsonl" "$DS_BASE/shipped/tasks.jsonl"
[ -f "$OUT/data/synthetic_cedar_matched.jsonl" ] || curl -fsSL -o "$OUT/data/synthetic_cedar_matched.jsonl" "$DS_BASE/synthetic_cedar_matched/tasks.jsonl"

python3 "$SCRIPT_DIR/eval_reproduce.py" \
    --data-dir "$OUT/data" \
    --base-url "$HALO_EVAL_URL" \
    --model "$HALO_EVAL_MODEL" \
    --max-tokens "$MAX_TOKENS" \
    --temperature "$TEMPERATURE" \
    --seeds "$SEEDS" \
    --workers "$WORKERS" \
    --out "$OUT/score-T${TEMPERATURE}-S${SEEDS}.json" \
    --trajectories "$OUT/trajectories-T${TEMPERATURE}-S${SEEDS}.jsonl"
