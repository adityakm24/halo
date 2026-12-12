#!/bin/sh
# Reproduces the ft-hf result: builds the dataset from its published bundle, checks it against the
# digests the bundle ships, then scores a served model on the held-out split with three seeds.
#
# Installs nothing: every step is the Python standard library plus this repository.
# Writes outside the repository tree, under $HALO_FT_OUT.
#
#   HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=Qwen/Qwen3-4B-Instruct-2507 \
#       bash ft_cyber_auth/reproduce.sh
#
# Serve the model first, on the public Halo vLLM image:
#   vllm serve <model> --port 8000 --return-tokens-as-token-ids
# Run it once for the base model and once for the checkpoint; the two numbers are
# result.baseline and result.value in competition/submission.yaml.

set -eu

OUT="${HALO_FT_OUT:-${TMPDIR:-/tmp}/ft_cyber_auth}"
SPLIT="${HALO_EVAL_SPLIT:-heldout,eval}"
BUDGET="${HALO_EVAL_MAX_TOKENS:-8192}"
SEEDS="${HALO_EVAL_SEEDS:-3}"
# Greedy, because the task is fully determined: a parser and the pinned OpenFGA engine recover all
# 156 held-out answers from the prompts. Sampling only adds spread, 2.6 to 5.1 points between seeds
# on one model, which is wider than the effects this submission reports.
TEMPERATURE="${HALO_EVAL_TEMPERATURE:-0}"

ARCHIVE_URL="https://huggingface.co/datasets/harness-hub/agent-tasks/resolve/main/bundles/cyber-authorization.tar.gz"
CATALOG_URL="https://huggingface.co/datasets/harness-hub/UltraTerminal/resolve/main/data/cyber.jsonl"

if [ -z "${HALO_EVAL_URL:-}" ] || [ -z "${HALO_EVAL_MODEL:-}" ]; then
    echo "Set HALO_EVAL_URL and HALO_EVAL_MODEL to an OpenAI-compatible endpoint and the model it serves." >&2
    echo "Example: HALO_EVAL_URL=http://localhost:8000/v1 HALO_EVAL_MODEL=Qwen/Qwen3-4B-Instruct-2507" >&2
    exit 2
fi

mkdir -p "$OUT/download"
[ -f "$OUT/download/cyber-authorization.tar.gz" ] || \
    curl -fsSL -o "$OUT/download/cyber-authorization.tar.gz" "$ARCHIVE_URL"
[ -f "$OUT/download/cyber.jsonl" ] || curl -fsSL -o "$OUT/download/cyber.jsonl" "$CATALOG_URL"

# prepare.py verifies the archive's sha256 and every extracted file against the bundle's own
# index.jsonl, then writes tasks.jsonl, splits.json and report.json.
python -m ft_cyber_auth.prepare \
    --archive "$OUT/download/cyber-authorization.tar.gz" \
    --catalog "$OUT/download/cyber.jsonl" \
    --out "$OUT/data" \
    --extract-to "$OUT/data/bundle"

python -m ft_cyber_auth.score \
    --dataset "$OUT/data" \
    --split "$SPLIT" \
    --base_url "$HALO_EVAL_URL" \
    --model "$HALO_EVAL_MODEL" \
    --max_tokens "$BUDGET" \
    --seeds "$SEEDS" \
    --temperature "$TEMPERATURE" \
    --out "$OUT/score-$SPLIT-$BUDGET.json" \
    --trajectories "$OUT/trajectories-$SPLIT-$BUDGET.jsonl"

echo "Wrote $OUT/score-$SPLIT-$BUDGET.json" >&2
