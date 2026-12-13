#!/usr/bin/env bash
# End-to-end test WITHOUT GPUs: real UltraTerminal tasks in Modal sandboxes, model via OpenRouter.
#   bash scripts/e2e_openrouter.sh [openrouter-model-id] [n_tasks]
# Default model: a Gemma model on OpenRouter -- check the exact id at openrouter.ai/models (search "gemma").
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f ../.env ] && source ../.env; [ -f .env ] && source .env; set +a   # project-root .env is the main one
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY in .env}"
MODEL="${1:-google/gemma-4-26b-a4b-it}"
N="${2:-10}"
OUT=data/e2e

echo "==> 0/4 check Python deps in $(python -c 'import sys; print(sys.prefix)')"
if ! python -c "import datasets, huggingface_hub, modal, requests, truststore, halo_harbor" 2>/dev/null; then
  echo "    installing halo-harbor-env + datasets/huggingface_hub/modal into the active venv"
  python -m pip install -q -e ".[modal,data,dev]"
fi

echo "==> 1/4 download $N tasks (coding + cyber) from harness-hub/UltraTerminal"
python scripts/prepare_tasks.py --limit "$N" --heldout-frac 0 --per-repo-cap 2 --out "$OUT"

echo "==> 2/4 grader controls on the first 3 tasks (Modal sandboxes)"
head -n 3 "$OUT/manifest.jsonl" > "$OUT/manifest_head.jsonl"
python scripts/validate_tasks.py --tasks-root "$OUT" --manifest "$OUT/manifest_head.jsonl" \
  --backend modal --concurrency 3 --out "$OUT/validation.jsonl"

echo "==> 3/4 agent runs: $MODEL via OpenRouter, 1 attempt per task"
python scripts/run_agent.py --tasks-root "$OUT" --dataset "$OUT/halo/train.jsonl" \
  --base-url https://openrouter.ai/api/v1 --api-key "$OPENROUTER_API_KEY" --model "$MODEL" \
  --profile generic --backend modal --attempts 1 --concurrency 5 --max-turns 30 \
  --out "$OUT/runs_${MODEL//\//_}.jsonl"

echo "==> 4/4 summary"
python scripts/screen_summary.py "$OUT/runs_${MODEL//\//_}.jsonl" --min-valid 1
echo "Results in $OUT/ (trajectories included). Share the .jsonl files with Claude for analysis."
