#!/usr/bin/env bash
# Score one model on the 45 held-out Harbor tasks (the submission's finetune.eval_command).
# Run from the Halo repo root on one GPU node with the public Halo vLLM image:
#
#   bash halo-harbor-env/scripts/eval_heldout.sh                                   # base model
#   bash halo-harbor-env/scripts/eval_heldout.sh DarshanAdiga/gemma4-26b-a4b-harbor-sft-lora   # + LoRA adapter
#
# Env: SEEDS (default 3), BACKEND (docker | modal; default docker: needs a Docker daemon that can pull the task
# images; modal needs MODAL_TOKEN_ID/SECRET), THINKING_CAP (default 2048), OUT (default outputs/eval-heldout).
# Mirrors the eval we measured (scripts/hf_jobs.py eval): same vLLM flags, profile, turns, timeouts, sampling.
set -euo pipefail
ADAPTER="${1:-}"
SEEDS="${SEEDS:-3}"; BACKEND="${BACKEND:-docker}"; CAP="${THINKING_CAP:-2048}"; OUT="${OUT:-outputs/eval-heldout}"
MODEL=google/gemma-4-26B-A4B-it
ENV_DIR="$(cd "$(dirname "$0")/.." && pwd)"; ROOT="$(cd "$ENV_DIR/.." && pwd)"
mkdir -p "$OUT" "$ENV_DIR/data/ut2"

# 1. tasks (public dataset): splits + tasks.tar.gz
hf download DarshanAdiga/halo-harbor-ut2-pack --repo-type dataset --local-dir "$ENV_DIR/data/ut2" >/dev/null
[ -d "$ENV_DIR/data/ut2/tasks" ] || tar -xzf "$ENV_DIR/data/ut2/tasks.tar.gz" -C "$ENV_DIR/data/ut2"
echo "tasks: $(ls "$ENV_DIR/data/ut2/tasks" | wc -l)"

# 2. serve the base model (and the adapter, as a LoRA on the same server)
SERVED="$MODEL"; LORA=()
if [ -n "$ADAPTER" ]; then
  [ -d "$ADAPTER" ] || ADAPTER="$(hf download "$ADAPTER")"
  SERVED=adapter; LORA=(--enable-lora --max-lora-rank 128 --max-loras 1 --lora-modules "adapter=$ADAPTER")
fi
vllm serve "$MODEL" --host 0.0.0.0 --port 8000 --dtype auto --max-model-len 65536 \
  --gpu-memory-utilization 0.88 --moe-backend triton --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --chat-template "$ROOT/jinja-templates/gemma4/gemma4-reasoning-effort.jinja" "${LORA[@]}" > "$OUT/vllm.log" 2>&1 &
VLLM=$!; trap 'kill $VLLM 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null && break
  kill -0 $VLLM 2>/dev/null || { tail -50 "$OUT/vllm.log"; exit 1; }; sleep 15
done

# 3. play every task SEEDS times; each episode graded by the task's own tests in a fresh sandbox
cd "$ENV_DIR"
export PYTHONPATH="$ENV_DIR:${PYTHONPATH:-}" HARBOR_SANDBOX_CPU=0.5 HARBOR_SANDBOX_MEMORY_MB=1024
python3 -u scripts/run_agent.py --tasks-root data/ut2 --dataset data/ut2/halo/heldout_eval.jsonl \
  --attempts "$SEEDS" --concurrency 24 --base-url http://localhost:8000/v1 --model "$SERVED" --profile generic \
  --backend "$BACKEND" --max-turns 30 --max-tokens 8192 --episode-timeout 600 --temperature 1.0 \
  --reasoning-effort medium --thinking-budget "$CAP" --resume --out "$ROOT/$OUT/episodes.jsonl"

# 4. score: strict solve rate (time-outs = 0), graded solve rate, tool calls and tokens
python3 - "$ROOT/$OUT/episodes.jsonl" <<'PY'
import json, statistics as st, sys
v = [r for r in map(json.loads, open(sys.argv[1])) if r.get("valid")]
ok = [r for r in v if r["reward"] >= 1]
strict = [r for r in ok if not r.get("timed_out")]
m = lambda xs: st.mean(xs) if xs else 0.0
print(f"valid={len(v)} solve_strict={len(strict)/max(len(v),1):.3f} solve_graded={len(ok)/max(len(v),1):.3f} "
      f"tool_calls={m([r['tool_calls'] for r in v]):.1f} tokens={m([r['generated_tokens'] for r in v]):.0f}")
PY
