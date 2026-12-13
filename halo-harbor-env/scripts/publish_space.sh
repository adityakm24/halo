#!/usr/bin/env bash
# Upload the write-up folder (../../writeup) to the static HF Space.
#   bash scripts/publish_space.sh [space-id]
set -euo pipefail
SPACE="${1:-${HF_SPACE:?usage: publish_space.sh <user>/<space> (or set HF_SPACE)}}"
DIR="$(cd "$(dirname "$0")/../.." && pwd)/writeup"
HF="${HF_BIN:-$HOME/.venvs/halo/bin/hf}"
[ -f "$DIR/index.html" ] || { echo "no $DIR/index.html"; exit 1; }
"$HF" upload "$SPACE" "$DIR" . --repo-type space --commit-message "update write-up"
echo "published: https://huggingface.co/spaces/$SPACE"
