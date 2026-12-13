#!/usr/bin/env bash
# Copy the project .env (single source of truth) into the Halo repo, where whitehalo expects it
# (repo root; whitehalo launch/run/shell pass it into the container). Re-run after editing keys.
#   bash scripts/sync_env.sh [path/to/halo-private]   (default: <project>/halo-private)
set -euo pipefail
SRC="$(cd "$(dirname "$0")/../.." && pwd)/.env"
DST_REPO="${1:-$(cd "$(dirname "$0")/../.." && pwd)/halo-private}"
[ -f "$SRC" ] || { echo "no $SRC"; exit 1; }
[ -d "$DST_REPO/.git" ] || { echo "$DST_REPO is not a git repo yet (run the competition setup.sh first)"; exit 1; }
cp "$SRC" "$DST_REPO/.env"
chmod 600 "$DST_REPO/.env"
if git -C "$DST_REPO" check-ignore -q .env; then
  echo "copied -> $DST_REPO/.env (git-ignored: OK)"
else
  echo "WARNING: .env is NOT git-ignored in $DST_REPO. Adding it to .git/info/exclude."
  echo ".env" >> "$DST_REPO/.git/info/exclude"
fi
echo "keys: $(sed -E 's/=.*//' "$DST_REPO/.env" | grep -v '^#' | grep -v '^$' | tr '\n' ' ')"
