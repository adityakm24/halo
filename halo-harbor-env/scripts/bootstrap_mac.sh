#!/usr/bin/env bash
# One-time setup on your Mac. Safe to re-run.
#   bash scripts/bootstrap_mac.sh
# Installs: Homebrew pkgs (gh, uv), a Python 3.12 venv with halo-harbor-env + modal + HF tools,
# then walks you through `modal setup` and `hf auth login` (browser logins), creates .env, runs tests.
set -euo pipefail
cd "$(dirname "$0")/.."
# Default venv: ~/.venvs/halo (outside OneDrive; `halo` alias in ~/.zshrc activates it).
VENV="${HALO_VENV:-$HOME/.venvs/halo}"

say() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

say "Homebrew packages (gh)"
command -v brew >/dev/null || { echo "Install Homebrew first: https://brew.sh"; exit 1; }
command -v gh >/dev/null || brew install gh

say "Python 3.12 venv at $VENV"
[ -d "$VENV" ] || { command -v python3.12 >/dev/null || brew install python@3.12; python3.12 -m venv "$VENV"; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip
python -m pip install -q -e ".[modal,data,dev]" "huggingface_hub[cli]"

say "Modal login (opens a browser; skip if already done)"
if [ ! -f "$HOME/.modal.toml" ]; then modal setup; else echo "found ~/.modal.toml"; fi

say "Hugging Face login (paste a WRITE token from huggingface.co/settings/tokens)"
if ! hf auth whoami >/dev/null 2>&1; then hf auth login; else hf auth whoami; fi

say ".env"
if [ -f ../.env ]; then echo "using project .env at $(cd .. && pwd)/.env (add missing keys there; see .env.example)"
else cp .env.example ../.env; echo "created $(cd .. && pwd)/.env -> fill in the keys"; fi

say "Unit tests"
python -m pytest -q tests

cat <<DONE

Done. Next time just run:   halo    (alias for: source "$VENV/bin/activate")
Next step:                   python scripts/modal_smoke.py      (checks Modal sandboxes)
DONE
