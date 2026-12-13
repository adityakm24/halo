"""Scrub coding-agent session logs (.jsonl / .json / .txt) before publishing them.

Removes every embedded image (screenshots can show keys or claim codes), redacts secrets, private e-mail addresses
and local home paths, and drops binary files. Writes a manifest of what it changed.

    python scripts/scrub_trajectories.py --src <session dir> --out <out dir>/trajectories
"""
import argparse
import json
import os
import re
from pathlib import Path

PUBLIC_EMAILS = {"noreply@anthropic.com", "halo@whitecircle.ai", "hello@whitecircle.com", "git@github.com"}
SECRET_PATTERNS = [
    r"hf_[A-Za-z0-9]{30,}",                      # Hugging Face
    r"\bak-[A-Za-z0-9]{16,}", r"\bas-[A-Za-z0-9]{16,}",  # Modal token id / secret
    r"\bsk-[A-Za-z0-9_\-]{20,}",                 # OpenAI / OpenRouter / Anthropic style
    r"gh[pousr]_[A-Za-z0-9]{30,}",               # GitHub
    r"AKIA[0-9A-Z]{16}",                         # AWS access key id
    r"sk-or-v1-[A-Za-z0-9]{8,}", r"wc(?:us|eu)?-[A-Za-z0-9]{16,}",  # OpenRouter, White Circle
    r"(?i)(?<=bearer )[A-Za-z0-9_\-\.]{20,}",
    r"(?i)((?:api[_-]?key|secret|password|token)[\"']?\s*[=:]\s*[\"']?)[A-Za-z0-9_\-\.]{24,}",
]
EMAIL = re.compile(r"[*A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[a-z]{2,}")
B64 = re.compile(r"[A-Za-z0-9+/=]{2000,}")
PATHS = [(re.compile(r"/Users/[A-Za-z0-9._-]+"), "/Users/user"), (re.compile(r"OneDrive-[A-Za-z]+Inc"), "OneDrive"),
         (re.compile(r"/sessions/[a-z]+-[a-z]+-[a-z]+"), "/sessions/vm"),
         # the owner's name/org as they appear in search patterns and system context (set via env to stay generic)
         *[(re.compile(t, re.I), "[REDACTED]") for t in os.environ.get("SCRUB_TERMS", "").split(",") if t]]
CANARY = "HALO-FTGEMMA-TRAJECTORY-CANARY 7c2b4e19-5d0a-4f3e-9b61-2a8e0c47d9f3"


def scrub_text(s: str, stats: dict) -> str:
    for p in SECRET_PATTERNS:
        s, n = re.subn(p, lambda m: (m.group(1) if m.lastindex else "") + "[SECRET_REDACTED]", s)
        stats["secrets"] += n

    def em(m):
        if m.group(0).lower() in PUBLIC_EMAILS or m.group(0).lower().endswith("@example.com"):
            return m.group(0)
        if re.search(r"\.(function|mark|app|parametrize)$", m.group(0)):  # python decorators, not addresses
            return m.group(0)
        stats["emails"] += 1
        return "[EMAIL_REDACTED]"
    s = EMAIL.sub(em, s)
    s, n = B64.subn("[BINARY_REMOVED]", s); stats["blobs"] += n
    for rx, rep in PATHS:
        s = rx.sub(rep, s)
    return s


def strip_images(o, stats):
    if isinstance(o, dict):
        if o.get("type") == "image" or ("source" in o and isinstance(o["source"], dict) and o["source"].get("type") == "base64"):
            stats["images"] += 1
            return {"type": "text", "text": "[IMAGE_REMOVED]"}
        return {k: strip_images(v, stats) for k, v in o.items()}
    if isinstance(o, list):
        return [strip_images(v, stats) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for f in sorted(src.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        stats = {"images": 0, "secrets": 0, "emails": 0, "blobs": 0}
        if f.suffix not in (".jsonl", ".json", ".txt"):
            manifest.append({"file": str(rel), "action": "dropped (binary)"}); continue
        dst = out / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for line in open(f, errors="replace"):
            if f.suffix == ".txt":
                lines.append(scrub_text(line, stats)); continue
            try:
                obj = strip_images(json.loads(line), stats)
                lines.append(scrub_text(json.dumps(obj, ensure_ascii=False), stats) + "\n")
            except json.JSONDecodeError:
                lines.append(scrub_text(line, stats))
        dst.write_text("".join(lines))
        manifest.append({"file": str(rel), "action": "scrubbed", **stats})
    (out / "README.md").write_text(
        "# Coding-agent trajectories (ft-gemma, team MenInBlack)\n\n"
        "Claude (Cowork / Claude Code) session logs used for this submission, Nov 29 - Dec 13 2026.\n"
        "Scrubbed with `halo-harbor-env/scripts/scrub_trajectories.py`: all images removed (screenshots may show keys),\n"
        "secrets, private e-mail addresses and local paths redacted. See `scrub_manifest.json`.\n\n"
        f"Canary: {CANARY}\n")
    (out / "scrub_manifest.json").write_text(json.dumps(manifest, indent=1))
    tot = {k: sum(m.get(k, 0) for m in manifest) for k in ("images", "secrets", "emails", "blobs")}
    print(len(manifest), "files", tot)


if __name__ == "__main__":
    main()
