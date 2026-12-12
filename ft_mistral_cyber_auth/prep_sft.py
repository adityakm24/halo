"""Build the SFT file Halo trains on: sft_balanced_v9 with the system message folded into the user turn.

    python prep_sft.py --out /tmp/sft.jsonl
    modal volume put mistral-cyber-auth /tmp/sft.jsonl data/sft.jsonl --force

Refuses to write if any eval / heldout / cedar_probe task id or prompt appears in the training rows.
"""
from __future__ import annotations

import argparse
import collections
import json
import urllib.request

import truststore

import prompting

truststore.inject_into_ssl()  # corporate TLS inspection: use the OS certificate store


def fetch(path: str) -> list[dict]:
    url = f"https://huggingface.co/datasets/{prompting.DATASET}/resolve/{prompting.REVISION}/{path}"
    with urllib.request.urlopen(url) as r:
        return [json.loads(line) for line in r.read().decode().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = fetch(prompting.TASKS_FILE)
    held = [t for t in tasks if t["split"] != "train"]
    held_ids, held_prompts = {t["task_id"] for t in held}, {t["prompt"] for t in held}
    rows = fetch(prompting.SFT_FILE)

    leaked = [r["task_id"] for r in rows
              if r["task_id"].split("#")[0] in held_ids
              or any(m["content"] in held_prompts for m in r["prompt"] if m["role"] == "user")]
    if leaked:
        raise SystemExit(f"{len(leaked)} SFT rows overlap the evaluation splits, e.g. {leaked[:3]}")

    with open(args.out, "w") as f:
        for r in rows:
            msgs = prompting.fold(r["prompt"])
            assert [m["role"] for m in msgs] == ["user", "assistant"], r["task_id"]
            f.write(json.dumps({"prompt": msgs}) + "\n")

    chars = sorted(sum(len(m["content"]) for m in r["prompt"]) for r in rows)
    print(f"wrote {len(rows)} rows to {args.out}; held-out tasks checked: {len(held)}, overlaps: 0")
    print("families:", dict(collections.Counter(r["family"] for r in rows)))
    print(f"chars p50={chars[len(chars) // 2]} p99={chars[int(len(chars) * .99)]} max={chars[-1]}")


if __name__ == "__main__":
    main()
