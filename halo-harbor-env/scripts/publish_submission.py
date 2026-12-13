"""Publish every Hugging Face artifact of the ft-gemma submission (models, datasets, write-up Space).

Run on the laptop from the halo-harbor-env folder (halo venv active). Uses HF_TOKEN from ../.env (your own
account, write access). DRY RUN unless --submit.

    python scripts/publish_submission.py                 # dry run: what would be uploaded where
    python scripts/publish_submission.py --submit        # create repos (private) and upload everything
    python scripts/publish_submission.py --make-public   # flip all repos to public (do this last)
    python scripts/publish_submission.py --check         # visibility + file list of every repo

Before --submit, download the SFT adapter from your bucket (once):
    hf buckets sync hf://buckets/DarshanAdiga/halo-runs/halo-sft-v2-12121538/checkpoints/checkpoint-66 data/adapters/sft_v2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]           # halo-harbor-env
ROOT = PKG.parent                                    # competition folder
CARDS = ROOT / "submission" / "hf"
DATA = PKG / "data"
USER = "DarshanAdiga"
ADAPTER = ["adapter_config.json", "adapter_model.safetensors"]

# (repo type, repo id, card folder, [(local path, path in repo, allow_patterns or None)])
REPOS = [
    ("model", f"{USER}/gemma4-26b-a4b-harbor-sft-lora", "sft-lora",
     [(DATA / "adapters/sft_v2" / f, f, None) for f in ADAPTER]),
    ("model", f"{USER}/gemma4-26b-a4b-harbor-lora", "lora-run1",
     [(DATA / "adapters/run1" / f, f, None) for f in ADAPTER]),
    ("model", f"{USER}/gemma4-26b-a4b-harbor-lora-run2", "lora-run2",
     [(DATA / "adapters/run2" / f, f, None) for f in ADAPTER]),
    ("model", f"{USER}/gemma4-26b-a4b-harbor-lora-run3", "lora-run3",
     [(DATA / "train/run3_ckpt5" / f, f, None) for f in ADAPTER]),
    ("dataset", f"{USER}/halo-harbor-ut2-pack", "ut2-pack",   # tasks.tar.gz + 4 splits are already there
     [(DATA / "ut2/halo/train_pool_v2.jsonl", "halo/train_pool_v2.jsonl", None),
      (DATA / "ut2/halo/heldout_eval.jsonl", "halo/heldout_eval.jsonl", None),
      (DATA / "ut2/contamination_train_vs_heldout.json", "contamination_train_vs_heldout.json", None)]),
    ("dataset", f"{USER}/halo-ftgemma-sft-rows", "sft-rows",
     [(DATA / "sft/sft_rows.jsonl", "sft_rows.jsonl", None)]),
    ("dataset", f"{USER}/halo-ftgemma-runs", "runs",
     [(DATA / "eval", "eval", ["**/*.jsonl", "**/*.txt", "**/*.log", "*.log"]),
      (DATA / "collect", "collect", ["*.jsonl", "*.log"]),
      (DATA / "train", "train", ["run*_completions/**/*.parquet", "*.log"]),
      (ROOT / "submission/trajectories.tar.gz", "trajectories.tar.gz", None)]),
    ("space", f"{USER}/halo-gemma-adg", None,
     [(ROOT / "writeup", ".", ["*.html", "*.md", "figures/*.png"])]),
]


def _token() -> str:
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.is_file() else []:
        if line.strip().startswith("HF_TOKEN="):
            return line.split("=", 1)[1].split(" #", 1)[0].strip().strip('"').strip("'")
    sys.exit("HF_TOKEN not found in .env")


def _size(p: Path, allow) -> int:
    if p.is_file():
        return p.stat().st_size
    files = [f for pat in (allow or ["**/*"]) for f in p.glob(pat) if f.is_file()]
    return sum(f.stat().st_size for f in set(files))


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--submit", action="store_true")
    g.add_argument("--make-public", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--only", help="comma-separated substrings of repo ids to act on")
    a = ap.parse_args()
    repos = [r for r in REPOS if not a.only or any(s in r[1] for s in a.only.split(","))]

    missing = [str(p) for _, _, _, items in repos for p, _, _ in items if not p.exists()]
    if missing and not (a.make_public or a.check):
        print("MISSING (fix before --submit):", *missing, sep="\n  ")
        if any("sft_v2" in m for m in missing):
            print("\n  -> hf buckets sync hf://buckets/DarshanAdiga/halo-runs/halo-sft-v2-12121538/checkpoints/"
                  "checkpoint-66 data/adapters/sft_v2")
        if a.submit:
            return 1

    if not (a.submit or a.make_public or a.check):
        for kind, rid, card, items in repos:
            mb = sum(_size(p, al) for p, _, al in items if p.exists()) / 1e6
            print(f"{kind:7s} {rid:48s} {mb:8.1f} MB  card={'yes' if card else 'writeup/README.md'}")
            for p, dst, al in items:
                print(f"          {p.relative_to(ROOT)} -> {dst}" + (f"  {al}" if al else ""))
        print("\nDry run. Add --submit to upload (repos stay private), then --make-public.")
        return 0

    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(token=_token())

    if a.check:
        for kind, rid, _, _ in repos:
            try:
                info = api.repo_info(rid, repo_type=kind, files_metadata=False)
                files = [s.rfilename for s in info.siblings or []]
                url = f"https://huggingface.co/{'' if kind == 'model' else kind + 's/'}{rid}"
                print(f"{'PRIVATE' if info.private else 'public '} {url}  ({len(files)} files: {', '.join(files[:6])}"
                      f"{' ...' if len(files) > 6 else ''})")
            except Exception as e:  # noqa: BLE001
                print(f"MISSING  {kind} {rid}: {type(e).__name__}")
        return 0

    if a.make_public:
        for kind, rid, _, _ in repos:
            api.update_repo_settings(rid, private=False, repo_type=kind)
            print("public:", kind, rid)
        return 0

    for kind, rid, card, items in repos:
        api.create_repo(rid, repo_type=kind, private=True, exist_ok=True,
                        **({"space_sdk": "static"} if kind == "space" else {}))
        ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(p))
               for p, dst, al in items if p.is_file()]
        if card:
            ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(CARDS / card / "README.md")))
        if ops:
            api.create_commit(rid, repo_type=kind, operations=ops, commit_message="ft-gemma submission artifacts")
        for p, dst, al in items:
            if p.is_dir():
                api.upload_folder(repo_id=rid, repo_type=kind, folder_path=str(p),
                                  path_in_repo=None if dst == "." else dst, allow_patterns=al,
                                  commit_message=f"add {dst}")
        print("uploaded (private):", kind, rid)
    print("\nNext: check the pages, then  python scripts/publish_submission.py --make-public")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
