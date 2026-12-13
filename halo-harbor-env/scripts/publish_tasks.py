"""Copy the ut2 task folders to a PRIVATE Hugging Face dataset, so HF Jobs can mount them.

Run on the laptop, from the halo-harbor-env folder (`halo` venv active):

    python scripts/publish_tasks.py                       # pull from Modal (if needed), check, upload
    python scripts/publish_tasks.py --skip-pull           # tasks already in data/ut2/tasks

Steps:
  1. `modal volume get halo-harbor-data ut2/tasks data/ut2/` -- uses your DEFAULT Modal CLI profile (the
     old workspace, where the Volume lives; reading still works while it is disabled). Free.
  2. checks that every task in train_pool / train_candidates / heldout_eval has a task.toml;
  3. packs the task folders the splits use into ONE tasks.tar.gz (18k small files upload very slowly to
     the Hub: commits are batched and rate-limited), then uploads tasks.tar.gz + the split jsonl files to a
     PRIVATE dataset repo (it stays private until submission).

The HF Job mounts the repo read-only at /data/ut2 and unpacks tasks.tar.gz at start (scripts/hf_jobs.py).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
UT2 = PKG / "data" / "ut2"
DOTENV = PKG.parent / ".env"
SPLITS = ["halo/train_pool.jsonl", "halo/train_mixed.jsonl", "halo/train_candidates.jsonl", "halo/heldout_eval.jsonl"]


def _hf_token() -> str | None:
    if DOTENV.is_file():
        for line in DOTENV.read_text().splitlines():
            if line.strip().startswith("HF_TOKEN="):
                return line.split("=", 1)[1].split(" #", 1)[0].strip().strip('"').strip("'") or None
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="DarshanAdiga/halo-harbor-ut2-pack")
    ap.add_argument("--skip-pull", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="pull + check only, no upload")
    args = ap.parse_args()

    try:
        import truststore  # corporate TLS inspection
        truststore.inject_into_ssl()
    except ImportError:
        pass

    if not args.skip_pull:
        UT2.mkdir(parents=True, exist_ok=True)  # must exist, or `volume get` writes a FILE named ut2
        print("$ modal volume get halo-harbor-data ut2/tasks data/ut2/ --force", flush=True)
        subprocess.run(["modal", "volume", "get", "halo-harbor-data", "ut2/tasks", str(UT2) + "/", "--force"],
                       check=True)

    missing, n, used = [], 0, set()
    for split in SPLITS:
        for line in open(UT2 / split):
            r = json.loads(line)
            n += 1
            used.add(r["task_path"])
            if not (UT2 / r["task_path"] / "task.toml").is_file():
                missing.append(r["task_path"])
    n_dirs = sum(1 for p in (UT2 / "tasks").iterdir() if p.is_dir()) if (UT2 / "tasks").is_dir() else 0
    print(f"check: {n} split rows, {len(set(missing))} missing task folders, {n_dirs} task folders on disk")
    if missing:
        print("missing e.g.:", sorted(set(missing))[:5])
        return 1

    pack = UT2.parent / "ut2_pack"
    if pack.exists():
        shutil.rmtree(pack)
    (pack / "halo").mkdir(parents=True)
    for f in (UT2 / "halo").glob("*.jsonl"):
        shutil.copy2(f, pack / "halo" / f.name)
    tgz = pack / "tasks.tar.gz"
    fixed = 0

    def _modes_for(tp: str) -> dict[str, int]:
        """Some graders (tests/trusted-inventory.json) check each private test file's permission bits. Copies that
        went Modal Volume -> laptop (OneDrive) lost the executable bit, so restore the modes the manifest records;
        everything else gets git-like defaults (0755 for scripts/executables, else 0644)."""
        inv = UT2 / tp / "tests" / "trusted-inventory.json"
        if not inv.is_file():
            return {}
        man = json.loads(inv.read_text())
        return {f"{tp}/tests/trusted/{n}": int(e["mode"]) for n, e in man.get("files", {}).items()}

    with tarfile.open(tgz, "w:gz") as tar:
        for tp in sorted(used):
            modes = _modes_for(tp)

            def _fix(ti: tarfile.TarInfo, modes=modes) -> tarfile.TarInfo:
                nonlocal fixed
                if ti.isdir():
                    ti.mode = 0o755
                elif ti.name in modes:
                    fixed += int((ti.mode & 0o777) != modes[ti.name])
                    ti.mode = modes[ti.name]
                else:
                    ti.mode = 0o755 if ti.name.endswith(".sh") else 0o644
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                return ti

            tar.add(UT2 / tp, arcname=tp, filter=_fix)  # arcname = tasks/<task_id>/...
    print(f"permission bits restored from trusted-inventory manifests: {fixed} files")
    print(f"packed {len(used)} tasks -> {tgz.relative_to(PKG)} ({tgz.stat().st_size / 1e6:.0f} MB)")
    if args.dry_run:
        return 0

    from huggingface_hub import HfApi

    api = HfApi(token=_hf_token())
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(args.repo, repo_type="dataset")
    if not info.private:
        print(f"REFUSING to upload: {args.repo} exists and is PUBLIC. Make it private first.")
        return 1
    api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=str(pack),
                      commit_message="ut2 tasks (tar.gz) + splits (private, for HF Jobs)")
    print(f"uploaded -> https://huggingface.co/datasets/{args.repo} (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
