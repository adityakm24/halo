"""Select and download UltraTerminal Harbor tasks; write a manifest and a Halo dataset.

    python scripts/prepare_tasks.py --pools coding_baseline coding_additions cyber_authorization \
        --per-repo-cap 40 --limit 400 --heldout-frac 0.12 --out data/ultraterminal

Outputs:
    data/ultraterminal/tasks/<task_id>/...      Harbor task folders
    data/ultraterminal/manifest.jsonl           selected rows (+ split: train|heldout)
    data/ultraterminal/halo/{train,heldout}.jsonl  {"prompt", "task_id", "task_path"}

Requires: pip install datasets huggingface_hub
NOTE: coding_baseline task files live in harness-hub/harness-adapters at each row's
task_revision; UltraTerminal also mirrors every task under tasks/<task_id>/ (dataset card,
"Harbor format"), which is what this script downloads. VERIFY on first run that the mirrored
folder contains the pinned PATH fix for SWE-smith Python tasks.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

REPO = "harness-hub/UltraTerminal"


def repo_key(row: dict) -> str:
    rec = row.get("source_record_json")
    try:
        rec = json.loads(rec) if isinstance(rec, str) else (rec or {})
    except json.JSONDecodeError:
        rec = {}
    return str(rec.get("source_repo") or rec.get("source_group") or row.get("source_group")
               or row["task_id"].split(".")[0])


def git_download(task_ids: list[str], out: Path, revision: str | None) -> None:
    """Sparse, blob-less clone of only the needed task folders: a handful of batched git requests
    instead of one HTTP request per file. Clones to local /tmp, then copies into `out/tasks`."""
    import shutil
    import subprocess
    import tempfile

    url = f"https://huggingface.co/datasets/{REPO}"
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    tok = os.environ.get("HF_TOKEN")
    if tok:  # authenticated requests get higher limits; the token never lands in a file
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.extraHeader"
        env["GIT_CONFIG_VALUE_0"] = f"Authorization: Bearer {tok}"
    tmp = Path(tempfile.mkdtemp(prefix="ut_clone_"))
    repo = tmp / "repo"

    def git(*a: str, cwd: Path | None = None) -> None:
        subprocess.run(["git", *a], cwd=cwd, env=env, check=True)

    # HF's git server does not serve lazy partial-clone fetches (--filter=blob:none fails at checkout), so take
    # one shallow pack of the latest commit (LFS objects skipped) and sparse-check-out only the needed folders.
    git("clone", "--no-checkout", "--depth", "1",
        *(["--branch", revision] if revision else []), url, str(repo))
    git("sparse-checkout", "init", "--no-cone", cwd=repo)
    (repo / ".git" / "info" / "sparse-checkout").write_text("".join(f"/tasks/{t}/\n" for t in task_ids))
    git("checkout", cwd=repo)
    if shutil.which("git-lfs"):  # fetch any LFS-tracked files inside the selected folders
        subprocess.run(["git", "lfs", "pull", "--include", ",".join(f"tasks/{t}/**" for t in task_ids)],
                       cwd=repo, env={k: v for k, v in env.items() if k != "GIT_LFS_SKIP_SMUDGE"}, check=False)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    missing = []
    for t in task_ids:
        src = repo / "tasks" / t
        if not src.is_dir():
            missing.append(t)
            continue
        dst = out / "tasks" / t
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"git download: {len(task_ids) - len(missing)}/{len(task_ids)} task folders"
          + (f"; missing: {missing[:5]}" if missing else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=["coding_baseline", "coding_additions"])  # cyber dropped (PLAN D13)
    ap.add_argument("--exclude-repos", nargs="*", default=[], help="repos used by eval benchmarks")
    ap.add_argument("--per-repo-cap", type=int, default=40)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--heldout-frac", type=float, default=0.12)
    ap.add_argument("--heldout-repos", type=int, default=0,
                    help="hold out this many WHOLE repo groups (overrides --heldout-frac); groups need >= --heldout-min tasks")
    ap.add_argument("--heldout-min", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--revision", default=None, help="pin the dataset revision")
    ap.add_argument("--out", default="data/ultraterminal")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--download-method", choices=["git", "hf"], default="git",
                    help="git: one sparse clone (no per-file HTTP requests, avoids HF 429 rate limits); "
                         "hf: huggingface_hub per-file download (slow for many files)")
    args = ap.parse_args()

    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    rows = [dict(r) for r in load_dataset(REPO, split="all", revision=args.revision)]
    rows = [r for r in rows if r["pool"] in args.pools and r.get("docker_image")]
    rows = [r for r in rows if repo_key(r) not in set(args.exclude_repos)]
    seen_instr: set[str] = set()
    dedup = []
    for r in rows:  # drop exact duplicate instructions (some automation tasks share text)
        k = r["instruction"].strip()
        if k in seen_instr and r["pool"] != "business_automation":
            continue
        seen_instr.add(k)
        dedup.append(r)
    rng = random.Random(args.seed)
    rng.shuffle(dedup)
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for r in dedup:
        if len(by_repo[repo_key(r)]) < args.per_repo_cap:
            by_repo[repo_key(r)].append(r)
    # held-out split by repo group so related tasks don't straddle splits
    groups = sorted(by_repo)
    rng.shuffle(groups)
    selected: list[dict] = []
    heldout_groups: set[str] = set()
    if args.heldout_repos:
        big = [g for g in groups if len(by_repo[g]) >= args.heldout_min]
        heldout_groups = set(big[: args.heldout_repos])
        for g in groups:  # held-out repos first, whole
            if g in heldout_groups:
                for r in by_repo[g]:
                    r["split"] = "heldout"
                    selected.append(r)
        for g in groups:
            if g in heldout_groups:
                continue
            for r in by_repo[g]:
                if len(selected) >= args.limit:
                    break
                r["split"] = "train"
                selected.append(r)
        heldout_n = sum(r["split"] == "heldout" for r in selected)
    else:
        n_heldout_target = int(args.limit * args.heldout_frac)
        heldout_n = 0
        for g in groups:  # whole repo groups go to one split
            if len(selected) >= args.limit:
                break
            split = "heldout" if heldout_n < n_heldout_target else "train"
            for r in by_repo[g]:
                if len(selected) >= args.limit:
                    break
                r["split"] = split
                selected.append(r)
                heldout_n += split == "heldout"

    out = Path(args.out)
    (out / "halo").mkdir(parents=True, exist_ok=True)
    if not args.no_download:
        ids = [r["task_id"] for r in selected]
        method = args.download_method
        if method == "git":
            try:
                git_download(ids, out, args.revision)
            except Exception as e:  # noqa: BLE001
                print(f"git download failed ({e}); falling back to per-file hf download (slower)")
                method = "hf"
        if method == "hf":
            patterns = [f"tasks/{i}/*" for i in ids]
            for i in range(0, len(patterns), 200):
                snapshot_download(REPO, repo_type="dataset", revision=args.revision,
                                  allow_patterns=patterns[i:i + 200], local_dir=out, max_workers=2)
    with (out / "manifest.jsonl").open("w") as fh:
        for r in selected:
            fh.write(json.dumps({k: r.get(k) for k in (
                "task_id", "pool", "split", "docker_image", "source_license", "task_repo", "task_revision",
                "task_path", "quality_bar", "usage", "training_admissible")} | {"repo_key": repo_key(r)}) + "\n")
    for split in ("train", "heldout"):
        with (out / "halo" / f"{split}.jsonl").open("w") as fh:
            for r in selected:
                if r["split"] == split:
                    fh.write(json.dumps({"prompt": r["instruction"], "task_id": r["task_id"],
                                         "task_path": f"tasks/{r['task_id']}"}) + "\n")
    used = {repo_key(r) for r in selected}
    print(f"selected {len(selected)} tasks ({heldout_n} held-out) from {len(used)} repo groups "
          f"(of {len(groups)} available) -> {out}")
    if heldout_groups:
        print("held-out repos:", sorted(heldout_groups))


if __name__ == "__main__":
    main()
