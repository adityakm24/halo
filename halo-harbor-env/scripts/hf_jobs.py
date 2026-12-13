"""Launch halo-harbor work on Hugging Face Jobs (GPUs) with sandboxes on Modal (hybrid plan).

Run on the laptop from the halo-harbor-env folder (`halo` venv active). Every command is a DRY RUN unless
you add --submit, so you can always see exactly what would be launched and what it may cost.

    python scripts/hf_jobs.py check                 # CPU job, ~$0.05 + <$1 Modal + ~$0.3 OpenRouter
    python scripts/hf_jobs.py smoke                 # 2x H200 (two h200 jobs), 3 steps, cap 1.5 h (<= $15)
    python scripts/hf_jobs.py train                 # 2x H200, 32 steps, cap 10 h (<= $100, expect ~$80)
    python scripts/hf_jobs.py <cmd> --submit        # actually launch

Jobs (both on the official Halo 1.3.0 images, Hopper = H200):
  * vllm    -- `h200`, image vllm-0.32.0-1.3.0: `vllm serve` Gemma 4 with Halo's training flags (NCCL weight
               transfer, token ids, processed logprobs) + the gemma4 tool/reasoning parsers and template.
  * trainer -- `h200`, image hopper-1.3.0: Halo environmental GRPO (LoRA) with our `harbor` environment;
               each episode runs in a Modal Sandbox in the workspace whose token is in .env (MODAL_TOKEN_*).
  Both join one HF network group; the trainer reaches the server at ${HF_NETWORK_GROUP_PREFIX}vllm:8000.
  When the trainer exits (success or failure) it cancels the vllm job, so the server never idles on credit.
  Both jobs also have a hard --timeout.

Mounts: our package (staged without data/) at /pkg, the private task dataset at /data/ut2, Halo's
jinja-templates at /jinja-templates, and the bucket hf://buckets/<user>/halo-runs at /outputs
(checkpoints, logs, check results).

Secrets come from the project .env via a temporary --secrets-file (deleted right after submit); values
never appear on the command line.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]           # halo-harbor-env
ROOT = PKG.parent                                    # WhiteCircle-halo-competition
DOTENV = ROOT / ".env"
STAGE = ROOT / ".hf_stage" / "halo-harbor-env"      # git-ignored copy of the package without data/
TEMPLATES = ROOT / "halo-private" / "jinja-templates"

USER = "DarshanAdiga"
DATASET = f"{USER}/halo-harbor-ut2-pack"
BUCKET = f"{USER}/halo-runs"
ADAPTER_REPO = f"{USER}/gemma4-26b-a4b-harbor-lora"

MODEL = "google/gemma-4-26B-A4B-it"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CONFIG = "configs/gemma4-26b-a4b-harbor-grpo-hf.yaml"

# mode: (max_steps, timeout_hours, push adapter)
MODES = {"smoke": (3, 1.5, False), "train": (32, 10.0, True)}  # train: ~8 h expected (smoke: ~15 min/step)
PRICE = {"h200": 5.0, "cpu-upgrade": 0.03}

SECRET_KEYS = ["HF_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HARBOR_MODAL_APP_NAME", "OPENROUTER_API_KEY",
               "WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID", "WHITECIRCLE_REGION"]

# Shared container prelude: copy the package, link the dataset, install the few extra deps.
PRELUDE = r"""
set -euo pipefail
cp -r /pkg /root/halo-harbor-env
mkdir -p /root/halo-harbor-env/data/ut2 && cp -r /data/ut2/halo /root/halo-harbor-env/data/ut2/
tar -xzf /data/ut2/tasks.tar.gz -C /root/halo-harbor-env/data/ut2
echo "tasks unpacked: $(ls /root/halo-harbor-env/data/ut2/tasks | wc -l)"
PKGS="modal tomli truststore requests"
python3 -m pip install -q $PKGS 2>/dev/null || python3 -m pip install -q --break-system-packages $PKGS 2>/dev/null \
  || uv pip install -q --python "$(command -v python3)" $PKGS
python3 -c "import modal; print('modal', modal.__version__)"
export PYTHONPATH=/workspace:/root/halo-harbor-env PYTHONUNBUFFERED=1
export HARBOR_SANDBOX_CPU=0.5 HARBOR_SANDBOX_MEMORY_MB=1024
if [ -n "${HARBOR_MODAL_APP_NAME:-}" ]; then export HARBOR_MODAL_APP="$HARBOR_MODAL_APP_NAME"; fi
"""


# ---- two-token mode -------------------------------------------------------------------------------------------
# If .env has HF_JOBS_TOKEN (a teammate's fine-grained, Jobs-only token), jobs are LAUNCHED and BILLED on that
# account, but nothing of ours is stored there: no -v mounts (local mounts would sync into the launcher's bucket).
# Instead each job fetches its inputs from YOUR account with YOUR HF_TOKEN (passed as a secret) and syncs /outputs
# back to YOUR bucket every 10 min and on exit. Only the job records and their logs live on the teammate's account.
JOBS_TOKEN: str | None = None   # set in main() from .env
PKG_URI: str | None = None      # hf://buckets/<you>/halo-runs/_pkg/<sha>.tgz (package + jinja templates)

FETCH = r"""
set -euo pipefail
HFCLI="hf"; command -v hf >/dev/null 2>&1 || HFCLI="python3 -m huggingface_hub.cli.hf"
$HFCLI buckets --help >/dev/null 2>&1 || { python3 -m pip install -q -U "huggingface_hub>=1.8" 2>/dev/null \
  || python3 -m pip install -q -U --break-system-packages "huggingface_hub>=1.8"; HFCLI="python3 -m huggingface_hub.cli.hf"; }
mkdir -p /outputs /data
__PULL_PKG__
__PULL_DATA__
__PULL_OUTPUTS__
_halo_upload() {  # retried: the exit-time upload is the last chance to save the final checkpoint
  for _try in 1 2 3 4 5; do
    if $HFCLI buckets sync /outputs "hf://buckets/__BUCKET__" --ignore-times > /tmp/halo_sync.log 2>&1; then
      echo "[sync] /outputs -> hf://buckets/__BUCKET__"; return 0; fi
    echo "[sync] upload failed (attempt $_try/5): $(tail -c 300 /tmp/halo_sync.log | tr '\n' ' ')"; sleep $((_try * 20))
  done
  return 0
}
__UPLOADER__
"""


def _fetch_prologue(volumes: list[str], pulls: list[str]) -> str:
    """Bash that recreates the -v mounts from YOUR account (two-token mode)."""
    def _target(v: str) -> str:  # "SRC:/mount[:ro|:rw]", where SRC may itself contain ':' (hf://...)
        for suffix in (":ro", ":rw"):
            if v.endswith(suffix):
                v = v[: -len(suffix)]
        return v.rsplit(":", 1)[1]

    targets = {_target(v) for v in volumes}
    pkg = ""
    if "/pkg" in targets or "/jinja-templates" in targets:
        pkg = (f'$HFCLI buckets cp "{PKG_URI}" /tmp/pkg.tgz && mkdir -p /tmp/pkgx && tar -xzf /tmp/pkg.tgz -C /tmp/pkgx\n'
               'mkdir -p /pkg && cp -r /tmp/pkgx/halo-harbor-env/. /pkg/ && rm -rf /jinja-templates '
               '&& cp -r /tmp/pkgx/jinja-templates /jinja-templates')
    data = (f"$HFCLI download {DATASET} --repo-type dataset --local-dir /data/ut2 >/dev/null && echo '[fetch] dataset ok'"
            if "/data/ut2" in targets else "")
    outs = "\n".join(f'mkdir -p "{p}" && $HFCLI buckets sync "hf://buckets/{BUCKET}/{p.removeprefix("/outputs/")}" '
                      f'"{p}" >/dev/null && echo "[fetch] {p}"' for p in pulls)
    uploader = ""
    if "/outputs" in targets:
        uploader = ("( while sleep 600; do _halo_upload; done ) &\n"
                    "trap '_halo_upload' EXIT   # jobs that set their own EXIT trap call _halo_upload themselves")
    return (FETCH.replace("__PULL_PKG__", pkg).replace("__PULL_DATA__", data).replace("__PULL_OUTPUTS__", outs)
            .replace("__UPLOADER__", uploader).replace("__BUCKET__", BUCKET))


def _dotenv() -> dict[str, str]:
    env: dict[str, str] = {}
    for line in DOTENV.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #", 1)[0].strip().strip('"').strip("'")
        if v:
            env[k.strip()] = v
    return env


def _stage() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    shutil.copytree(PKG, STAGE, ignore=shutil.ignore_patterns(
        "data", ".git", "__pycache__", ".pytest_cache", "*.egg-info", "*.zip", ".hf_stage"))
    print(f"staged package -> {STAGE} ({sum(1 for _ in STAGE.rglob('*'))} files)")


def _upload_pkg(my_token: str, submit: bool) -> None:
    """Two-token mode: package + jinja templates -> one tarball in YOUR bucket (the job pulls it with your token)."""
    import hashlib
    import tarfile
    global PKG_URI
    tgz = STAGE.parent / "pkg.tgz"
    with tarfile.open(tgz, "w:gz") as tar:
        tar.add(STAGE, arcname="halo-harbor-env")
        tar.add(TEMPLATES, arcname="jinja-templates")
    sha = hashlib.sha256(tgz.read_bytes()).hexdigest()[:16]
    PKG_URI = f"hf://buckets/{BUCKET}/_pkg/{sha}.tgz"
    if not submit:
        print(f"(dry run) would upload package -> {PKG_URI}")
        return
    out = subprocess.run(["hf", "buckets", "cp", str(tgz), PKG_URI], capture_output=True, text=True,
                         env=dict(os.environ, HF_TOKEN=my_token))
    if out.returncode != 0:
        raise SystemExit(f"package upload to your bucket failed: {out.stderr[-500:]}")
    print(f"uploaded package -> {PKG_URI} (your account)")


def _vols(templates: bool = False) -> list[str]:
    v = ["-v", f"{STAGE}:/pkg:ro", "-v", f"hf://datasets/{DATASET}:/data/ut2", "-v", f"hf://buckets/{BUCKET}:/outputs"]
    if templates:
        v += ["-v", f"{TEMPLATES}:/jinja-templates:ro"]
    return v


def _run(args: list[str], secrets: dict[str, str], submit: bool, pulls: list[str] | None = None) -> str | None:
    """Run `hf jobs run ...` with a temp secrets file. Returns the job id when submitted.

    Two-token mode (HF_JOBS_TOKEN in .env): launch with the teammate's token, drop every -v mount and prepend a
    prologue that fetches the same inputs from YOUR account and syncs /outputs back to YOUR bucket."""
    run_env = None
    if JOBS_TOKEN:
        vols, rest, i = [], [], 0
        while i < len(args):
            if args[i] == "-v":
                vols.append(args[i + 1])
                i += 2
            else:
                rest.append(args[i])
                i += 1
        rest[-1] = _fetch_prologue(vols, pulls or []) + rest[-1]
        args = rest
        secrets = dict(secrets, HF_JOBS_TOKEN=JOBS_TOKEN)  # lets a trainer cancel its own vLLM job
        run_env = dict(os.environ, HF_TOKEN=JOBS_TOKEN)    # launch + bill on the teammate's account
    cmd = ["hf", "jobs", "run"] + (["--detach"] if submit else ["--dry-run"]) + args
    with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as fh:
        for k, v in secrets.items():
            fh.write(f"{k}={v}\n")
        sfile = fh.name
    try:
        cmd = cmd[:3] + ["--secrets-file", sfile] + cmd[3:]
        shown = [c if c != sfile else "<temp-secrets-file>" for c in cmd]
        print("\n$ " + " ".join(f"'{c}'" if (" " in c or "\n" in c) else c for c in shown[:-1]) + " '<script>'")
        out = subprocess.run(cmd, capture_output=True, text=True, env=run_env)
        sys.stdout.write(out.stdout[-4000:])
        sys.stderr.write(out.stderr[-4000:])
        if out.returncode != 0:
            raise SystemExit(f"hf jobs run failed (exit {out.returncode})")
        if submit:
            m = re.search(r"\b([0-9a-f]{24})\b", out.stdout + out.stderr)
            return m.group(1) if m else None
    finally:
        os.unlink(sfile)
    return None


def cmd_check(env: dict[str, str], submit: bool, config: str = CONFIG, validate_only: bool = False) -> None:
    """CPU job: (1) Halo's parser validates the HF config, (2) 10 real episodes with Gemma via OpenRouter in
    Modal sandboxes at the new small reservation -- proves HF -> Modal works and measures sandbox time."""
    script = PRELUDE + r"""
cd /root/halo-harbor-env
echo "== 1/2 config check (Halo parser) =="
sed "s#__VLLM_HOST__#vllm-check#" """ + config + r""" > /tmp/cfg.yaml
python3 scripts/validate_halo_config.py /tmp/cfg.yaml
echo "== 2/2 sandbox check: 10 episodes, Gemma via OpenRouter, Modal sandboxes 0.5 core / 1 GiB =="
mkdir -p /outputs/check
echo "Modal sandbox app: ${HARBOR_MODAL_APP:-halo-harbor}"
python3 -u scripts/run_agent.py --tasks-root data/ut2 --dataset data/ut2/halo/train_pool.jsonl --limit ${CHECK_EPISODES:-4} \
  --attempts 1 --concurrency 10 --base-url https://openrouter.ai/api/v1 --model google/gemma-4-26b-a4b-it \
  --profile generic --backend modal --max-turns 30 --episode-timeout 600 --out /outputs/check/episodes.jsonl
python3 - <<'EOF'
import json
rs = [json.loads(l) for l in open('/outputs/check/episodes.jsonl')]
h = sum(r.get('wall_sec', 0) for r in rs) / 3600
print(f"episodes={len(rs)} valid={sum(bool(r.get('valid')) for r in rs)} solved={sum(r.get('reward') == 1.0 for r in rs)}")
print(f"sandbox-hours={h:.2f}  est. cost at reservation only (0.5 core, 1 GiB): ${h * 0.095:.2f}"
      "  (burst CPU/memory is billed on top: compare with the Modal usage page)")
EOF
"""
    if validate_only:  # stop after Halo's parser + environment build (seconds of CPU, no episodes)
        script = script.split('echo "== 2/2')[0]
        # marker: proves the job can write to YOUR bucket (two-token mode syncs /outputs on exit)
        script += 'mkdir -p /outputs/_checks && date -u +"%Y-%m-%dT%H:%M:%SZ validate-only ok" > /outputs/_checks/last_check.txt\n'
    secrets = {k: env[k] for k in ("HF_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HARBOR_MODAL_APP_NAME",
                                   "OPENROUTER_API_KEY") if k in env}
    _run(["--name", "halo-harbor-check", "--flavor", "cpu-upgrade", "--timeout", "45m", *_vols(),
          TRAIN_IMAGE, "--", "bash", "-lc", script], secrets, submit)
    print("\ncost cap: 45 min x $0.03/h (HF) + Modal sandboxes (<$1) + OpenRouter (~$0.3)")


def cmd_eval(env: dict[str, str], submit: bool, adapters: list[str], seeds: int, label: str, base: bool,
             base_efforts: list[str] | None = None, effort: str = "medium",
             base_caps: list[int | None] | None = None, seeds_note: str = "",
             dataset: str = "data/ut2/halo/heldout_eval.jsonl", hours: float = 1.5,
             adapter_cap: int | None = None) -> None:
    """One h200 job: vLLM serves the base model AND the LoRA adapter (same server, same flags => a fair
    comparison), then run_agent plays every held-out task `seeds` times per model in Modal sandboxes (2 GiB).
    Episode settings match training: profile generic, max_turns 30, 600 s, reasoning_effort medium."""
    group = f"halo-eval-{label}-{time.strftime('%m%d%H%M')}"
    out = f"/outputs/{group}"
    named = [a.split("=", 1) if "=" in a else (f"lora{i + 1}", a) for i, a in enumerate(adapters)]
    # (label, served model name, reasoning effort): every arm shares one vLLM server, so load is identical
    efforts = base_efforts or ["medium"]
    caps = base_caps or [None]
    arms = []  # (label, served model, effort, thinking cap)
    if base:
        for e in efforts:
            for c in caps:
                lab = "base" + (f"-{e}" if len(efforts) > 1 else "") + (f"-cap{c}" if c else ("-nocap" if len(caps) > 1 else ""))
                arms.append((lab, MODEL, e, c))
    arms += [(n, n, effort, adapter_cap) for n, _ in named]
    models = [a[0] for a in arms]
    conc = max(8, 48 // len(arms))
    runs = "\n".join(
        f"python3 -u scripts/run_agent.py --tasks-root data/ut2 --dataset {dataset} "
        f"--attempts {seeds} --concurrency {conc} --base-url http://localhost:8000/v1 "
        f"--model {served} --profile generic --backend modal --max-turns 30 "
        f"--max-tokens 8192 --episode-timeout 600 --temperature 1.0 --reasoning-effort {eff} "
        + (f"--thinking-budget {cap} " if cap else "")
        + f"--resume --out {out}/{m}.jsonl > {out}/{m}.log 2>&1 &"
        for m, served, eff, cap in arms)
    summary = (
        "import json, statistics as st, os\n"
        f"out = '{out}'\n"
        f"for m in {models!r}:\n"
        "    f = f'{out}/{m}.jsonl'\n"
        "    if not os.path.exists(f):\n"
        "        continue\n"
        "    rs = [json.loads(l) for l in open(f)]\n"
        "    v = [r for r in rs if r.get('valid')]\n"
        "    sv = [r for r in v if r['reward'] >= 1.0]\n"
        "    mean = lambda xs: st.mean(xs) if xs else 0.0\n"
        "    print(f\"{m:12s} episodes={len(rs)} valid={len(v)} solve={len(sv) / max(len(v), 1):.3f} \"\n"
        "          f\"calls={mean([r['tool_calls'] for r in v]):.1f} calls_solved={mean([r['tool_calls'] for r in sv]):.1f} \"\n"
        "          f\"tokens={mean([r['generated_tokens'] for r in v]):.0f} wall={mean([r['wall_sec'] for r in v]):.0f}s\")\n"
    )
    lora_flags = (f"  --enable-lora --max-lora-rank 128 --max-loras {len(named)} --lora-modules "
                  + " ".join(f"{n}={p}" for n, p in named) + " \\") if named else "  \\"
    script = PRELUDE + f"""
export HARBOR_SANDBOX_MEMORY_MB=1024   # eval: 1 GiB (2 GiB ruled out memory as a grader issue; ~halves eval sandbox cost)
for A in {" ".join(p for _, p in named)} ; do
  [ -z "$A" ] && continue
  test -f "$A/adapter_config.json" || {{ echo "no adapter_config.json in $A"; ls -la "$A" || true; exit 1; }}
done
mkdir -p {out}
vllm serve {MODEL} --host 0.0.0.0 --port 8000 --dtype auto --max-model-len 65536 \\
  --gpu-memory-utilization 0.88 --moe-backend triton --enable-prefix-caching \\
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \\
  --chat-template /jinja-templates/gemma4/gemma4-reasoning-effort.jinja \\
{lora_flags}
  > {out}/vllm.log 2>&1 &
VLLM_PID=$!
for i in $(seq 1 120); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; then
    echo "vLLM healthy after $((i * 15)) s"; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM exited:"; tail -60 {out}/vllm.log; exit 1; fi
  if [ "$i" = 120 ]; then echo "vLLM not healthy after 30 min"; tail -60 {out}/vllm.log; exit 1; fi
  sleep 15
done
python3 -c "import json,urllib.request; print([m['id'] for m in json.load(urllib.request.urlopen('http://localhost:8000/v1/models'))['data']])"
cd /root/halo-harbor-env
{runs}
for p in $(jobs -p); do [ "$p" = "$VLLM_PID" ] || wait "$p" || true; done
cat > /tmp/summary.py <<'PYEOF'
{summary}PYEOF
python3 /tmp/summary.py | tee {out}/summary.txt
kill $VLLM_PID || true
"""
    secrets = {k: env[k] for k in ("HF_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HARBOR_MODAL_APP_NAME") if k in env}
    _run(["--name", group, "--flavor", "h200", "--timeout", f"{int(hours * 60)}m", *_vols(templates=True),
          VLLM_IMAGE, "--", "bash", "-lc", script], secrets, submit, pulls=[p for _, p in named])
    n = sum(1 for _ in open(PKG / dataset)) * seeds * len(models)
    print(f"\neval: {models} x {dataset} x {seeds} seeds = {n} episodes; adapters {named}")
    print(f"cost cap: 1x h200 x {hours} h = ${5 * hours:.2f} + Modal ~${n * 0.010:.1f} (1 GiB sandboxes). "
          f"Outputs: hf://buckets/{BUCKET}/{group}/")


def cmd_wc(env: dict[str, str], submit: bool, files: list[str], limit: int | None, create: bool) -> None:
    """CPU job: (optionally) create the reward-hacking policies in the White Circle environment, then score saved
    eval trajectories (bucket paths under /outputs) with Halo's White Circle scorer. Results: /outputs/wc/."""
    tag = "pilot" if limit else "full"
    create_cmd = (r"""halo run create-whitecircle-policies --environment-id "$WHITECIRCLE_ENVIRONMENT_ID" \
  --policies configs/whitecircle-policies.json --region "${WHITECIRCLE_REGION:-us}" | tee /outputs/wc/rewards_block.txt
""" if create else "test -f /outputs/wc/rewards_block.txt || { echo 'no /outputs/wc/rewards_block.txt: run with --wc-create first'; exit 1; }\n")
    script = PRELUDE + r"""
python3 -c "import whitecircle" 2>/dev/null || python3 -m pip install -q "whitecircle>=0.1.0,<0.3.0" \
  || uv pip install -q --python "$(command -v python3)" "whitecircle>=0.1.0,<0.3.0"
cd /root/halo-harbor-env && mkdir -p /outputs/wc
""" + create_cmd + r"""python3 -u scripts/whitecircle_score.py --rewards-block /outputs/wc/rewards_block.txt \
  --out /outputs/wc/scores_""" + tag + r""".jsonl """ + (f"--limit {limit} " if limit else "") + " ".join(files) + r""" \
  2>&1 | tee /outputs/wc/summary_""" + tag + r""".txt
"""
    secrets = {k: env[k] for k in ("HF_TOKEN", "WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID", "WHITECIRCLE_REGION")
               if k in env}
    _run(["--name", f"halo-wc-{tag}", "--flavor", "cpu-upgrade", "--timeout", "8h", *_vols(),
          TRAIN_IMAGE, "--", "bash", "-lc", script], secrets, submit,
         pulls=sorted({f.rsplit("/", 1)[0] for f in files} | {"/outputs/wc"}))
    print(f"\nWhite Circle {tag}: {len(files)} files" + (f", {limit} episodes each" if limit else "")
          + "; HF cost ~$0.03/h (CPU); White Circle usage billed to your White Circle credit.")


def _upload_to_bucket(local: Path, remote_sub: str, my_token: str, submit: bool) -> str:
    """Copy a local file to YOUR bucket (always with your token); returns the /outputs path the job will see."""
    uri = f"hf://buckets/{BUCKET}/{remote_sub}"
    if submit:
        out = subprocess.run(["hf", "buckets", "cp", str(local), uri], capture_output=True, text=True,
                             env=dict(os.environ, HF_TOKEN=my_token))
        if out.returncode != 0:
            raise SystemExit(f"upload of {local} to your bucket failed: {out.stderr[-400:]}")
        print(f"uploaded {local.name} -> {uri} (your account)")
    else:
        print(f"(dry run) would upload {local} -> {uri}")
    return f"/outputs/{remote_sub}"


def cmd_sft(env: dict[str, str], submit: bool, rows: str, check_only: bool, hours: float, tag: str,
            sft_config: str = "configs/gemma4-26b-a4b-harbor-sft.yaml", push: bool = False) -> None:
    """sft-check: CPU job, Halo parses the SFT config + renders/tokenizes every row (cents).
    sft: one H200, LoRA SFT on the rows; adapter checkpoints to your bucket, pushed to your private Hub repo."""
    local = PKG / rows
    if not local.is_file():
        raise SystemExit(f"rows file not found: {local} (run scripts/build_sft.py first)")
    import hashlib
    sha = hashlib.sha256(local.read_bytes()).hexdigest()[:12]
    job_rows = _upload_to_bucket(local, f"sft-data/{sha}/{local.name}", env["HF_TOKEN"], submit)
    group = f"halo-sft{('-' + tag) if tag else ''}-{time.strftime('%m%d%H%M')}"
    out_dir = f"/outputs/{group}/checkpoints"
    rewrite = (r"""python3 - <<'PYEOF'
import yaml
c = yaml.safe_load(open('""" + sft_config + r"""'))
c['dataset'] = ['""" + job_rows + r"""']
c['output_dir'] = '""" + out_dir + r"""'
yaml.safe_dump(c, open('/tmp/sft.yaml', 'w'), sort_keys=False)
PYEOF
""")
    if check_only:
        script = PRELUDE + "cd /root/halo-harbor-env\n" + rewrite + \
            f"cd /workspace && python3 /root/halo-harbor-env/scripts/validate_sft.py /tmp/sft.yaml {job_rows}\n"
        flavor, tmo, name = "cpu-upgrade", "45m", f"{group}-check"
    else:
        repo = f"{USER}/gemma4-26b-a4b-harbor-sft" + (f"-{tag}" if tag else "")
        script = PRELUDE + "cd /root/halo-harbor-env\n" + rewrite + f"""mkdir -p /outputs/{group}
cd /workspace
torchrun --nproc_per_node=1 scripts/training/sft.py /tmp/sft.yaml \\
  """ + (f"--push_to_hub=true --hub_model_id={repo} --hub_private_repo=true --hub_strategy=end " if push else "") + f"""\\
  2>&1 | tee -a /outputs/{group}/train.log
"""
        flavor, tmo, name = "h200", f"{int(hours * 60)}m", group
    secrets = {k: env[k] for k in ("HF_TOKEN",) if k in env}
    _run(["--name", name, "--flavor", flavor, "--timeout", tmo, "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
          *_vols(), TRAIN_IMAGE, "--", "bash", "-lc", script], secrets, submit,
         pulls=[job_rows.rsplit("/", 1)[0]])
    cost = "~$0.03/h CPU" if check_only else f"cap {hours} h x $5 = ${5 * hours:.0f}"
    print(f"\n{name}: rows {local.name} ({sha}); {cost}. Outputs: hf://buckets/{BUCKET}/{group}/")


def cmd_gpu(mode: str, env: dict[str, str], submit: bool, steps_override: int | None = None,
            lr: float | None = None, tag: str = "", config: str = CONFIG, thinking_cap: int | None = None,
            gate_at: int | None = None, resume_dir: str | None = None) -> None:
    steps, hours, push = MODES[mode]
    if steps_override:
        steps = steps_override
        hours = round(1.5 + 0.55 * steps, 1)  # run 3 measured ~25-30 min/step (KL ref pass); + start-up
    group = f"halo-{mode}{('-' + tag) if tag else ''}-{time.strftime('%m%d%H%M')}"
    # Output folder: a new one under the group, or (resume) the gated run's own checkpoints folder.
    out_dir = resume_dir.rstrip("/") if resume_dir else f"/outputs/{group}/checkpoints"
    log_dir = out_dir.rsplit("/", 1)[0]
    if gate_at:  # pay only for the steps before the stop/go check (+ start-up)
        hours = round(1.5 + 0.55 * gate_at, 1)
    tmo = f"{int(hours * 60)}m"

    vllm_script = r"""
set -euo pipefail
exec vllm serve """ + MODEL + r""" --host 0.0.0.0 --port 8000 --dtype auto \
  --max-model-len 65536 --gpu-memory-utilization 0.85 \
  --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --chat-template /jinja-templates/gemma4/gemma4-reasoning-effort.jinja
"""
    vllm_id = _run(["--name", f"{group}-vllm", "--flavor", "h200", "--timeout", tmo,
                    "--network-group", group, "--network-alias", "vllm",
                    "-e", "VLLM_SERVER_DEV_MODE=1", "-v", f"{TEMPLATES}:/jinja-templates:ro",
                    VLLM_IMAGE, "--", "bash", "-lc", vllm_script], {"HF_TOKEN": env["HF_TOKEN"]}, submit)
    if submit and not vllm_id:
        print("WARNING: could not read the vllm job id; cancel it yourself when training ends (hf jobs ps).")

    repo = ADAPTER_REPO + (f"-{tag}" if tag else "")
    hub = (f" --push_to_hub=true --hub_model_id={repo} --hub_private_repo=true --hub_strategy=end"
           if push else "")  # end only: every_save keeps one full copy per save against the private-storage quota
    if lr:
        hub += f" --learning_rate={lr} --warmup_steps=2"
    if thinking_cap:
        hub += f" --rollout_max_thinking_tokens={thinking_cap}"
    if resume_dir:
        hub += " --resume_from_checkpoint=true"  # newest complete checkpoint in out_dir (Halo restores optimizer + LR)
    gate = ""
    if gate_at:  # stop/go: end the run once checkpoint-<gate_at> is fully written (trainer_state.json comes last)
        gate = (f'( while [ ! -f "{out_dir}/checkpoint-{gate_at}/trainer_state.json" ]; do sleep 30; done; '
                f'echo "GATE: checkpoint-{gate_at} written, stopping for the stop/go check"; sleep 90; '
                f'pkill -TERM -f train_harbor.py ) &\n')
    train_script = PRELUDE + r"""
VLLM="${HF_NETWORK_GROUP_PREFIX}vllm"
cleanup() {
  if type _halo_upload >/dev/null 2>&1; then _halo_upload; fi
  if [ -n "${VLLM_JOB_ID:-}" ]; then echo "cancelling vllm job $VLLM_JOB_ID"
    HF_TOKEN="${HF_JOBS_TOKEN:-$HF_TOKEN}" hf jobs cancel "$VLLM_JOB_ID" || true; fi
}
trap cleanup EXIT
sed "s#__VLLM_HOST__#${VLLM}#" /root/halo-harbor-env/""" + config + r""" > /tmp/cfg.yaml
echo "waiting for vLLM at http://${VLLM}:8000 ..."
for i in $(seq 1 120); do
  if python3 -c "import urllib.request,sys; urllib.request.urlopen('http://${VLLM}:8000/health', timeout=5)" 2>/dev/null; then
    echo "vLLM healthy after $((i * 15)) s"; break; fi
  if [ "$i" = 120 ]; then echo "vLLM never became healthy (30 min) -- giving up"; exit 1; fi
  sleep 15
done
mkdir -p """ + out_dir + r"""
cd /workspace
""" + gate + r"""DIST_NCCL_TIMEOUT_MINUTES=60 torchrun --nproc_per_node=1 /root/halo-harbor-env/scripts/train_harbor.py /tmp/cfg.yaml \
  --max_steps=""" + str(steps) + r""" --output_dir=""" + out_dir + hub + r""" \
  2>&1 | tee -a """ + log_dir + r"""/train.log || true
"""
    secrets = {k: env[k] for k in SECRET_KEYS if k in env}
    args = ["--name", f"{group}-trainer", "--flavor", "h200", "--timeout", tmo,
            "--network-group", group, "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"]
    if vllm_id:
        args += ["-e", f"VLLM_JOB_ID={vllm_id}"]
    _run(args + _vols() + [TRAIN_IMAGE, "--", "bash", "-lc", train_script], secrets, submit,
         pulls=[out_dir] if resume_dir else [])
    cap = 2 * PRICE["h200"] * hours
    print(f"\n{mode}: {steps} steps, network group {group}; cost cap {2} x h200 x {hours} h = ${cap:.0f} (HF) "
          f"+ Modal sandboxes. Outputs: hf://buckets/{BUCKET}/{out_dir.removeprefix('/outputs/')}")
    print("monitor:  hf jobs ps   |   hf jobs logs <id>   |   hf jobs cancel <id>")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "smoke", "train", "eval", "wc", "jobs", "sft", "sft-check"])
    ap.add_argument("jobs_args", nargs="*", help="jobs: passthrough to `hf jobs` (ps | logs <id> | cancel <id> | "
                    "inspect <id>) using the launching account's token")
    ap.add_argument("--submit", action="store_true", help="launch for real (default: dry run)")
    ap.add_argument("--steps", type=int, default=None, help="override the number of training steps")
    ap.add_argument("--adapter", action="append", default=None,
                    help="eval: NAME=/outputs/<run>/checkpoints/checkpoint-N (repeatable); "
                         "default run1=/outputs/adapters/run1")
    ap.add_argument("--lr", type=float, default=None, help="train: learning rate override (warmup 2 steps)")
    ap.add_argument("--tag", default="", help="train: run tag, e.g. run2 (output folder + hub repo suffix)")
    ap.add_argument("--validate-only", action="store_true", help="check: config + environment build only")
    ap.add_argument("--config", default=CONFIG, help="train/smoke: config path inside halo-harbor-env")
    ap.add_argument("--thinking-cap", type=int, default=None, help="train: per-turn reasoning cap (rollout_max_thinking_tokens)")
    ap.add_argument("--wc-files", default="/outputs/backup/eval/final/base.jsonl,/outputs/backup/eval/final/run1.jsonl,"
                    "/outputs/backup/eval/final/run2.jsonl,/outputs/backup/eval/caps/base-nocap.jsonl,"
                    "/outputs/backup/eval/caps/base-cap2048.jsonl,/outputs/backup/eval/caps/base-cap1024.jsonl",
                    help="wc: comma list of eval record files (bucket paths)")
    ap.add_argument("--wc-limit", type=int, default=None, help="wc: episodes per file (pilot: 5)")
    ap.add_argument("--wc-create", action="store_true", help="wc: create the policies first")
    ap.add_argument("--gate-at", type=int, default=None, help="train: stop after checkpoint-N for the stop/go check")
    ap.add_argument("--resume-dir", default=None,
                    help="train: continue a gated run, e.g. /outputs/halo-train-run3-<ts>/checkpoints")
    ap.add_argument("--seeds", type=int, default=2, help="eval: attempts per task per model")
    ap.add_argument("--label", default="run1", help="eval: name tag for the output folder")
    ap.add_argument("--no-base", action="store_true", help="eval: adapter only (reuse an earlier base run)")
    ap.add_argument("--base-only", action="store_true", help="eval: no adapters, base model only")
    ap.add_argument("--base-efforts", default="medium", help="eval: comma list of reasoning efforts for the base arm(s)")
    ap.add_argument("--effort", default="medium", help="eval: reasoning effort for adapter arms")
    ap.add_argument("--push", action="store_true", help="sft: also push the final adapter to your private Hub repo")
    ap.add_argument("--rows", default="data/sft/sft_rows.jsonl", help="sft: SFT rows file (from scripts/build_sft.py)")
    ap.add_argument("--dataset", default="data/ut2/halo/heldout_eval.jsonl",
                    help="eval: task list (e.g. data/ut2/halo/train_candidates.jsonl to collect SFT data)")
    ap.add_argument("--hours", type=float, default=1.5, help="eval: job time cap in hours")
    ap.add_argument("--adapter-cap", type=int, default=None, help="eval: per-turn thinking cap for adapter arms (e.g. 2048)")
    ap.add_argument("--base-caps", default="", help="eval: comma list of per-turn thinking caps for base arms, e.g. none,2048,1024")
    a = ap.parse_args()
    if not shutil.which("hf"):
        raise SystemExit("`hf` CLI not found: pip install -U 'huggingface_hub>=1.8'")
    env = _dotenv()
    global JOBS_TOKEN
    JOBS_TOKEN = env.get("HF_JOBS_TOKEN")
    if a.cmd == "jobs":  # monitor jobs on whichever account launches them (token never typed or shown)
        tok = JOBS_TOKEN or env["HF_TOKEN"]
        sub = a.jobs_args or ["ps"]
        if sub == ["whoami"]:
            raise SystemExit(subprocess.run(["hf", "auth", "whoami"], env=dict(os.environ, HF_TOKEN=tok)).returncode)
        raise SystemExit(subprocess.run(["hf", "jobs", *sub], env=dict(os.environ, HF_TOKEN=tok)).returncode)
    need = (["HF_TOKEN"] if a.cmd in ("sft", "sft-check") else
            ["HF_TOKEN", "WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID"] if a.cmd == "wc"
            else ["HF_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"] + (["OPENROUTER_API_KEY"] if a.cmd == "check" else []))
    miss = [k for k in need if k not in env]
    if miss:
        raise SystemExit(f"missing in .env: {miss}")
    _stage()
    if JOBS_TOKEN:
        print("TWO-TOKEN MODE: jobs launch and bill on the HF_JOBS_TOKEN account; all inputs/outputs stay on yours")
        _upload_pkg(env["HF_TOKEN"], a.submit)
    print("mode:", "SUBMIT" if a.submit else "DRY RUN (add --submit to launch)")
    if a.cmd == "check":
        cmd_check(env, a.submit, a.config, a.validate_only)
    elif a.cmd == "wc":
        cmd_wc(env, a.submit, [f for f in a.wc_files.split(",") if f], a.wc_limit, a.wc_create)
    elif a.cmd in ("sft", "sft-check"):
        cmd_sft(env, a.submit, a.rows, a.cmd == "sft-check", a.hours, a.tag, push=a.push)
    elif a.cmd == "eval":
        adapters = [] if a.base_only else (a.adapter or ["run1=/outputs/adapters/run1"])
        cmd_eval(env, a.submit, adapters, a.seeds, a.label, not a.no_base,
                 [e.strip() for e in a.base_efforts.split(",") if e.strip()], a.effort,
                 [None if c.strip() in ("none", "0") else int(c) for c in a.base_caps.split(",") if c.strip()] or None,
                 dataset=a.dataset, hours=a.hours, adapter_cap=a.adapter_cap)
    else:
        cmd_gpu(a.cmd, env, a.submit, a.steps, a.lr, a.tag, a.config, a.thinking_cap, a.gate_at, a.resume_dir)


if __name__ == "__main__":
    main()
