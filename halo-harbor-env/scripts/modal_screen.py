"""Difficulty screening of the base model, fully inside Modal (one GPU container).

What it does, in one container:
  1. starts vLLM serving Gemma 4 26B-A4B on 1x H200, with the SAME chat template, tool-call parser and
     reasoning parser Halo uses for training (so screening behaviour == rollout behaviour at step 0);
  2. runs scripts/run_agent.py against http://localhost:8000/v1 -- each attempt gets its own CPU Modal
     Sandbox built from the task's image (same as training);
  3. writes one JSON line per attempt to the Modal Volume and prints the all-pass / all-fail / mixed summary.

Why screen: GRPO learns only from tasks the model solves SOMETIMES (mixed). All-pass and all-fail tasks
give zero advantage and waste rollouts.

Usage (from the halo-harbor-env folder, `halo` venv active):

    modal run scripts/modal_screen.py --mode pilot     # 20 tasks x 2 attempts, ~45 min cap  (~$3-4)
    modal run scripts/modal_screen.py --mode full      # 174 tasks x 4 attempts, resumes the full file

Budget guards: the GPU function has a hard timeout, run_agent stops starting new attempts at a deadline,
and the full run resumes (already-valid attempts are never paid for twice). Weights are cached on a
Volume (`hf-cache`) so the second run skips the ~52 GB download.

Copy results back:
    modal volume get halo-harbor-data ut2/screening/gemma4_base_pilot.jsonl data/ut2/screening/gemma4_base_pilot.jsonl --force
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

PKG = Path(__file__).resolve().parents[1]  # halo-harbor-env
REMOTE = "/root/halo-harbor-env"
TEMPLATES = PKG.parent / "halo-private" / "jinja-templates"
DOTENV = PKG.parent / ".env"

MODEL = "google/gemma-4-26B-A4B-it"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # the rollout-server image Halo trains with
GPU = "H200"

MODES = {
    # name: (limit tasks, attempts, concurrency, agent deadline minutes, function timeout seconds)
    "pilot": (20, 2, 20, 35, 60 * 60),
    # k=3 (not 4) and 48-way concurrency: sized from the pilot (mean ~445 s/attempt) to fit the credit left
    "full": (None, 3, 48, 120, int(2.25 * 3600)),
}


def _dotenv() -> dict[str, str]:
    env: dict[str, str] = {}
    if DOTENV.is_file():
        for line in DOTENV.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.split(" #", 1)[0].strip().strip('"').strip("'")
            if v and not k.strip().startswith("MODAL_"):  # Modal tokens are for HF Jobs, not Modal containers
                env[k.strip()] = v
    return env


app = modal.App("halo-harbor-screen")
data_vol = modal.Volume.from_name("halo-harbor-data", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])  # the image's entrypoint is the vLLM server; we start it ourselves
    # The vLLM image only has `python3` (no `python`), so Modal's pip_install step fails. Install with
    # python3 directly, falling back through the usual pip setups (PEP 668, missing pip, uv-managed env).
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        "PKGS='requests truststore tomli modal'; "
        "python3 -m pip install $PKGS "
        "|| python3 -m pip install --break-system-packages $PKGS "
        "|| (python3 -m ensurepip && python3 -m pip install --break-system-packages $PKGS) "
        '|| uv pip install --python "$(command -v python3)" $PKGS',
        "python3 -c 'import vllm, modal, truststore; print(\"vllm\", vllm.__version__, \"modal\", modal.__version__)'",
    )
    .add_local_dir(TEMPLATES, "/jinja-templates")
    .add_local_dir(PKG, REMOTE, ignore=["data", "data/**", ".git", "**/__pycache__", ".pytest_cache", "*.egg-info"])
)


def _wait_health(proc: subprocess.Popen, timeout: float = 1800) -> None:
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {proc.returncode} (see log above)")
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            print(f"[screen] vLLM healthy after {time.time() - t0:.0f}s", flush=True)
            return
        except Exception:
            time.sleep(10)
    raise TimeoutError("vLLM did not become healthy in time")


def _periodic_commit(stop: threading.Event) -> None:
    while not stop.wait(120):
        try:
            data_vol.commit()
        except Exception as e:  # a failed commit must not kill the run
            print(f"[screen] volume commit failed: {e}", flush=True)


@app.function(
    image=image,
    gpu=GPU,
    volumes={f"{REMOTE}/data": data_vol, "/hf-cache": hf_vol},
    secrets=[modal.Secret.from_dict(_dotenv())],
    timeout=3 * 3600 + 900,
    cpu=8.0,
    memory=65536,
)
def screen(mode: str, dataset: str, out: str, reasoning_effort: str, dataset_text: str) -> int:
    import json

    limit, attempts, conc, deadline, fn_timeout = MODES[mode]
    # The dataset file is built on the laptop; write it onto the Volume so run_agent can read it.
    ds = Path(REMOTE) / dataset
    ds.parent.mkdir(parents=True, exist_ok=True)
    ds.write_text(dataset_text)
    (Path(REMOTE) / out).parent.mkdir(parents=True, exist_ok=True)
    # Reuse the pilot's attempts (same settings) so the full run does not pay for them again.
    pilot = Path(REMOTE) / "data/ut2/screening/gemma4_base_pilot.jsonl"
    if mode == "full" and pilot.is_file() and not (Path(REMOTE) / out).is_file():
        (Path(REMOTE) / out).write_text(pilot.read_text())
        print(f"[screen] seeded {out} with {sum(1 for _ in open(pilot))} pilot attempts", flush=True)
    # Pre-flight before paying for GPU warm-up: every task folder must be on the Volume.
    rows = [json.loads(l) for l in dataset_text.splitlines() if l.strip()][:limit]
    missing = [r["task_path"] for r in rows if not (Path(REMOTE) / "data/ut2" / r["task_path"] / "task.toml").is_file()]
    print(f"[screen] pre-flight: {len(rows)} tasks, {len(missing)} missing on the Volume", flush=True)
    if missing:
        print("[screen] missing e.g.:", missing[:5], flush=True)
        return 2
    hard_stop = time.time() + fn_timeout  # our own cap, below the Modal timeout
    env = dict(os.environ, PYTHONPATH=REMOTE, PYTHONUNBUFFERED="1", HF_HOME="/hf-cache")

    vllm_cmd = [
        "vllm", "serve", MODEL, "--port", "8000", "--served-model-name", MODEL,
        "--max-model-len", "65536", "--gpu-memory-utilization", "0.90", "--dtype", "auto",
        "--moe-backend", "triton", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
        "--reasoning-parser", "gemma4",
        "--chat-template", "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        "--max-num-seqs", str(max(conc, 16)),
    ]
    print("[screen] $", " ".join(vllm_cmd), flush=True)
    vllm = subprocess.Popen(vllm_cmd, env=env)
    stop = threading.Event()
    try:
        _wait_health(vllm)
        hf_vol.commit()  # keep the downloaded weights for the next run
        threading.Thread(target=_periodic_commit, args=(stop,), daemon=True).start()
        left_min = (hard_stop - time.time()) / 60 - 10  # leave 10 min for in-flight attempts to finish
        agent_cmd = [
            sys.executable, "-u", "scripts/run_agent.py",
            "--tasks-root", "data/ut2", "--dataset", dataset, "--out", out,
            "--base-url", "http://localhost:8000/v1", "--model", MODEL,
            "--profile", "generic", "--backend", "modal",
            "--attempts", str(attempts), "--concurrency", str(conc),
            "--max-turns", "30", "--max-tokens", "8192", "--episode-timeout", "1200",
            "--temperature", "1.0", "--reasoning-effort", reasoning_effort,
            "--deadline-min", f"{min(deadline, left_min):.0f}", "--resume",
        ]
        if limit:
            agent_cmd += ["--limit", str(limit)]
        print("[screen] $", " ".join(agent_cmd), flush=True)
        rc = subprocess.run(agent_cmd, cwd=REMOTE, env=env,
                            timeout=max(60, hard_stop - time.time())).returncode
        summ = [sys.executable, "scripts/screen_summary.py", out, "--min-valid", str(min(attempts, 3) if mode == "full" else 2)]
        if mode == "full":
            summ += ["--dataset", dataset, "--out-mixed", "data/ut2/halo/train_mixed.jsonl"]
        subprocess.run(summ, cwd=REMOTE, env=env)
        return rc
    finally:
        stop.set()
        vllm.terminate()
        try:
            vllm.wait(30)
        except Exception:
            vllm.kill()
        data_vol.commit()


@app.local_entrypoint()
def main(mode: str = "pilot", reasoning_effort: str = "medium",
         dataset: str = "data/ut2/halo/train_candidates.jsonl", out: str = "") -> None:
    if mode not in MODES:
        raise SystemExit(f"--mode must be one of {list(MODES)}")
    out = out or f"data/ut2/screening/gemma4_base_{mode}.jsonl"
    t0 = time.time()
    local_ds = PKG / dataset
    if not local_ds.is_file():
        raise SystemExit(f"dataset not found locally: {local_ds}")
    rc = screen.remote(mode, dataset, out, reasoning_effort, local_ds.read_text())
    rel = out.removeprefix("data/")
    print(f"\nexit code: {rc}   wall time: {(time.time() - t0) / 60:.1f} min")
    print(f"copy back:  mkdir -p {Path(out).parent} && modal volume get halo-harbor-data {rel} {out} --force")
