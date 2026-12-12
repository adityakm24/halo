"""Runs the submission's own reproduce command from a clean clone of the public fork.

    modal run ft_cyber_auth/verify_reproduce.py --ref ft-cyber-auth

Checklist item 2 asks that the command work from a clean checkout. Running it against the working
tree proves nothing: the tree holds files that were never committed, and an import that resolves
here can fail for a judge. So this clones the fork at a ref, serves the model the manifest names,
and runs `bash ft_cyber_auth/reproduce.sh` with nothing of this machine on the path.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request

import modal

FORK = "https://github.com/adityakm24/halo.git"
MODEL = "/cache/models/soup-v24-s75-50-50"
PORT = 8000
READY_TIMEOUT = 900

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install("vllm==0.32.0", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)
app = modal.App("ft-cyber-auth-verify-reproduce")
cache = modal.Volume.from_name("ft-cyber-auth-cache", create_if_missing=True)


def _healthy(server: subprocess.Popen, log) -> float:
    started = time.monotonic()
    while time.monotonic() - started < READY_TIMEOUT:
        if server.poll() is not None:
            raise RuntimeError(f"vllm exited with {server.returncode}:\n{log.read_text()[-3000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=10) as r:
                if r.status == 200:
                    return round(time.monotonic() - started, 1)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(3)
    raise RuntimeError(f"vllm never became healthy:\n{log.read_text()[-3000:]}")


@app.function(image=image, gpu="L40S", timeout=45 * 60, volumes={"/cache": cache}, cpu=8.0, memory=32768)
def verify(ref: str) -> dict:
    """Clone, serve, run the participant's own command, report what it wrote."""
    from pathlib import Path

    work = Path("/root/clean")
    subprocess.run(["git", "clone", "--depth", "1", "--branch", ref, FORK, str(work)], check=True)
    head = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    log = Path("/cache/logs/verify-vllm.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        server = subprocess.Popen(
            [
                "vllm",
                "serve",
                MODEL,
                "--port",
                str(PORT),
                "--return-tokens-as-token-ids",
                # Matching the harness that produced the manifest's number. Greedy decoding is
                # deterministic within one serving configuration, not necessarily across two.
                "--max-model-len",
                "36864",
                "--gpu-memory-utilization",
                "0.90",
            ],
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    try:
        ready = _healthy(server, log)
        started = time.monotonic()
        finished = subprocess.run(
            ["bash", "ft_cyber_auth/reproduce.sh"],
            cwd=work,
            capture_output=True,
            text=True,
            env={
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": "/root",
                "HALO_EVAL_URL": f"http://127.0.0.1:{PORT}/v1",
                "HALO_EVAL_MODEL": MODEL,
                "HALO_FT_OUT": "/root/out",
            },
        )
        seconds = round(time.monotonic() - started, 1)
    finally:
        server.terminate()
        server.wait(timeout=60)

    scores = sorted(Path("/root/out").glob("score-*.json")) if Path("/root/out").exists() else []
    result = json.loads(scores[0].read_text()) if scores else {}
    pooled = (result.get("pooled") or {}).get("all") or {}
    return {
        "head": head,
        "ref": ref,
        "exit_code": finished.returncode,
        "server_ready_seconds": ready,
        "script_seconds": seconds,
        "wrote": [p.name for p in scores],
        "strict": pooled.get("strict"),
        "tail": (finished.stdout + finished.stderr)[-1500:],
    }


@app.local_entrypoint()
def main(ref: str = "ft-cyber-auth") -> None:
    print(json.dumps(verify.remote(ref), indent=2))
