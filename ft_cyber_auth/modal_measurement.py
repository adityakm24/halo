"""Runs the measurement on one Modal GPU: builds the dataset, serves a model, scores it.

    modal deploy ft_cyber_auth/modal_measurement.py      # once, for the live status URL
    modal run ft_cyber_auth/modal_measurement.py --phase base

Model and GPU are per-run inputs, so the same harness scores any checkpoint. Progress
and GPU samples go to a shared dict that a web endpoint serves while a run is live.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

MODEL = os.environ.get("FT_MEASURE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
GPU = os.environ.get("FT_MEASURE_GPU", "L40S")
VLLM_VERSION = "0.32.0"
SERVED_CONTEXT = 36864
GPU_MEMORY_UTILIZATION = 0.90
SERVER_PORT = 8000
SERVER_READY_TIMEOUT_SECONDS = 1800
SERVER_POLL_SECONDS = 5.0
#: vLLM serves a trained adapter beside its base; the name the scorer asks for.
ADAPTER_NAME = "ft"
#: 128, not 32: the v19 lineage trains r=128 adapters and vLLM refuses to load one above the cap.
MAX_LORA_RANK = 128
SAMPLE_SECONDS = 3.0
SAMPLE_HISTORY = 400
STATUS_KEY = "status"
#: The status endpoint is unauthenticated, so its label carries a random suffix: the numbers
#: it serves are this submission's, and the competition runs on private forks until judging.
STATUS_LABEL = os.environ.get("FT_STATUS_LABEL", "ft-cyber-auth-status-d56253fe741bb4c0")
GPU_QUERY = "utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"
ARCHIVE_URL = "https://huggingface.co/datasets/harness-hub/agent-tasks/resolve/main/bundles/cyber-authorization.tar.gz"
CATALOG_URL = "https://huggingface.co/datasets/harness-hub/UltraTerminal/resolve/main/data/cyber.jsonl"

# Accuracy at three token caps, three seeds each, at the scorer's own sampling defaults.
BASE_JOBS = [
    {"name": "heldout-8192", "split": "heldout", "max_tokens": 8192, "seeds": 3},
    {"name": "heldout-16384", "split": "heldout", "max_tokens": 16384, "seeds": 3},
    {"name": "heldout-32768", "split": "heldout", "max_tokens": 32768, "seeds": 3},
    {"name": "eval-8192", "split": "eval", "max_tokens": 8192, "seeds": 3},
    {"name": "cedar_probe-8192", "split": "cedar_probe", "max_tokens": 8192, "seeds": 3},
]
# What GRPO would see: the training config's temperature, token budget and group size.
SPREAD_JOBS = [
    {"name": "spread-cedar_probe", "split": "cedar_probe", "max_tokens": 2048, "seeds": 8, "temperature": 1.0},
    {"name": "spread-heldout", "split": "heldout", "max_tokens": 2048, "seeds": 8, "temperature": 1.0},
    {"name": "spread-eval", "split": "eval", "max_tokens": 2048, "seeds": 8, "temperature": 1.0},
]
# The control arm: the 113 Cedar tasks the dataset itself measured, at its own 8 attempts each.
CALIBRATION_JOBS = [
    {"name": "published-113", "split": "all", "max_tokens": 8192, "seeds": 8, "measured_only": True},
]
#: Caps spanning the Cedar answer length (about 90 tokens) up to well past what the model spends.
TOKEN_CAPS = (128, 192, 256, 384, 512, 1024)
# Where the tokens actually go: accuracy against a shrinking cap, which is the archetype's own axis.
BUDGET_JOBS = [
    *({"name": f"cedar-cap-{cap}", "split": "cedar_probe", "max_tokens": cap, "seeds": 3} for cap in TOKEN_CAPS),
    # OpenFGA already answers in nine tokens; a 16-token cap measures whether anything is left to cut.
    {"name": "openfga-cap-16", "split": "heldout", "max_tokens": 16, "seeds": 3},
    {"name": "openfga-cap-32", "split": "heldout", "max_tokens": 32, "seeds": 3},
]
# Which training tasks carry a gradient at all: the config's own group size, temperature and cap,
# over the whole training split. A task whose eight samples score alike is dropped before the run.
SCREEN_JOBS = [
    {"name": "screen-train", "split": "train", "max_tokens": 2048, "seeds": 8, "temperature": 1.0},
]
# A corpus nobody here wrote: same question, other people's examples, a one-word answer.
TRANSFER_JOBS = [
    {
        "name": "transfer-native",
        "split": "transfer",
        "scorer": "transfer",
        "track": "native",
        "max_tokens": 16,
        "seeds": 1,
        "temperature": 0.0,
    },
    {
        "name": "transfer-language",
        "split": "transfer",
        "scorer": "transfer",
        "track": "language",
        "max_tokens": 16,
        "seeds": 1,
        "temperature": 0.0,
    },
]
# Eight tasks, one seed, a short cap: proves the image, the server and the scorer for pennies.
SMOKE_JOBS = [{"name": "smoke", "split": "heldout", "max_tokens": 512, "seeds": 1, "limit": 8}]
PHASES = {
    "smoke": SMOKE_JOBS,
    "base": BASE_JOBS,
    "spread": SPREAD_JOBS,
    "budget": BUDGET_JOBS,
    "screen": SCREEN_JOBS,
    "trained": [*BASE_JOBS, *CALIBRATION_JOBS],
    "transfer": TRANSFER_JOBS,
    # A Cedar eval composed from scratch and labelled by the engine, so Cedar finally
    # has a held-out number: its tasks share no component with anything we trained on.
    "synthetic": [
        {
            "name": "synthetic-matched",
            "split": "synthetic_eval",
            "dataset": "/cache/synthetic/matched",
            "max_tokens": 8192,
            "seeds": 3,
        },
    ],
    # The pair whose training half shares no domain, and so no vocabulary, with its eval half:
    # the only set here that can be trained on and scored within.
    "disjoint": [
        {
            "name": "synthetic-disjoint",
            "split": "synthetic_eval",
            "dataset": "/cache/synthetic/disjoint",
            "max_tokens": 8192,
            "seeds": 3,
        },
    ],
    "disjoint_matched": [
        {
            "name": "synthetic-disjoint-matched",
            "split": "synthetic_eval",
            "dataset": "/cache/synthetic/disjoint-matched",
            "max_tokens": 8192,
            "seeds": 3,
        },
    ],
    # Reads the ALLOW-vs-BLOCK margin rather than the emitted label, so the ranking can be scored on
    # its own and a threshold fitted where it belongs instead of left at the model's default.
    # Keeps every sampled answer, so the tasks the model gets wrong can be read rather than counted.
    "failures": [
        {"name": "fail-heldout", "split": "heldout", "max_tokens": 8192, "seeds": 1, "trajectories": True},
        {"name": "fail-eval", "split": "eval", "max_tokens": 8192, "seeds": 1, "trajectories": True},
    ],
    # Scores a generated pool and keeps every answer, so the tasks this checkpoint gets wrong can be
    # mined as training signal rather than guessed at.
    # The judged metric samples at 0.7 on a task a parser and the engine solve 156/156, so its answer
    # is fully determined. Greedy decoding removes variance the task does not have.
    "greedy": [
        {"name": "greedy-heldout", "split": "heldout", "max_tokens": 8192, "seeds": 1, "temperature": 0.0},
        {"name": "greedy-eval", "split": "eval", "max_tokens": 8192, "seeds": 1, "temperature": 0.0},
        {"name": "greedy-cedar_probe", "split": "cedar_probe", "max_tokens": 8192, "seeds": 1, "temperature": 0.0},
    ],
    "mine": [
        {
            "name": "mine-pool",
            "split": "synthetic_train",
            "dataset": "/cache/synthetic/mine-pool",
            "max_tokens": 8192,
            "seeds": 1,
            "trajectories": True,
        },
    ],
    "margin": [
        {"name": "margin-native", "scorer": "calibrate", "track": "native", "max_tokens": 8, "seeds": 1},
        {"name": "margin-language", "scorer": "calibrate", "track": "language", "max_tokens": 8, "seeds": 1},
    ],
    # Reasoning over the trained layout, single greedy pass and then a self-consistency vote.
    "cot": [
        {"name": "cot-greedy", "scorer": "calibrate", "track": "native", "render": "cot", "max_tokens": 512, "seeds": 1},
        {
            "name": "cot-greedy-language",
            "scorer": "calibrate",
            "track": "language",
            "render": "cot-corpus",
            "max_tokens": 512,
            "seeds": 1,
        },
    ],
    # Phani's result is CoT on the stock base model, which our SFT can no longer do. We own the same
    # base, so we can run his arm ourselves and keep it as a second, decorrelated opinion.
    "cot-base": [
        {
            "name": "base-cot-native",
            "scorer": "calibrate",
            "track": "native",
            "render": "cot-corpus",
            "max_tokens": 512,
            "seeds": 1,
        },
        {
            "name": "base-cot-language",
            "scorer": "calibrate",
            "track": "language",
            "render": "cot-corpus",
            "max_tokens": 512,
            "seeds": 1,
        },
    ],
    # A vote share is a real confidence where the first token's log-odds saturate: when ALLOW never
    # reaches the top-20, every such row carries the same margin and the threshold can only separate
    # "some mass" from "none".
    "vote": [
        {
            "name": "trained-vote5",
            "scorer": "calibrate",
            "track": "native",
            "render": "trained",
            "samples": 5,
            "max_tokens": 16,
            "seeds": 1,
        },
    ],
    "cot-vote": [
        {
            "name": "cot-vote5",
            "scorer": "calibrate",
            "track": "native",
            "render": "cot",
            "samples": 5,
            "max_tokens": 512,
            "seeds": 1,
        },
    ],
    # The same rows, asked in the layout and answer shape the model was actually trained on.
    "native-format": [
        {
            "name": "native-format",
            "scorer": "calibrate",
            "track": "native",
            "render": "trained",
            "max_tokens": 16,
            "seeds": 1,
        },
    ],
    "calibration": CALIBRATION_JOBS,
    "gauntlet": [{"name": "gauntlet-40", "split": "gauntlet", "scorer": "gauntlet_check", "max_tokens": 256, "seeds": 1}],
    "eval_full": [
        {"name": "heldout-8192", "split": "heldout", "max_tokens": 8192, "seeds": 3},
        {"name": "eval-8192", "split": "eval", "max_tokens": 8192, "seeds": 3},
        {"name": "cedar_probe-8192", "split": "cedar_probe", "max_tokens": 8192, "seeds": 3},
        {
            "name": "synthetic-matched",
            "split": "synthetic_eval",
            "dataset": "/cache/synthetic/matched",
            "max_tokens": 8192,
            "seeds": 3,
        },
        {
            "name": "transfer-native",
            "split": "transfer",
            "scorer": "transfer",
            "track": "native",
            "max_tokens": 16,
            "seeds": 1,
            "temperature": 0.0,
        },
        {
            "name": "transfer-language",
            "split": "transfer",
            "scorer": "transfer",
            "track": "language",
            "max_tokens": 16,
            "seeds": 1,
            "temperature": 0.0,
        },
        {"name": "gauntlet-40", "split": "gauntlet", "scorer": "gauntlet_check", "max_tokens": 256, "seeds": 1},
    ],
    "all": [*BASE_JOBS, *SPREAD_JOBS],
}
SCORER_FLAGS = ("temperature", "limit", "family", "measured_only", "track")
#: The transfer corpus, downloaded beside the bundle and scored by its own module.
TRANSFER_DATA = "/cache/transfer/authorizationpairs.jsonl"
#: The same corpus carrying its published development/test split, so a threshold can be fitted on
#: one half and read on the other instead of on the rows it was chosen from.
SPLIT_TRANSFER_DATA = "/cache/transfer/authorizationpairs_split.jsonl"

serving = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": "/cache/hf",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            # FlashInfer cannot JIT here (no nvcc, no ninja, no cubin wheel), and vLLM
            # otherwise picks it for top-p/top-k and dies in sampler warm-up.
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
    .add_local_dir(
        str(Path(__file__).parent),
        remote_path="/root/ft_cyber_auth",
        ignore=["__pycache__", "*.pyc"],
    )
)
reporting = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]==0.115.12")
app = modal.App("ft-cyber-auth-measurement")
cache = modal.Volume.from_name("ft-cyber-auth-cache", create_if_missing=True)
archive = modal.Volume.from_name("ft-cyber-auth-results", create_if_missing=True)
progress = modal.Dict.from_name("ft-cyber-auth-progress", create_if_missing=True)


def _gpu_sample() -> dict:
    """One nvidia-smi reading, or the reason it could not be taken."""
    probe = subprocess.run(
        ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        return {"error": probe.stderr.strip()[:200]}
    fields = [field.strip() for field in probe.stdout.strip().splitlines()[0].split(",")]
    names = ("utilization_percent", "memory_used_mib", "memory_total_mib", "power_watts", "temperature_c")
    reading: dict = {}
    for name, field in zip(names, fields, strict=False):
        try:
            reading[name] = float(field)
        except ValueError:
            reading[name] = None
    return reading


def _gpu_name() -> str:
    """The device nvidia-smi reports, which is the only account of the hardware worth recording."""
    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.stdout.strip() or probe.stderr.strip()[:200]


def _host_facts(model: str, gpu: str) -> dict:
    """GPU, disk and memory as the container sees them, recorded beside the numbers."""
    usage = shutil.disk_usage("/cache")
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    return {
        "gpu_requested": gpu,
        "device": _gpu_name(),
        "model": model,
        "vllm_version": VLLM_VERSION,
        "gpu_sample": _gpu_sample(),
        "cache_free_gib": round(usage.free / 1024**3, 1),
        "host_mem": next((line for line in meminfo if line.startswith("MemAvailable")), "").strip(),
    }


class _Status:
    """The live record of one run: the stage it is in, what each job did, and the GPU trace."""

    def __init__(self, run_id: str, jobs: list[dict], facts: dict, model: str, gpu: str, slot: str) -> None:
        self.started = time.time()
        self.slot = slot
        self.state = {
            "run_id": run_id,
            "kind": "measurement",
            "model": model,
            "gpu": facts.get("device") or gpu,
            "host": facts,
            "stage": "starting",
            "started_at": self.started,
            "jobs": [
                {"name": job["name"], "split": job.get("split", job.get("track", "-")), "state": "pending"}
                for job in jobs
            ],
            "samples": [],
        }
        self._watched: Path | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample_until_stopped, daemon=True)

    def _publish(self) -> None:
        self.state["updated_at"] = time.time()
        self.state["elapsed_seconds"] = round(self.state["updated_at"] - self.started, 1)
        progress[self.slot] = self.state

    def _sample_until_stopped(self) -> None:
        while not self._stop.is_set():
            sample = {"at": time.time(), **_gpu_sample()}
            if self._watched and self._watched.exists():
                with contextlib.suppress(json.JSONDecodeError, OSError):
                    sample["requests"] = json.loads(self._watched.read_text())
            self.state["samples"] = [*self.state["samples"][-(SAMPLE_HISTORY - 1) :], sample]
            self._publish()
            self._stop.wait(SAMPLE_SECONDS)

    def start(self) -> None:
        self._publish()
        self._thread.start()

    def stop(self, stage: str) -> None:
        self.state["stage"] = stage
        self._stop.set()
        self._thread.join(timeout=10)
        self._publish()

    def enter(self, stage: str) -> None:
        self.state["stage"] = stage
        self._publish()

    def watch_job(self, name: str, watched: Path) -> None:
        self._watched = watched
        self.state["stage"] = f"scoring {name}"
        for job in self.state["jobs"]:
            if job["name"] == name:
                job.update(state="running", started_at=time.time())
        self._publish()

    def finish_job(self, name: str, score: dict, seconds: float) -> None:
        self._watched = None
        pooled = score["pooled"]["all"]
        pooled = {"strict": pooled.get("accuracy", pooled.get("strict", 0.0)), **pooled}
        pooled.setdefault("dense", pooled.get("accuracy", 0.0))
        pooled.setdefault("truncated", 0.0)
        for job in self.state["jobs"]:
            if job["name"] == name:
                job.update(
                    state="done",
                    seconds=round(seconds, 1),
                    samples=score.get("samples", pooled.get("n", 0)),
                    strict=pooled["strict"],
                    dense=pooled["dense"],
                    mean_completion_tokens=pooled["mean_completion_tokens"],
                    truncated=pooled["truncated"],
                )
        self._publish()


def _download(url: str, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=600) as response, target.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def _build_dataset(out: Path) -> dict:
    """Downloads the published bundle, verifies it and writes tasks.jsonl; returns the report."""
    downloads = out / "download"
    _download(ARCHIVE_URL, downloads / "cyber-authorization.tar.gz")
    _download(CATALOG_URL, downloads / "cyber.jsonl")
    subprocess.run(
        [
            "python",
            "-m",
            "ft_cyber_auth.prepare",
            "--archive",
            str(downloads / "cyber-authorization.tar.gz"),
            "--catalog",
            str(downloads / "cyber.jsonl"),
            "--out",
            str(out / "data"),
            "--extract-to",
            str(out / "data" / "bundle"),
        ],
        cwd="/root",
        check=True,
    )
    return json.loads((out / "data" / "report.json").read_text())


def _server_failure(log: Path, reason: str) -> RuntimeError:
    """Prints the server's whole log — the root cause sits above its shutdown trace — and returns the error."""
    print(log.read_text(), flush=True)
    return RuntimeError(f"{reason}; the vllm log is printed above")


def _serve_model(log: Path, model: str, adapter: str = "") -> subprocess.Popen:
    """Serves the base model, and the adapter beside it when one is given."""
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "vllm",
        "serve",
        model,
        "--port",
        str(SERVER_PORT),
        "--return-tokens-as-token-ids",
        "--max-model-len",
        str(SERVED_CONTEXT),
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
    ]
    if adapter:
        command += [
            "--enable-lora",
            "--max-lora-rank",
            str(MAX_LORA_RANK),
            "--lora-modules",
            f"{ADAPTER_NAME}={adapter}",
        ]
    with log.open("w") as handle:
        return subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, cwd="/root")


def _wait_until_healthy(server: subprocess.Popen, log: Path) -> float:
    """Seconds the server took to answer /health; raises with the server's log if it never does."""
    deadline = time.monotonic() + SERVER_READY_TIMEOUT_SECONDS
    started = time.monotonic()
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise _server_failure(log, f"vllm exited with {server.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=10) as response:
                if response.status == 200:
                    return round(time.monotonic() - started, 1)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(SERVER_POLL_SECONDS)
    raise _server_failure(log, f"vllm did not become healthy in {SERVER_READY_TIMEOUT_SECONDS}s")


def _run_job(job: dict, out: Path, watched: Path, served: str) -> dict:
    """Scores one job with the module it names; returns that scorer's own result document."""
    result = out / "scores" / f"{job['name']}.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    if job.get("scorer") == "gauntlet_check":
        command = [
            "python",
            "-m",
            "ft_cyber_auth.gauntlet_check",
            "--base-url",
            f"http://127.0.0.1:{SERVER_PORT}/v1",
            "--model",
            served,
            "--out",
            str(result),
        ]
        subprocess.run(command, cwd="/root", check=True)
        raw = json.loads(result.read_text())
        overall = raw["scores"]["overall"]
        return {
            **raw,
            "samples": raw["n"],
            "pooled": {
                "all": {
                    "n": raw["n"],
                    "strict": overall,
                    "dense": overall,
                    "mean_completion_tokens": 0.0,
                    "truncated": 0.0,
                }
            },
        }
    if job.get("scorer") == "calibrate":
        command = [
            "python",
            "-m",
            "ft_cyber_auth.calibrate",
            "--data",
            SPLIT_TRANSFER_DATA,
            "--base_url",
            f"http://127.0.0.1:{SERVER_PORT}/v1",
            "--model",
            served,
            "--track",
            job.get("track", "native"),
            "--render",
            job.get("render", "corpus"),
            "--samples",
            str(job.get("samples", 1)),
            "--max_tokens",
            str(job["max_tokens"]),
            "--out",
            str(result),
        ]
        # check=True alone reports only the exit code, which says nothing about why a scorer died.
        finished = subprocess.run(command, cwd="/root", capture_output=True, text=True)
        if finished.returncode != 0:
            print(finished.stdout[-3000:], flush=True)
            print(finished.stderr[-4000:], flush=True)
            raise RuntimeError(f"calibrate exited with {finished.returncode}; its output is above")
        raw = json.loads(result.read_text())
        summary = raw["summary"]
        return {
            **raw,
            "samples": summary["n"],
            "pooled": {
                "all": {
                    "n": summary["n"],
                    "strict": summary.get("emitted_label_accuracy") or 0.0,
                    "dense": summary.get("auc") or 0.0,
                    "mean_completion_tokens": 0.0,
                    "truncated": 0.0,
                }
            },
        }
    if job.get("scorer") == "transfer" and not Path(TRANSFER_DATA).exists():
        _download(
            "https://huggingface.co/datasets/Egbertjing/authorizationpairs/resolve/main/dataset.jsonl",
            Path(TRANSFER_DATA),
        )
    source = (
        ["--data", TRANSFER_DATA]
        if job.get("scorer") == "transfer"
        else ["--dataset", job.get("dataset", str(out / "data")), "--split", job["split"]]
    )
    command = [
        "python",
        "-m",
        f"ft_cyber_auth.{job.get('scorer', 'score')}",
        *source,
        "--base_url",
        f"http://127.0.0.1:{SERVER_PORT}/v1",
        "--model",
        served,
        "--max_tokens",
        str(job["max_tokens"]),
        "--seeds",
        str(job["seeds"]),
        # A job naming a temperature was being ignored: the scorer kept its own 0.7 default, so the
        # spread jobs never ran at the 1.0 they ask for.
        *(["--temperature", str(job["temperature"])] if "temperature" in job else []),
        "--out",
        str(result),
        "--progress",
        str(watched),
        # /results, not the run directory under /cache: measure() commits the results volume, so a
        # trajectory written to the cache is discarded when the container stops.
        "--trajectories",
        f"/results/trajectories/{job['name']}.jsonl",
    ]
    for flag in SCORER_FLAGS:
        if flag not in job:
            continue
        if job[flag] is True:
            command.append(f"--{flag}")
        else:
            command += [f"--{flag}", str(job[flag])]
    subprocess.run(command, cwd="/root", check=True, stdout=subprocess.DEVNULL)
    return json.loads(result.read_text())


@app.function(
    image=serving,
    gpu=GPU,
    cpu=8.0,
    memory=32768,
    volumes={"/cache": cache, "/results": archive},
    # 45 minutes, not hours: the longest real pass was about 3. A cap sized for a runaway is a
    # cap that spends the whole budget on one.
    timeout=45 * 60,
)
def measure(
    jobs: list[dict], run_id: str, model: str, gpu: str, slot: str = STATUS_KEY, adapter: str = "", hf_token: str = ""
) -> dict:
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    out = Path("/cache/run" if slot == STATUS_KEY else f"/cache/run-{slot}")
    facts = _host_facts(model, gpu)
    print(json.dumps(facts, indent=2), flush=True)
    status = _Status(run_id, jobs, facts, model, gpu, slot)
    status.start()
    watched = out / "progress.json"

    try:
        status.enter("building the dataset")
        report = _build_dataset(out)
        status.enter("starting the server")
        log = out / "vllm.log"
        server = _serve_model(log, model, adapter)
        try:
            ready_seconds = _wait_until_healthy(server, log)
            status.state["server_ready_seconds"] = ready_seconds
            scores = {}
            for job in jobs:
                started = time.monotonic()
                status.watch_job(job["name"], watched)
                scores[job["name"]] = _run_job(job, out, watched, ADAPTER_NAME if adapter else model)
                seconds = time.monotonic() - started
                status.finish_job(job["name"], scores[job["name"]], seconds)
                print(f"{job['name']}: {round(seconds, 1)}s", flush=True)
        finally:
            server.terminate()
            server.wait(timeout=120)
    except BaseException as error:
        status.stop(f"failed: {type(error).__name__}")
        raise

    result = {
        "run_id": run_id,
        "model": model,
        "adapter": adapter,
        "host": facts,
        "server_ready_seconds": ready_seconds,
        "dataset_report": report,
        "scores": scores,
        "gpu_samples": status.state["samples"],
    }
    target = Path("/results") / f"{run_id}.json"
    target.write_text(json.dumps(result, indent=2))
    archive.commit()
    status.stop("done")
    return result


IDLE_STATUS = {"stage": "idle", "jobs": [], "samples": []}


@app.function(image=reporting, min_containers=0)
@modal.asgi_app(label=STATUS_LABEL)
def status():
    """Serves the live run record for a dashboard to poll. Read-only; no credentials pass through."""

    async def serve(scope, receive, send) -> None:
        body = json.dumps(progress.get(STATUS_KEY) or IDLE_STATUS).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"access-control-allow-origin", b"*"),
                    (b"cache-control", b"no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    return serve


@app.local_entrypoint()
def main(
    phase: str = "base", model: str = "", gpu: str = "", slot: str = "", adapter: str = "", out: str = ""
) -> None:
    if phase not in PHASES:
        raise SystemExit(f"--phase must be one of {sorted(PHASES)}")
    model, gpu = model or MODEL, gpu or GPU
    run_id = f"{phase}-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"{run_id}: {model}{' + ' + adapter if adapter else ''} on {gpu}", flush=True)
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.exists():
            tok = tok_path.read_text().strip()
    result = measure.with_options(gpu=gpu).remote(PHASES[phase], run_id, model, gpu, slot or STATUS_KEY, adapter, tok)
    destination = Path(out or os.environ.get("HALO_FT_OUT", "/tmp/ft_cyber_auth")) / f"{run_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2))
    for name, score in result["scores"].items():
        pooled = score["pooled"]["all"]
        strict = pooled.get("strict", pooled.get("accuracy", 0.0))
        dense = pooled.get("dense", strict)
        toks = pooled.get("mean_completion_tokens", 0.0)
        trunc = pooled.get("truncated", 0.0)
        print(f"{name:22s} strict={strict:.4f} dense={dense:.4f} tokens={toks:.0f} truncated={trunc:.3f}")
    print(f"wrote {destination}")
