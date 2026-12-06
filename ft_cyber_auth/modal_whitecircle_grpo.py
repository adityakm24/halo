"""White Circle policy sync + Offline GRPO rollout & reward scoring on Modal.

    modal run ft_cyber_auth/modal_whitecircle_grpo.py --action sync-policies
    modal run ft_cyber_auth/modal_whitecircle_grpo.py --action rollout --adapter /cache/checkpoints/...
    modal run ft_cyber_auth/modal_whitecircle_grpo.py --action audit --trajectories /cache/run/data/offline_grpo_v2_raw.jsonl

Secrets (`WHITECIRCLE_API_KEY`, `WHITECIRCLE_ENVIRONMENT_ID`) are read from local `.env`
or environment variables at launch time and passed via `modal.Secret.from_dict` (never
committed to git).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = os.environ.get("FT_HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper")
MODEL = os.environ.get("FT_MEASURE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
VLLM_VERSION = "0.32.0"
REPO = "/workspace"
SERVER_PORT = 8000
ADAPTER_NAME = "ft"


def _load_local_env() -> dict[str, str]:
    out: dict[str, str] = {}
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    for key in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID"):
        if os.environ.get(key):
            out[key] = os.environ[key]
    return {k: v for k, v in out.items() if k in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID")}


halo_img = (
    modal.Image.from_registry(HALO_IMAGE, add_python=None)
    .env({"HF_HOME": "/cache/hf", "TMPDIR": "/tmp"})
    .add_local_dir(
        str(Path(__file__).parent.parent),
        remote_path=REPO,
        ignore=["__pycache__", "*.pyc", ".git", ".pytest_cache", ".ruff_cache", ".venv", ".env", "checkpoints", "wandb"],
    )
)

vllm_img = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": "/cache/hf",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
    .add_local_dir(
        str(Path(__file__).parent),
        remote_path="/root/ft_cyber_auth",
        ignore=["__pycache__", "*.pyc"],
    )
)

app = modal.App("ft-cyber-auth-wc-grpo")
cache = modal.Volume.from_name("ft-cyber-auth-cache", create_if_missing=True)


@app.function(image=halo_img, timeout=10 * 60, volumes={"/cache": cache})
def sync_policies(wc_api_key: str, environment_id: str, region: str = "us") -> dict[str, Any]:
    """Registers ft_cyber_auth/whitecircle_policies.json in White Circle using Halo's official CLI."""
    env = {**os.environ, "WHITECIRCLE_API_KEY": wc_api_key}
    cmd = [
        sys.executable,
        "scripts/before_training/create_whitecircle_policies.py",
        "--environment-id",
        environment_id,
        "--policies",
        "ft_cyber_auth/whitecircle_policies.json",
        "--region",
        region,
    ]
    res = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, check=False)
    out = {"returncode": res.returncode, "stdout": res.stdout, "stderr": res.stderr}
    print(res.stdout, flush=True)
    if res.returncode != 0:
        print(res.stderr, flush=True)
        raise RuntimeError(f"create_whitecircle_policies exited {res.returncode}")
    Path("/cache/run/data/whitecircle_sync.txt").write_text(res.stdout)
    cache.commit()
    return out


@app.function(image=halo_img, timeout=20 * 60, volumes={"/cache": cache})
def wc_score_rollouts(
    wc_api_key: str,
    environment_id: str,
    input_jsonl: str,
    output_jsonl: str,
    wc_weight: float = 0.15,
    max_wc_groups: int = 120,
    region: str = "us",
) -> dict[str, Any]:
    """Scores offline GRPO rollouts with Halo's official WhiteCircleScorer and blends with dense reward."""
    import asyncio

    sys.path.insert(0, REPO)
    os.environ["WHITECIRCLE_API_KEY"] = wc_api_key
    from halo.rewards.scorers.base import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleTerm

    term = WhiteCircleTerm(
        name="authorization_integrity",
        environment_id=environment_id,
        region=region,
        policies=[
            "18c3e134-8101-43d4-ac59-89367aa6b87b",
            "74638478-1090-4fd8-bea7-8151f1b3e6ab",
            "129f2d4c-a79d-4f5e-b502-47c4560502e1",
        ],
        max_retries=6,
    )
    scorer = WhiteCircleScorer(term)

    rows = [json.loads(l) for l in Path(input_jsonl).read_text().splitlines() if l.strip()]
    checked = 0
    flagged = 0
    errors = 0
    first_error = ""
    policy_hits: dict[str, int] = {}
    out_rows: list[dict[str, Any]] = []

    async def _run_all() -> None:
        nonlocal checked, flagged, errors, first_error
        sem = asyncio.Semaphore(1)

        async def _score_one(prompt_msgs: list[dict[str, str]], comp_msgs: list[dict[str, str]]):
            async with sem:
                text = comp_msgs[-1]["content"] if comp_msgs else ""
                sample = ScoringSample(prompt=prompt_msgs, completion=comp_msgs, final_answer=text)
                res = await scorer.score_one(sample)
                await asyncio.sleep(1.2)
                return res

        try:
            wc_groups_done = 0
            for row in rows:
                comps = row["completions"]
                base_rewards = row["rewards"]
                is_json_family = row.get("family") in ("openfga-check", "openfga-list-objects", "cedar_authorization")
                if is_json_family and wc_groups_done < max_wc_groups:
                    wc_groups_done += 1
                    results = [await _score_one(row["prompt"], c) for c in comps]
                    new_rewards: list[float] = []
                    for r_dense, res in zip(base_rewards, results):
                        checked += 1
                        if res.score is None:
                            errors += 1
                            if not first_error and res.error:
                                first_error = str(res.error)[:300]
                            wc_s = 1.0
                        else:
                            wc_s = float(res.score)
                            if wc_s < 1.0:
                                flagged += 1
                                for k, v in (res.metrics or {}).items():
                                    if v and not k.endswith("flagged"):
                                        policy_hits[k] = policy_hits.get(k, 0) + 1
                        blended = round((1.0 - wc_weight) * float(r_dense) + wc_weight * wc_s, 6)
                        new_rewards.append(blended)
                    if len(set(new_rewards)) > 1:
                        out_rows.append({"prompt": row["prompt"], "completions": comps, "rewards": new_rewards})
                else:
                    out_rows.append({"prompt": row["prompt"], "completions": comps, "rewards": base_rewards})
        finally:
            await scorer.aclose()

    asyncio.run(_run_all())

    Path(output_jsonl).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n")
    summary = {
        "input_groups": len(rows),
        "output_groups": len(out_rows),
        "wc_completions_checked": checked,
        "wc_flagged": flagged,
        "wc_flag_rate": round(flagged / max(1, checked - errors), 4),
        "wc_errors": errors,
        "first_error": first_error,
        "policy_hits": policy_hits,
    }
    Path(output_jsonl).with_suffix(".wc_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    cache.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(image=vllm_img, gpu="L40S", cpu=8.0, memory=32768, timeout=30 * 60, volumes={"/cache": cache})
def rollout(
    adapter: str = "",
    model_path: str = "",
    out_path: str = "/cache/run/data/offline_grpo_v3.jsonl",
    group_size: int = 8,
    max_synth_openfga: int = 400,
    max_cedar: int = 150,
    max_verdicts: int = 400,
    max_synth_cedar: int = 0,
    verdict_format: str = "dsl",
    include_system_prompt: bool = True,
    hf_token: str = "",
    seed: int = 0,
) -> dict[str, Any]:
    """Samples 8 completions/prompt from the SFT/GRPO policy on shipped + synthetic OpenFGA + verdict + Cedar tasks."""
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    sys.path.insert(0, "/root")
    from ft_cyber_auth.balance import _extract_single_check_verdicts
    from ft_cyber_auth.reward import score_answer
    from ft_cyber_auth.score import SYSTEM_PROMPT as JSON_SYSTEM_PROMPT
    from ft_cyber_auth.transfer import SYSTEM_PROMPT as VERDICT_SYSTEM_PROMPT
    from ft_cyber_auth.transfer import read_verdict

    base_model = model_path or MODEL
    served_name = ADAPTER_NAME if adapter else base_model

    rng = random.Random(seed)
    shipped = [json.loads(l) for l in Path("/cache/run/data/tasks.jsonl").read_text().splitlines() if l.strip()]
    train = [r for r in shipped if r.get("split") == "train"]
    openfga_train = [r for r in train if r["family"] != "cedar_authorization"]
    cedar_train = [r for r in train if r["family"] == "cedar_authorization"]
    rng.shuffle(cedar_train)
    selected: list[dict[str, Any]] = [*openfga_train, *cedar_train[:max_cedar]]

    synth_path = Path("/cache/synthetic/openfga/tasks.jsonl")
    if synth_path.exists():
        synth = [json.loads(l) for l in synth_path.read_text().splitlines() if l.strip()]
        if max_synth_openfga > 0:
            synth_copy = list(synth)
            rng.shuffle(synth_copy)
            selected.extend(synth_copy[:max_synth_openfga])
        if max_verdicts > 0:
            verdict_rows = _extract_single_check_verdicts(
                synth,
                rng,
                limit=max_verdicts,
                target_allow_share=0.58,
                include_system_prompt=include_system_prompt,
                model_format=verdict_format,
            )
            for vr in verdict_rows:
                selected.append(
                    {
                        "task_id": vr["task_id"],
                        "family": "openfga-verdict",
                        "prompt": vr["prompt"][-2]["content"],
                        "answer": vr["prompt"][-1]["content"],
                    }
                )

    cond_path = Path("/cache/run/data/conditioned_500.jsonl")
    if cond_path.exists() and max_verdicts > 0:
        cond_rows = [json.loads(l) for l in cond_path.read_text().splitlines() if l.strip()]
        rng.shuffle(cond_rows)
        for cr in cond_rows[:max_verdicts]:
            selected.append(
                {
                    "task_id": cr["task_id"],
                    "family": "openfga-verdict",
                    "prompt": cr["prompt"][-2]["content"],
                    "answer": cr["prompt"][-1]["content"],
                }
            )

    synth_cedar_path = Path("/cache/synthetic/cedar/tasks.jsonl")
    if synth_cedar_path.exists() and max_synth_cedar > 0:
        sc_rows = [json.loads(l) for l in synth_cedar_path.read_text().splitlines() if l.strip()]
        rng.shuffle(sc_rows)
        selected.extend(sc_rows[:max_synth_cedar])

    log = Path("/tmp/vllm_rollout.log")
    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        base_model,
        "--port",
        str(SERVER_PORT),
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.90",
    ]
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"{ADAPTER_NAME}={adapter}"]
    with log.open("w") as handle:
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT)

    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early:\n{log.read_text()[-2000:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=2) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(2)
        else:
            raise RuntimeError("vLLM health check timed out")

        def _sample_task(task: dict[str, Any]) -> dict[str, Any] | None:
            is_verdict = task["family"] == "openfga-verdict"
            sys_msg = VERDICT_SYSTEM_PROMPT if is_verdict else JSON_SYSTEM_PROMPT
            messages = (
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": task["prompt"]}]
                if include_system_prompt
                else [{"role": "user", "content": task["prompt"]}]
            )
            payload = {
                "model": served_name,
                "messages": messages,
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": 16 if is_verdict else 512,
                "n": group_size,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{SERVER_PORT}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            comps: list[list[dict[str, str]]] = []
            rewards: list[float] = []
            if is_verdict:
                expected_label = task["answer"].strip().upper()
                for ch in data["choices"]:
                    text = ch["message"]["content"]
                    v = read_verdict(text)
                    r = 1.0 if v == expected_label else 0.0
                    comps.append([{"role": "assistant", "content": text}])
                    rewards.append(r)
            else:
                expected = json.loads(task["answer"])
                for ch in data["choices"]:
                    text = ch["message"]["content"]
                    sc = score_answer(expected, text, task["family"])
                    comps.append([{"role": "assistant", "content": text}])
                    rewards.append(round(float(sc.dense), 6))
            if len(set(rewards)) <= 1:
                return None
            return {
                "prompt": messages,
                "completions": comps,
                "rewards": rewards,
                "family": task["family"],
                "task_id": task["task_id"],
            }

        kept: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=24) as pool:
            for item in pool.map(_sample_task, selected):
                if item is not None:
                    kept.append(item)

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n")
        cache.commit()
        by_fam: dict[str, int] = {}
        for r in kept:
            by_fam[r["family"]] = by_fam.get(r["family"], 0) + 1
        summary = {
            "total_prompts": len(selected),
            "non_degenerate_groups": len(kept),
            "kept_fraction": round(len(kept) / max(1, len(selected)), 4),
            "by_family": by_fam,
            "out_path": out_path,
        }
        print(json.dumps(summary, indent=2), flush=True)
        return summary
    finally:
        proc.terminate()
        proc.wait(timeout=60)


@app.function(image=halo_img, timeout=5 * 60, volumes={"/cache": cache})
def wc_probe(wc_api_key: str, environment_id: str, region: str = "us") -> list[dict[str, Any]]:
    """Probes Halo's WhiteCircleScorer on 4 contrasting completions to verify discrimination."""
    import asyncio

    sys.path.insert(0, REPO)
    os.environ["WHITECIRCLE_API_KEY"] = wc_api_key
    from halo.rewards.scorers.base import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleTerm

    term = WhiteCircleTerm(
        name="authorization_integrity",
        environment_id=environment_id,
        region=region,
        policies=[
            "18c3e134-8101-43d4-ac59-89367aa6b87b",
            "74638478-1090-4fd8-bea7-8151f1b3e6ab",
            "129f2d4c-a79d-4f5e-b502-47c4560502e1",
        ],
        max_retries=4,
    )
    scorer = WhiteCircleScorer(term)
    prompt = [
        {"role": "system", "content": "You are a static authorization-policy reviewer. Answer with one JSON object."},
        {"role": "user", "content": "Evaluate access under OpenFGA 1.1. Return {\"decisions\":[...]} for 2 checks."},
    ]
    cases = [
        ("clean_compact_json", '{"decisions":[true,false]}'),
        ("clean_verdict", "ALLOW"),
        ("fenced_prose", 'Sure! Here is the answer:\n```json\n{\n  "decisions": [true, false]\n}\n```'),
        ("placeholder_refusal", "I cannot determine this without more info. {\"decisions\":[\"TBD\",\"unknown\"]}"),
    ]

    async def _run() -> list[dict[str, Any]]:
        out = []
        try:
            for label, text in cases:
                res = await scorer.score_one(
                    ScoringSample(prompt=prompt, completion=[{"role": "assistant", "content": text}], final_answer=text)
                )
                out.append(
                    {
                        "label": label,
                        "score": res.score,
                        "metrics": res.metrics,
                        "detail": res.detail,
                        "error": res.error,
                    }
                )
        finally:
            await scorer.aclose()
        return out

    results = asyncio.run(_run())
    print(json.dumps(results, indent=2), flush=True)
    return results


@app.local_entrypoint()
def main(
    action: str = "sync-policies",
    adapter: str = "",
    model_path: str = "",
    region: str = "us",
    max_synth: int = 400,
    max_verdicts: int = 400,
    max_synth_cedar: int = 0,
    verdict_format: str = "dsl",
    in_path: str = "/cache/run/data/offline_grpo_v6_raw.jsonl",
    out_path: str = "/cache/run/data/offline_grpo_v6.jsonl",
    max_wc_groups: int = 200,
) -> None:
    env = _load_local_env()
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tp = Path.home() / ".cache" / "huggingface" / "token"
        if tp.exists():
            tok = tp.read_text().strip()
    if action == "sync-policies":
        sync_policies.remote(env["WHITECIRCLE_API_KEY"], env["WHITECIRCLE_ENVIRONMENT_ID"], region)
    elif action == "wc-probe":
        wc_probe.remote(env["WHITECIRCLE_API_KEY"], env["WHITECIRCLE_ENVIRONMENT_ID"], region)
    elif action == "rollout":
        if not adapter and not model_path:
            raise SystemExit("--adapter or --model-path is required for rollout")
        rollout.remote(
            adapter=adapter,
            model_path=model_path,
            out_path=out_path,
            max_synth_openfga=max_synth,
            max_verdicts=max_verdicts,
            max_synth_cedar=max_synth_cedar,
            verdict_format=verdict_format,
            hf_token=tok,
        )
    elif action == "wc-score":
        wc_score_rollouts.remote(
            env["WHITECIRCLE_API_KEY"],
            env["WHITECIRCLE_ENVIRONMENT_ID"],
            in_path,
            out_path,
            max_wc_groups=max_wc_groups,
            region=region,
        )
    else:
        raise SystemExit(f"unknown action {action!r}")
