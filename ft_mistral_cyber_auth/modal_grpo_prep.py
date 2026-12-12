"""Step 4 prep: merge r=128 ep3 LoRA SFT into Mistral-7B and generate on-policy G=8 offline GRPO rollouts.

    modal run modal_grpo_prep.py

Outputs on volume `mistral-cyber-auth`:
  - /vol/models/sft-r128-ep3-merged/                 (merged bf16 SFT model, also serves as frozen KL ref)
  - /vol/data/offline_grpo_mistral_r128.jsonl        (Halo offline GRPO JSONL: prompt, completions, rewards)
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
ADAPTER = "/vol/adapters/sft-v9-r128-3ep/checkpoint-330"
MERGED_DIR = "/vol/models/sft-r128-ep3-merged"
OUT_JSONL = "/vol/data/offline_grpo_mistral_r128.jsonl"

DATASET = "adityakm24/cyber-auth-halo-dataset"
REVISION = "3b353fe02f1226b7cadfc26961e055d5dd3ec29b"

app = modal.App("mistral-cyber-auth-grpo-prep")
volume = modal.Volume.from_name("mistral-cyber-auth", create_if_missing=True)

merge_image = (
    modal.Image.from_registry(os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0"))
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
)

rollout_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.8", "huggingface_hub>=0.26", "hf_transfer", "transformers")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    .add_local_dir(HERE / "upstream", "/root/upstream")
    .add_local_python_source("prompting")
)

SECRETS = [modal.Secret.from_name("hf-read")]


@app.function(image=merge_image, gpu="L40S", memory=65536, timeout=1800, volumes={"/vol": volume}, secrets=SECRETS)
def merge_sft(adapter_path: str = ADAPTER, out_dir: str = MERGED_DIR) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(out_dir)
    if (out / "config.json").exists() and list(out.glob("*.safetensors")):
        print(f"Merged model already exists at {out_dir}; skipping merge.", flush=True)
        return out_dir

    print(f"Loading base {MODEL} in bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    print(f"Loading LoRA adapter {adapter_path}...", flush=True)
    peft_model = PeftModel.from_pretrained(base, adapter_path)
    print("Merging and unloading LoRA weights...", flush=True)
    merged = peft_model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(out_dir)
    volume.commit()
    print(f"Saved merged bf16 model to {out_dir}", flush=True)
    return out_dir


def _parse_json(text: str):
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        t = "\n".join(lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:]).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    i, j = t.find("{"), t.rfind("}")
    if i != -1 and j > i:
        try:
            return json.loads(t[i : j + 1])
        except Exception:
            return None
    return None


def _f1(pred_set: set, exp_set: set) -> float:
    if not pred_set and not exp_set:
        return 1.0
    if not pred_set or not exp_set:
        return 0.0
    tp = len(pred_set & exp_set)
    return (2.0 * tp) / (len(pred_set) + len(exp_set))


def _dense_reward(family: str, exp_text: str, completion_text: str) -> float:
    if family in ("openfga-verdict", "openfga-verdict-conditioned", "cedar-verdict"):
        toks = completion_text.strip().upper().replace(".", " ").replace(":", " ").split()
        got = toks[0] if toks and toks[0] in ("ALLOW", "DENY") else None
        exp = exp_text.strip().upper()
        return 1.0 if got == exp else 0.0

    got = _parse_json(completion_text)
    if not isinstance(got, dict):
        return 0.0
    exp = json.loads(exp_text)

    if family == "cedar_authorization":
        er = exp.get("results")
        gr = got.get("results")
        if not isinstance(er, list) or not isinstance(gr, list) or len(gr) != len(er) or not er:
            return 0.0
        # Map by request id if present, otherwise positional
        gmap = {r.get("request"): r for r in gr if isinstance(r, dict) and "request" in r}
        scores = []
        err_mismatch = False
        for idx, e in enumerate(er):
            g = gmap.get(e.get("request")) if e.get("request") in gmap else (gr[idx] if isinstance(gr[idx], dict) else None)
            if not isinstance(g, dict):
                scores.append(0.0)
                continue
            dec_ok = 1.0 if g.get("decision") == e.get("decision") else 0.0
            edet = set(e.get("determining") or [])
            gdet = set(g.get("determining") or []) if isinstance(g.get("determining"), list) else set()
            det_f1 = _f1(gdet, edet)
            eerr = set(e.get("errors") or [])
            gerr = set(g.get("errors") or []) if isinstance(g.get("errors"), list) else set()
            if eerr != gerr:
                err_mismatch = True
            scores.append(0.70 * dec_ok + 0.30 * det_f1)
        r = sum(scores) / len(scores)
        return round(r * (0.85 if err_mismatch else 1.0), 6)

    if family == "openfga-check":
        ed = exp.get("decisions")
        gd = got.get("decisions")
        if not isinstance(ed, list) or not isinstance(gd, list) or not ed:
            return 0.0
        acc = sum(i < len(gd) and gd[i] is e for i, e in enumerate(ed)) / len(ed)
        return round(acc * (1.0 if len(gd) == len(ed) else 0.85), 6)

    if family == "openfga-list-objects":
        eo = exp.get("objects")
        go = got.get("objects")
        if not isinstance(eo, list) or not isinstance(go, list):
            return 0.0
        if not all(isinstance(x, str) for x in go):
            return 0.0
        return round(_f1(set(go), set(eo)), 6)

    return 0.0


@app.function(image=rollout_image, gpu="L40S", memory=65536, timeout=3600, volumes={"/vol": volume}, secrets=SECRETS)
def rollout_grpo(
    model_path: str = MERGED_DIR,
    out_jsonl: str = OUT_JSONL,
    n_samples: int = 8,
    temperature: float = 1.0,
    top_p: float = 0.95,
    seed: int = 42,
) -> dict:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import prompting

    rng = random.Random(seed)

    # Build leakage guard set from ALL eval/test prompts
    shipped_path = hf_hub_download(DATASET, "shipped/tasks.jsonl", repo_type="dataset", revision=REVISION)
    synth_cedar_path = hf_hub_download(DATASET, "synthetic_cedar_matched/tasks.jsonl", repo_type="dataset", revision=REVISION)
    forbidden_prompts = set()
    for path in (shipped_path, synth_cedar_path):
        for line in open(path):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                forbidden_prompts.add(row["prompt"].strip())
    print(f"Leakage guard loaded: {len(forbidden_prompts)} forbidden eval/test prompts", flush=True)

    # Load sft_balanced_v9.jsonl (strictly training data) and build stratified rollout pool
    sft_path = hf_hub_download(DATASET, "train/sft_balanced_v9.jsonl", repo_type="dataset", revision=REVISION)
    sft_rows = [json.loads(l) for l in open(sft_path) if l.strip()]

    by_bucket: dict[str, list[dict]] = {}
    for r in sft_rows:
        msgs = r["prompt"]
        user_txt = msgs[-2]["content"].strip()
        if user_txt in forbidden_prompts:
            continue
        src = r.get("source", "unknown")
        by_bucket.setdefault(src, []).append(r)

    # Stratified cap per source: take ALL shipped + ALL synthetic_cedar_disjoint, plus stratified OpenFGA & verdicts
    caps = {
        "shipped": 1000,
        "synthetic_cedar_disjoint": 1000,
        "synthetic_openfga_wildcard_seed202": 350,
        "synthetic_openfga": 250,
        "synthetic_openfga_seed42": 150,
        "synthetic_openfga_short_check": 100,
        "synthetic_openfga_verdict_json": 200,
        "synthetic_openfga_conditioned": 150,
        "shipped_cedar_verdict": 150,
    }
    pool = []
    for src, items in sorted(by_bucket.items()):
        rng.shuffle(items)
        cap = caps.get(src, 150)
        chosen = items[:cap]
        pool.extend(chosen)
        print(f"  pool source={src}: took {len(chosen)}/{len(items)}", flush=True)
    print(f"Total rollout prompts: {len(pool)} (x {n_samples} = {len(pool)*n_samples} completions)", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path)
    folded_prompts = []
    token_prompts = []
    for r in pool:
        # r["prompt"] is [system, user, assistant]; fold [system, user] into single user message for Mistral
        prompt_msgs = prompting.fold(r["prompt"][:-1])
        folded_prompts.append(prompt_msgs)
        ids = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        token_prompts.append(TokensPrompt(prompt_token_ids=ids))

    # Split into structured JSON (max_tokens=1024) vs verdict (max_tokens=16) for speed
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        disable_log_stats=True,
    )

    sp_json = SamplingParams(n=n_samples, temperature=temperature, top_p=top_p, max_tokens=1024, seed=seed)
    sp_verd = SamplingParams(n=n_samples, temperature=temperature, top_p=top_p, max_tokens=16, seed=seed)

    json_idx = [i for i, r in enumerate(pool) if "verdict" not in r["family"]]
    verd_idx = [i for i, r in enumerate(pool) if "verdict" in r["family"]]

    outs_by_idx = {}
    if json_idx:
        print(f"Generating {len(json_idx)} structured JSON groups x {n_samples}...", flush=True)
        j_outs = llm.generate([token_prompts[i] for i in json_idx], sp_json, use_tqdm=True)
        for i, o in zip(json_idx, j_outs):
            outs_by_idx[i] = o
    if verd_idx:
        print(f"Generating {len(verd_idx)} verdict groups x {n_samples}...", flush=True)
        v_outs = llm.generate([token_prompts[i] for i in verd_idx], sp_verd, use_tqdm=True)
        for i, o in zip(verd_idx, v_outs):
            outs_by_idx[i] = o

    kept_rows = []
    dropped_all_1 = 0
    dropped_all_0 = 0
    dropped_flat = 0
    kept_by_family = Counter()
    kept_by_source = Counter()
    mean_spreads = []

    for i, r in enumerate(pool):
        fam = r["family"]
        exp_text = r["prompt"][-1]["content"]
        comps = [c.text.strip() for c in outs_by_idx[i].outputs]
        rewards = [_dense_reward(fam, exp_text, c) for c in comps]
        lo, hi = min(rewards), max(rewards)
        spread = hi - lo
        if spread < 0.05:
            if hi >= 0.999:
                dropped_all_1 += 1
            elif hi <= 0.001:
                dropped_all_0 += 1
            else:
                dropped_flat += 1
            continue
        kept_rows.append({
            "prompt": folded_prompts[i],
            "completions": [[{"role": "assistant", "content": c}] for c in comps],
            "rewards": rewards,
        })
        kept_by_family[fam] += 1
        kept_by_source[r.get("source", "unknown")] += 1
        mean_spreads.append(spread)

    rng.shuffle(kept_rows)
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for row in kept_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()

    stats = {
        "total_prompts": len(pool),
        "kept_groups": len(kept_rows),
        "dropped_all_1": dropped_all_1,
        "dropped_all_0": dropped_all_0,
        "dropped_flat": dropped_flat,
        "mean_reward_spread": round(sum(mean_spreads) / len(mean_spreads), 4) if mean_spreads else 0.0,
        "kept_by_family": dict(kept_by_family),
        "kept_by_source": dict(kept_by_source),
        "out_jsonl": out_jsonl,
    }
    print("GRPO rollout prep complete:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.local_entrypoint()
def main(skip_merge: bool = False):
    if not skip_merge:
        merge_sft.remote()
    stats = rollout_grpo.remote()
    print("\nFINAL STATS:", json.dumps(stats, indent=2))
