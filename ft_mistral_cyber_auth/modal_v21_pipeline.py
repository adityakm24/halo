"""Upgraded v21 pipeline prep on Modal (works on fresh halosas3 workspace with zero secrets needed):

  1. prep_sft_v21: downloads train/sft_v21.jsonl from adityakm24/cyber-auth-halo-dataset, folds system->user
     for Mistral-7B, verifies 0 prompt collisions against all eval/heldout/probe/unseen-Cedar splits, writes
     /vol/data/sft_v21.jsonl.
  2. merge_lora: merges any LoRA adapter (optionally scaled by alpha_override for Model Soup!) into a
     standalone bf16 model on /vol/models/<out_name>.
  3. rollout_grpo_hybrid: samples G=12 on-policy completions at T=1.0, top_p=0.95, scores with
     strict-anchored hybrid reward (w_strict * strict + (1 - w_strict) * dense) including FIXED ALLOW/BLOCK
     verdict grading, keeps top-4 + bottom-4 = 8 completions per non-degenerate group, writes Halo offline GRPO JSONL.

Usage:
    modal run modal_v21_pipeline.py::prep_sft
    modal run modal_v21_pipeline.py::merge --base mistralai/Mistral-7B-Instruct-v0.3 --adapter /vol/adapters/sft-v21-r128-3ep/checkpoint-330 --out /vol/models/sft-v21-r128-merged
    modal run modal_v21_pipeline.py::rollout --model /vol/models/sft-v21-r128-merged --out /vol/data/offline_grpo_v21_r1.jsonl --w-strict 0.65
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DATASET = "adityakm24/cyber-auth-halo-dataset"

app = modal.App("mistral-cyber-auth-v21-pipeline")
volume = modal.Volume.from_name("mistral-cyber-auth", create_if_missing=True)

halo_image = (
    modal.Image.from_registry(os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0"))
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("prompting")
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.8", "huggingface_hub[hf_transfer]>=0.26", "transformers")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    .add_local_dir(HERE / "upstream", "/root/upstream")
    .add_local_python_source("prompting")
)


def _sha256(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()


@app.function(image=halo_image, cpu=4.0, memory=16384, timeout=1800, volumes={"/vol": volume})
def prep_sft_v21(out_jsonl: str = "/vol/data/sft_v21.jsonl") -> dict:
    from huggingface_hub import hf_hub_download
    import prompting

    # Build strict zero-leakage eval/test prompt guard set
    shipped_p = hf_hub_download(DATASET, "shipped/tasks.jsonl", repo_type="dataset")
    synth_cedar_p = hf_hub_download(DATASET, "synthetic_cedar_matched/tasks.jsonl", repo_type="dataset")
    forbidden_hashes = set()
    for p in (shipped_p, synth_cedar_p):
        for line in open(p):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") != "train":
                forbidden_hashes.add(_sha256(r["prompt"]))

    sft_p = hf_hub_download(DATASET, "train/sft_v21.jsonl", repo_type="dataset")
    rows = [json.loads(l) for l in open(sft_p) if l.strip()]

    by_fam = Counter()
    by_src = Counter()
    collisions = 0
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(out_jsonl, "w") as out:
        for r in rows:
            msgs = r["prompt"]
            usr = msgs[-2]["content"]
            if _sha256(usr) in forbidden_hashes:
                collisions += 1
                continue
            folded = prompting.fold(msgs)
            out.write(json.dumps({"prompt": folded}, ensure_ascii=False) + "\n")
            by_fam[r.get("family", "unknown")] += 1
            by_src[r.get("source", "unknown")] += 1
            kept += 1
    volume.commit()
    stats = {
        "total_raw": len(rows),
        "kept": kept,
        "collisions_dropped": collisions,
        "forbidden_eval_prompts": len(forbidden_hashes),
        "by_family": dict(by_fam),
        "by_source": dict(by_src),
        "out_jsonl": out_jsonl,
    }
    print("Prepared sft_v21:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.function(image=halo_image, gpu="L40S", memory=65536, timeout=1800, volumes={"/vol": volume})
def merge_lora(
    base_model: str = MODEL,
    adapter_path: str = "",
    out_dir: str = "",
    alpha_override: float = 0.0,
    force: bool = False,
) -> str:
    import shutil
    import tempfile
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(out_dir)
    if not force and (out / "config.json").exists() and list(out.glob("*.safetensors")):
        print(f"Merged model already exists at {out_dir}; skipping.", flush=True)
        return out_dir

    use_adapter = adapter_path
    tmp_dir = None
    if alpha_override > 0.0:
        tmp_dir = tempfile.mkdtemp(prefix="scaled_lora_")
        dst = Path(tmp_dir) / "adapter"
        shutil.copytree(adapter_path, dst)
        cfg_p = dst / "adapter_config.json"
        cfg = json.loads(cfg_p.read_text())
        print(f"Overriding lora_alpha: {cfg.get('lora_alpha')} -> {alpha_override} (r={cfg.get('r')})", flush=True)
        cfg["lora_alpha"] = alpha_override
        cfg_p.write_text(json.dumps(cfg, indent=2) + "\n")
        use_adapter = str(dst)

    print(f"Loading base {base_model} in bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto")
    print(f"Merging adapter {use_adapter}...", flush=True)
    peft_model = PeftModel.from_pretrained(base, use_adapter)
    merged = peft_model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(out_dir)
    if tmp_dir:
        shutil.rmtree(tmp_dir, ignore_errors=True)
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


def _parse_verdict(text: str) -> str | None:
    m = re.search(r"\b(ALLOW|BLOCK|DENY)\b", text.strip().upper())
    if not m:
        return None
    tok = m.group(1)
    return "BLOCK" if tok == "DENY" else tok


def _hybrid_reward(family: str, exp_text: str, completion_text: str, grader: dict, w_strict: float = 0.65) -> float:
    if "verdict" in family:
        got_v = _parse_verdict(completion_text)
        exp_v = _parse_verdict(exp_text)
        return 1.0 if (got_v is not None and got_v == exp_v) else 0.0

    got = _parse_json(completion_text)
    if not isinstance(got, dict):
        return 0.0
    exp = json.loads(exp_text)

    try:
        strict = float(grader["reward"](exp, got))
    except Exception:
        strict = 0.0

    if family == "cedar_authorization":
        er = exp.get("results")
        gr = got.get("results")
        if not isinstance(er, list) or not isinstance(gr, list) or len(gr) != len(er) or not er:
            dense = 0.0
        else:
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
            dense = (sum(scores) / len(scores)) * (0.85 if err_mismatch else 1.0)
    elif family == "openfga-check":
        ed = exp.get("decisions")
        gd = got.get("decisions")
        if not isinstance(ed, list) or not isinstance(gd, list) or not ed:
            dense = 0.0
        else:
            acc = sum(i < len(gd) and gd[i] is e for i, e in enumerate(ed)) / len(ed)
            dense = acc * (1.0 if len(gd) == len(ed) else 0.85)
    elif family == "openfga-list-objects":
        eo = exp.get("objects")
        go = got.get("objects")
        if not isinstance(eo, list) or not isinstance(go, list) or not all(isinstance(x, str) for x in go):
            dense = 0.0
        else:
            dense = _f1(set(go), set(eo))
    else:
        dense = strict

    return round(w_strict * strict + (1.0 - w_strict) * dense, 6)


@app.function(image=vllm_image, gpu="L40S", memory=65536, timeout=3600, volumes={"/vol": volume})
def rollout_grpo_hybrid(
    model_path: str = "/vol/models/sft-v21-r128-merged",
    out_jsonl: str = "/vol/data/offline_grpo_v21_r1.jsonl",
    n_samples: int = 12,
    keep_k: int = 8,
    w_strict: float = 0.65,
    temperature: float = 1.0,
    top_p: float = 0.95,
    seed: int = 42,
    max_groups: int = 1000,
) -> dict:
    from runpy import run_path
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import prompting

    grader = run_path("/root/upstream/grading.py")
    rng = random.Random(seed)

    # Zero-leakage guard set
    shipped_p = hf_hub_download(DATASET, "shipped/tasks.jsonl", repo_type="dataset")
    synth_cedar_p = hf_hub_download(DATASET, "synthetic_cedar_matched/tasks.jsonl", repo_type="dataset")
    forbidden_hashes = set()
    for p in (shipped_p, synth_cedar_p):
        for line in open(p):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                forbidden_hashes.add(_sha256(row["prompt"]))

    sft_p = hf_hub_download(DATASET, "train/sft_v21.jsonl", repo_type="dataset")
    sft_rows = [json.loads(l) for l in open(sft_p) if l.strip()]

    by_bucket: dict[str, list[dict]] = {}
    for r in sft_rows:
        usr = r["prompt"][-2]["content"]
        if _sha256(usr) in forbidden_hashes:
            continue
        by_bucket.setdefault(r.get("source", "unknown"), []).append(r)

    # Stratified frontier pool: full OpenFGA + rich verdict pool (fixes AP-native deny bias!)
    # + focused Cedar pool (sft-v21-ep3 is already 91% on Cedar so 1,100 prompts yields plenty of frontier groups fast!)
    caps = {
        "shipped": 1000,
        "disallowed_openfga_505": 800,
        "synthetic_openfga_wildcard_seed202": 700,
        "synthetic_openfga": 500,
        "synthetic_openfga_seed42": 350,
        "synthetic_openfga_short_check": 300,
        "synthetic_openfga_verdict_json": 700,
        "synthetic_openfga_conditioned": 400,
        "shipped_cedar_verdict": 250,
        "cedar_s2029": 400,
        "cedar_s2030": 400,
        "synthetic_cedar_disjoint": 300,
    }
    pool = []
    for src, items in sorted(by_bucket.items()):
        rng.shuffle(items)
        cap = caps.get(src, 300)
        chosen = items[:cap]
        pool.extend(chosen)
        print(f"  pool source={src}: took {len(chosen)}/{len(items)}", flush=True)
    print(f"Total rollout prompts: {len(pool)} (x {n_samples} = {len(pool)*n_samples} completions, w_strict={w_strict})", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path)
    folded_prompts = []
    token_prompts = []
    for r in pool:
        prompt_msgs = prompting.fold(r["prompt"][:-1])
        folded_prompts.append(prompt_msgs)
        ids = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        token_prompts.append(TokensPrompt(prompt_token_ids=ids))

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
        for i, o in zip(json_idx, llm.generate([token_prompts[i] for i in json_idx], sp_json, use_tqdm=True)):
            outs_by_idx[i] = o
    if verd_idx:
        print(f"Generating {len(verd_idx)} verdict groups x {n_samples}...", flush=True)
        for i, o in zip(verd_idx, llm.generate([token_prompts[i] for i in verd_idx], sp_verd, use_tqdm=True)):
            outs_by_idx[i] = o

    kept_rows = []
    dropped_all_1 = dropped_all_0 = dropped_flat = 0
    kept_by_family = Counter()
    kept_by_source = Counter()
    spreads = []

    half = keep_k // 2
    for i, r in enumerate(pool):
        fam = r["family"]
        exp_text = r["prompt"][-1]["content"]
        pairs = []
        for c in outs_by_idx[i].outputs:
            txt = c.text.strip()
            rew = _hybrid_reward(fam, exp_text, txt, grader, w_strict=w_strict)
            pairs.append((rew, txt))
        rews = [p[0] for p in pairs]
        lo, hi = min(rews), max(rews)
        spread = hi - lo
        if spread < 0.05:
            if hi >= 0.999:
                dropped_all_1 += 1
            elif hi <= 0.001:
                dropped_all_0 += 1
            else:
                dropped_flat += 1
            continue
        # Keep top-(keep_k/2) + bottom-(keep_k/2) for maximum contrast (matches Aditya's G=12 -> keep 8!)
        pairs.sort(key=lambda x: x[0])
        selected = pairs[:half] + pairs[-half:] if len(pairs) >= keep_k else pairs
        rng.shuffle(selected)
        kept_rows.append({
            "prompt": folded_prompts[i],
            "completions": [[{"role": "assistant", "content": txt}] for _, txt in selected],
            "rewards": [rew for rew, _ in selected],
            "_meta_family": fam,
            "_meta_source": r.get("source", "unknown"),
        })
        spreads.append(spread)

    # Stratified family-balanced cap so no single family crowds out OpenFGA, Cedar, or Verdict
    by_fam: dict[str, list[dict]] = {}
    for row in kept_rows:
        by_fam.setdefault(row["_meta_family"], []).append(row)
    for items in by_fam.values():
        rng.shuffle(items)
    if max_groups > 0 and len(kept_rows) > max_groups:
        # Round-robin draw across families with priority for OpenFGA + Verdict + Cedar
        selected_rows = []
        fam_order = sorted(by_fam.keys())
        ptrs = {f: 0 for f in fam_order}
        while len(selected_rows) < max_groups:
            progressed = False
            for f in fam_order:
                if ptrs[f] < len(by_fam[f]) and len(selected_rows) < max_groups:
                    selected_rows.append(by_fam[f][ptrs[f]])
                    ptrs[f] += 1
                    progressed = True
            if not progressed:
                break
        kept_rows = selected_rows
    rng.shuffle(kept_rows)

    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for row in kept_rows:
            kept_by_family[row.pop("_meta_family")] += 1
            kept_by_source[row.pop("_meta_source")] += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()

    stats = {
        "total_prompts": len(pool),
        "kept_groups": len(kept_rows),
        "dropped_all_1": dropped_all_1,
        "dropped_all_0": dropped_all_0,
        "dropped_flat": dropped_flat,
        "mean_reward_spread": round(sum(spreads) / len(spreads), 4) if spreads else 0.0,
        "w_strict": w_strict,
        "n_samples": n_samples,
        "keep_k": keep_k,
        "kept_by_family": dict(kept_by_family),
        "kept_by_source": dict(kept_by_source),
        "out_jsonl": out_jsonl,
    }
    print("Hybrid GRPO rollout prep complete:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.function(image=vllm_image, gpu="L40S", memory=65536, timeout=3600, volumes={"/vol": volume})
def rollout_grpo_fga(
    model_path: str = "/vol/models/sft-v21-r128-merged",
    out_jsonl: str = "/vol/data/offline_grpo_v21_fga.jsonl",
    n_samples: int = 12,
    keep_k: int = 8,
    w_strict: float = 0.65,
    temp_fga: float = 1.25,
    temp_cedar: float = 1.0,
    seed: int = 44,
    cap_check: int = 260,
    cap_list: int = 200,
    cap_cedar: int = 150,
    max_disallowed: int = 35,
) -> dict:
    """OpenFGA-dominant (~75% OpenFGA / ~25% Cedar) strict-anchored frontier rollout generator."""
    from runpy import run_path
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import prompting

    grader = run_path("/root/upstream/grading.py")
    rng = random.Random(seed)

    # Zero-leakage guard set (all non-train shipped + synthetic_cedar_matched)
    shipped_p = hf_hub_download(DATASET, "shipped/tasks.jsonl", repo_type="dataset")
    synth_cedar_p = hf_hub_download(DATASET, "synthetic_cedar_matched/tasks.jsonl", repo_type="dataset")
    forbidden_hashes = set()
    for p in (shipped_p, synth_cedar_p):
        for line in open(p):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                forbidden_hashes.add(_sha256(row["prompt"]))

    sft_p = hf_hub_download(DATASET, "train/sft_v21.jsonl", repo_type="dataset")
    sft_rows = [json.loads(l) for l in open(sft_p) if l.strip()]

    by_bucket: dict[str, list[dict]] = {}
    seen_hashes = set()
    for r in sft_rows:
        usr = r["prompt"][-2]["content"]
        h = _sha256(usr)
        if h in forbidden_hashes:
            continue
        by_bucket.setdefault(r.get("source", "unknown"), []).append(r)

    # Pull extra OpenFGA tasks from synthetic_openfga/tasks.jsonl if not already in sft_v21
    synth_fga_p = hf_hub_download(DATASET, "synthetic_openfga/tasks.jsonl", repo_type="dataset")
    extra_fga = []
    # Grab canonical OpenFGA system prompt from sft_v21
    fga_sys = next((r["prompt"][0]["content"] for r in sft_rows if r.get("family") == "openfga-check"), "")
    for r in sft_rows:
        seen_hashes.add(_sha256(r["prompt"][-2]["content"]))
    for line in open(synth_fga_p):
        if not line.strip():
            continue
        t = json.loads(line)
        h = _sha256(t["prompt"])
        if h in forbidden_hashes or h in seen_hashes:
            continue
        seen_hashes.add(h)
        extra_fga.append({
            "family": t["family"],
            "source": "synthetic_openfga_tasks_extra",
            "prompt": [
                {"role": "system", "content": fga_sys},
                {"role": "user", "content": t["prompt"]},
                {"role": "assistant", "content": t["answer"]},
            ],
        })
    if extra_fga:
        by_bucket["synthetic_openfga_tasks_extra"] = extra_fga

    caps = {
        "shipped": 1000,
        "synthetic_openfga_wildcard_seed202": 1200,
        "synthetic_openfga": 1100,
        "synthetic_openfga_seed42": 800,
        "synthetic_openfga_short_check": 500,
        "synthetic_openfga_tasks_extra": 1200,
        "disallowed_openfga_505": 200,
        "cedar_s2029": 200,
        "cedar_s2030": 150,
        "synthetic_cedar_disjoint": 150,
    }
    pool = []
    for src, cap in caps.items():
        items = list(by_bucket.get(src, []))
        rng.shuffle(items)
        chosen = items[:cap]
        pool.extend(chosen)
        print(f"  fga-pool source={src}: took {len(chosen)}/{len(items)}", flush=True)
    print(f"Total FGA-dominant rollout prompts: {len(pool)} (x {n_samples}, T_fga={temp_fga}, T_ced={temp_cedar})", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path)
    folded_prompts = []
    token_prompts = []
    for r in pool:
        prompt_msgs = prompting.fold(r["prompt"][:-1])
        folded_prompts.append(prompt_msgs)
        ids = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        token_prompts.append(TokensPrompt(prompt_token_ids=ids))

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        disable_log_stats=True,
    )

    fga_idx = [i for i, r in enumerate(pool) if r["family"] in ("openfga-check", "openfga-list-objects")]
    ced_idx = [i for i, r in enumerate(pool) if r["family"] == "cedar_authorization"]

    sp_fga = SamplingParams(n=n_samples, temperature=temp_fga, top_p=0.98, max_tokens=256, seed=seed)
    sp_ced = SamplingParams(n=n_samples, temperature=temp_cedar, top_p=0.95, max_tokens=1024, seed=seed)

    outs_by_idx = {}
    if fga_idx:
        print(f"Generating {len(fga_idx)} OpenFGA groups x {n_samples} at T={temp_fga}...", flush=True)
        for i, o in zip(fga_idx, llm.generate([token_prompts[i] for i in fga_idx], sp_fga, use_tqdm=True)):
            outs_by_idx[i] = o
    if ced_idx:
        print(f"Generating {len(ced_idx)} Cedar groups x {n_samples} at T={temp_cedar}...", flush=True)
        for i, o in zip(ced_idx, llm.generate([token_prompts[i] for i in ced_idx], sp_ced, use_tqdm=True)):
            outs_by_idx[i] = o

    buckets: dict[str, list[dict]] = {"openfga-check": [], "openfga-list-objects": [], "cedar_authorization": []}
    disallowed_rows: list[dict] = []
    dropped_all_1 = dropped_all_0 = dropped_flat = 0
    half = keep_k // 2

    for i, r in enumerate(pool):
        if i not in outs_by_idx:
            continue
        fam = r["family"]
        src = r.get("source", "unknown")
        exp_text = r["prompt"][-1]["content"]
        pairs = []
        for c in outs_by_idx[i].outputs:
            txt = c.text.strip()
            rew = _hybrid_reward(fam, exp_text, txt, grader, w_strict=w_strict)
            pairs.append((rew, txt))
        rews = [p[0] for p in pairs]
        lo, hi = min(rews), max(rews)
        spread = hi - lo
        if spread < 0.05:
            if hi >= 0.999:
                dropped_all_1 += 1
            elif hi <= 0.001:
                dropped_all_0 += 1
            else:
                dropped_flat += 1
            continue
        pairs.sort(key=lambda x: x[0])
        selected = pairs[:half] + pairs[-half:] if len(pairs) >= keep_k else pairs
        rng.shuffle(selected)
        row = {
            "prompt": folded_prompts[i],
            "completions": [[{"role": "assistant", "content": txt}] for _, txt in selected],
            "rewards": [rew for rew, _ in selected],
            "_meta_family": fam,
            "_meta_source": src,
            "_spread": spread,
        }
        if src == "disallowed_openfga_505":
            disallowed_rows.append(row)
        elif fam in buckets:
            buckets[fam].append(row)

    for items in buckets.values():
        rng.shuffle(items)
    rng.shuffle(disallowed_rows)

    # Combine non-disallowed openfga-check + capped disallowed_openfga_505
    sel_disallowed = disallowed_rows[:max_disallowed]
    sel_check = buckets["openfga-check"][:max(0, cap_check - len(sel_disallowed))] + sel_disallowed
    sel_list = buckets["openfga-list-objects"][:cap_list]
    sel_cedar = buckets["cedar_authorization"][:cap_cedar]

    kept_rows = sel_check + sel_list + sel_cedar
    rng.shuffle(kept_rows)

    kept_by_family = Counter()
    kept_by_source = Counter()
    spreads = []
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for row in kept_rows:
            kept_by_family[row.pop("_meta_family")] += 1
            kept_by_source[row.pop("_meta_source")] += 1
            spreads.append(row.pop("_spread"))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()

    stats = {
        "total_prompts": len(pool),
        "raw_candidates": {k: len(v) for k, v in buckets.items()} | {"disallowed_openfga_505": len(disallowed_rows)},
        "kept_groups": len(kept_rows),
        "dropped_all_1": dropped_all_1,
        "dropped_all_0": dropped_all_0,
        "dropped_flat": dropped_flat,
        "mean_reward_spread": round(sum(spreads) / len(spreads), 4) if spreads else 0.0,
        "w_strict": w_strict,
        "kept_by_family": dict(kept_by_family),
        "kept_by_source": dict(kept_by_source),
        "out_jsonl": out_jsonl,
    }
    print("FGA-dominant hybrid GRPO rollout prep complete:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.function(image=halo_image, gpu="L40S", memory=65536, timeout=1800, volumes={"/vol": volume})
def soup_merge_loras(base_model: str, specs: list[tuple[str, float]], out_dir: str, force: bool = False) -> str:
    """Sequentially merge one or more LoRA adapters with custom scale factors (lambda) into a standalone bf16 model.
    Each (adapter_path, lam) applies lam * ΔW_adapter onto the running weights.
    """
    import shutil
    import tempfile
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    out_p = Path(out_dir)
    if (out_p / "config.json").exists() and not force:
        print(f"Merged soup already exists at {out_dir}; skipping (pass --force to rebuild).", flush=True)
        return out_dir

    print(f"Loading base {base_model} in bf16...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cpu")
    tok = AutoTokenizer.from_pretrained(base_model)

    for adapter_path, lam in specs:
        if abs(lam) < 1e-8:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "adapter"
            shutil.copytree(adapter_path, dst)
            cfg_p = dst / "adapter_config.json"
            cfg = json.loads(cfg_p.read_text())
            orig_alpha = float(cfg["lora_alpha"])
            cfg["lora_alpha"] = orig_alpha * float(lam)
            cfg_p.write_text(json.dumps(cfg, indent=2))
            print(f"Merging {adapter_path} with lambda={lam:.3f} (alpha {orig_alpha} -> {cfg['lora_alpha']:.3f})...", flush=True)
            model = PeftModel.from_pretrained(model, str(dst)).merge_and_unload()

    out_p.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(out_dir)
    volume.commit()
    print(f"Saved merged soup bf16 model to {out_dir}", flush=True)
    return out_dir


@app.function(image=halo_image, cpu=4.0, memory=16384, timeout=900, volumes={"/vol": volume})
def build_lora_soups(specs: list[dict]) -> list[str]:
    """Create exact LoRA soup adapters on /vol/adapters/soups/ without touching base weights.
    Each spec: {"out": "/vol/adapters/soups/...", "terms": [(adapter_path, lam), ...]}.
    For 1 term: copies adapter and scales lora_alpha *= lam.
    For 2 terms of rank r each: concatenates [A1; A2] and [s1*B1, s2*B2] with r_out=2r, alpha_out=2r (exact!).
    """
    import shutil
    import torch
    from safetensors.torch import load_file, save_file

    created = []
    for sp in specs:
        out_p = Path(sp["out"])
        terms = [(p, float(l)) for p, l in sp["terms"] if abs(float(l)) > 1e-8]
        if out_p.exists():
            shutil.rmtree(out_p)
        out_p.mkdir(parents=True, exist_ok=True)

        if len(terms) == 1:
            src_p, lam = Path(terms[0][0]), terms[0][1]
            shutil.copytree(src_p, out_p, dirs_exist_ok=True)
            cfg_p = out_p / "adapter_config.json"
            cfg = json.loads(cfg_p.read_text())
            if lam < 0:
                sd = load_file(str(out_p / "adapter_model.safetensors"))
                sd = {k: (-v if ".lora_B." in k else v) for k, v in sd.items()}
                save_file(sd, str(out_p / "adapter_model.safetensors"))
            cfg["lora_alpha"] = float(cfg["lora_alpha"]) * abs(lam)
            cfg_p.write_text(json.dumps(cfg, indent=2))
        else:
            # Exact concatenation of multiple LoRA adapters onto rank = sum(r_i), lora_alpha = sum(r_i)
            cfgs = [json.loads((Path(p) / "adapter_config.json").read_text()) for p, _ in terms]
            sds = [load_file(str(Path(p) / "adapter_model.safetensors")) for p, _ in terms]
            scales = [lam * float(c["lora_alpha"]) / float(c["r"]) for (_, lam), c in zip(terms, cfgs)]
            total_r = sum(int(c["r"]) for c in cfgs)
            merged_sd = {}
            for k in sds[0].keys():
                if ".lora_A." in k:
                    merged_sd[k] = torch.cat([sd[k] for sd in sds], dim=0).contiguous()
                elif ".lora_B." in k:
                    merged_sd[k] = torch.cat([sd[k].float().mul(sc).to(sd[k].dtype) for sd, sc in zip(sds, scales)], dim=1).contiguous()
                else:
                    merged_sd[k] = sds[0][k]
            save_file(merged_sd, str(out_p / "adapter_model.safetensors"))
            cfg = dict(cfgs[0])
            cfg["r"] = total_r
            cfg["lora_alpha"] = total_r
            (out_p / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        created.append(str(out_p))
        print(f"Built soup adapter: {out_p}", flush=True)
    volume.commit()
    return created


@app.function(image=halo_image, cpu=2.0, memory=8192, timeout=300, volumes={"/vol": volume})
def audit_sft_v21() -> dict:
    from huggingface_hub import hf_hub_download
    sft_p = hf_hub_download(DATASET, "train/sft_v21.jsonl", repo_type="dataset")
    by_src = {}
    samples = {}
    for line in open(sft_p):
        if not line.strip():
            continue
        r = json.loads(line)
        src = r.get("source", "unknown")
        fam = r.get("family", "unknown")
        ans = r["prompt"][-1]["content"].strip()
        usr = r["prompt"][-2]["content"]
        d = by_src.setdefault(f"{src}::{fam}", {"n": 0, "allow": 0, "block": 0, "true_rate_num": 0, "true_rate_den": 0})
        d["n"] += 1
        if "verdict" in fam:
            v = _parse_verdict(ans)
            if v == "ALLOW":
                d["allow"] += 1
            elif v == "BLOCK":
                d["block"] += 1
            if src not in samples:
                samples[src] = {"usr_head": usr[:350], "ans": ans}
        elif fam == "openfga-check":
            try:
                decs = json.loads(ans).get("decisions", [])
                d["true_rate_num"] += sum(1 for x in decs if x is True)
                d["true_rate_den"] += len(decs)
            except Exception:
                pass
    return {"by_src": by_src, "verdict_samples": samples}


@app.function(image=halo_image, cpu=4.0, memory=16384, timeout=600, volumes={"/vol": volume})
def prep_sft_polish(out_jsonl: str = "/vol/data/sft_v21_polish.jsonl", seed: int = 45) -> dict:
    """Token-balanced continuation SFT dataset fixing the 85%-Cedar output-token skew in sft_v21:
    - 1x all OpenFGA structured tasks (sft_v21 + synthetic_openfga/tasks.jsonl extras, zero eval leakage)
    - 2x all Verdict tasks (openfga-verdict, openfga-verdict-conditioned, cedar-verdict)
    - 500 stratified Cedar replay tasks (preserves 91-92% Cedar while shifting ~55% token gradient to OpenFGA+Verdict)
    """
    from huggingface_hub import hf_hub_download
    import prompting

    rng = random.Random(seed)
    shipped_p = hf_hub_download(DATASET, "shipped/tasks.jsonl", repo_type="dataset")
    synth_cedar_p = hf_hub_download(DATASET, "synthetic_cedar_matched/tasks.jsonl", repo_type="dataset")
    forbidden_hashes = set()
    for p in (shipped_p, synth_cedar_p):
        for line in open(p):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                forbidden_hashes.add(_sha256(row["prompt"]))

    sft_p = hf_hub_download(DATASET, "train/sft_v21.jsonl", repo_type="dataset")
    raw_rows = [json.loads(l) for l in open(sft_p) if l.strip()]

    fga_rows = []
    verdict_rows = []
    cedar_by_src: dict[str, list[dict]] = {}
    seen_hashes = set()
    fga_sys = ""
    collisions = 0

    for r in raw_rows:
        usr = r["prompt"][-2]["content"]
        h = _sha256(usr)
        if h in forbidden_hashes:
            collisions += 1
            continue
        seen_hashes.add(h)
        fam = r.get("family", "")
        src = r.get("source", "unknown")
        if fam in ("openfga-check", "openfga-list-objects"):
            if fam == "openfga-check" and not fga_sys:
                fga_sys = r["prompt"][0]["content"]
            fga_rows.append(r)
        elif "verdict" in fam:
            verdict_rows.append(r)
        elif fam == "cedar_authorization":
            cedar_by_src.setdefault(src, []).append(r)

    # Add disjoint extra OpenFGA tasks from synthetic_openfga/tasks.jsonl
    synth_fga_p = hf_hub_download(DATASET, "synthetic_openfga/tasks.jsonl", repo_type="dataset")
    extra_fga = 0
    for line in open(synth_fga_p):
        if not line.strip():
            continue
        t = json.loads(line)
        h = _sha256(t["prompt"])
        if h in forbidden_hashes or h in seen_hashes:
            continue
        seen_hashes.add(h)
        fga_rows.append({
            "family": t["family"],
            "source": "synthetic_openfga_tasks_extra",
            "prompt": [
                {"role": "system", "content": fga_sys},
                {"role": "user", "content": t["prompt"]},
                {"role": "assistant", "content": t["answer"]},
            ],
        })
        extra_fga += 1

    # Stratified Cedar replay (500 rows ~= 50k output tokens -> ~45% token share)
    cedar_caps = {"shipped": 200, "cedar_s2029": 125, "cedar_s2030": 125, "synthetic_cedar_disjoint": 50}
    cedar_replay = []
    for src, cap in cedar_caps.items():
        items = list(cedar_by_src.get(src, []))
        rng.shuffle(items)
        cedar_replay.extend(items[:cap])

    combined = list(fga_rows) + list(verdict_rows) + list(verdict_rows) + cedar_replay
    rng.shuffle(combined)

    by_family = Counter()
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for r in combined:
            by_family[r.get("family", "unknown")] += 1
            f.write(json.dumps({"messages": prompting.fold(r["prompt"])}, ensure_ascii=False) + "\n")
    volume.commit()

    stats = {
        "total_rows": len(combined),
        "openfga_rows": len(fga_rows),
        "extra_openfga_rows": extra_fga,
        "verdict_rows_2x": 2 * len(verdict_rows),
        "cedar_replay_rows": len(cedar_replay),
        "collisions_dropped": collisions,
        "by_family": dict(by_family),
        "out_jsonl": out_jsonl,
    }
    print("Prepared token-balanced sft_v21_polish:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.local_entrypoint()
def prep_polish(out: str = "/vol/data/sft_v21_polish.jsonl"):
    print(json.dumps(prep_sft_polish.remote(out), indent=2))


@app.local_entrypoint()
def audit_sft():
    print(json.dumps(audit_sft_v21.remote(), indent=2))


@app.local_entrypoint()
def prep_sft(out: str = "/vol/data/sft_v21.jsonl"):
    print(json.dumps(prep_sft_v21.remote(out), indent=2))


@app.local_entrypoint()
def merge(base: str = MODEL, adapter: str = "", out: str = "", alpha_override: float = 0.0, force: bool = False):
    print(merge_lora.remote(base, adapter, out, alpha_override, force))


@app.local_entrypoint()
def make_soups(spec_json: str = ""):
    specs = json.loads(spec_json)
    print(json.dumps(build_lora_soups.remote(specs), indent=2))


@app.local_entrypoint()
def make_v27_soups():
    s100 = "/vol/adapters/grpo-v27-frontier/checkpoint-100"
    s309 = "/vol/adapters/grpo-v27-frontier/checkpoint-309"
    specs = [
        {"out": "/vol/adapters/soups/v27_s100_25", "terms": [(s100, 0.25)]},
        {"out": "/vol/adapters/soups/v27_s100_40", "terms": [(s100, 0.40)]},
        {"out": "/vol/adapters/soups/v27_s100_55", "terms": [(s100, 0.55)]},
        {"out": "/vol/adapters/soups/v27_s309_25", "terms": [(s309, 0.25)]},
        {"out": "/vol/adapters/soups/v27_s309_40", "terms": [(s309, 0.40)]},
        {"out": "/vol/adapters/soups/v27_s309_55", "terms": [(s309, 0.55)]},
        {"out": "/vol/adapters/soups/v27_mix_20_20", "terms": [(s100, 0.20), (s309, 0.20)]},
        {"out": "/vol/adapters/soups/v27_mix_25_25", "terms": [(s100, 0.25), (s309, 0.25)]},
    ]
    print(json.dumps(build_lora_soups.remote(specs), indent=2))


@app.local_entrypoint()
def make_v29_soups():
    s180 = "/vol/adapters/sft-v29-verdict-pure/checkpoint-180"
    s360 = "/vol/adapters/sft-v29-verdict-pure/checkpoint-360"
    specs = [
        {"out": "/vol/adapters/soups/v29_s180_15", "terms": [(s180, 0.15)]},
        {"out": "/vol/adapters/soups/v29_s180_30", "terms": [(s180, 0.30)]},
        {"out": "/vol/adapters/soups/v29_s180_50", "terms": [(s180, 0.50)]},
        {"out": "/vol/adapters/soups/v29_s180_75", "terms": [(s180, 0.75)]},
        {"out": "/vol/adapters/soups/v29_s360_15", "terms": [(s360, 0.15)]},
        {"out": "/vol/adapters/soups/v29_s360_30", "terms": [(s360, 0.30)]},
        {"out": "/vol/adapters/soups/v29_s360_50", "terms": [(s360, 0.50)]},
        {"out": "/vol/adapters/soups/v29_s360_75", "terms": [(s360, 0.75)]},
    ]
    print(json.dumps(build_lora_soups.remote(specs), indent=2))


@app.local_entrypoint()
def soup(base: str = MODEL, adapters: str = "", out: str = "", force: bool = False):
    """adapters: comma-separated 'path:lambda' pairs."""
    specs = []
    for part in adapters.split(","):
        part = part.strip()
        if not part:
            continue
        p, lam = part.rsplit(":", 1)
        specs.append((p.strip(), float(lam)))
    print(soup_merge_loras.remote(base, specs, out, force))


@app.local_entrypoint()
def rollout_fga(
    model: str = "/vol/models/sft-v21-r128-merged",
    out: str = "/vol/data/offline_grpo_v21_fga.jsonl",
    w_strict: float = 0.65,
    temp_fga: float = 1.25,
    seed: int = 44,
):
    print(json.dumps(rollout_grpo_fga.remote(model, out, w_strict=w_strict, temp_fga=temp_fga, seed=seed), indent=2))


@app.local_entrypoint()
def rollout(
    model: str = "/vol/models/sft-v21-r128-merged",
    out: str = "/vol/data/offline_grpo_v21_r1.jsonl",
    w_strict: float = 0.65,
    seed: int = 42,
    max_groups: int = 1000,
):
    print(json.dumps(rollout_grpo_hybrid.remote(model, out, w_strict=w_strict, seed=seed, max_groups=max_groups), indent=2))
