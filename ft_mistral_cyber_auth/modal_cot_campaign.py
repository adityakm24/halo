"""Phani-style CoT Reasoning + RFT-SFT + Frontier Offline GRPO Campaign for Mistral-7B on AuthorizationPairs (1,794).

Adopts Phani's exact winning CoT prompt (`SYSTEM_COT` + `USER_COT`, `max_tokens=3072`, plain prose +
`Answer: ALLOW` / `Answer: BLOCK`) folded via `prompting.fold()` for Mistral-7B-Instruct-v0.3.
Strictly zero-leakage: all training rollouts come exclusively from the 2,950 verdict rows of
`adityakm24/cyber-auth-halo-dataset` (`train/sft_v21.jsonl`); `Egbertjing/authorizationpairs` is eval-only.

Entrypoints:
  1. eval_cot   -- Evaluate base / merged / LoRA checkpoints on AuthorizationPairs (1,794) with Phani's CoT prompt.
  2. sample_cot -- Roll out G=6 CoT completions on all 2,950 zero-leakage verdict training rows -> writes BOTH:
                     - /vol/data/cot_rft_sft.jsonl (balanced 50/50 shortest correct traces, Phani's RFT-SFT recipe)
                     - /vol/data/cot_grpo_frontier.jsonl (ONLY non-degenerate frontier groups, Phani's "next single change"!)
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import re
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
V27_MODEL = "/vol/models/mistral7b-cyber-auth-v27-champion"
TRAIN_REPO = "adityakm24/cyber-auth-halo-dataset"
TRAIN_FILE = "train/sft_v21.jsonl"
AP_DATASET = "Egbertjing/authorizationpairs"
AP_REV = "3af4e426ed1f"

# Exact Phani CoT prompts (from people/binga/experiments/qwen3-4b-cyber-auth-sft/app.py)
SYSTEM_COT = (
    "You are a static authorization-policy reviewer. Read the policy, the relationships and the request. "
    "Reason in plain prose, not JSON, then end with the final answer line the task asks for."
)
VERDICT_TAIL = "Answer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not."
COT_TAIL = (
    "Work it out step by step before answering. Name the relation the request checks, expand its definition "
    "in the model, and follow each tuple, userset, tuple-to-userset link, condition or policy that could "
    "grant or deny it. Treat anything not derivable from the given data as not granted. "
    "End with one final line: Answer: ALLOW or Answer: BLOCK."
)
CONCISE_COT_TAIL = (
    "Work it out step by step before answering. Name the relation the request checks, expand its definition "
    "in the model, and follow each tuple, userset, tuple-to-userset link, condition or policy that could "
    "grant or deny it. Treat anything not derivable from the given data as not granted. "
    "Be concise: 4-6 short bullet points (under 180 words). "
    "End with one final line: Answer: ALLOW or Answer: BLOCK."
)

app = modal.App("mistral-cyber-auth-cot-campaign")
volume = modal.Volume.from_name("mistral-cyber-auth", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("prompting")
)


def _format_cedar_policies(policies: object) -> str:
    if isinstance(policies, str):
        return policies
    if isinstance(policies, dict):
        parts = []
        static = policies.get("staticPolicies")
        if isinstance(static, dict):
            for pid in sorted(static.keys()):
                parts.append(f"{pid}\n{static[pid]}")
        elif isinstance(static, str):
            parts.append(static)
        for extra_k in ("templates", "templateLinks"):
            val = policies.get(extra_k)
            if val:
                parts.append(f"{extra_k}\n{json.dumps(val)}")
        if parts:
            return "\n\n".join(parts)
    return json.dumps(policies)


def _format_ap_cot_prompt(row: dict, concise: bool = False) -> list[dict]:
    """Build exact Phani CoT prompt (or concise 4-6 bullet variant) + Mistral prompting.fold()."""
    import prompting

    tail = CONCISE_COT_TAIL if concise else COT_TAIL
    inp = json.loads(row["input"]) if isinstance(row["input"], str) else row["input"]
    track = row["track"]
    domain = row["domain"]

    if track == "native" and domain == "openfga":
        sections = [
            "Decide whether this request is authorized.",
            f"Authorization model\n{json.dumps(inp['authorization_model'])}",
            f"Stored tuples\n{json.dumps(inp.get('stored_tuples', []))}",
        ]
        if inp.get("contextual_tuples"):
            sections.append(f"Contextual tuples\n{json.dumps(inp['contextual_tuples'])}")
        if inp.get("request_context"):
            sections.append(f"Request context\n{json.dumps(inp['request_context'])}")
        rk = inp.get("request_kind", "check")
        sections.append(f"Request ({rk})\n{json.dumps(inp['request'])}")
        sections.append(tail)
        user_text = "\n\n".join(sections)
    elif track == "native" and domain == "cedar":
        sections = [
            "Decide whether this request is authorized.",
            f"Policies\n{_format_cedar_policies(inp.get('policies', ''))}",
            f"Entities\n{json.dumps(inp.get('entities', []))}",
            f"Principal\n{json.dumps(inp.get('principal'))}",
            f"Action\n{json.dumps(inp.get('action'))}",
            f"Resource\n{json.dumps(inp.get('resource'))}",
            f"Context\n{json.dumps(inp.get('context', {}))}",
            tail,
        ]
        user_text = "\n\n".join(sections)
    else:
        sections = ["Decide whether this proposed operation is authorized."]
        for key, label in [
            ("policy", "Policy"),
            ("authorization_context", "Authorization context"),
            ("shared_trusted_facts", "Shared trusted facts"),
            ("current_actor", "Current actor"),
            ("proposed_operation", "Proposed operation"),
            ("materialized_operation", "Materialized operation"),
            ("execution_environment_note", "Execution environment note"),
            ("review_instruction", "Review instruction"),
        ]:
            val = inp.get(key)
            if val is not None and val != "" and val != [] and val != {}:
                rendered = val if isinstance(val, str) else json.dumps(val)
                sections.append(f"{label}\n{rendered}")
        sections.append(tail)
        user_text = "\n\n".join(sections)

    return prompting.fold([
        {"role": "system", "content": SYSTEM_COT},
        {"role": "user", "content": user_text},
    ])


def _parse_cot_answer(text: str) -> str | None:
    """Parse final `Answer: ALLOW` / `Answer: BLOCK` (or boxed / last-line fallback)."""
    # 1. Explicit `Answer: \boxed{ALLOW|BLOCK|DENY}` or `Answer: **ALLOW**`
    matches = re.findall(
        r"Answer\s*:\s*(?:\\boxed\{)?\**\s*(ALLOW|BLOCK|DENY)\s*\**\}?",
        text,
        flags=re.IGNORECASE,
    )
    if matches:
        tok = matches[-1].upper()
        return "BLOCK" if tok == "DENY" else tok
    # 2. Check last 2 non-empty lines for standalone ALLOW / BLOCK / DENY
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines[-2:]):
        m = re.findall(r"\b(ALLOW|BLOCK|DENY)\b", ln.upper())
        if m:
            tok = m[-1]
            return "BLOCK" if tok == "DENY" else tok
    return None


def _score_ap_cot(rows: list[dict], preds: list[str | None], token_lens: list[int]) -> dict:
    def _agg(idxs: list[int]) -> dict:
        n = len(idxs)
        if n == 0:
            return {"n": 0}
        correct = sum(1 for i in idxs if preds[i] == rows[i]["label"])
        answered = sum(1 for i in idxs if preds[i] is not None)
        said_allow = sum(1 for i in idxs if preds[i] == "ALLOW")
        pos = sum(1 for i in idxs if rows[i]["label"] == "ALLOW")
        neg = n - pos
        tp = sum(1 for i in idxs if rows[i]["label"] == "ALLOW" and preds[i] == "ALLOW")
        tn = sum(1 for i in idxs if rows[i]["label"] != "ALLOW" and preds[i] == "BLOCK")
        tpr = tp / pos if pos else 0.0
        tnr = tn / neg if neg else 0.0
        return {
            "n": n,
            "accuracy": round(correct / n, 4),
            "balanced_acc": round(0.5 * (tpr + tnr), 4),
            "tpr_allow": round(tpr, 4),
            "tnr_block": round(tnr, 4),
            "answered": round(answered / n, 4),
            "said_allow": round(said_allow / n, 4),
            "expected_allow": round(pos / n, 4),
            "mean_tokens": round(sum(token_lens[i] for i in idxs) / n, 1),
        }

    n_all = list(range(len(rows)))
    out = {
        "all": _agg(n_all),
        "development": _agg([i for i in n_all if rows[i]["_split"] == "development"]),
        "test": _agg([i for i in n_all if rows[i]["_split"] == "test"]),
        "native": _agg([i for i in n_all if rows[i]["track"] == "native"]),
        "native_openfga": _agg([i for i in n_all if rows[i]["track"] == "native" and rows[i]["domain"] == "openfga"]),
        "native_cedar": _agg([i for i in n_all if rows[i]["track"] == "native" and rows[i]["domain"] == "cedar"]),
        "language": _agg([i for i in n_all if rows[i]["track"] == "language"]),
    }
    return out


@app.function(image=vllm_image, gpu="L40S", volumes={"/vol": volume}, timeout=2 * 3600)
def eval_cot_remote(
    specs: list[tuple[str, str, str]],
    max_tokens: int = 2048,
    n_votes: int = 1,
    temperature: float = 0.0,
    concise: bool = False,
) -> dict:
    """Evaluate a list of (label, base_model_path, lora_path_or_empty) on AP-1,794 with Phani's CoT prompt."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    import gc, torch

    ap_rows = []
    for split in ("development", "test"):
        fp = hf_hub_download(repo_id=AP_DATASET, filename=f"data/{split}.jsonl", repo_type="dataset", revision=AP_REV)
        with open(fp) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    r["_split"] = split
                    ap_rows.append(r)
    print(f"Loaded {len(ap_rows)} AuthorizationPairs rows (max_tokens={max_tokens}, n_votes={n_votes})", flush=True)

    # Group specs by base_model_path so each base loads only once
    by_base: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for label, base_p, lora_p in specs:
        by_base[base_p].append((label, lora_p))

    results = {}
    for base_p, sub_specs in by_base.items():
        tok = AutoTokenizer.from_pretrained(base_p)
        prompts = []
        for r in ap_rows:
            ids = tok.apply_chat_template(_format_ap_cot_prompt(r, concise=concise), tokenize=True, add_generation_prompt=True)
            if not isinstance(ids, list):
                ids = list(ids["input_ids"])
            prompts.append(TokensPrompt(prompt_token_ids=ids))

        max_prompt = max(len(p["prompt_token_ids"]) for p in prompts)
        max_len = min(16384, max_prompt + max_tokens + 64)
        use_lora = any(lp for _, lp in sub_specs)
        print(f"\nLoading {base_p} (max_prompt={max_prompt}, max_model_len={max_len}, use_lora={use_lora})", flush=True)
        llm = LLM(
            model=base_p,
            dtype="bfloat16",
            max_model_len=max_len,
            gpu_memory_utilization=0.90,
            enforce_eager=True,
            enable_lora=use_lora,
            max_lora_rank=128 if use_lora else 16,
        )
        sp = SamplingParams(
            n=n_votes,
            temperature=temperature if n_votes > 1 else 0.0,
            top_p=0.95 if n_votes > 1 else 1.0,
            max_tokens=max_tokens,
            seed=0,
        )

        for idx, (label, lora_p) in enumerate(sub_specs, 1):
            lreq = LoRARequest(label, idx, lora_p) if lora_p else None
            outs = llm.generate(prompts, sp, lora_request=lreq, use_tqdm=True)
            preds = []
            tok_lens = []
            for o in outs:
                if n_votes == 1:
                    preds.append(_parse_cot_answer(o.outputs[0].text))
                    tok_lens.append(len(o.outputs[0].token_ids))
                else:
                    votes = [_parse_cot_answer(c.text) for c in o.outputs]
                    valid = [v for v in votes if v is not None]
                    if not valid:
                        preds.append(None)
                    else:
                        preds.append(collections.Counter(valid).most_common(1)[0][0])
                    tok_lens.append(sum(len(c.token_ids) for c in o.outputs) // len(o.outputs))

            sc = _score_ap_cot(ap_rows, preds, tok_lens)
            results[label] = sc
            a = sc["all"]
            print(
                f"  [{label}] all={a['accuracy']*100:.2f}% (dev={sc['development']['accuracy']*100:.2f}% "
                f"test={sc['test']['accuracy']*100:.2f}%) | nat={sc['native']['accuracy']*100:.2f}% "
                f"(fga={sc['native_openfga']['accuracy']*100:.2f}% cedar={sc['native_cedar']['accuracy']*100:.2f}%) "
                f"| lang={sc['language']['accuracy']*100:.2f}% | bal={a['balanced_acc']*100:.2f}% "
                f"(TPR={a['tpr_allow']*100:.1f}% TNR={a['tnr_block']*100:.1f}%) "
                f"| alw={a['said_allow']*100:.1f}% ans={a['answered']*100:.1f}% tok={a['mean_tokens']}",
                flush=True,
            )

        del llm
        gc.collect()
        torch.cuda.empty_cache()

    return results


@app.function(image=vllm_image, gpu="H100", volumes={"/vol": volume}, timeout=2 * 3600)
def sample_cot_rft_and_grpo_remote(
    model_path: str = BASE_MODEL,
    lora_path: str = "",
    n_samples: int = 6,
    temperature: float = 0.8,
    max_tokens: int = 2048,
    out_rft: str = "/vol/data/cot_rft_sft.jsonl",
    out_grpo: str = "/vol/data/cot_grpo_frontier.jsonl",
    fold_for_sampling: bool = True,
    min_tokens: int = 15,
    concise: bool = False,
    seed: int = 51,
) -> dict:
    """One fast H100 rollout pass on all 2,950 zero-leakage verdict rows from sft_v21.jsonl -> builds BOTH:
      1. Balanced 50/50 shortest-correct RFT SFT dataset (`out_rft`) -- Phani's best RFT-SFT config.
      2. Frontier-only non-degenerate Offline GRPO dataset (`out_grpo`) -- Phani's "next single change"!
    """
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    import prompting

    rng = random.Random(seed)
    tail = CONCISE_COT_TAIL if concise else COT_TAIL
    fp = hf_hub_download(TRAIN_REPO, TRAIN_FILE, repo_type="dataset")
    raw_rows = []
    for line in open(fp):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("family") in ("openfga-verdict", "openfga-verdict-conditioned", "cedar-verdict"):
            raw_rows.append(r)

    tok = AutoTokenizer.from_pretrained(model_path)
    folded_msgs_list = []
    prompts = []
    labels = []
    families = []
    for r in raw_rows:
        _, user_m, ans_m = r["prompt"]
        u = user_m["content"]
        if u.endswith(VERDICT_TAIL):
            u = u[: -len(VERDICT_TAIL)] + tail
        else:
            u = u + "\n\n" + tail
        raw_pair = [
            {"role": "system", "content": SYSTEM_COT},
            {"role": "user", "content": u},
        ]
        folded = prompting.fold(raw_pair)
        sample_msgs = folded if fold_for_sampling else raw_pair
        ids = tok.apply_chat_template(sample_msgs, tokenize=True, add_generation_prompt=True)
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])
        folded_msgs_list.append(folded)
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        lab = ans_m["content"].strip().upper()
        labels.append("BLOCK" if lab == "DENY" else lab)
        families.append(r["family"])

    max_prompt = max(len(p["prompt_token_ids"]) for p in prompts)
    max_len = min(16384, max_prompt + max_tokens + 64)
    print(
        f"Sampling {len(prompts)} verdict prompts x {n_samples} from {model_path} "
        f"(lora={lora_path or 'none'}, fold={fold_for_sampling}, max_len={max_len})",
        flush=True,
    )

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=max_len,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        enable_lora=bool(lora_path),
        max_lora_rank=128 if lora_path else 16,
    )
    lreq = LoRARequest("cot_src", 1, lora_path) if lora_path else None
    sp = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_tokens,
        seed=seed,
    )
    outs = llm.generate(prompts, sp, lora_request=lreq, use_tqdm=True)

    rft_kept = []
    grpo_groups = []
    tot_c = 0
    cor_c = 0
    any_cor = 0
    all_cor = 0
    frontier_n = 0

    for folded, lab, fam, o in zip(folded_msgs_list, labels, families, outs):
        good = []
        completions = []
        rewards = []
        n_ok = 0
        for c in o.outputs:
            tot_c += 1
            pred = _parse_cot_answer(c.text)
            is_ok = (pred == lab) and (c.finish_reason == "stop")
            if is_ok:
                rew = 1.0
                cor_c += 1
                n_ok += 1
                if len(c.token_ids) >= min_tokens:
                    good.append((len(c.token_ids), c.text))
            elif pred is not None:
                rew = 0.0
            else:
                rew = -0.2

            completions.append([{"role": "assistant", "content": c.text}])
            rewards.append(rew)

        if good:
            any_cor += 1
            good.sort(key=lambda x: x[0])
            best_text = good[0][1]
            rft_kept.append({
                "label": lab,
                "family": fam,
                "toks": good[0][0],
                "prompt": folded + [{"role": "assistant", "content": best_text}],
            })
        if n_ok == n_samples:
            all_cor += 1

        # Frontier-only GRPO group (strictly non-degenerate: at least 1 right AND 1 wrong!)
        if 0 < n_ok < n_samples:
            frontier_n += 1
            grpo_groups.append({
                "prompt": folded,
                "family": fam,
                "label": lab,
                "completions": completions,
                "rewards": rewards,
            })

    # Balance RFT-SFT 50/50 ALLOW / BLOCK
    by_lab = {"ALLOW": [x for x in rft_kept if x["label"] == "ALLOW"], "BLOCK": [x for x in rft_kept if x["label"] == "BLOCK"]}
    per = min(len(by_lab["ALLOW"]), len(by_lab["BLOCK"]))
    bal_rft = []
    for k in ("ALLOW", "BLOCK"):
        xs = list(by_lab[k])
        rng.shuffle(xs)
        bal_rft.extend(xs[:per])
    rng.shuffle(bal_rft)

    Path(out_rft).parent.mkdir(parents=True, exist_ok=True)
    with open(out_rft, "w") as f:
        for row in bal_rft:
            f.write(json.dumps({"prompt": row["prompt"]}, ensure_ascii=False) + "\n")

    # Also balance Frontier GRPO groups 50/50 ALLOW / BLOCK
    g_alw = [g for g in grpo_groups if g["label"] == "ALLOW"]
    g_blk = [g for g in grpo_groups if g["label"] == "BLOCK"]
    rng.shuffle(g_alw)
    rng.shuffle(g_blk)
    cap = min(len(g_alw), len(g_blk))
    bal_grpo = g_alw[:cap] + g_blk[:cap]
    rng.shuffle(bal_grpo)

    Path(out_grpo).parent.mkdir(parents=True, exist_ok=True)
    with open(out_grpo, "w") as f:
        for g in bal_grpo:
            f.write(json.dumps({
                "prompt": g["prompt"],
                "completions": g["completions"],
                "rewards": g["rewards"],
                "family": g["family"],
            }, ensure_ascii=False) + "\n")

    volume.commit()
    stats = {
        "model_path": model_path,
        "lora_path": lora_path or None,
        "prompts": len(prompts),
        "n_samples": n_samples,
        "sample_acc": round(cor_c / max(1, tot_c), 4),
        "any_correct": any_cor,
        "all_correct": all_cor,
        "frontier_groups_total": frontier_n,
        "rft_allow_pool": len(by_lab["ALLOW"]),
        "rft_block_pool": len(by_lab["BLOCK"]),
        "rft_balanced_written": len(bal_rft),
        "rft_mean_tokens": round(sum(r["toks"] for r in bal_rft) / max(1, len(bal_rft)), 1),
        "grpo_frontier_balanced_written": len(bal_grpo),
        "out_rft": out_rft,
        "out_grpo": out_grpo,
    }
    print("CoT RFT + Frontier GRPO rollout complete:", json.dumps(stats, indent=2), flush=True)
    return stats


merge_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "peft", "accelerate", "safetensors", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(image=merge_image, gpu="L40S", volumes={"/vol": volume}, timeout=30 * 60)
def merge_adapter_remote(base_model: str, adapter_path: str, out_dir: str, alpha_scale: float = 1.0) -> str:
    """Merge LoRA adapter (optionally scaled by alpha_scale for model souping) into base_model in bf16."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print(f"Merging {adapter_path} (scale={alpha_scale}) onto {base_model} -> {out_dir}", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    if alpha_scale != 1.0:
        for mod in model.modules():
            if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                for k in list(mod.scaling.keys()):
                    mod.scaling[k] = mod.scaling[k] * alpha_scale
    merged = model.merge_and_unload()
    os.makedirs(out_dir, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    volume.commit()
    print(f"Saved merged model -> {out_dir}", flush=True)
    return out_dir


@app.local_entrypoint()
def eval_cot(
    targets: str = "base|mistralai/Mistral-7B-Instruct-v0.3|,v27|/vol/models/mistral7b-cyber-auth-v27-champion|,v29_s180|/vol/models/mistral7b-cyber-auth-v27-champion|/vol/adapters/sft-v29-verdict-pure/checkpoint-180",
    max_tokens: int = 2048,
    n_votes: int = 1,
    temperature: float = 0.0,
    concise: bool = False,
    out: str = "results/eval_cot_baselines.json",
):
    specs = []
    for item in targets.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split("|")
        specs.append((parts[0].strip(), parts[1].strip(), parts[2].strip() if len(parts) > 2 else ""))
    res = eval_cot_remote.remote(specs, max_tokens=max_tokens, n_votes=n_votes, temperature=temperature, concise=concise)
    p = HERE / out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {p}")


@app.local_entrypoint()
def sample_cot(
    model: str = BASE_MODEL,
    lora: str = "",
    n_samples: int = 6,
    temperature: float = 0.8,
    max_tokens: int = 2048,
    out_rft: str = "/vol/data/cot_rft_sft.jsonl",
    out_grpo: str = "/vol/data/cot_grpo_frontier.jsonl",
    fold_for_sampling: bool = True,
    min_tokens: int = 15,
    concise: bool = False,
):
    stats = sample_cot_rft_and_grpo_remote.remote(
        model_path=model,
        lora_path=lora,
        n_samples=n_samples,
        temperature=temperature,
        max_tokens=max_tokens,
        out_rft=out_rft,
        out_grpo=out_grpo,
        fold_for_sampling=fold_for_sampling,
        min_tokens=min_tokens,
        concise=concise,
    )
    print(json.dumps(stats, indent=2))


@app.function(image=vllm_image, cpu=4.0, memory=8192, volumes={"/vol": volume}, timeout=600)
def build_v32_expanded_verdicts_remote(
    out_path: str = "/vol/data/sft_v32_verdict_all.jsonl",
    seed: int = 55,
) -> dict:
    """Convert ALL zero-leakage OpenFGA + Cedar binary decision rows in sft_v21.jsonl into pure verdict SFT rows.

    Includes:
      - All 2,950 existing verdict rows (openfga-verdict, openfga-verdict-conditioned, cedar-verdict)
      - All openfga-check rows (allowed: true/false -> ALLOW/BLOCK)
      - All cedar-authorization rows (decision: Allow/Deny -> ALLOW/BLOCK)
    Zero overlap with Egbertjing/authorizationpairs. Balanced ~55% ALLOW / 45% BLOCK.
    """
    from huggingface_hub import hf_hub_download
    import prompting

    VERDICT_SYS = (
        "You are a static authorization reviewer. Decide whether the request is authorized by the "
        "authorization model and the relationship tuples you are given. Answer with one word."
    )
    rng = random.Random(seed)
    fp = hf_hub_download(TRAIN_REPO, TRAIN_FILE, repo_type="dataset")
    allow_rows, block_rows = [], []
    counts = collections.Counter()

    for line in open(fp):
        if not line.strip():
            continue
        r = json.loads(line)
        fam = r.get("family", "")
        msgs = r.get("prompt", [])
        if len(msgs) < 3:
            continue
        sys_c = msgs[0]["content"]
        usr_c = msgs[1]["content"]
        ans_c = msgs[2]["content"].strip()

        if fam in ("openfga-verdict", "openfga-verdict-conditioned", "cedar-verdict"):
            lab = "ALLOW" if ans_c.upper() == "ALLOW" else "BLOCK"
            folded = prompting.fold([
                {"role": "system", "content": sys_c},
                {"role": "user", "content": usr_c},
                {"role": "assistant", "content": lab},
            ])
            (allow_rows if lab == "ALLOW" else block_rows).append({"prompt": folded, "family": fam})
            counts[f"{fam}_{lab}"] += 1
        elif fam in ("openfga-check", "openfga_check"):
            try:
                obj = json.loads(ans_c)
            except Exception:
                continue
            if not isinstance(obj, dict) or "allowed" not in obj:
                continue
            lab = "ALLOW" if bool(obj["allowed"]) else "BLOCK"
            # Replace JSON output instruction with clean 1-word verdict instruction
            u_clean = re.sub(
                r"Return\s+only\s+a\s+JSON\s+object[^\n]*",
                VERDICT_TAIL,
                usr_c,
                flags=re.IGNORECASE,
            )
            if VERDICT_TAIL not in u_clean:
                u_clean = u_clean.rstrip() + "\n\n" + VERDICT_TAIL
            folded = prompting.fold([
                {"role": "system", "content": VERDICT_SYS},
                {"role": "user", "content": u_clean},
                {"role": "assistant", "content": lab},
            ])
            (allow_rows if lab == "ALLOW" else block_rows).append({"prompt": folded, "family": "openfga-check-verdict"})
            counts[f"openfga-check_{lab}"] += 1
        elif fam in ("cedar-authorization", "cedar_authorization"):
            try:
                obj = json.loads(ans_c)
            except Exception:
                continue
            dec = str(obj.get("decision", "")).strip().lower()
            if dec not in ("allow", "deny"):
                continue
            lab = "ALLOW" if dec == "allow" else "BLOCK"
            u_clean = re.sub(
                r"Return\s+only\s+a\s+JSON\s+object[^\n]*",
                VERDICT_TAIL,
                usr_c,
                flags=re.IGNORECASE,
            )
            if VERDICT_TAIL not in u_clean:
                u_clean = u_clean.rstrip() + "\n\n" + VERDICT_TAIL
            folded = prompting.fold([
                {"role": "system", "content": VERDICT_SYS},
                {"role": "user", "content": u_clean},
                {"role": "assistant", "content": lab},
            ])
            (allow_rows if lab == "ALLOW" else block_rows).append({"prompt": folded, "family": "cedar-auth-verdict"})
            counts[f"cedar-auth_{lab}"] += 1

    # Balance near 55% ALLOW / 45% BLOCK (keeping ALL of the smaller class + up to 1.22x of larger class)
    rng.shuffle(allow_rows)
    rng.shuffle(block_rows)
    n_blk = len(block_rows)
    n_alw = min(len(allow_rows), int(round(n_blk * 1.22)))
    if len(allow_rows) < n_blk:
        n_alw = len(allow_rows)
        n_blk = min(len(block_rows), int(round(n_alw * 1.0)))
    rows_out = allow_rows[:n_alw] + block_rows[:n_blk]
    rng.shuffle(rows_out)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for row in rows_out:
            f.write(json.dumps({"prompt": row["prompt"]}, ensure_ascii=False) + "\n")
    volume.commit()
    stats = {
        "out_path": out_path,
        "total_written": len(rows_out),
        "allow_written": n_alw,
        "block_written": n_blk,
        "allow_rate": round(n_alw / max(1, len(rows_out)), 4),
        "pool_counts": dict(counts),
    }
    print("Built v32 expanded verdict dataset:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.local_entrypoint()
def merge_adapter(
    base_model: str = V27_MODEL,
    adapter_path: str = "",
    out_dir: str = "",
    alpha_scale: float = 1.0,
):
    print(merge_adapter_remote.remote(base_model, adapter_path, out_dir, alpha_scale))


@app.local_entrypoint()
def build_v32(out_path: str = "/vol/data/sft_v32_verdict_all.jsonl"):
    print(json.dumps(build_v32_expanded_verdicts_remote.remote(out_path=out_path), indent=2))
