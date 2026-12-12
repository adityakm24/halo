"""Zero-training logit-AUROC & feature-slice diagnostic on Egbertjing/authorizationpairs.

Measures first-token logprob margin `s = log P(ALLOW) - log P(BLOCK|DENY)` for Base vs
fine-tuned models across all 1,794 items (1,548 OpenFGA native, 46 Cedar native, 200 Language),
reporting Greedy Acc, Balanced Acc, ROC-AUC, Oracle-Threshold Acc, and feature slices
(contextual_tuples, request_context, conditions, request_kind).
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
V27_MODEL = "/vol/models/mistral7b-cyber-auth-v27-champion"
AP_DATASET = "Egbertjing/authorizationpairs"
AP_REV = "3af4e426ed1f"

VERDICT_SYSTEM = (
    "You are a static authorization reviewer. Decide whether the request is authorized by the "
    "authorization model and the relationship tuples you are given. Answer with one word."
)

app = modal.App("mistral-cyber-auth-ap-auroc")
volume = modal.Volume.from_name("mistral-cyber-auth", create_if_missing=True)
image = (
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


def _format_ap_prompt(row: dict) -> list[dict]:
    import prompting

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
        sections.append("Answer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not.")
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
            "Answer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not.",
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
        sections.append("Answer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not.")
        user_text = "\n\n".join(sections)

    return prompting.fold([
        {"role": "system", "content": VERDICT_SYSTEM},
        {"role": "user", "content": user_text},
    ])


def _roc_auc(y_true: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _metrics(y_true: list[int], scores: list[float], greedy_allow: list[bool]) -> dict:
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    pos = sum(y_true)
    neg = n - pos
    tp = sum(1 for y, p in zip(y_true, greedy_allow) if y == 1 and p)
    tn = sum(1 for y, p in zip(y_true, greedy_allow) if y == 0 and not p)
    acc = (tp + tn) / n
    tpr = tp / pos if pos else 0.0
    tnr = tn / neg if neg else 0.0
    bal_acc = 0.5 * (tpr + tnr)
    auc = _roc_auc(y_true, scores)

    # Best single scalar threshold on margin s = logP(ALLOW) - logP(BLOCK/DENY)
    best_acc = acc
    best_tau = 0.0
    best_allow = sum(greedy_allow) / n
    uniq = sorted(set(scores))
    # Evaluate midpoints
    cands = [uniq[0] - 1.0] + [0.5 * (a + b) for a, b in zip(uniq, uniq[1:])] + [uniq[-1] + 1.0]
    for tau in cands:
        preds = [s >= tau for s in scores]
        c = sum(int((1 if p else 0) == y) for y, p in zip(y_true, preds))
        a = c / n
        if a > best_acc:
            best_acc = a
            best_tau = tau
            best_allow = sum(preds) / n

    return {
        "n": n,
        "true_allow": round(pos / n, 4),
        "greedy_acc": round(acc, 4),
        "greedy_said_allow": round(sum(greedy_allow) / n, 4),
        "tpr_allow": round(tpr, 4),
        "tnr_block": round(tnr, 4),
        "balanced_acc": round(bal_acc, 4),
        "roc_auc": round(auc, 4),
        "oracle_tau": round(best_tau, 4),
        "oracle_acc": round(best_acc, 4),
        "oracle_said_allow": round(best_allow, 4),
    }


def _score_model(model_path: str, ap_rows: list[dict], lora_specs: list[tuple[str, str]] | None = None) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(model_path)

    def _first_tok_ids(words: list[str]) -> set[int]:
        ids = set()
        for w in words:
            for prefix in ("", " "):
                enc = tok.encode(prefix + w, add_special_tokens=False)
                if enc:
                    ids.add(enc[0])
        return ids

    allow_ids = _first_tok_ids(["ALLOW", "Allow", "allow"])
    block_ids = _first_tok_ids(["BLOCK", "Block", "block", "DENY", "Deny", "deny"])
    print(f"[{model_path}] allow_ids={allow_ids} block_ids={block_ids}")

    prompts = []
    for r in ap_rows:
        ids = tok.apply_chat_template(_format_ap_prompt(r), tokenize=True, add_generation_prompt=True)
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])
        prompts.append(TokensPrompt(prompt_token_ids=ids))

    max_len = min(16384, max(len(p["prompt_token_ids"]) for p in prompts) + 64)
    use_lora = bool(lora_specs)
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=max_len,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        enable_lora=use_lora,
        max_lora_rank=128 if use_lora else 16,
    )
    params = SamplingParams(temperature=0.0, max_tokens=4, logprobs=20)
    run_list = lora_specs if lora_specs else [("base_only", "")]
    all_out = {}
    for idx, (label, lpath) in enumerate(run_list, 1):
        lreq = LoRARequest(label, idx, lpath) if lpath else None
        outs = llm.generate(prompts, params, lora_request=lreq, use_tqdm=True)

        slices: dict[str, list[tuple[int, float, bool]]] = collections.defaultdict(list)
        for row, out in zip(ap_rows, outs):
            y = 1 if row["label"] == "ALLOW" else 0
            txt = out.outputs[0].text.strip().upper()
            greedy_is_allow = txt.startswith("ALLOW")
            lp_dict = out.outputs[0].logprobs[0] if out.outputs[0].logprobs else {}

            def _lse(cand_ids: set[int]) -> float:
                vals = [lp_dict[tid].logprob for tid in cand_ids if tid in lp_dict]
                if not vals:
                    return -25.0
                m = max(vals)
                return m + math.log(sum(math.exp(v - m) for v in vals))

            margin = _lse(allow_ids) - _lse(block_ids)

            track = row["track"]
            domain = row["domain"]
            slices["all_1794"].append((y, margin, greedy_is_allow))
            slices[f"{track}_all"].append((y, margin, greedy_is_allow))
            slices[f"{track}_{domain}"].append((y, margin, greedy_is_allow))

            if track == "native" and domain == "openfga":
                inp = json.loads(row["input"]) if isinstance(row["input"], str) else row["input"]
                has_ctx_tup = bool(inp.get("contextual_tuples"))
                has_req_ctx = bool(inp.get("request_context"))
                has_cond = bool((inp.get("authorization_model") or {}).get("conditions"))
                rk = inp.get("request_kind", "check")
                slices[f"fga_ctx_tuples={has_ctx_tup}"].append((y, margin, greedy_is_allow))
                slices[f"fga_req_ctx={has_req_ctx}"].append((y, margin, greedy_is_allow))
                slices[f"fga_conditions={has_cond}"].append((y, margin, greedy_is_allow))
                slices[f"fga_kind={rk}"].append((y, margin, greedy_is_allow))

        all_out[label] = {
            k: _metrics([x[0] for x in v], [x[1] for x in v], [x[2] for x in v])
            for k, v in sorted(slices.items())
        }

    del llm
    import gc, torch
    gc.collect()
    torch.cuda.empty_cache()

    return all_out


@app.function(image=image, gpu="L40S", volumes={"/vol": volume}, timeout=3600)
def run_auroc(models: list[tuple[str, str]], v29_loras: list[tuple[str, str]] | None = None) -> dict:
    from huggingface_hub import hf_hub_download

    ap_rows = []
    for split in ("data/development.jsonl", "data/test.jsonl"):
        fp = hf_hub_download(repo_id=AP_DATASET, filename=split, repo_type="dataset", revision=AP_REV)
        with open(fp) as f:
            for line in f:
                if line.strip():
                    ap_rows.append(json.loads(line))
    print(f"Loaded {len(ap_rows)} AuthorizationPairs rows")

    out = {}
    for label, path in models:
        res = _score_model(path, ap_rows)["base_only"]
        out[label] = res
    if v29_loras:
        lora_res = _score_model(V27_MODEL, ap_rows, lora_specs=v29_loras)
        out.update(lora_res)

    for label, res in out.items():
        print(f"\n=== {label} ===")
        for k in ("all_1794", "native_all", "native_openfga", "native_cedar", "language_all",
                  "fga_conditions=True", "fga_conditions=False", "fga_req_ctx=True"):
            if k in res:
                m = res[k]
                print(
                    f"  {k:24s} n={m['n']:4d} greedy={m['greedy_acc']*100:5.1f}% "
                    f"(alw={m['greedy_said_allow']*100:4.1f}%) bal={m['balanced_acc']*100:5.1f}% "
                    f"AUC={m['roc_auc']:.4f} oracle={m['oracle_acc']*100:5.1f}% (tau={m['oracle_tau']:+.2f})"
                )
    return out


@app.local_entrypoint()
def main(out: str = "results/diag_ap_auroc.json", v29: bool = False):
    if v29:
        loras = [
            ("v29_s90_raw", "/vol/adapters/sft-v29-verdict-pure/checkpoint-90"),
            ("v29_s180_50", "/vol/adapters/soups/v29_s180_50"),
            ("v29_s180_raw", "/vol/adapters/sft-v29-verdict-pure/checkpoint-180"),
        ]
        res = run_auroc.remote([], v29_loras=loras)
    else:
        models = [
            ("base", BASE_MODEL),
            ("v27-champion", V27_MODEL),
        ]
        res = run_auroc.remote(models)
    p = HERE / out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {p}")
