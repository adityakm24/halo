"""Diagnostic eval suite for Mistral-7B-Instruct-v0.3 (base + LoRA checkpoints) in one warm L40S container.

Evaluates each checkpoint on:
  1. synthetic_cedar_matched (200 disjoint-domain unseen Cedar tasks, exact upstream/grading.py)
  2. AuthorizationPairs native (1,594 engine-labelled: 1,548 OpenFGA + 46 Cedar)
  3. AuthorizationPairs language (200 authored minimal pairs)
  4. General-capability sanity check (40 deterministic items: 10 GK, 10 math, 10 logic/code, 10 JSON/tool)

Usage:
    modal run modal_eval_suite.py --runs "base=,sft-ep2=/vol/adapters/sft-v9-2ep/checkpoint-220" --out results/diag_r32.json
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
AP_DATASET = "Egbertjing/authorizationpairs"
AP_REV = "3af4e426ed1f"
SYNTH_CEDAR_FILE = "synthetic_cedar_matched/tasks.jsonl"

VERDICT_SYSTEM = (
    "You are a static authorization reviewer. Decide whether the request is authorized by the "
    "authorization model and the relationship tuples you are given. Answer with one word."
)

# 40 deterministic general-capability items (10 GK, 10 math, 10 code/logic, 10 JSON/tool-use)
GENERAL_ITEMS = [
    # 10 General Knowledge
    {"cat": "gk", "q": "What is the capital of Japan? Reply with just the city name.", "ans": "tokyo"},
    {"cat": "gk", "q": "What is the chemical symbol for gold? Reply with just the symbol.", "ans": "au"},
    {"cat": "gk", "q": "Which planet is closest to the Sun? Reply with just the planet name.", "ans": "mercury"},
    {"cat": "gk", "q": "Who wrote the play Hamlet? Reply with just the author's last name.", "ans": "shakespeare"},
    {"cat": "gk", "q": "In which year did the Apollo 11 Moon landing happen? Reply with just the 4-digit year.", "ans": "1969"},
    {"cat": "gk", "q": "What is the largest ocean on Earth? Reply with just the ocean name (one word).", "ans": "pacific"},
    {"cat": "gk", "q": "How many continents are there on Earth? Reply with just the number.", "ans": "7"},
    {"cat": "gk", "q": "What gas makes up approximately 78% of Earth's atmosphere? Reply with just the gas name.", "ans": "nitrogen"},
    {"cat": "gk", "q": "What is the boiling point of water at standard atmospheric pressure in degrees Celsius? Reply with just the number.", "ans": "100"},
    {"cat": "gk", "q": "Which programming language was created by Guido van Rossum? Reply with just the language name.", "ans": "python"},
    # 10 Math
    {"cat": "math", "q": "Compute 17 * 23. Reply with just the integer.", "ans": "391"},
    {"cat": "math", "q": "Compute 144 / 12 + 19. Reply with just the integer.", "ans": "31"},
    {"cat": "math", "q": "Solve for x: 3x + 7 = 28. Reply with just the integer.", "ans": "7"},
    {"cat": "math", "q": "What is 15% of 240? Reply with just the number.", "ans": "36"},
    {"cat": "math", "q": "What is 2 to the power of 10? Reply with just the integer.", "ans": "1024"},
    {"cat": "math", "q": "What is the greatest common divisor of 48 and 18? Reply with just the integer.", "ans": "6"},
    {"cat": "math", "q": "A rectangle has width 9 and length 14. What is its perimeter? Reply with just the integer.", "ans": "46"},
    {"cat": "math", "q": "What is the sum of the first 10 positive integers (1+2+...+10)? Reply with just the integer.", "ans": "55"},
    {"cat": "math", "q": "If a train travels 180 km in 2.5 hours, what is its average speed in km/h? Reply with just the integer.", "ans": "72"},
    {"cat": "math", "q": "What is the square root of 625? Reply with just the integer.", "ans": "25"},
    # 10 Code & Logic
    {"cat": "logic", "q": "In Python, what does `len([1, 2, [3, 4]])` evaluate to? Reply with just the integer.", "ans": "3"},
    {"cat": "logic", "q": "In Python, what does `'abcdef'[1:4]` evaluate to? Reply with just the string (no quotes).", "ans": "bcd"},
    {"cat": "logic", "q": "In HTTP, what 3-digit status code means Not Found? Reply with just the number.", "ans": "404"},
    {"cat": "logic", "q": "What is the time complexity of binary search on a sorted array of n elements? Reply as O(...).", "ans": "o(log n)"},
    {"cat": "logic", "q": "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Reply with yes or no.", "ans": "yes"},
    {"cat": "logic", "q": "In SQL, which keyword removes duplicate rows from a SELECT result? Reply with just the keyword.", "ans": "distinct"},
    {"cat": "logic", "q": "In binary, what decimal number does `10110` represent? Reply with just the integer.", "ans": "22"},
    {"cat": "logic", "q": "In Git, which command creates and switches to a new branch named `dev` using `switch`? Reply with just `git switch -c dev`.", "ans": "git switch -c dev"},
    {"cat": "logic", "q": "What does `(True and False) or (not False)` evaluate to in Python? Reply with True or False.", "ans": "true"},
    {"cat": "logic", "q": "Alice is older than Bob, and Bob is older than Carol. Who is the youngest? Reply with just the name.", "ans": "carol"},
    # 10 JSON & Tool-Use Formatting
    {"cat": "tool", "q": 'Return a JSON object with keys "tool" set to "get_weather" and "city" set to "Boston". Output only JSON.', "json": {"tool": "get_weather", "city": "Boston"}},
    {"cat": "tool", "q": 'Return a JSON object with keys "sum" set to 15 and "even" set to false. Output only JSON.', "json": {"sum": 15, "even": False}},
    {"cat": "tool", "q": 'Return a JSON object with key "items" set to ["a", "b", "c"]. Output only JSON.', "json": {"items": ["a", "b", "c"]}},
    {"cat": "tool", "q": 'Return a JSON object calling tool "search_docs" with arguments {"query": "tls", "limit": 5} under keys "name" and "arguments". Output only JSON.', "json": {"name": "search_docs", "arguments": {"query": "tls", "limit": 5}}},
    {"cat": "tool", "q": 'Return a JSON object with keys "status" set to "ok" and "code" set to 200. Output only JSON.', "json": {"status": "ok", "code": 200}},
    {"cat": "tool", "q": 'Return a JSON object with keys "active" set to true and "count" set to 0. Output only JSON.', "json": {"active": True, "count": 0}},
    {"cat": "tool", "q": 'Return a JSON object with keys "action" set to "delete" and "dry_run" set to true. Output only JSON.', "json": {"action": "delete", "dry_run": True}},
    {"cat": "tool", "q": 'Return a JSON object with key "ports" set to [80, 443]. Output only JSON.', "json": {"ports": [80, 443]}},
    {"cat": "tool", "q": 'Return a JSON object with keys "user" set to "ada" and "role" set to "admin". Output only JSON.', "json": {"user": "ada", "role": "admin"}},
    {"cat": "tool", "q": 'Return a JSON object with key "nested" set to {"x": 1, "y": 2}. Output only JSON.', "json": {"nested": {"x": 1, "y": 2}}},
]

app = modal.App("mistral-cyber-auth-eval-suite")
volume = modal.Volume.from_name("mistral-cyber-auth", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("prompting")
    .add_local_dir(HERE / "upstream", "/root/upstream")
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
        # Language track (authored scenarios): include every structured field cleanly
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


def _parse_verdict(text: str) -> str | None:
    m = re.search(r"\b(ALLOW|BLOCK|DENY)\b", text.strip().upper())
    if not m:
        return None
    tok = m.group(1)
    return "BLOCK" if tok == "DENY" else tok


def _score_ap(rows: list[dict], outputs: list[tuple[str, int]]) -> dict:
    by_slice: dict[str, list[tuple[dict, str | None, int]]] = collections.defaultdict(list)
    for row, (text, ntok) in zip(rows, outputs):
        pred = _parse_verdict(text)
        by_slice["all"].append((row, pred, ntok))
        by_slice[row["domain"]].append((row, pred, ntok))

    out = {}
    for name, items in sorted(by_slice.items()):
        n = len(items)
        correct = sum(p == r["label"] for r, p, _ in items)
        answered = sum(p is not None for _, p, _ in items)
        said_allow = sum(p == "ALLOW" for _, p, _ in items)
        exp_allow = sum(r["label"] == "ALLOW" for r, _, _ in items)
        maj_label = "ALLOW" if exp_allow >= n - exp_allow else "BLOCK"
        maj_floor = max(exp_allow, n - exp_allow) / n
        groups = collections.defaultdict(list)
        for r, p, _ in items:
            groups[r["group_id"]].append(p == r["label"])
        g_all = sum(all(v) for v in groups.values()) / len(groups)
        out[name] = {
            "n": n,
            "accuracy": round(correct / n, 6),
            "majority_floor": round(maj_floor, 6),
            "majority_label": maj_label,
            "answered": round(answered / n, 6),
            "said_allow": round(said_allow / n, 6),
            "expected_allow": round(exp_allow / n, 6),
            "mean_tokens": round(sum(t for _, _, t in items) / n, 2),
            "groups": len(groups),
            "groups_all_correct": round(g_all, 6),
        }
    return out


def _score_general(items: list[dict], outputs: list[str]) -> dict:
    by_cat = collections.defaultdict(lambda: [0, 0])
    details = []
    for item, out in zip(items, outputs):
        ok = False
        raw = out.strip()
        if "json" in item:
            s = raw
            fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", s, flags=re.DOTALL | re.IGNORECASE)
            if fence:
                s = fence.group(1).strip()
            try:
                ok = json.loads(s) == item["json"]
            except Exception:
                ok = False
        else:
            norm = re.sub(r"[^a-z0-9()/\- ]+", "", raw.lower()).strip()
            norm = re.sub(r"\s+", " ", norm)
            target = item["ans"]
            ok = (norm == target) or (norm.split("\n")[0].strip() == target) or (
                target in norm.split() if len(target) > 2 else norm == target
            )
        by_cat[item["cat"]][1] += 1
        by_cat[item["cat"]][0] += int(ok)
        details.append({"cat": item["cat"], "ok": ok, "got": raw[:120]})

    total_ok = sum(v[0] for v in by_cat.values())
    total_n = sum(v[1] for v in by_cat.values())
    return {
        "overall": round(total_ok / total_n, 4),
        "correct": total_ok,
        "n": total_n,
        "by_cat": {k: {"correct": v[0], "n": v[1], "acc": round(v[0] / v[1], 4)} for k, v in sorted(by_cat.items())},
        "failures": [d for d in details if not d["ok"]],
    }


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/vol": volume},
    timeout=2 * 3600,
)
def run_suite(
    run_specs: list[tuple[str, str]],
    base_model: str = MODEL,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seeds: list[int] | None = None,
) -> dict:
    from runpy import run_path
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    import prompting

    grader = run_path("/root/upstream/grading.py")

    def parse_json(text: str):
        try:
            return grader["parse_answer"](text)
        except Exception:
            return None

    def cedar_dense(exp: dict, got) -> float:
        if not isinstance(got, dict):
            return 0.0
        exp_r = exp["results"]
        sub_r = got.get("results")
        if not isinstance(sub_r, list):
            return 0.0
        hits = 0
        for i, e in enumerate(exp_r):
            if i < len(sub_r):
                try:
                    if grader["canonical"](e) == grader["canonical"](sub_r[i]):
                        hits += 1
                except Exception:
                    pass
        return hits / len(exp_r)

    # Download datasets once inside container
    shipped_path = hf_hub_download(prompting.DATASET, prompting.TASKS_FILE, repo_type="dataset", revision=prompting.REVISION)
    shipped_tasks = [json.loads(l) for l in open(shipped_path) if l.strip() and json.loads(l)["split"] != "train"]
    cedar_path = hf_hub_download(prompting.DATASET, SYNTH_CEDAR_FILE, repo_type="dataset", revision=prompting.REVISION)
    cedar_tasks = [json.loads(l) for l in open(cedar_path) if l.strip()]

    ap_rows = []
    for sp in ("data/development.jsonl", "data/test.jsonl"):
        p = hf_hub_download(AP_DATASET, sp, repo_type="dataset", revision=AP_REV)
        ap_rows.extend(json.loads(l) for l in open(p) if l.strip())
    ap_native = [r for r in ap_rows if r["track"] == "native"]
    ap_lang = [r for r in ap_rows if r["track"] == "language"]

    tok = AutoTokenizer.from_pretrained(base_model)

    def encode_msgs(msgs: list[dict]) -> TokensPrompt:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        return TokensPrompt(prompt_token_ids=ids)

    shipped_prompts = [encode_msgs(prompting.task_messages(t["prompt"])) for t in shipped_tasks]
    cedar_prompts = [encode_msgs(prompting.task_messages(t["prompt"])) for t in cedar_tasks]
    ap_native_prompts = [encode_msgs(_format_ap_prompt(r)) for r in ap_native]
    ap_lang_prompts = [encode_msgs(_format_ap_prompt(r)) for r in ap_lang]
    gen_prompts = [encode_msgs([{"role": "user", "content": g["q"]}]) for g in GENERAL_ITEMS]

    max_prompt_tok = max(
        max(len(p["prompt_token_ids"]) for p in shipped_prompts),
        max(len(p["prompt_token_ids"]) for p in cedar_prompts),
        max(len(p["prompt_token_ids"]) for p in ap_native_prompts),
        max(len(p["prompt_token_ids"]) for p in ap_lang_prompts),
    )
    print(f"Loaded {len(shipped_tasks)} shipped(eval+heldout+cedar_probe), {len(cedar_tasks)} synth-cedar, "
          f"{len(ap_native)} AP-native, {len(ap_lang)} AP-lang, {len(GENERAL_ITEMS)} general; max_prompt_tok={max_prompt_tok}")

    any_lora = any(lora for _, lora in run_specs)
    llm = LLM(
        base_model,
        max_model_len=max(16384, min(32768, max_prompt_tok + 1024)),
        dtype="bfloat16",
        seed=0,
        enable_lora=any_lora,
        max_lora_rank=128,
        gpu_memory_utilization=0.9,
    )

    seed_list = seeds if seeds else [0]
    results = {"model": base_model, "max_prompt_tok": max_prompt_tok, "temperature": temperature, "top_p": top_p, "seeds": seed_list, "runs": {}}
    expanded = []
    for idx, (name, lora_path) in enumerate(run_specs, start=1):
        for s in seed_list:
            rname = name if (len(seed_list) == 1 and temperature == 0.0) else f"{name}_s{s}"
            expanded.append((idx, rname, lora_path, s))

    for idx, name, lora_path, cur_seed in expanded:
        print(f"\n=== Evaluating {name} (lora={lora_path or 'None'}, T={temperature}, seed={cur_seed}) ===")
        p_cedar = SamplingParams(temperature=temperature, top_p=top_p if temperature > 0 else 1.0, max_tokens=1024, seed=cur_seed)
        p_verdict = SamplingParams(temperature=temperature, top_p=top_p if temperature > 0 else 1.0, max_tokens=16, seed=cur_seed)
        p_gen = SamplingParams(temperature=temperature, top_p=top_p if temperature > 0 else 1.0, max_tokens=128, seed=cur_seed)
        lreq = LoRARequest(f"adapter_{idx}", idx, lora_path) if lora_path else None

        # 0. Shipped splits (eval, heldout, pooled OpenFGA, cedar_probe)
        s_outs = llm.generate(shipped_prompts, p_cedar, lora_request=lreq, use_tqdm=True)
        shipped_res = {}
        for gname, splits in [
            ("pooled_openfga", {"eval", "heldout"}),
            ("eval", {"eval"}),
            ("heldout", {"heldout"}),
            ("openfga_check", {"eval", "heldout"}),
            ("openfga_list_objects", {"eval", "heldout"}),
            ("cedar_probe", {"cedar_probe"}),
        ]:
            sel = [(t, o.outputs[0]) for t, o in zip(shipped_tasks, s_outs)
                   if t["split"] in splits and (
                       gname not in ("openfga_check", "openfga_list_objects")
                       or t["family"] == gname.replace("_", "-")
                   )]
            st = dn = val = tr = toks = 0
            pos_pred = []
            pos_exp = []
            for t, c in sel:
                exp = grader["parse_answer"](t["answer"])
                got = parse_json(c.text)
                st += grader["reward"](exp, got)
                if t["family"] == "cedar_authorization":
                    dn += cedar_dense(exp, got)
                    if isinstance(got, dict) and isinstance(got.get("results"), list):
                        pos_pred.extend(isinstance(r, dict) and r.get("decision") == "allow" for r in got["results"])
                    pos_exp.extend(r.get("decision") == "allow" for r in exp["results"])
                elif t["family"] == "openfga-check":
                    sub = got.get("decisions") if isinstance(got, dict) else None
                    sub = sub if isinstance(sub, list) else []
                    dn += sum(i < len(sub) and sub[i] is e for i, e in enumerate(exp["decisions"])) / len(exp["decisions"])
                    pos_pred.extend(d is True for d in sub)
                    pos_exp.extend(d is True for d in exp["decisions"])
                else:
                    dn += float(grader["reward"](exp, got))
                val += got is not None
                tr += c.finish_reason == "length"
                toks += len(c.token_ids)
            ns = len(sel)
            shipped_res[gname] = {
                "n": ns,
                "strict": round(st / ns, 6),
                "dense": round(dn / ns, 6),
                "valid_json": round(val / ns, 6),
                "truncated": round(tr / ns, 6),
                "mean_tokens": round(toks / ns, 2),
                "allow_rate": round(sum(pos_pred) / len(pos_pred), 6) if pos_pred else None,
                "expected_allow": round(sum(pos_exp) / len(pos_exp), 6) if pos_exp else None,
            }

        # 1. Unseen Cedar (synthetic_cedar_matched)
        c_outs = llm.generate(cedar_prompts, p_cedar, lora_request=lreq, use_tqdm=True)
        c_strict = c_dense = c_valid = c_trunc = c_toks = c_fl_s = c_fl_d = 0
        for t, o in zip(cedar_tasks, c_outs):
            c = o.outputs[0]
            exp = grader["parse_answer"](t["answer"])
            got = parse_json(c.text)
            fl = {"results": [{"decision": "deny", "determining": [], "errors": [], "request": r["request"]} for r in exp["results"]]}
            c_strict += grader["reward"](exp, got)
            c_dense += cedar_dense(exp, got)
            c_fl_s += grader["reward"](exp, fl)
            c_fl_d += cedar_dense(exp, fl)
            c_valid += got is not None
            c_trunc += c.finish_reason == "length"
            c_toks += len(c.token_ids)
        nc = len(cedar_tasks)
        cedar_res = {
            "n": nc,
            "strict": round(c_strict / nc, 6),
            "dense": round(c_dense / nc, 6),
            "floor_strict": round(c_fl_s / nc, 6),
            "floor_dense": round(c_fl_d / nc, 6),
            "valid_json": round(c_valid / nc, 6),
            "truncated": round(c_trunc / nc, 6),
            "mean_tokens": round(c_toks / nc, 2),
        }

        # 2. AuthorizationPairs native (1,594)
        an_outs = llm.generate(ap_native_prompts, p_verdict, lora_request=lreq, use_tqdm=True)
        ap_native_res = _score_ap(ap_native, [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in an_outs])

        # 3. AuthorizationPairs language (200)
        al_outs = llm.generate(ap_lang_prompts, p_verdict, lora_request=lreq, use_tqdm=True)
        ap_lang_res = _score_ap(ap_lang, [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in al_outs])

        # 4. General capability check (40)
        g_outs = llm.generate(gen_prompts, p_gen, lora_request=lreq, use_tqdm=True)
        gen_res = _score_general(GENERAL_ITEMS, [o.outputs[0].text for o in g_outs])

        results["runs"][name] = {
            "lora": lora_path or None,
            "shipped": shipped_res,
            "synthetic_cedar_matched": cedar_res,
            "authorization_pairs_native": ap_native_res,
            "authorization_pairs_language": ap_lang_res,
            "general_capability_40": gen_res,
        }
        print(f"  shipped OpenFGA: pooled={shipped_res['pooled_openfga']['strict']*100:.1f}% "
              f"(eval={shipped_res['eval']['strict']*100:.1f}% heldout={shipped_res['heldout']['strict']*100:.1f}% "
              f"check={shipped_res['openfga_check']['strict']*100:.1f}% list={shipped_res['openfga_list_objects']['strict']*100:.1f}% "
              f"allow={shipped_res['pooled_openfga']['allow_rate']*100:.1f}%) "
              f"cedar_probe={shipped_res['cedar_probe']['strict']*100:.1f}% ({shipped_res['cedar_probe']['mean_tokens']}t)")
        print(f"  unseen Cedar: strict={cedar_res['strict']*100:.1f}% dense={cedar_res['dense']*100:.1f}% tok={cedar_res['mean_tokens']}")
        print(f"  AP-native:    all={ap_native_res['all']['accuracy']*100:.1f}% (allow={ap_native_res['all']['said_allow']*100:.1f}%) "
              f"openfga={ap_native_res['openfga']['accuracy']*100:.1f}% cedar={ap_native_res['cedar']['accuracy']*100:.1f}%")
        print(f"  AP-language:  all={ap_lang_res['all']['accuracy']*100:.1f}% (allow={ap_lang_res['all']['said_allow']*100:.1f}%)")
        print(f"  General-40:   {gen_res['overall']*100:.1f}% ({gen_res['correct']}/{gen_res['n']})")

    return results


@app.local_entrypoint()
def main(
    runs: str = "base=,sft-ep2=/vol/adapters/sft-v9-2ep/checkpoint-220",
    out: str = "results/diag_r32.json",
    base_model: str = MODEL,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seeds: str = "0",
) -> None:
    specs = []
    for part in runs.split(","):
        k, v = part.split("=", 1)
        specs.append((k.strip(), v.strip()))
    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
    res = run_suite.remote(specs, base_model=base_model, temperature=temperature, top_p=top_p, seeds=seed_list)
    out_path = HERE / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved full results to {out_path}")
