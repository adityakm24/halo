"""Cross-branch weight-space Model Soup for Mistral-7B-Instruct-v0.3 (Branch A: sft-v9 OpenFGA specialist x Branch B: v21-final Cedar specialist).

Reuses modal_eval_suite.py's exact cached Modal image and 6-benchmark scoring protocol.
Computes exact bf16 merges in CPU RAM (64 GiB) + evaluates each candidate in a clean spawned
vLLM L40S subprocess so 100% of GPU VRAM is freed between full-weight arms (~10 min total).

Usage:
    modal --profile halosas3 run modal_cross_soup.py --out results/eval_v22_cross_soup.json
"""
from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import shutil
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
V21_FINAL = "/vol/models/mistral7b-cyber-auth-v21-final"
V9_SFT = "/vol/adapters/v9_cross/sft_v9_ep3"
V9_GRPO = "/vol/adapters/v9_cross/grpo100_soup35"
POL_S100 = "/vol/adapters/sft-v21-polish/checkpoint-100"
OUT_BEST_MODEL = "/vol/models/mistral7b-cyber-auth-v22-cross"

app = modal.App("mistral-cyber-auth-cross-soup")
volume = modal.Volume.from_name("mistral-cyber-auth", create_if_missing=True)

# Exact same image definition as modal_eval_suite.py so Modal hits its cached layer immediately.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("prompting")
    .add_local_python_source("modal_eval_suite")
    .add_local_dir(HERE / "upstream", "/root/upstream")
)


def _load_safetensors_dir(model_dir: str) -> dict:
    from safetensors.torch import load_file

    d = Path(model_dir)
    idx = d / "model.safetensors.index.json"
    sd = {}
    if idx.exists():
        weight_map = json.loads(idx.read_text())["weight_map"]
        for fname in sorted(set(weight_map.values())):
            sd.update(load_file(str(d / fname), device="cpu"))
    else:
        single = d / "model.safetensors"
        sd.update(load_file(str(single), device="cpu"))
    return sd


def _load_lora_deltas(adapter_dir: str, scale_mult: float = 1.0) -> dict:
    """Return {target_weight_key: (scale, lora_A_bf16, lora_B_bf16)} from a PEFT adapter."""
    from safetensors.torch import load_file

    d = Path(adapter_dir)
    cfg = json.loads((d / "adapter_config.json").read_text())
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = (alpha / r) * float(scale_mult)

    raw = load_file(str(d / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, dict] = {}
    for k, v in raw.items():
        if ".lora_A." in k:
            base_k = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")
            pairs.setdefault(base_k, {})["A"] = v
        elif ".lora_B." in k:
            base_k = k.replace("base_model.model.", "", 1).replace(".lora_B.weight", ".weight")
            pairs.setdefault(base_k, {})["B"] = v

    out = {}
    for base_k, ab in pairs.items():
        assert "A" in ab and "B" in ab, f"Incomplete LoRA pair for {base_k}"
        out[base_k] = (scale, ab["A"], ab["B"])
    return out


def _apply_lora_inplace(sd: dict, adapter_dir: str, scale_mult: float = 1.0) -> int:
    import torch

    deltas = _load_lora_deltas(adapter_dir, scale_mult=scale_mult)
    matched = 0
    for k, (scale, A, B) in deltas.items():
        if k not in sd:
            raise KeyError(f"LoRA target key {k} not found in model state dict (sample: {list(sd.keys())[:3]})")
        # Compute B @ A in float32 on CUDA for speed & numerical accuracy, then add to CPU bf16 tensor.
        with torch.no_grad():
            dw = (B.to(device="cuda", dtype=torch.float32) @ A.to(device="cuda", dtype=torch.float32)) * scale
            sd[k] = (sd[k].to(torch.float32) + dw.cpu()).to(torch.bfloat16)
            del dw
        matched += 1
    torch.cuda.empty_cache()
    return matched


def _save_sharded(sd: dict, template_dir: str, out_dir: str, max_shard_bytes: int = 5 * 1024**3) -> None:
    from safetensors.torch import save_file

    out_p = Path(out_dir)
    if out_p.exists():
        shutil.rmtree(out_p)
    out_p.mkdir(parents=True, exist_ok=True)

    # Copy config & tokenizer metadata from template_dir
    for f in Path(template_dir).iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, out_p / f.name)

    # Split state dict into <=5GB shards
    shards: list[dict] = []
    cur: dict = {}
    cur_bytes = 0
    total_bytes = 0
    for k, v in sd.items():
        nbytes = v.numel() * v.element_size()
        total_bytes += nbytes
        if cur and cur_bytes + nbytes > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = v.contiguous()
        cur_bytes += nbytes
    if cur:
        shards.append(cur)

    weight_map = {}
    n_shards = len(shards)
    for i, shard in enumerate(shards, start=1):
        fname = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        save_file(shard, str(out_p / fname), metadata={"format": "pt"})
        for k in shard:
            weight_map[k] = fname

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_p / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


def _eval_one_arm_worker(
    model_dir: str,
    arm_name: str,
    temperature: float,
    top_p: float,
    seeds: list[int],
    out_json_path: str,
) -> None:
    """Subprocess worker: runs modal_eval_suite's exact 6-benchmark protocol on model_dir."""
    from runpy import run_path
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    import prompting
    import modal_eval_suite as mes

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

    shipped_path = hf_hub_download(prompting.DATASET, prompting.TASKS_FILE, repo_type="dataset", revision=prompting.REVISION)
    shipped_tasks = [json.loads(l) for l in open(shipped_path) if l.strip() and json.loads(l)["split"] != "train"]
    cedar_path = hf_hub_download(prompting.DATASET, mes.SYNTH_CEDAR_FILE, repo_type="dataset", revision=prompting.REVISION)
    cedar_tasks = [json.loads(l) for l in open(cedar_path) if l.strip()]

    ap_rows = []
    for sp in ("data/development.jsonl", "data/test.jsonl"):
        p = hf_hub_download(mes.AP_DATASET, sp, repo_type="dataset", revision=mes.AP_REV)
        ap_rows.extend(json.loads(l) for l in open(p) if l.strip())
    ap_native = [r for r in ap_rows if r["track"] == "native"]
    ap_lang = [r for r in ap_rows if r["track"] == "language"]

    tok = AutoTokenizer.from_pretrained(model_dir)

    def encode_msgs(msgs: list[dict]) -> TokensPrompt:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        return TokensPrompt(prompt_token_ids=ids)

    shipped_prompts = [encode_msgs(prompting.task_messages(t["prompt"])) for t in shipped_tasks]
    cedar_prompts = [encode_msgs(prompting.task_messages(t["prompt"])) for t in cedar_tasks]
    ap_native_prompts = [encode_msgs(mes._format_ap_prompt(r)) for r in ap_native]
    ap_lang_prompts = [encode_msgs(mes._format_ap_prompt(r)) for r in ap_lang]
    gen_prompts = [encode_msgs([{"role": "user", "content": g["q"]}]) for g in mes.GENERAL_ITEMS]

    max_prompt_tok = max(
        max(len(p["prompt_token_ids"]) for p in shipped_prompts),
        max(len(p["prompt_token_ids"]) for p in cedar_prompts),
        max(len(p["prompt_token_ids"]) for p in ap_native_prompts),
        max(len(p["prompt_token_ids"]) for p in ap_lang_prompts),
    )

    llm = LLM(
        model_dir,
        max_model_len=max(16384, min(32768, max_prompt_tok + 1024)),
        dtype="bfloat16",
        seed=0,
        enable_lora=False,
        gpu_memory_utilization=0.9,
    )

    out_runs = {}
    for s in seeds:
        rname = arm_name if (len(seeds) == 1 and temperature == 0.0) else f"{arm_name}_s{s}"
        print(f"\n=== Evaluating {rname} (T={temperature}, seed={s}) ===", flush=True)
        p_cedar = SamplingParams(temperature=temperature, top_p=top_p if temperature > 0 else 1.0, max_tokens=1024, seed=s)
        p_verdict = SamplingParams(temperature=temperature, top_p=top_p if temperature > 0 else 1.0, max_tokens=16, seed=s)
        p_gen = SamplingParams(temperature=temperature, top_p=top_p if temperature > 0 else 1.0, max_tokens=128, seed=s)

        s_outs = llm.generate(shipped_prompts, p_cedar, use_tqdm=True)
        shipped_res = {}
        for gname, splits in [
            ("pooled_openfga", {"eval", "heldout"}),
            ("eval", {"eval"}),
            ("heldout", {"heldout"}),
            ("openfga_check", {"eval", "heldout"}),
            ("openfga_list_objects", {"eval", "heldout"}),
            ("cedar_probe", {"cedar_probe"}),
        ]:
            sel = [
                (t, o.outputs[0])
                for t, o in zip(shipped_tasks, s_outs)
                if t["split"] in splits
                and (gname not in ("openfga_check", "openfga_list_objects") or t["family"] == gname.replace("_", "-"))
            ]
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

        c_outs = llm.generate(cedar_prompts, p_cedar, use_tqdm=True)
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

        an_outs = llm.generate(ap_native_prompts, p_verdict, use_tqdm=True)
        ap_native_res = mes._score_ap(ap_native, [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in an_outs])

        al_outs = llm.generate(ap_lang_prompts, p_verdict, use_tqdm=True)
        ap_lang_res = mes._score_ap(ap_lang, [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in al_outs])

        g_outs = llm.generate(gen_prompts, p_gen, use_tqdm=True)
        gen_res = mes._score_general(mes.GENERAL_ITEMS, [o.outputs[0].text for o in g_outs])

        out_runs[rname] = {
            "lora": None,
            "shipped": shipped_res,
            "synthetic_cedar_matched": cedar_res,
            "authorization_pairs_native": ap_native_res,
            "authorization_pairs_language": ap_lang_res,
            "general_capability_40": gen_res,
        }
        avg6 = (
            shipped_res["pooled_openfga"]["strict"]
            + shipped_res["cedar_probe"]["strict"]
            + cedar_res["strict"]
            + ap_native_res["all"]["accuracy"]
            + ap_lang_res["all"]["accuracy"]
            + gen_res["overall"]
        ) / 6.0
        print(
            f"  [{rname}] 6Avg={avg6*100:.2f}% | FGA={shipped_res['pooled_openfga']['strict']*100:.2f}% "
            f"(ev={shipped_res['eval']['strict']*100:.1f}%, ho={shipped_res['heldout']['strict']*100:.1f}%, "
            f"chk={shipped_res['openfga_check']['strict']*100:.1f}%, lst={shipped_res['openfga_list_objects']['strict']*100:.1f}%) "
            f"| cp={shipped_res['cedar_probe']['strict']*100:.2f}% | uc={cedar_res['strict']*100:.2f}% "
            f"| APn={ap_native_res['all']['accuracy']*100:.2f}% (alw={ap_native_res['all']['said_allow']*100:.1f}%) "
            f"| APl={ap_lang_res['all']['accuracy']*100:.2f}% | G40={gen_res['overall']*100:.1f}%",
            flush=True,
        )

    Path(out_json_path).write_text(json.dumps(out_runs, indent=2))


@app.function(
    image=image,
    gpu="L40S",
    memory=65536,
    volumes={"/vol": volume},
    timeout=3600,
)
def run_cross_soup_sweep(
    arms: list[tuple[str, float, float]],
    save_if_beats_6avg: float = 0.8380,
) -> dict:
    """Evaluate cross-branch weight blends (1 - alpha_v9) * W_v21_final + alpha_v9 * W_v9_soup35 + lam_pol100 * dW_pol100."""
    import torch
    from huggingface_hub import snapshot_download

    print("1/3 Loading base Mistral-7B & merging sft-v9 + grpo100-soup35 on CPU RAM...", flush=True)
    base_dir = snapshot_download(BASE_MODEL, allow_patterns=["*.safetensors", "*.json"])
    w_v9 = _load_safetensors_dir(base_dir)
    n1 = _apply_lora_inplace(w_v9, V9_SFT, scale_mult=1.0)
    n2 = _apply_lora_inplace(w_v9, V9_GRPO, scale_mult=1.0)
    print(f"  Merged v9 branch: sft_v9={n1} tensors, grpo100_soup35={n2} tensors.", flush=True)

    print("2/3 Loading v21-final & computing delta = W_v9 - W_v21_final...", flush=True)
    w_v21 = _load_safetensors_dir(V21_FINAL)
    assert set(w_v9.keys()) == set(w_v21.keys()), "State dict key mismatch between base/v9 and v21-final!"

    # Compute delta in-place inside w_v9 dict to stay at ~29 GB RAM
    for k in w_v21:
        w_v9[k] = (w_v9[k].to(torch.float32) - w_v21[k].to(torch.float32)).to(torch.bfloat16)
    delta_v9 = w_v9

    pol_deltas = _load_lora_deltas(POL_S100, scale_mult=1.0)
    print(f"  Loaded pol-s100 delta ({len(pol_deltas)} tensors).", flush=True)

    ctx = mp.get_context("spawn")
    all_runs = {}
    best_arm = None
    best_score = (-1.0, -1.0)  # (6avg, pooled_openfga)

    for arm_name, alpha_v9, lam_pol in arms:
        print(f"\n3/3 Materializing {arm_name}: alpha_v9={alpha_v9:.2f}, lam_pol100={lam_pol:.2f}...", flush=True)
        blended = {}
        with torch.no_grad():
            for k in w_v21:
                t = w_v21[k].to(torch.float32)
                if abs(alpha_v9) > 1e-8:
                    t = t + float(alpha_v9) * delta_v9[k].to(torch.float32)
                if abs(lam_pol) > 1e-8 and k in pol_deltas:
                    sc, A, B = pol_deltas[k]
                    dw = (B.to(device="cuda", dtype=torch.float32) @ A.to(device="cuda", dtype=torch.float32)) * (sc * float(lam_pol))
                    t = t + dw.cpu()
                    del dw
                blended[k] = t.to(torch.bfloat16)
        torch.cuda.empty_cache()

        tmp_dir = f"/tmp/cross_eval_{arm_name}"
        _save_sharded(blended, V21_FINAL, tmp_dir)
        del blended
        gc.collect()

        out_json = f"/tmp/res_{arm_name}.json"
        p = ctx.Process(target=_eval_one_arm_worker, args=(tmp_dir, arm_name, 0.0, 0.95, [0], out_json))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Eval subprocess for {arm_name} exited with code {p.exitcode}")

        arm_res = json.loads(Path(out_json).read_text())
        all_runs.update(arm_res)
        r = arm_res[arm_name]
        fga = r["shipped"]["pooled_openfga"]["strict"]
        uc = r["synthetic_cedar_matched"]["strict"]
        avg6 = (
            fga
            + r["shipped"]["cedar_probe"]["strict"]
            + uc
            + r["authorization_pairs_native"]["all"]["accuracy"]
            + r["authorization_pairs_language"]["all"]["accuracy"]
            + r["general_capability_40"]["overall"]
        ) / 6.0

        # Track best Pareto candidate (must beat v21-final 6-bench avg OR clear >=86% FGA & >=85% UC)
        qualifies = (avg6 > save_if_beats_6avg and fga >= 0.846) or (fga >= 0.858 and uc >= 0.85)
        if qualifies and (avg6, fga) > best_score:
            best_score = (avg6, fga)
            best_arm = (arm_name, alpha_v9, lam_pol, avg6, fga, uc)
            print(f"  >>> NEW CROSS-BRANCH LEADER: {arm_name} (6Avg={avg6*100:.2f}%, FGA={fga*100:.2f}%, UC={uc*100:.2f}%)", flush=True)
            # Save winner immediately while tmp_dir is hot
            if Path(OUT_BEST_MODEL).exists():
                shutil.rmtree(OUT_BEST_MODEL)
            shutil.copytree(tmp_dir, OUT_BEST_MODEL)
            volume.commit()
            print(f"  >>> Saved winning merged bf16 model to {OUT_BEST_MODEL}", flush=True)

        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "model": "cross-branch(v21-final x sft-v9-grpo100-soup35 x pol-s100)",
        "temperature": 0.0,
        "top_p": 0.95,
        "seeds": [0],
        "saved_winner": best_arm,
        "runs": all_runs,
    }


V26_SFT = "/vol/adapters/sft-v26-unpacked/checkpoint-1386"
OUT_V26_SOUP_MODEL = "/vol/models/mistral7b-cyber-auth-v26-soup"


@app.function(
    image=image,
    gpu="L40S",
    memory=65536,
    volumes={"/vol": volume},
    timeout=3600,
)
def run_v26_soup_sweep(
    arms: list[tuple[str, float, float]],
    save_if_beats_6avg: float = 0.8380,
) -> dict:
    """Evaluate same-schema weight blends (1 - alpha_v26) * W_v21_final + alpha_v26 * W_sft_v26_ep2 + lam_pol100 * dW_pol100."""
    import torch
    from huggingface_hub import snapshot_download

    print("1/3 Loading base Mistral-7B & merging sft-v26-unpacked ep2.0 on CPU RAM...", flush=True)
    base_dir = snapshot_download(BASE_MODEL, allow_patterns=["*.safetensors", "*.json"])
    w_v26 = _load_safetensors_dir(base_dir)
    n1 = _apply_lora_inplace(w_v26, V26_SFT, scale_mult=1.0)
    print(f"  Merged v26-ep2.0 branch: {n1} tensors.", flush=True)

    print("2/3 Loading v21-final & computing delta = W_v26 - W_v21_final...", flush=True)
    w_v21 = _load_safetensors_dir(V21_FINAL)
    assert set(w_v26.keys()) == set(w_v21.keys()), "State dict key mismatch!"

    for k in w_v21:
        w_v26[k] = (w_v26[k].to(torch.float32) - w_v21[k].to(torch.float32)).to(torch.bfloat16)
    delta_v26 = w_v26

    pol_deltas = _load_lora_deltas(POL_S100, scale_mult=1.0)
    ctx = mp.get_context("spawn")
    all_runs = {}
    best_arm = None
    best_score = (-1.0, -1.0)

    for arm_name, alpha_v26, lam_pol in arms:
        print(f"\n3/3 Materializing {arm_name}: alpha_v26={alpha_v26:.2f}, lam_pol100={lam_pol:.2f}...", flush=True)
        blended = {}
        with torch.no_grad():
            for k in w_v21:
                t = w_v21[k].to(torch.float32)
                if abs(alpha_v26) > 1e-8:
                    t = t + float(alpha_v26) * delta_v26[k].to(torch.float32)
                if abs(lam_pol) > 1e-8 and k in pol_deltas:
                    sc, A, B = pol_deltas[k]
                    dw = (B.to(device="cuda", dtype=torch.float32) @ A.to(device="cuda", dtype=torch.float32)) * (sc * float(lam_pol))
                    t = t + dw.cpu()
                    del dw
                blended[k] = t.to(torch.bfloat16)
        torch.cuda.empty_cache()

        tmp_dir = f"/tmp/v26_eval_{arm_name}"
        _save_sharded(blended, V21_FINAL, tmp_dir)
        del blended
        gc.collect()

        out_json = f"/tmp/res_{arm_name}.json"
        p = ctx.Process(target=_eval_one_arm_worker, args=(tmp_dir, arm_name, 0.0, 0.95, [0], out_json))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Eval subprocess for {arm_name} exited with code {p.exitcode}")

        arm_res = json.loads(Path(out_json).read_text())
        all_runs.update(arm_res)
        r = arm_res[arm_name]
        fga = r["shipped"]["pooled_openfga"]["strict"]
        uc = r["synthetic_cedar_matched"]["strict"]
        avg6 = (
            fga
            + r["shipped"]["cedar_probe"]["strict"]
            + uc
            + r["authorization_pairs_native"]["all"]["accuracy"]
            + r["authorization_pairs_language"]["all"]["accuracy"]
            + r["general_capability_40"]["overall"]
        ) / 6.0
        print(f"  => {arm_name}: 6Avg={avg6*100:.2f}%, FGA={fga*100:.2f}%, UC={uc*100:.2f}%", flush=True)

        if avg6 > save_if_beats_6avg and (avg6, fga) > best_score:
            best_score = (avg6, fga)
            best_arm = (arm_name, alpha_v26, lam_pol, avg6, fga, uc)
            print(f"  >>> NEW V26-SOUP LEADER: {arm_name} (6Avg={avg6*100:.2f}%, FGA={fga*100:.2f}%, UC={uc*100:.2f}%)", flush=True)
            if Path(OUT_V26_SOUP_MODEL).exists():
                shutil.rmtree(OUT_V26_SOUP_MODEL)
            shutil.copytree(tmp_dir, OUT_V26_SOUP_MODEL)
            volume.commit()
            print(f"  >>> Saved winning merged bf16 model to {OUT_V26_SOUP_MODEL}", flush=True)

        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "model": "same-schema-soup(v21-final x sft-v26-ep2 x pol-s100)",
        "temperature": 0.0,
        "top_p": 0.95,
        "seeds": [0],
        "saved_winner": best_arm,
        "runs": all_runs,
    }


@app.local_entrypoint()
def v26_soup(out: str = "results/eval_v26_soup.json") -> None:
    arms = [
        ("v26mix_20", 0.20, 0.00),
        ("v26mix_35", 0.35, 0.00),
        ("v26mix_50", 0.50, 0.00),
        ("v26mix_25_p100_25", 0.25, 0.25),
    ]
    res = run_v26_soup_sweep.remote(arms)
    out_path = HERE / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved v26 soup results to {out_path}")
    print("Winner saved to volume:", res.get("saved_winner"))


@app.local_entrypoint()
def main(out: str = "results/eval_v22_cross_soup.json") -> None:
    arms = [
        ("cross_v9_20", 0.20, 0.00),
        ("cross_v9_35", 0.35, 0.00),
        ("cross_v9_50", 0.50, 0.00),
        ("cross_v9_25_p100_25", 0.25, 0.25),
    ]
    res = run_cross_soup_sweep.remote(arms)
    out_path = HERE / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved cross-branch soup results to {out_path}")
    print("Winner saved to volume:", res.get("saved_winner"))
