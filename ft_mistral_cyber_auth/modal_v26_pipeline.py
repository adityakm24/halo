"""Stage 1+2 v26 Unpacked + Frontier-GRPO Pipeline for Mistral-7B-Instruct-v0.3 on Modal.

Key upgrades over v21 (which capped at 84.6% OpenFGA / 64.7% AP-native due to packing=true 85%-Cedar skew):
  1. prep_sft_v26: Builds /vol/data/sft_v26_unpacked.jsonl combining:
       - All 10,595 rows of train/sft_v21.jsonl (0 SHA-256 collisions)
       - All disjoint extra OpenFGA tasks from synthetic_openfga/tasks.jsonl
       - All disjoint engine-verified (reward >= 0.9999) OpenFGA tasks from train/offline_grpo_v10..v24.jsonl
     Also audits exact per-family row & output-token shares and checks Halo scripts/training/sft.py settings.
  2. rollout_grpo_v26: Pure on-policy G=12 strict-anchored hybrid rollouts (0.70*strict + 0.30*dense)
     on a balanced hard OpenFGA + Cedar frontier pool, keeping top-4 + bottom-4 = 8 completions per group.

Usage:
    modal --profile halosas3 run modal_v26_pipeline.py::prep_sft
    modal --profile halosas3 run modal_v26_pipeline.py::rollout --model /vol/models/sft-v26-merged --out /vol/data/offline_grpo_v26_r1.jsonl
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DATASET = "adityakm24/cyber-auth-halo-dataset"

app = modal.App("mistral-cyber-auth-v26-pipeline")
volume = modal.Volume.from_name("mistral-cyber-auth", create_if_missing=True)

halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("prompting")
    .add_local_dir(HERE / "upstream", "/root/upstream")
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("prompting")
    .add_local_dir(HERE / "upstream", "/root/upstream")
)


def _sha256(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()


def _extract_user_content(prompt_msgs: list[dict]) -> str:
    # Handles both [system, user, assistant] and [system, user] and [user]
    users = [m["content"] for m in prompt_msgs if m.get("role") == "user"]
    return users[-1] if users else ""


def _parse_verdict(text: str) -> str | None:
    s = text.strip().upper()
    if not s:
        return None
    first = s.split()[0].strip(".,!?:;\"'`")
    if first in ("ALLOW", "ALLOWED", "TRUE", "YES", "PERMIT"):
        return "ALLOW"
    if first in ("DENY", "DENIED", "BLOCK", "BLOCKED", "FALSE", "NO", "FORBID"):
        return "BLOCK"
    return None


@app.function(image=halo_image, cpu=4.0, memory=16384, timeout=1800, volumes={"/vol": volume})
def prep_sft_v26(out_jsonl: str = "/vol/data/sft_v26_unpacked.jsonl", seed: int = 46) -> dict:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    import prompting

    rng = random.Random(seed)

    # 0. Inspect Halo scripts/training/sft.py key flags so our YAML is 100% exact
    sft_py = Path("/workspace/scripts/training/sft.py").read_text()
    sft_py_hints = [
        line.strip()
        for line in sft_py.splitlines()
        if any(k in line for k in ("packing", "average_tokens", "assistant_only_loss", "train_on_completions_only", "per_device_train_batch_size"))
    ][:25]

    # 1. Build strict zero-leakage eval/test prompt guard set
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

    # 2. Load base train/sft_v21.jsonl (10,595 rows)
    sft_p = hf_hub_download(DATASET, "train/sft_v21.jsonl", repo_type="dataset")
    v21_rows = [json.loads(l) for l in open(sft_p) if l.strip()]

    all_rows: list[dict] = []
    seen_hashes = set()
    collisions = 0
    fga_sys = ""

    for r in v21_rows:
        msgs = r["prompt"]
        usr = _extract_user_content(msgs)
        h = _sha256(usr)
        if h in forbidden_hashes:
            collisions += 1
            continue
        seen_hashes.add(h)
        if r.get("family") == "openfga-check" and not fga_sys and msgs[0].get("role") == "system":
            fga_sys = msgs[0]["content"]
        all_rows.append({
            "family": r.get("family", "unknown"),
            "source": r.get("source", "sft_v21"),
            "prompt": msgs,
        })

    # 3. Add disjoint extra OpenFGA tasks from synthetic_openfga/tasks.jsonl
    synth_fga_p = hf_hub_download(DATASET, "synthetic_openfga/tasks.jsonl", repo_type="dataset")
    extra_synth_fga = 0
    for line in open(synth_fga_p):
        if not line.strip():
            continue
        t = json.loads(line)
        h = _sha256(t["prompt"])
        if h in forbidden_hashes or h in seen_hashes:
            continue
        seen_hashes.add(h)
        all_rows.append({
            "family": t["family"],
            "source": "synthetic_openfga_extra",
            "prompt": [
                {"role": "system", "content": fga_sys},
                {"role": "user", "content": t["prompt"]},
                {"role": "assistant", "content": t["answer"]},
            ],
        })
        extra_synth_fga += 1

    # 4. Add disjoint engine-verified (reward >= 0.9999 exact-match) OpenFGA tasks from train/offline_grpo_v10..v24.jsonl
    #    These include wildcard_seed303, compact_openfga_404, disallowed_openfga_505, and hard frontier OpenFGA tasks!
    extra_grpo_fga = 0
    grpo_files = [
        f"train/offline_grpo_v{v}.jsonl"
        for v in (10, 12, 15, 16, 17, 18, 19, 21, 22, 23, 24)
    ]
    for gf in grpo_files:
        try:
            gp = hf_hub_download(DATASET, gf, repo_type="dataset")
        except Exception:
            continue
        for line in open(gp):
            if not line.strip():
                continue
            row = json.loads(line)
            fam = row.get("family", "")
            if fam not in ("openfga-check", "openfga-list-objects"):
                continue
            p_msgs = row.get("prompt") or []
            usr = _extract_user_content(p_msgs)
            if not usr:
                continue
            h = _sha256(usr)
            if h in forbidden_hashes or h in seen_hashes:
                continue
            # Find a strict reward == 1.0 completion (mathematically identical to exact oracle match under grading.py)
            comps = row.get("completions") or []
            rews = row.get("rewards") or []
            oracle_ans = None
            for c, rw in zip(comps, rews):
                if float(rw) >= 0.9999:
                    if isinstance(c, list) and c and isinstance(c[-1], dict):
                        txt = c[-1].get("content", "").strip()
                    elif isinstance(c, str):
                        txt = c.strip()
                    else:
                        txt = ""
                    # Validate compact JSON cleanly
                    try:
                        parsed = json.loads(txt)
                        if isinstance(parsed, dict) and ("decisions" in parsed or "objects" in parsed):
                            oracle_ans = json.dumps(parsed, separators=(",", ":"))
                            break
                    except Exception:
                        continue
            if oracle_ans is None:
                continue
            seen_hashes.add(h)
            sys_txt = p_msgs[0]["content"] if (p_msgs and p_msgs[0].get("role") == "system") else fga_sys
            all_rows.append({
                "family": fam,
                "source": f"grpo_oracle_{Path(gf).stem}",
                "prompt": [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": usr},
                    {"role": "assistant", "content": oracle_ans},
                ],
            })
            extra_grpo_fga += 1

    # Shuffle cleanly
    rng.shuffle(all_rows)

    # Audit per-family row count and output-token shares
    tok = AutoTokenizer.from_pretrained(MODEL)
    by_fam = Counter()
    by_src = Counter()
    tok_by_fam = Counter()
    verdict_bal = Counter()

    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as out:
        for r in all_rows:
            folded = prompting.fold(r["prompt"])
            out.write(json.dumps({"prompt": folded}, ensure_ascii=False) + "\n")
            fam = r["family"]
            by_fam[fam] += 1
            by_src[r["source"]] += 1
            ans = r["prompt"][-1]["content"]
            tok_by_fam[fam] += len(tok.encode(ans, add_special_tokens=False))
            if "verdict" in fam:
                verdict_bal[_parse_verdict(ans) or "OTHER"] += 1

    volume.commit()
    total_tok = sum(tok_by_fam.values()) or 1
    stats = {
        "total_rows": len(all_rows),
        "base_v21_rows": len(v21_rows),
        "extra_synth_fga": extra_synth_fga,
        "extra_grpo_oracle_fga": extra_grpo_fga,
        "collisions_dropped": collisions,
        "forbidden_eval_prompts": len(forbidden_hashes),
        "by_family": dict(by_fam),
        "output_tok_share_pct": {k: round(100.0 * v / total_tok, 2) for k, v in tok_by_fam.items()},
        "verdict_balance": dict(verdict_bal),
        "sft_py_hints": sft_py_hints,
        "out_jsonl": out_jsonl,
    }
    print("Prepared sft_v26_unpacked:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.function(image=vllm_image, gpu="L40S", memory=65536, timeout=3 * 3600, volumes={"/vol": volume})
def rollout_grpo_v26(
    model_path: str = "/vol/models/mistral7b-cyber-auth-v21-final",
    out_jsonl: str = "/vol/data/offline_grpo_v27_frontier.jsonl",
    n_samples: int = 12,
    keep_k: int = 8,
    w_strict: float = 0.70,
    temp_fga: float = 1.0,
    temp_cedar: float = 0.9,
    seed: int = 52,
    max_fga_groups: int = 650,
    max_cedar_groups: int = 350,
    max_verdict_groups: int = 100,
) -> dict:
    """Balanced hard frontier GRPO rollout generator (~60% OpenFGA incl. 605 fresh hard tasks, ~31% Cedar, ~9% Verdict anchors)."""
    from runpy import run_path
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import prompting

    rng = random.Random(seed)
    grader = run_path("/root/upstream/grading.py")

    def parse_json(text: str):
        try:
            return grader["parse_answer"](text)
        except Exception:
            return None

    def dense_score(family: str, exp, got) -> float:
        if got is None or not isinstance(got, dict):
            return 0.0
        if family == "cedar_authorization":
            exp_r = exp.get("results", [])
            sub_r = got.get("results")
            if not isinstance(sub_r, list) or not exp_r:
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
        if family == "openfga-check":
            exp_d = exp.get("decisions", [])
            sub_d = got.get("decisions")
            if not isinstance(sub_d, list) or not exp_d:
                return 0.0
            return sum(i < len(sub_d) and sub_d[i] is e for i, e in enumerate(exp_d)) / len(exp_d)
        if family == "openfga-list-objects":
            exp_o = set(exp.get("objects", []))
            sub_o = got.get("objects")
            if not isinstance(sub_o, list):
                return 0.0
            sub_s = set(sub_o)
            if not exp_o and not sub_s:
                return 1.0
            if not exp_o or not sub_s:
                return 0.0
            inter = len(exp_o & sub_s)
            return (2.0 * inter) / (len(exp_o) + len(sub_s))
        return float(grader["reward"](exp, got))

    # Strict eval/test leakage guard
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
    sft_rows = [json.loads(l) for l in open(sft_p) if l.strip()]

    fresh_fga_pool: list[dict] = []
    sft_fga_pool: list[dict] = []
    cedar_pool: list[dict] = []
    verdict_pool: list[dict] = []
    seen = set()
    fga_sys = ""

    for r in sft_rows:
        usr = _extract_user_content(r["prompt"])
        h = _sha256(usr)
        if h in forbidden_hashes or h in seen:
            continue
        seen.add(h)
        fam = r.get("family", "")
        if fam in ("openfga-check", "openfga-list-objects"):
            if fam == "openfga-check" and not fga_sys and r["prompt"][0].get("role") == "system":
                fga_sys = r["prompt"][0]["content"]
            sft_fga_pool.append(r)
        elif fam == "cedar_authorization":
            cedar_pool.append(r)
        elif "verdict" in fam:
            verdict_pool.append(r)

    # Add disjoint synthetic_openfga extras (prioritized in fresh_fga_pool!)
    synth_fga_p = hf_hub_download(DATASET, "synthetic_openfga/tasks.jsonl", repo_type="dataset")
    for line in open(synth_fga_p):
        if not line.strip():
            continue
        t = json.loads(line)
        h = _sha256(t["prompt"])
        if h in forbidden_hashes or h in seen:
            continue
        seen.add(h)
        fresh_fga_pool.append({
            "family": t["family"],
            "source": "synthetic_openfga_extra",
            "prompt": [
                {"role": "system", "content": fga_sys},
                {"role": "user", "content": t["prompt"]},
                {"role": "assistant", "content": t["answer"]},
            ],
        })

    # Add ALL disjoint engine-verified (reward >= 0.9999) hard OpenFGA tasks from train/offline_grpo_v10..v24.jsonl
    # Includes wildcard_seed303, compact_openfga_404, disallowed_openfga_505!
    grpo_files = [f"train/offline_grpo_v{v}.jsonl" for v in (10, 12, 15, 16, 17, 18, 19, 21, 22, 23, 24)]
    for gf in grpo_files:
        try:
            gp = hf_hub_download(DATASET, gf, repo_type="dataset")
        except Exception:
            continue
        for line in open(gp):
            if not line.strip():
                continue
            row = json.loads(line)
            fam = row.get("family", "")
            if fam not in ("openfga-check", "openfga-list-objects"):
                continue
            p_msgs = row.get("prompt") or []
            usr = _extract_user_content(p_msgs)
            if not usr:
                continue
            h = _sha256(usr)
            if h in forbidden_hashes or h in seen:
                continue
            comps = row.get("completions") or []
            rews = row.get("rewards") or []
            oracle_ans = None
            for c, rw in zip(comps, rews):
                if float(rw) >= 0.9999:
                    if isinstance(c, list) and c and isinstance(c[-1], dict):
                        txt = c[-1].get("content", "").strip()
                    elif isinstance(c, str):
                        txt = c.strip()
                    else:
                        txt = ""
                    try:
                        parsed = json.loads(txt)
                        if isinstance(parsed, dict) and ("decisions" in parsed or "objects" in parsed):
                            oracle_ans = json.dumps(parsed, separators=(",", ":"))
                            break
                    except Exception:
                        continue
            if oracle_ans is None:
                continue
            seen.add(h)
            sys_txt = p_msgs[0]["content"] if (p_msgs and p_msgs[0].get("role") == "system") else fga_sys
            fresh_fga_pool.append({
                "family": fam,
                "source": f"grpo_oracle_{Path(gf).stem}",
                "prompt": [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": usr},
                    {"role": "assistant", "content": oracle_ans},
                ],
            })

    # Always include 100% of fresh_fga_pool (unseen in SFT!) + up to 2,900 sft_fga_pool + 1,200 Cedar + 800 Verdicts
    rng.shuffle(fresh_fga_pool)
    rng.shuffle(sft_fga_pool)
    rng.shuffle(cedar_pool)
    rng.shuffle(verdict_pool)
    fga_sel = fresh_fga_pool + sft_fga_pool[:max(0, 3500 - len(fresh_fga_pool))]
    pool = fga_sel + cedar_pool[:1200] + verdict_pool[:800]
    rng.shuffle(pool)
    print(
        f"Rolling out {len(pool)} prompts (fresh_FGA={len(fresh_fga_pool)}, sft_FGA={len(fga_sel)-len(fresh_fga_pool)}, "
        f"Cedar={min(1200, len(cedar_pool))}, Verdict={min(800, len(verdict_pool))}) x {n_samples}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(model_path)
    folded_prompts = []
    tok_prompts = []
    for r in pool:
        p_msgs = prompting.fold(r["prompt"][:-1])
        folded_prompts.append(p_msgs)
        ids = tok.apply_chat_template(p_msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        tok_prompts.append(TokensPrompt(prompt_token_ids=ids))

    max_ptok = max(len(p["prompt_token_ids"]) for p in tok_prompts)
    llm = LLM(
        model_path,
        max_model_len=max(16384, min(32768, max_ptok + 1024)),
        dtype="bfloat16",
        seed=seed,
        gpu_memory_utilization=0.9,
    )

    fga_idx = [i for i, r in enumerate(pool) if r["family"] in ("openfga-check", "openfga-list-objects")]
    ced_idx = [i for i, r in enumerate(pool) if r["family"] == "cedar_authorization"]
    ver_idx = [i for i, r in enumerate(pool) if "verdict" in r["family"]]
    sp_fga = SamplingParams(n=n_samples, temperature=temp_fga, top_p=0.98, max_tokens=256, seed=seed)
    sp_ced = SamplingParams(n=n_samples, temperature=temp_cedar, top_p=0.95, max_tokens=1024, seed=seed)
    sp_ver = SamplingParams(n=n_samples, temperature=1.25, top_p=0.98, max_tokens=16, seed=seed)

    outs_by_idx = {}
    for i, o in zip(fga_idx, llm.generate([tok_prompts[i] for i in fga_idx], sp_fga, use_tqdm=True)):
        outs_by_idx[i] = o.outputs
    for i, o in zip(ced_idx, llm.generate([tok_prompts[i] for i in ced_idx], sp_ced, use_tqdm=True)):
        outs_by_idx[i] = o.outputs
    if ver_idx:
        for i, o in zip(ver_idx, llm.generate([tok_prompts[i] for i in ver_idx], sp_ver, use_tqdm=True)):
            outs_by_idx[i] = o.outputs

    kept_fresh_fga, kept_sft_fga, kept_cedar, kept_verdict = [], [], [], []
    w_dense = 1.0 - w_strict
    for i, r in enumerate(pool):
        fam = r["family"]
        src = r.get("source", "")
        if "verdict" in fam:
            exp_v = _parse_verdict(r["prompt"][-1]["content"])
            if not exp_v:
                continue
            scored = []
            for c in outs_by_idx[i]:
                got_v = _parse_verdict(c.text)
                rw = 1.0 if got_v == exp_v else 0.0
                scored.append((rw, rw, c.text))
            scored.sort(key=lambda x: x[0], reverse=True)
            spread = scored[0][0] - scored[-1][0]
            if spread < 0.5:
                continue
            half = keep_k // 2
            sel = scored[:half] + scored[-half:]
            row = {
                "prompt": folded_prompts[i],
                "completions": [[{"role": "assistant", "content": x[2]}] for x in sel],
                "rewards": [x[0] for x in sel],
                "family": fam,
                "expected_verdict": exp_v,
            }
            kept_verdict.append((spread, exp_v, row))
            continue

        exp = grader["parse_answer"](r["prompt"][-1]["content"])
        scored = []
        for c in outs_by_idx[i]:
            got = parse_json(c.text)
            st = float(grader["reward"](exp, got))
            dn = dense_score(fam, exp, got)
            rw = round(w_strict * st + w_dense * dn, 6)
            scored.append((rw, st, c.text))
        scored.sort(key=lambda x: x[0], reverse=True)
        spread = scored[0][0] - scored[-1][0]
        if spread < 0.12:
            continue
        half = keep_k // 2
        sel = scored[:half] + scored[-half:]
        row = {
            "prompt": folded_prompts[i],
            "completions": [[{"role": "assistant", "content": x[2]}] for x in sel],
            "rewards": [x[0] for x in sel],
            "family": fam,
        }
        if fam == "cedar_authorization":
            kept_cedar.append((spread, row))
        elif src.startswith("grpo_oracle_") or src == "synthetic_openfga_extra":
            kept_fresh_fga.append((spread, row))
        else:
            kept_sft_fga.append((spread, row))

    # Prioritize fresh unseen-in-SFT OpenFGA groups FIRST, then fill remaining OpenFGA quota with highest-spread sft_fga
    kept_fresh_fga.sort(key=lambda x: x[0], reverse=True)
    kept_sft_fga.sort(key=lambda x: x[0], reverse=True)
    kept_cedar.sort(key=lambda x: x[0], reverse=True)
    fga_selected = [r for _, r in kept_fresh_fga[:max_fga_groups]]
    if len(fga_selected) < max_fga_groups:
        fga_selected.extend(r for _, r in kept_sft_fga[: max_fga_groups - len(fga_selected)])

    # Calibrated ALLOW/BLOCK verdict anchor balance (~58% ALLOW / 42% BLOCK)
    v_allow = [r for _, ev, r in kept_verdict if ev == "ALLOW"]
    v_block = [r for _, ev, r in kept_verdict if ev == "BLOCK"]
    rng.shuffle(v_allow)
    rng.shuffle(v_block)
    n_va = min(len(v_allow), int(round(max_verdict_groups * 0.58)))
    n_vb = min(len(v_block), max_verdict_groups - n_va)
    verdict_selected = v_allow[:n_va] + v_block[:n_vb]

    final_rows = fga_selected + [r for _, r in kept_cedar[:max_cedar_groups]] + verdict_selected
    rng.shuffle(final_rows)

    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for row in final_rows:
            row.pop("expected_verdict", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()

    stats = {
        "model_path": model_path,
        "total_rolled_out": len(pool),
        "raw_non_degenerate_fresh_fga": len(kept_fresh_fga),
        "raw_non_degenerate_sft_fga": len(kept_sft_fga),
        "raw_non_degenerate_cedar": len(kept_cedar),
        "raw_non_degenerate_verdict": len(kept_verdict),
        "written_fresh_fga": min(len(kept_fresh_fga), max_fga_groups),
        "written_fga_total": len(fga_selected),
        "written_cedar": min(len(kept_cedar), max_cedar_groups),
        "written_verdict_allow": n_va,
        "written_verdict_block": n_vb,
        "total_written": len(final_rows),
        "out_jsonl": out_jsonl,
    }
    print("Frontier GRPO rollout complete:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.function(image=halo_image, cpu=4.0, memory=16384, timeout=600, volumes={"/vol": volume})
def prep_sft_v29_verdict_pure(out_jsonl: str = "/vol/data/sft_v29_verdict_pure.jsonl", seed: int = 49) -> dict:
    """Pure 100%-verdict unpacked calibration dataset from train/sft_v21.jsonl (0 eval/AP leakage).

    Extracts all 2,950 single-token verdict rows (1,600 openfga-verdict + 800 openfga-verdict-conditioned
    + 550 cedar-verdict; 57.5% ALLOW) with zero long Cedar JSON rows in batch so token-averaged loss
    gives 100% gradient to OpenFGA & Cedar verdict reasoning and eliminates the -5.125-nat BLOCK bias.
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
    rows = []
    by_family = Counter()
    allow_n = 0
    block_n = 0
    collisions = 0
    for line in open(sft_p):
        if not line.strip():
            continue
        r = json.loads(line)
        fam = r.get("family", "")
        if "verdict" not in fam:
            continue
        usr = _extract_user_content(r["prompt"])
        if _sha256(usr) in forbidden_hashes:
            collisions += 1
            continue
        ans = r["prompt"][-1]["content"].strip()
        v = _parse_verdict(ans)
        if v == "ALLOW":
            allow_n += 1
        elif v == "BLOCK":
            block_n += 1
        by_family[fam] += 1
        rows.append({"prompt": prompting.fold(r["prompt"])})

    rng.shuffle(rows)
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()

    stats = {
        "out_jsonl": out_jsonl,
        "total_rows": len(rows),
        "by_family": dict(by_family),
        "allow_n": allow_n,
        "block_n": block_n,
        "allow_rate": round(allow_n / max(1, allow_n + block_n), 4),
        "collisions": collisions,
    }
    print("Prepared sft_v29_verdict_pure:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.local_entrypoint()
def prep_v29(out: str = "/vol/data/sft_v29_verdict_pure.jsonl") -> None:
    stats = prep_sft_v29_verdict_pure.remote(out)
    print(json.dumps(stats, indent=2))


@app.local_entrypoint()
def prep_sft(out: str = "/vol/data/sft_v26_unpacked.jsonl") -> None:
    stats = prep_sft_v26.remote(out)
    print(json.dumps(stats, indent=2))


@app.local_entrypoint()
def rollout(
    model: str = "/vol/models/sft-v26-merged",
    out: str = "/vol/data/offline_grpo_v26_r1.jsonl",
    w_strict: float = 0.70,
    seed: int = 52,
) -> None:
    stats = rollout_grpo_v26.remote(model_path=model, out_jsonl=out, w_strict=w_strict, seed=seed)
    print(json.dumps(stats, indent=2))
