#!/usr/bin/env python3
"""Stdlib-only reproducible evaluator for ft-mistral (Mistral-7B-Instruct-v0.3 Cyber-Auth).

Installs nothing and needs no tokens: uses only the Python standard library,
`prompting.py`, and the unmodified vendored `upstream/grading.py`.

Evaluates any OpenAI-compatible vLLM endpoint on:
  - Held-Out OpenFGA (`eval` + `heldout` pooled, n=156, union-find component-disjoint)
  - `cedar_probe` (n=61, in-distribution Cedar)
  - Domain-disjoint Unseen Cedar (`synthetic_cedar_matched`, n=200)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import prompting
from upstream import grading


def _load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _chat_completion(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: int = 180,
) -> tuple[str, int, str]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if temperature > 0:
        payload["top_p"] = 0.95
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = body["choices"][0]
            content = choice["message"].get("content") or ""
            finish = choice.get("finish_reason") or ""
            usage = body.get("usage") or {}
            comp_tok = int(usage.get("completion_tokens", 0))
            return content, comp_tok, finish
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            if attempt == 2:
                raise RuntimeError(f"vLLM request failed after 3 attempts: {exc}") from exc
            time.sleep(2.0 * (attempt + 1))
    raise AssertionError("unreachable")


def _score_split(
    name: str,
    rows: list[dict],
    base_url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    workers: int,
) -> tuple[dict, list[dict]]:
    def _one(row: dict) -> dict:
        msgs = prompting.task_messages(row["prompt"])
        text, comp_tok, finish = _chat_completion(
            base_url=base_url,
            model=model,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
        expected = grading.parse_answer(row["answer"]) if isinstance(row["answer"], str) else row["answer"]
        valid_json = False
        strict = 0
        try:
            parsed = grading.parse_answer(text)
            valid_json = True
            strict = grading.reward(expected, parsed)
        except Exception:
            pass
        return {
            "split": name,
            "task_id": row["task_id"],
            "family": row.get("family"),
            "seed": seed,
            "strict": strict,
            "valid_json": int(valid_json),
            "truncated": int(finish == "length"),
            "completion_tokens": comp_tok,
            "output": text,
        }

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_one, rows))
    elapsed = time.time() - t0
    n = len(records)
    summary = {
        "n": n,
        "strict": round(sum(r["strict"] for r in records) / max(n, 1), 6),
        "valid_json": round(sum(r["valid_json"] for r in records) / max(n, 1), 6),
        "truncated": round(sum(r["truncated"] for r in records) / max(n, 1), 6),
        "mean_tokens": round(sum(r["completion_tokens"] for r in records) / max(n, 1), 2),
        "elapsed_s": round(elapsed, 2),
    }
    return summary, records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trajectories", type=Path, required=True)
    args = ap.parse_args()

    shipped = _load_jsonl(args.data_dir / "shipped_tasks.jsonl")
    unseen_cedar = _load_jsonl(args.data_dir / "synthetic_cedar_matched.jsonl")

    eval_rows = [r for r in shipped if r.get("split") == "eval"]
    heldout_rows = [r for r in shipped if r.get("split") == "heldout"]
    cedar_probe_rows = [r for r in shipped if r.get("split") == "cedar_probe"]
    assert len(eval_rows) == 78 and len(heldout_rows) == 78 and len(cedar_probe_rows) == 61 and len(unseen_cedar) == 200, (
        f"Unexpected split counts: eval={len(eval_rows)} heldout={len(heldout_rows)} "
        f"cedar_probe={len(cedar_probe_rows)} unseen_cedar={len(unseen_cedar)}"
    )

    target_splits = {
        "eval": eval_rows,
        "heldout": heldout_rows,
        "pooled_openfga": eval_rows + heldout_rows,
        "cedar_probe": cedar_probe_rows,
        "unseen_cedar": unseen_cedar,
    }

    per_seed = []
    all_records = []
    for seed in range(args.seeds):
        seed_res = {}
        # Run eval, heldout, cedar_probe, unseen_cedar once each; pool eval+heldout exactly
        s_eval, r_eval = _score_split("eval", eval_rows, args.base_url, args.model, args.max_tokens, args.temperature, seed, args.workers)
        s_ho, r_ho = _score_split("heldout", heldout_rows, args.base_url, args.model, args.max_tokens, args.temperature, seed, args.workers)
        r_pool = r_eval + r_ho
        n_pool = len(r_pool)
        s_pool = {
            "n": n_pool,
            "strict": round(sum(r["strict"] for r in r_pool) / max(n_pool, 1), 6),
            "valid_json": round(sum(r["valid_json"] for r in r_pool) / max(n_pool, 1), 6),
            "truncated": round(sum(r["truncated"] for r in r_pool) / max(n_pool, 1), 6),
            "mean_tokens": round(sum(r["completion_tokens"] for r in r_pool) / max(n_pool, 1), 2),
        }
        s_cp, r_cp = _score_split("cedar_probe", cedar_probe_rows, args.base_url, args.model, args.max_tokens, args.temperature, seed, args.workers)
        s_uc, r_uc = _score_split("unseen_cedar", unseen_cedar, args.base_url, args.model, args.max_tokens, args.temperature, seed, args.workers)
        seed_res = {
            "seed": seed,
            "eval": s_eval,
            "heldout": s_ho,
            "pooled_openfga": s_pool,
            "cedar_probe": s_cp,
            "unseen_cedar": s_uc,
        }
        per_seed.append(seed_res)
        all_records.extend(r_eval + r_ho + r_cp + r_uc)
        print(
            f"[seed={seed}] pooled_openfga={s_pool['strict']:.4f} "
            f"(eval={s_eval['strict']:.4f}, heldout={s_ho['strict']:.4f}) | "
            f"cedar_probe={s_cp['strict']:.4f} | unseen_cedar={s_uc['strict']:.4f} "
            f"(mean_tok={s_uc['mean_tokens']:.1f})",
            flush=True,
        )

    agg = {}
    for k in ("pooled_openfga", "eval", "heldout", "cedar_probe", "unseen_cedar"):
        vals = [s[k]["strict"] for s in per_seed]
        toks = [s[k]["mean_tokens"] for s in per_seed]
        agg[k] = {
            "n": target_splits[k].__len__(),
            "mean_strict": round(sum(vals) / len(vals), 6),
            "min_strict": round(min(vals), 6),
            "max_strict": round(max(vals), 6),
            "mean_tokens": round(sum(toks) / len(toks), 2),
        }

    out_obj = {
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seeds": args.seeds,
        "aggregate": agg,
        "per_seed": per_seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n")
    with args.trajectories.open("w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {args.out} and {args.trajectories}", flush=True)


if __name__ == "__main__":
    main()
