"""Builds a per-family label-balanced SFT dataset, optionally merged with synthetic OpenFGA.

    python -m ft_cyber_auth.balance \\
        --shipped data/cyber_auth/tasks.jsonl \\
        --synthetic-openfga synthetic-openfga-data/sft.jsonl \\
        --out data/cyber_auth/sft_balanced_v2.jsonl

Unlike aggregate balancing (which fixed OpenFGA's ALLOW rate while leaving Cedar
deny-collapsed at 46/46 BLOCK on AuthorizationPairs), this balances each family
independently and writes a reproducible provenance report beside the JSONL.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


from ft_cyber_auth.score import SYSTEM_PROMPT as JSON_SYSTEM_PROMPT
from ft_cyber_auth.synthetic.openfga.model import (
    Computed,
    Difference,
    Direct,
    Intersection,
    Model,
    Restriction,
    Traverse,
    TypeDef,
    Union,
)
from ft_cyber_auth.transfer import SYSTEM_PROMPT as VERDICT_SYSTEM_PROMPT


def parse_openfga_dsl_to_json(dsl: str) -> dict[str, Any]:
    """Parses OpenFGA 1.1 DSL into its exact OpenFGA JSON authorization_model."""

    def _parse_restriction(tok: str) -> Restriction:
        tok = tok.strip()
        if tok.endswith(":*"):
            return Restriction(tok[:-2], wildcard=True)
        if "#" in tok:
            t, r = tok.split("#", 1)
            return Restriction(t, relation=r)
        return Restriction(tok)

    def _split_top(s: str, sep: str) -> list[str]:
        parts, buf, depth, br = [], [], 0, 0
        i = 0
        while i < len(s):
            c = s[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == "[":
                br += 1
            elif c == "]":
                br -= 1
            if depth == 0 and br == 0 and s[i:].startswith(sep):
                parts.append("".join(buf).strip())
                buf = []
                i += len(sep)
                continue
            buf.append(c)
            i += 1
        parts.append("".join(buf).strip())
        return parts

    def _parse_expr(expr: str):
        expr = expr.strip()
        while expr.startswith("(") and expr.endswith(")"):
            depth = 0
            balanced = True
            for i, ch in enumerate(expr):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                if depth == 0 and i < len(expr) - 1:
                    balanced = False
                    break
            if balanced:
                expr = expr[1:-1].strip()
            else:
                break
        if " but not " in expr:
            bn = _split_top(expr, " but not ")
            if len(bn) == 2:
                return Difference(_parse_expr(bn[0]), _parse_expr(bn[1]))
        ors = _split_top(expr, " or ")
        if len(ors) > 1:
            return Union(tuple(_parse_expr(p) for p in ors))
        ands = _split_top(expr, " and ")
        if len(ands) > 1:
            return Intersection(tuple(_parse_expr(p) for p in ands))
        if expr.startswith("[") and expr.endswith("]"):
            rs = tuple(_parse_restriction(x) for x in expr[1:-1].split(",") if x.strip())
            return Direct(rs)
        if " from " in expr:
            rel, tupleset = expr.split(" from ", 1)
            return Traverse(rel.strip(), tupleset.strip())
        return Computed(expr)

    types: list[TypeDef] = []
    cur_type: str | None = None
    cur_rels: list[tuple[str, Any]] = []
    for raw in dsl.splitlines():
        line = raw.strip()
        if not line or line in ("model", "schema 1.1", "relations"):
            continue
        if line.startswith("type "):
            if cur_type is not None:
                types.append(TypeDef(cur_type, tuple(cur_rels)))
            cur_type = line[5:].strip()
            cur_rels = []
        elif line.startswith("define "):
            name, expr = line[7:].split(":", 1)
            cur_rels.append((name.strip(), _parse_expr(expr)))
    if cur_type is not None:
        types.append(TypeDef(cur_type, tuple(cur_rels)))
    return Model(tuple(types)).as_json()


def _cedar_allow_share(answer_str: str) -> float:
    obj = json.loads(answer_str)
    results = obj.get("results", [])
    if not results:
        return 0.0
    allows = sum(1 for r in results if r.get("decision") == "allow")
    return allows / len(results)


def _openfga_check_true_share(answer_str: str) -> float:
    obj = json.loads(answer_str)
    decisions = obj.get("decisions", [])
    if not decisions:
        return 0.0
    return sum(1 for d in decisions if d is True) / len(decisions)


def _as_sft_row(
    prompt: str,
    answer: str,
    family: str,
    task_id: str,
    source: str,
    *,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": answer})
    return {
        "prompt": messages,
        "family": family,
        "task_id": task_id,
        "source": source,
    }


def _extract_single_check_verdicts(
    synth_tasks: list[dict[str, Any]],
    rng: random.Random,
    *,
    limit: int,
    target_allow_share: float = 0.55,
    include_system_prompt: bool = True,
    model_format: str = "dsl",
) -> list[dict[str, Any]]:
    """Derives format-diverse single-check ALLOW/BLOCK rows from synthetic OpenFGA check tasks."""
    allows: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    sys_prompt = VERDICT_SYSTEM_PROMPT if include_system_prompt else None

    for task in synth_tasks:
        if task.get("family") != "openfga-check":
            continue
        prompt = task["prompt"]
        model_idx = prompt.find("\nmodel\n")
        stored_idx = prompt.find("\nStored relationships:\n")
        checks_idx = prompt.find("\nAccess checks in order:\n")
        if model_idx < 0 or stored_idx < 0 or checks_idx < 0:
            continue
        model_dsl = prompt[model_idx + 1 : stored_idx].strip()
        if model_format == "json":
            model_body = json.dumps(parse_openfga_dsl_to_json(model_dsl), ensure_ascii=False)
        else:
            model_body = model_dsl
        stored_line = prompt[stored_idx + len("\nStored relationships:\n") : checks_idx].strip().splitlines()[0]
        checks_line = prompt[checks_idx + len("\nAccess checks in order:\n") :].strip().splitlines()[0]
        try:
            stored_raw = json.loads(stored_line)
            checks_raw = json.loads(checks_line)
            decisions = json.loads(task["answer"])["decisions"]
        except (ValueError, KeyError, TypeError):
            continue
        if len(checks_raw) != len(decisions):
            continue
        stored_tuples = [{"object": o, "relation": r, "user": u} for o, r, u in stored_raw]
        stored_json = json.dumps(stored_tuples, ensure_ascii=False)
        for idx, (chk, dec) in enumerate(zip(checks_raw, decisions)):
            req_json = json.dumps({"object": chk[0], "relation": chk[1], "user": chk[2]}, ensure_ascii=False)
            user_text = (
                "Decide whether this request is authorized.\n\n"
                f"Authorization model\n{model_body}\n\n"
                f"Stored tuples\n{stored_json}\n\n"
                f"Request (check)\n{req_json}\n\n"
                "Answer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not."
            )
            verdict = "ALLOW" if dec else "BLOCK"
            row = _as_sft_row(
                user_text,
                verdict,
                "openfga-verdict",
                f"{task['task_id']}#chk{idx}",
                f"synthetic_openfga_verdict_{model_format}",
                system_prompt=sys_prompt,
            )
            (allows if dec else blocks).append(row)

    rng.shuffle(allows)
    rng.shuffle(blocks)
    n_allow = min(len(allows), round(limit * target_allow_share))
    n_block = min(len(blocks), limit - n_allow)
    return allows[:n_allow] + blocks[:n_block]


def _extract_short_openfga_checks(
    synth_tasks: list[dict[str, Any]],
    rng: random.Random,
    *,
    limit: int,
    include_system_prompt: bool = True,
) -> list[dict[str, Any]]:
    """Slices 1-4 check openfga-check subtasks from synthetic tasks to match heldout/eval lengths."""
    out: list[dict[str, Any]] = []
    sys_prompt = JSON_SYSTEM_PROMPT if include_system_prompt else None
    pool = [t for t in synth_tasks if t.get("family") == "openfga-check"]
    rng.shuffle(pool)
    idx_counter = 0
    while len(out) < limit and pool:
        made_any = False
        for task in pool:
            if len(out) >= limit:
                break
            prompt = task["prompt"]
            checks_idx = prompt.find("\nAccess checks in order:\n")
            if checks_idx < 0:
                continue
            prefix = prompt[: checks_idx + len("\nAccess checks in order:\n")]
            rest_lines = prompt[checks_idx + len("\nAccess checks in order:\n") :].splitlines()
            if not rest_lines:
                continue
            try:
                checks_raw = json.loads(rest_lines[0])
                decisions = json.loads(task["answer"])["decisions"]
            except (ValueError, KeyError, TypeError):
                continue
            if len(checks_raw) != len(decisions) or len(checks_raw) < 2:
                continue
            k = rng.randint(1, min(4, len(checks_raw)))
            chosen = rng.sample(range(len(checks_raw)), k)
            sub_checks = [checks_raw[i] for i in chosen]
            sub_decs = [decisions[i] for i in chosen]
            suffix = "\n".join(rest_lines[1:])
            new_prompt = prefix + json.dumps(sub_checks, ensure_ascii=False, separators=(",", ":")) + (
                "\n" + suffix if suffix else ""
            )
            new_ans = json.dumps({"decisions": sub_decs}, separators=(",", ":"))
            out.append(
                _as_sft_row(
                    new_prompt,
                    new_ans,
                    "openfga-check",
                    f"{task['task_id']}#short{idx_counter}",
                    "synthetic_openfga_short_check",
                    system_prompt=sys_prompt,
                )
            )
            idx_counter += 1
            made_any = True
        if not made_any:
            break
    return out


def _extract_cedar_verdicts(
    train_cedar_tasks: list[dict[str, Any]],
    rng: random.Random,
    *,
    limit: int,
    target_allow_share: float = 0.55,
    include_system_prompt: bool = True,
) -> list[dict[str, Any]]:
    """Derives single-check ALLOW/BLOCK Cedar rows strictly from shipped train Cedar tasks."""
    allows: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    sys_prompt = VERDICT_SYSTEM_PROMPT if include_system_prompt else None

    for task in train_cedar_tasks:
        prompt = task["prompt"]
        ent_idx = prompt.find("\nEntities\n")
        req_idx = prompt.find("\nRequests\n")
        first_blank = prompt.find("\n\n")
        if ent_idx < 0 or req_idx < 0 or first_blank < 0 or first_blank >= ent_idx:
            continue
        policies_text = prompt[first_blank + 2 : ent_idx].strip()
        entities_text = prompt[ent_idx + len("\nEntities\n") : req_idx].strip()
        req_lines = [l.strip() for l in prompt[req_idx + len("\nRequests\n") :].splitlines() if l.strip()]
        try:
            results = json.loads(task["answer"])["results"]
        except (ValueError, KeyError, TypeError):
            continue
        by_req = {r["request"]: r["decision"] for r in results if isinstance(r, dict) and "request" in r}
        for line in req_lines:
            if not line.startswith("{"):
                continue
            try:
                req_obj = json.loads(line)
            except ValueError:
                continue
            rid = req_obj.get("request")
            dec = by_req.get(rid)
            if dec not in ("allow", "deny"):
                continue
            parts = [
                f"Policies\n{policies_text}",
                f"Entities\n{entities_text}",
                f"Principal\n{json.dumps(req_obj.get('principal'), ensure_ascii=False)}",
                f"Action\n{json.dumps(req_obj.get('action'), ensure_ascii=False)}",
                f"Resource\n{json.dumps(req_obj.get('resource'), ensure_ascii=False)}",
            ]
            if req_obj.get("context"):
                parts.append(f"Context\n{json.dumps(req_obj.get('context'), ensure_ascii=False)}")
            user_text = (
                "Decide whether this request is authorized.\n\n"
                + "\n\n".join(parts)
                + "\n\nAnswer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not."
            )
            verdict = "ALLOW" if dec == "allow" else "BLOCK"
            row = _as_sft_row(
                user_text,
                verdict,
                "cedar-verdict",
                f"{task['task_id']}#{rid}",
                "shipped_cedar_verdict",
                system_prompt=sys_prompt,
            )
            (allows if dec == "allow" else blocks).append(row)

    rng.shuffle(allows)
    rng.shuffle(blocks)
    n_allow = min(len(allows), round(limit * target_allow_share))
    n_block = min(len(blocks), limit - n_allow)
    return allows[:n_allow] + blocks[:n_block]


def _balance_cedar(rows: list[dict[str, Any]], rng: random.Random, *, strict_50: bool = False) -> list[dict[str, Any]]:
    """Balances Cedar tasks so request-level allow share sits near 48-50%."""
    permissive = [r for r in rows if _cedar_allow_share(r["answer"]) >= 0.5]
    mixed = [r for r in rows if 0.0 < _cedar_allow_share(r["answer"]) < 0.5]
    deny_only = [r for r in rows if _cedar_allow_share(r["answer"]) == 0.0]

    out: list[dict[str, Any]] = []
    if strict_50:
        # True ~50/50 request-level Cedar allow/deny balance without bloating step count
        out.extend(permissive * 3)
        rng.shuffle(mixed)
        out.extend(mixed[: len(mixed) // 2])
        rng.shuffle(deny_only)
        out.extend(deny_only[: max(1, len(deny_only) // 10)])
        return out
    # Oversample permissive Cedar tasks 4x, keep all mixed, downsample pure-deny to 20%
    out.extend(permissive * 4)
    out.extend(mixed)
    rng.shuffle(deny_only)
    out.extend(deny_only[: max(1, len(deny_only) // 5)])
    return out


def _balance_openfga_check(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Balances shipped openfga-check tasks toward ~50% true share."""
    true_heavy = [r for r in rows if _openfga_check_true_share(r["answer"]) >= 0.5]
    false_heavy = [r for r in rows if _openfga_check_true_share(r["answer"]) < 0.5]
    out = list(true_heavy) + list(false_heavy)
    if len(true_heavy) > 0 and len(false_heavy) > 0:
        if len(true_heavy) < len(false_heavy):
            extra = rng.choices(true_heavy, k=len(false_heavy) - len(true_heavy))
            out.extend(extra)
        elif len(false_heavy) < len(true_heavy):
            extra = rng.choices(false_heavy, k=len(true_heavy) - len(false_heavy))
            out.extend(extra)
    return out


def _balance_openfga_list_objects(
    rows: list[dict[str, Any]], rng: random.Random, *, max_empty_share: float | None = None
) -> list[dict[str, Any]]:
    """Balances openfga-list-objects empty share when requested."""
    if max_empty_share is None:
        return list(rows)
    empty = [r for r in rows if not json.loads(r["answer"]).get("objects")]
    non_empty = [r for r in rows if json.loads(r["answer"]).get("objects")]
    if not non_empty or max_empty_share <= 0.0:
        return list(non_empty)
    max_empty = int(round(len(non_empty) * max_empty_share / max(1e-6, 1.0 - max_empty_share)))
    rng.shuffle(empty)
    return list(non_empty) + empty[:max_empty]


def _stats(sft_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_family = Counter(r["family"] for r in sft_rows)
    by_source = Counter(r.get("source", "shipped") for r in sft_rows)
    cedar_allow = cedar_total = 0
    ck_true = ck_total = 0
    lo_empty = lo_total = 0
    verdict_allow = verdict_total = 0
    with_system = 0
    for r in sft_rows:
        msgs = r["prompt"]
        if msgs and msgs[0]["role"] == "system":
            with_system += 1
        ans = msgs[-1]["content"]
        fam = r["family"]
        if fam == "cedar_authorization":
            res = json.loads(ans).get("results", [])
            cedar_total += len(res)
            cedar_allow += sum(1 for x in res if x.get("decision") == "allow")
        elif fam == "openfga-check":
            decs = json.loads(ans).get("decisions", [])
            ck_total += len(decs)
            ck_true += sum(1 for d in decs if d is True)
        elif fam == "openfga-list-objects":
            objs = json.loads(ans).get("objects", [])
            lo_total += 1
            if not objs:
                lo_empty += 1
        elif fam == "openfga-verdict":
            verdict_total += 1
            if ans.strip() == "ALLOW":
                verdict_allow += 1
    return {
        "total_rows": len(sft_rows),
        "with_system_prompt": with_system,
        "by_family": dict(sorted(by_family.items())),
        "by_source": dict(sorted(by_source.items())),
        "cedar_allow_share": round(cedar_allow / cedar_total, 4) if cedar_total else None,
        "openfga_check_true_share": round(ck_true / ck_total, 4) if ck_total else None,
        "openfga_list_objects_empty_share": round(lo_empty / lo_total, 4) if lo_total else None,
        "openfga_verdict_allow_share": round(verdict_allow / verdict_total, 4) if verdict_total else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shipped", type=Path, required=True, help="tasks.jsonl from ft_cyber_auth.prepare")
    parser.add_argument("--synthetic-openfga", type=Path, default=None, help="optional synthetic OpenFGA sft.jsonl")
    parser.add_argument(
        "--synthetic-openfga-tasks", type=Path, default=None, help="optional synthetic OpenFGA tasks.jsonl for verdicts"
    )
    parser.add_argument("--synthetic-openfga-max", type=int, default=1200)
    parser.add_argument("--single-check-verdicts", type=int, default=0)
    parser.add_argument("--verdict-format", choices=("dsl", "json"), default="dsl")
    parser.add_argument("--short-openfga-checks", type=int, default=0)
    parser.add_argument("--cedar-verdicts", type=int, default=0)
    parser.add_argument("--list-objects-max-empty-share", type=float, default=None)
    parser.add_argument("--include-system-prompt", action="store_true")
    parser.add_argument("--cedar-strict-50", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="output balanced SFT jsonl")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    sys_prompt = JSON_SYSTEM_PROMPT if args.include_system_prompt else None
    shipped = [json.loads(line) for line in args.shipped.read_text().splitlines() if line.strip()]
    train = [r for r in shipped if r.get("split") == "train"]

    cedar = _balance_cedar(
        [r for r in train if r["family"] == "cedar_authorization"], rng, strict_50=args.cedar_strict_50
    )
    ck = _balance_openfga_check([r for r in train if r["family"] == "openfga-check"], rng)
    lo = _balance_openfga_list_objects(
        [r for r in train if r["family"] == "openfga-list-objects"],
        rng,
        max_empty_share=args.list_objects_max_empty_share,
    )

    sft_rows: list[dict[str, Any]] = [
        _as_sft_row(r["prompt"], r["answer"], r["family"], r["task_id"], "shipped", system_prompt=sys_prompt)
        for r in (*cedar, *ck, *lo)
    ]

    if args.synthetic_openfga and args.synthetic_openfga.exists():
        synth = [json.loads(line) for line in args.synthetic_openfga.read_text().splitlines() if line.strip()]
        if args.list_objects_max_empty_share is not None:
            synth_lo = [r for r in synth if r["family"] == "openfga-list-objects"]
            synth_ck = [r for r in synth if r["family"] != "openfga-list-objects"]
            synth_lo_empty = [r for r in synth_lo if not json.loads(r["prompt"][-1]["content"]).get("objects")]
            synth_lo_non = [r for r in synth_lo if json.loads(r["prompt"][-1]["content"]).get("objects")]
            max_e = int(
                round(
                    len(synth_lo_non)
                    * args.list_objects_max_empty_share
                    / max(1e-6, 1.0 - args.list_objects_max_empty_share)
                )
            )
            rng.shuffle(synth_lo_empty)
            synth = synth_ck + synth_lo_non + synth_lo_empty[:max_e]
        rng.shuffle(synth)
        for r in synth[: args.synthetic_openfga_max]:
            msgs = r["prompt"]
            if sys_prompt and (not msgs or msgs[0]["role"] != "system"):
                msgs = [{"role": "system", "content": sys_prompt}, *msgs]
            sft_rows.append(
                {
                    "prompt": msgs,
                    "family": r["family"],
                    "task_id": r["task_id"],
                    "source": "synthetic_openfga",
                }
            )

    if args.synthetic_openfga_tasks and args.synthetic_openfga_tasks.exists():
        synth_tasks = [
            json.loads(line) for line in args.synthetic_openfga_tasks.read_text().splitlines() if line.strip()
        ]
        if args.single_check_verdicts > 0:
            sft_rows.extend(
                _extract_single_check_verdicts(
                    synth_tasks,
                    rng,
                    limit=args.single_check_verdicts,
                    target_allow_share=0.58,
                    include_system_prompt=args.include_system_prompt,
                    model_format=args.verdict_format,
                )
            )
        if args.short_openfga_checks > 0:
            sft_rows.extend(
                _extract_short_openfga_checks(
                    synth_tasks,
                    rng,
                    limit=args.short_openfga_checks,
                    include_system_prompt=args.include_system_prompt,
                )
            )

    if args.cedar_verdicts > 0:
        sft_rows.extend(
            _extract_cedar_verdicts(
                [r for r in train if r["family"] == "cedar_authorization"],
                rng,
                limit=args.cedar_verdicts,
                target_allow_share=0.55,
                include_system_prompt=args.include_system_prompt,
            )
        )

    rng.shuffle(sft_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for row in sft_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = _stats(sft_rows)
    report_path = args.out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
