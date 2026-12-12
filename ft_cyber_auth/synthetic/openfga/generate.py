"""Builds the OpenFGA training set: compose, label with the engine, filter, write.

    python -m ft_cyber_auth.synthetic.openfga.generate --base-url http://127.0.0.1:8080 \
        --shipped <shipped_openfga.jsonl> --out <dir> --count 800

Runs wherever an engine is reachable; `ft_cyber_auth/modal_openfga_oracle.py` stands one
up on Modal and calls `build` directly. Writes `tasks.jsonl` on the same surface as
`ft_cyber_auth.prepare`, so `ft_cyber_auth.score` reads it unchanged, plus `sft.jsonl`,
`report.json` and `samples.md`.

No eval split: OpenFGA already has two leak-free evals — the held-out components of the
shipped corpus and the external AuthorizationPairs rows — so generating a third would add
a contamination risk for no measurement.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ft_cyber_auth.reward import canonical, degenerate_answer, majority_answer, score_answer
from ft_cyber_auth.synthetic import audit
from ft_cyber_auth.synthetic.domains import DOMAINS, Domain, load_all_domains
from ft_cyber_auth.synthetic.openfga.composer import Draw, compose
from ft_cyber_auth.synthetic.openfga.oracle import OpenFgaError, OpenFgaOracle
from ft_cyber_auth.synthetic.openfga.prompt import CHECK_FAMILY, LIST_OBJECTS_FAMILY, render

TRAIN_SPLIT = "synthetic_train"
ATTEMPTS_PER_TASK = 30


def build(
    oracle: OpenFgaOracle,
    *,
    shipped_prompts: list[str],
    count: int,
    seed: int,
    draw: Draw,
    max_similarity: float = audit.MAX_WORD_SIMILARITY,
    target_true_share: float = audit.TARGET_ALLOW_SHARE,
    family_mode: str = "check",
    list_objects_share: float = 0.60,
    target_empty_share: float = 0.35,
    domains: tuple[Domain, ...] = DOMAINS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compose and label until the batch is full. Returns the rows and the report."""
    draw.validate()
    if family_mode not in ("check", "list-objects", "mixed"):
        raise ValueError(f"unknown family_mode {family_mode!r}")
    # Word shingles, not character ones: on this family a 5-character shingle cannot tell
    # a copy from a different task, so the bound would be arbitrary at any value.
    index = audit.SimilarityIndex(
        [audit.word_shingles(audit.body(prompt)) for prompt in shipped_prompts], max_similarity
    )
    tally = audit.BooleanTally()
    lo_total = 0
    lo_empty = 0
    rng = random.Random(seed)

    seen: set[str] = set()
    rejected = {
        "engine_refused": 0,
        "duplicate": 0,
        "near_duplicate": 0,
        "label_balance": 0,
        "tuples_the_model_refused": 0,
    }
    accepted: list[tuple[Any, str, dict[str, Any]]] = []
    target_lo = (
        count
        if family_mode == "list-objects"
        else 0
        if family_mode == "check"
        else round(count * list_objects_share)
    )
    target_ck = count - target_lo
    got_lo = 0
    got_ck = 0

    for _ in range(count * ATTEMPTS_PER_TASK):
        if len(accepted) >= count:
            break
        if got_lo < target_lo and got_ck < target_ck:
            fam = LIST_OBJECTS_FAMILY if rng.random() < list_objects_share else CHECK_FAMILY
        elif got_lo < target_lo:
            fam = LIST_OBJECTS_FAMILY
        else:
            fam = CHECK_FAMILY
        scenario = compose(rng, draw, domains=domains, family=fam)
        if scenario.fingerprint in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(scenario.fingerprint)
        task = scenario.as_task_text()
        # Similarity is a property of the prompt, so it is settled before the engine is
        # asked. This family rejects about thirteen candidates for each one it keeps and a
        # label costs roughly 25 calls, so labelling first would spend almost all of them
        # on tasks that were never going to be kept.
        prompt = render(task)
        candidate = audit.word_shingles(audit.body(prompt))
        if index.exceeds(candidate):
            rejected["near_duplicate"] += 1
            continue
        try:
            expected = oracle.answer(task)
        except (OpenFgaError, ValueError):
            rejected["engine_refused"] += 1
            continue
        if oracle.skipped_tuples:
            # The composer wrote a tuple the model does not admit, which is its own bug
            # rather than the deliberate case the shipped corpus relies on. Discard it.
            rejected["tuples_the_model_refused"] += 1
            continue
        if fam == CHECK_FAMILY:
            if not tally.would_improve(expected, target_true_share):
                rejected["label_balance"] += 1
                continue
            tally.add(expected)
            got_ck += 1
        else:
            is_empty = len(expected.get("objects", [])) == 0
            # Keep empty share near target_empty_share once warm-up passes
            if lo_total >= 20:
                cur_empty = lo_empty / lo_total
                if is_empty and cur_empty > target_empty_share + 0.05:
                    rejected["label_balance"] += 1
                    continue
                if not is_empty and cur_empty < target_empty_share - 0.05:
                    rejected["label_balance"] += 1
                    continue
            lo_total += 1
            if is_empty:
                lo_empty += 1
            got_lo += 1
        index.accept(candidate)
        accepted.append((scenario, prompt, expected))

    if len(accepted) < count:
        raise OpenFgaError(
            f"only {len(accepted)} of {count} tasks cleared the bar in "
            f"{count * ATTEMPTS_PER_TASK} attempts. Raise --max-similarity or lower --count."
        )

    rows = [
        _row(f"openfga_synthetic-{scenario.fingerprint}", scenario, prompt, expected)
        for scenario, prompt, expected in accepted
    ]
    return rows, _report(
        rows, accepted, rejected, shipped_prompts, draw, seed, max_similarity, target_true_share, index
    )


def _row(task_id: str, scenario: Any, prompt: str, expected: dict[str, Any]) -> dict[str, Any]:
    """One `tasks.jsonl` row, on `ft_cyber_auth.prepare`'s surface plus this batch's provenance."""
    trivial = score_answer(expected, degenerate_answer(scenario.family), scenario.family)
    return {
        "prompt": prompt,
        "answer": canonical(expected).decode(),
        "family": scenario.family,
        "task_id": task_id,
        "group_id": task_id,
        "source_scenario": scenario.domain,
        "split": TRAIN_SPLIT,
        "component": task_id,
        "difficulty": None,
        "shipped_pass_rate": None,
        "trivial_strict": trivial.strict,
        "trivial_dense": round(trivial.dense, 6),
        "types": len(scenario.model.types),
        "definitions": scenario.model.definition_count,
        "stored_tuples": len(scenario.tuples),
        "checks": len(scenario.checks) if scenario.family == CHECK_FAMILY else 1,
        "depth": scenario.depth,
    }


def _report(
    rows: list[dict[str, Any]],
    accepted: list[tuple[Any, str, dict[str, Any]]],
    rejected: dict[str, int],
    shipped_prompts: list[str],
    draw: Draw,
    seed: int,
    max_similarity: float,
    target_true_share: float,
    index: audit.SimilarityIndex,
) -> dict[str, Any]:
    """Everything a reader needs to judge the batch without opening the data."""
    tally = audit.BooleanTally()
    lo_lens: list[int] = []
    for scenario, _, expected in accepted:
        if scenario.family == CHECK_FAMILY:
            tally.add(expected)
        else:
            lo_lens.append(len(expected.get("objects", [])))
    dsl_with = sum(1 for _, prompt, _ in accepted if " from " in prompt)
    families = sorted({row["family"] for row in rows})
    return {
        "oracle": {"engine": "openfga/openfga:v1.23.0", "families": families},
        "draw": {**asdict(draw), "seed": seed},
        "filters": {
            "max_similarity": max_similarity,
            "measure": f"Jaccard over {audit.WORD_SHINGLE_WIDTH}-word shingles of the task body",
            "target_true_share": target_true_share,
            "rejected": rejected,
        },
        "tasks": len(rows),
        "families": {f: sum(1 for r in rows if r["family"] == f) for f in families},
        "splits": {TRAIN_SPLIT: len(rows)},
        "answer_shape": {
            "check_decisions": tally.total,
            "check_true": tally.true,
            "check_false": tally.false,
            "check_true_share": round(tally.true_share, 4) if tally.total else None,
            "list_objects_tasks": len(lo_lens),
            "list_objects_empty": sum(1 for n in lo_lens if n == 0),
            "list_objects_empty_share": round(sum(1 for n in lo_lens if n == 0) / len(lo_lens), 4) if lo_lens else None,
            "list_objects_max": max(lo_lens) if lo_lens else None,
        },
        "structure": {
            "types_per_model": audit.histogram([row["types"] for row in rows]),
            "definitions_per_model": _quantiles([row["definitions"] for row in rows]),
            "stored_tuples": _quantiles([row["stored_tuples"] for row in rows]),
            "checks_per_task": audit.histogram([row["checks"] for row in rows]),
            "traversal_depth": audit.histogram([row["depth"] for row in rows]),
            "tuple_to_userset_share": round(dsl_with / len(rows), 4),
            "domains": {
                domain: sum(1 for row in rows if row["source_scenario"] == domain)
                for domain in sorted({row["source_scenario"] for row in rows})
            },
        },
        "overlap_with_shipped_corpus": {
            "note": "a profile, not a figure: the same tasks read 0.875 similar at 5-character "
            "shingles and 0.420 at 5-word, so no claim rests on any one row. Leak-freeness here "
            "rests on provenance — every task is generated, so no shipped task is in it.",
            "shipped_self_similarity": {"char_5": 0.776, "word_5": 0.656},
            "nearest_shipped_task": audit.overlap_profile(
                [row["prompt"] for row in rows], shipped_prompts, random.Random(seed)
            ),
        },
        "reference_policies": {
            "blind_constant": _floor(
                [(s.family, e) for s, _, e in accepted], lambda fam, expected: degenerate_answer(fam)
            ),
            "majority_at_correct_shape": _floor(
                [(s.family, e) for s, _, e in accepted], lambda fam, expected: majority_answer(expected, fam)
            ),
        },
        "prompt_characters": {
            "min": min(len(row["prompt"]) for row in rows),
            "mean": round(sum(len(row["prompt"]) for row in rows) / len(rows), 1),
            "max": max(len(row["prompt"]) for row in rows),
        },
    }


def _quantiles(values: list[int]) -> dict[str, int]:
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p25": ordered[len(ordered) // 4],
        "median": ordered[len(ordered) // 2],
        "p75": ordered[3 * len(ordered) // 4],
        "max": ordered[-1],
    }


def _floor(items: list[tuple[str, dict[str, Any]]], policy) -> dict[str, float]:
    scores = [score_answer(expected, policy(fam, expected), fam) for fam, expected in items]
    return {
        "n": len(scores),
        "strict": round(sum(score.strict for score in scores) / len(scores), 6),
        "dense": round(sum(score.dense for score in scores) / len(scores), 6),
    }


def write_dataset(out: Path, rows: list[dict[str, Any]], report: dict[str, Any], seed: int) -> dict[str, Any]:
    """Writes `tasks.jsonl`, `sft.jsonl`, `samples.md` and `report.json` into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "tasks.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    written = 0
    with (out / "sft.jsonl").open("w") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    {
                        "prompt": [
                            {"role": "user", "content": row["prompt"]},
                            {"role": "assistant", "content": row["answer"]},
                        ],
                        "family": row["family"],
                        "task_id": row["task_id"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    report["sft_rows"] = written
    audit.write_samples(out / "samples.md", rows, random.Random(seed))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="a running OpenFGA server, e.g. http://127.0.0.1:8080")
    parser.add_argument("--shipped", type=Path, required=True, help="shipped_openfga.jsonl, for overlap")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--count", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-similarity", type=float, default=audit.MAX_WORD_SIMILARITY)
    parser.add_argument("--target-true-share", type=float, default=audit.TARGET_ALLOW_SHARE)
    parser.add_argument("--family", choices=("check", "list-objects", "mixed"), default="mixed")
    parser.add_argument("--list-objects-share", type=float, default=0.60)
    parser.add_argument("--include-openrouter-domains", action="store_true")
    parser.add_argument(
        "--operator-bias",
        type=float,
        default=0.0,
        help="0 keeps the composer's own operator mix; 1 makes intersections, unions and exclusions "
        "the norm. The held-out failures concentrate on those: intersection fails 30.8%% of the "
        "tasks carrying it, exclusion 28.6%%, against a 16.7%% baseline and 6.9%% for traversal.",
    )
    args = parser.parse_args()

    domains = load_all_domains() if args.include_openrouter_domains else DOMAINS
    prompts = [
        json.loads(line)["prompt"] for line in args.shipped.read_text().splitlines() if line.strip()
    ]
    try:
        with OpenFgaOracle(args.base_url) as oracle:
            rows, report = build(
                oracle,
                shipped_prompts=prompts,
                count=args.count,
                seed=args.seed,
                draw=Draw(operator_bias=args.operator_bias),
                max_similarity=args.max_similarity,
                target_true_share=args.target_true_share,
                family_mode=args.family,
                list_objects_share=args.list_objects_share,
                domains=domains,
            )
    except OpenFgaError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    print(json.dumps(write_dataset(args.out, rows, report, args.seed), indent=2))


if __name__ == "__main__":
    main()
