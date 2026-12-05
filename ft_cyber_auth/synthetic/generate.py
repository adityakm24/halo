"""Generates leak-free Cedar authorization tasks, labelled by the Cedar engine.

    python -m ft_cyber_auth.synthetic.generate --bundle <extracted bundle> \
        --cedar-wasm <package dir> --out <dir> --eval-count 200 --train-count 600

Writes `<out>/tasks.jsonl` on the same surface as `ft_cyber_auth.prepare`, so
`ft_cyber_auth.score` scores it unchanged, plus `sft.jsonl`, `report.json` and
`samples.md`. Nothing here writes an answer key: every one comes from
`@cedar-policy/cedar-wasm`, and the run refuses to start until that oracle has
reproduced all 610 shipped Cedar keys.

Generated data is a build artifact. Write it outside the repository tree and keep the
command and the report, not the bytes.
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
from ft_cyber_auth.synthetic.cedar.composer import Draw, compose
from ft_cyber_auth.synthetic.domains import DOMAINS, Domain, load_all_domains
from ft_cyber_auth.splits import CEDAR_FAMILY
from ft_cyber_auth.synthetic.gate import require_pass
from ft_cyber_auth.synthetic.cedar.oracle import CedarOracle, OracleError, resolve_cedar_wasm
from ft_cyber_auth.synthetic.cedar.patterns import PATTERNS
from ft_cyber_auth.synthetic.cedar.prompt import render

EVAL_SPLIT = "synthetic_eval"
TRAIN_SPLIT = "synthetic_train"
#: Attempts allowed per accepted task before the run gives up and says how far it got.
ATTEMPTS_PER_TASK = 40


def resolve_domains(names: str | None) -> tuple[Domain, ...] | None:
    """The named domains, or None for all of them. Raises on a name no domain carries."""
    if not names:
        return None
    wanted = [name.strip() for name in names.split(",") if name.strip()]
    known = {domain.name: domain for domain in load_all_domains()}
    missing = sorted(set(wanted) - set(known))
    if missing:
        raise ValueError(f"no domain named {missing}; the domains are {sorted(known)}")
    return tuple(known[name] for name in wanted)


def _answer_text(expected: dict[str, Any]) -> str:
    """The answer key as the canonical JSON text the shipped grader compares."""
    return canonical(expected).decode()


def _row(task_id: str, scenario, prompt: str, expected: dict[str, Any], split: str) -> dict[str, Any]:
    """One `tasks.jsonl` row, on `ft_cyber_auth.prepare`'s surface plus this batch's provenance."""
    answer = _answer_text(expected)
    trivial = score_answer(expected, degenerate_answer(CEDAR_FAMILY), CEDAR_FAMILY)
    return {
        "prompt": prompt,
        "answer": answer,
        "family": CEDAR_FAMILY,
        "task_id": task_id,
        "group_id": task_id,
        "source_scenario": scenario.domain,
        "split": split,
        "component": task_id,
        "difficulty": None,
        "shipped_pass_rate": None,
        "trivial_strict": trivial.strict,
        "trivial_dense": round(trivial.dense, 6),
        "patterns": list(scenario.patterns),
        "policy_count": len(scenario.policies),
        "request_count": len(scenario.requests),
    }


def generate(
    *,
    bundle: Path,
    cedar_wasm: Path,
    eval_count: int,
    train_count: int,
    seed: int,
    draw: Draw,
    max_similarity: float,
    target_allow_share: float,
    eval_domains: tuple[Domain, ...] | None = None,
    train_domains: tuple[Domain, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compose, label and filter until both splits are full. Returns the rows and the report."""
    draw.validate()
    gate = require_pass(bundle, cedar_wasm)

    reference = audit.reference_shingles(
        [(bundle / "tasks" / task_id / "instruction.md").read_text() for task_id in _shipped_cedar_ids(bundle)]
    )
    index = audit.SimilarityIndex(reference, max_similarity)
    rng = random.Random(seed)
    seen: set[str] = set()
    rejected = {"oracle_refused": 0, "duplicate": 0, "near_duplicate": 0, "label_balance": 0}

    # One pass over both splits when they draw from the same domains, which keeps the
    # random stream — and so the dataset — identical to the batches already measured.
    # Disjoint domains need a pass each, so that no eval task shares a vocabulary with a
    # training task: same-domain tasks sit near this measure's floor however different
    # their content, so a shared domain would put training data 0.6 from the eval set.
    if eval_domains is None and train_domains is None:
        passes = [(None, eval_count + train_count, None)]
    else:
        passes = [(EVAL_SPLIT, eval_count, eval_domains), (TRAIN_SPLIT, train_count, train_domains)]

    accepted: list[tuple[Any, str, dict[str, Any]]] = []
    labelled: list[tuple[str | None, Any, str, dict[str, Any]]] = []
    with CedarOracle(cedar_wasm) as oracle:
        for split, count, domains in passes:
            if count <= 0:
                continue
            tally = audit.DecisionTally()
            pool = domains or DOMAINS
            budget = count * ATTEMPTS_PER_TASK
            taken = 0
            for _ in range(budget):
                if taken >= count:
                    break
                scenario = compose(rng, draw, rng.choice(pool))
                if scenario.fingerprint in seen:
                    rejected["duplicate"] += 1
                    continue
                seen.add(scenario.fingerprint)
                task = scenario.as_task_text()
                try:
                    expected = oracle.answer(task)
                except OracleError:
                    rejected["oracle_refused"] += 1
                    continue
                prompt = render(task)
                candidate = audit.shingles(audit.body(prompt))
                if index.exceeds(candidate):
                    rejected["near_duplicate"] += 1
                    continue
                if not tally.would_improve(expected, target_allow_share):
                    rejected["label_balance"] += 1
                    continue
                index.accept(candidate)
                tally.add(expected)
                taken += 1
                accepted.append((scenario, prompt, expected))
                labelled.append((split, scenario, prompt, expected))
            if taken < count:
                raise OracleError(
                    f"only {taken} of {count} tasks cleared the bar in {budget} attempts"
                    + (f" for domains {[d.name for d in pool]}" if domains else "")
                    + ". Raise --max-similarity, widen --target-allow-share, or lower the counts."
                )

    rows = []
    for position, (split, scenario, prompt, expected) in enumerate(labelled):
        resolved = split or (EVAL_SPLIT if position < eval_count else TRAIN_SPLIT)
        rows.append(_row(f"cedar_synthetic-{scenario.fingerprint}", scenario, prompt, expected, resolved))

    report = _report(rows, accepted, gate, rejected, draw, seed, max_similarity, target_allow_share, index)
    return rows, report


def _shipped_cedar_ids(bundle: Path) -> list[str]:
    rows = [json.loads(line) for line in (bundle / "index.jsonl").read_text().splitlines() if line.strip()]
    return sorted(row["task_id"] for row in rows if row["family"] == CEDAR_FAMILY)


def _report(
    rows: list[dict[str, Any]],
    accepted: list[tuple[Any, str, dict[str, Any]]],
    gate,
    rejected: dict[str, int],
    draw: Draw,
    seed: int,
    max_similarity: float,
    target_allow_share: float,
    index: audit.SimilarityIndex,
) -> dict[str, Any]:
    """Everything a reader needs to judge the batch without opening the data."""
    expecteds = [expected for _, _, expected in accepted]
    features_of = {pattern.name: pattern.features for pattern in PATTERNS}
    patterns_per_task = [tuple(row["patterns"]) for row in rows]

    # Against the shipped corpus only: every row is in the index itself, so a query that
    # included accepted rows would match the row against itself and report 1.0.
    overlap_rng = random.Random(seed)
    overlap = sorted(
        index.sampled_reference_overlap(audit.shingles(audit.body(row["prompt"])), overlap_rng) for row in rows
    )
    by_split: dict[str, int] = {}
    for row in rows:
        by_split[row["split"]] = by_split.get(row["split"], 0) + 1

    per_split_shape = {
        split: audit.answer_shape([expected for row, (_, _, expected) in zip(rows, accepted) if row["split"] == split])
        for split in sorted(by_split)
    }
    return {
        "oracle": {
            "engine": "@cedar-policy/cedar-wasm",
            "gate": gate.as_dict(),
        },
        "draw": {**asdict(draw), "seed": seed},
        "split_domains": {
            split: sorted({row["source_scenario"] for row in rows if row["split"] == split})
            for split in sorted({row["split"] for row in rows})
        },
        "filters": {
            "max_similarity": max_similarity,
            "corpus_self_similarity": audit.CORPUS_SELF_SIMILARITY,
            "target_allow_share": target_allow_share,
            "rejected": rejected,
        },
        "overlap_with_shipped_corpus": {
            "measure": f"Jaccard over {audit.SHINGLE_WIDTH}-character shingles of the task body, "
            "excluding the lines every Cedar prompt shares; highest against a 120-task sample of the "
            "610 shipped Cedar prompts",
            "min": round(overlap[0], 4),
            "median": round(overlap[len(overlap) // 2], 4),
            "max": round(overlap[-1], 4),
        },
        "overlap_within_batch": audit.pairwise_overlap(rows, random.Random(seed)),
        "tasks": len(rows),
        "splits": by_split,
        "answer_shape": audit.answer_shape(expecteds),
        "answer_shape_per_split": per_split_shape,
        "structure": {
            "policies_per_task": audit.histogram([row["policy_count"] for row in rows]),
            "requests_per_task": audit.histogram([row["request_count"] for row in rows]),
            "domains": {
                domain: sum(1 for row in rows if row["source_scenario"] == domain)
                for domain in sorted({row["source_scenario"] for row in rows})
            },
            "patterns": {
                name: sum(1 for names in patterns_per_task if name in names)
                for name in sorted(features_of)
            },
            "feature_coverage": audit.feature_coverage(patterns_per_task, features_of),
        },
        "reference_policies": {
            "blind_constant": _floor(expecteds, lambda expected: degenerate_answer(CEDAR_FAMILY)),
            "majority_at_correct_shape": _floor(
                expecteds, lambda expected: majority_answer(expected, CEDAR_FAMILY)
            ),
        },
        "prompt_characters": {
            "min": min(len(row["prompt"]) for row in rows),
            "mean": round(sum(len(row["prompt"]) for row in rows) / len(rows), 1),
            "max": max(len(row["prompt"]) for row in rows),
        },
    }


def _floor(expecteds: list[dict[str, Any]], policy) -> dict[str, float]:
    """What a reference policy earns here, on both metrics, as `ft_cyber_auth.prepare` reports it."""
    scores = [score_answer(expected, policy(expected), CEDAR_FAMILY) for expected in expecteds]
    return {
        "n": len(scores),
        "strict": round(sum(score.strict for score in scores) / len(scores), 6),
        "dense": round(sum(score.dense for score in scores) / len(scores), 6),
    }


def _write_sft(path: Path, rows: list[dict[str, Any]]) -> int:
    """The training split as chat rows, in the shape `qwen3-4b-cyber-auth-sft*.yaml` reads."""
    written = 0
    with path.open("w") as handle:
        for row in rows:
            if row["split"] != TRAIN_SPLIT:
                continue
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
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="the extracted cyber-authorization bundle")
    parser.add_argument("--cedar-wasm", type=Path, default=None, help="the @cedar-policy/cedar-wasm package")
    parser.add_argument("--out", type=Path, required=True, help="output directory, outside the repository tree")
    parser.add_argument("--eval-count", type=int, default=200, help=f"tasks written as split {EVAL_SPLIT}")
    parser.add_argument("--train-count", type=int, default=600, help=f"tasks written as split {TRAIN_SPLIT}")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-policies", type=int, default=Draw.policy_count[0])
    parser.add_argument("--max-policies", type=int, default=Draw.policy_count[1])
    parser.add_argument("--min-requests", type=int, default=Draw.request_count[0])
    parser.add_argument("--max-requests", type=int, default=Draw.request_count[1])
    parser.add_argument("--forbid-share", type=float, default=Draw.forbid_share)
    parser.add_argument(
        "--max-similarity",
        type=float,
        default=audit.MAX_SIMILARITY,
        help=f"reject a task this close to any other; the shipped corpus's own median is "
        f"{audit.CORPUS_SELF_SIMILARITY}",
    )
    parser.add_argument("--target-allow-share", type=float, default=audit.TARGET_ALLOW_SHARE)
    parser.add_argument(
        "--eval-domains",
        default=None,
        help="comma-separated domains the eval split draws from; with --train-domains disjoint from it, "
        "no eval task shares a vocabulary with a training task",
    )
    parser.add_argument("--train-domains", default=None, help="comma-separated domains the train split draws from")
    args = parser.parse_args()

    draw = Draw(
        policy_count=(args.min_policies, args.max_policies),
        request_count=(args.min_requests, args.max_requests),
        forbid_share=args.forbid_share,
    )
    try:
        rows, report = generate(
            bundle=args.bundle,
            cedar_wasm=resolve_cedar_wasm(args.cedar_wasm),
            eval_count=args.eval_count,
            train_count=args.train_count,
            seed=args.seed,
            draw=draw,
            max_similarity=args.max_similarity,
            target_allow_share=args.target_allow_share,
            eval_domains=resolve_domains(args.eval_domains),
            train_domains=resolve_domains(args.train_domains),
        )
    except OracleError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "tasks.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["sft_rows"] = _write_sft(args.out / "sft.jsonl", rows)
    audit.write_samples(args.out / "samples.md", rows, random.Random(args.seed))
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
