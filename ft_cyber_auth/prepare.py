"""Builds the local training dataset and the split report from the bundle.

    python -m ft_cyber_auth.prepare --archive <bundle.tar.gz> --catalog <cyber.jsonl> --out <dir>

Writes `<out>/tasks.jsonl` (one row per task, Halo's `prompt`/`answer` surface plus
the context fields), `<out>/splits.json` and `<out>/report.json`. Every artifact stays
well under the submission's 10 MB per-file limit.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from ft_cyber_auth.bundle import read_tasks, verify_archive, verify_extracted
from ft_cyber_auth.reward import degenerate_answer, majority_answer, score_answer
from ft_cyber_auth.splits import assign, openfga_components

#: Columns beyond `prompt`/`answer` that the training run passes through as
#: `context_fields`, so the environment can dispatch its reward on `family`.
CONTEXT_FIELDS = ("family", "task_id", "group_id", "source_scenario", "split", "component")


def _extract(archive: Path, into: Path) -> Path:
    """The bundle unpacked into its own empty directory, with the member paths checked first."""
    into.mkdir(parents=True, exist_ok=True)
    if any(into.iterdir()):
        raise ValueError(f"{into} is not empty; extract the bundle into a fresh directory")
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (into / member.name).resolve()
            if not str(target).startswith(str(into.resolve())) or member.issym() or member.islnk():
                raise ValueError(f"{archive} holds an unsafe member {member.name!r}")
        tar.extractall(into, filter="data")
    return into


def _trivial_scores(tasks: list, policy) -> dict[str, dict[str, float]]:
    """What a reference policy earns on each metric, per family and overall."""
    per_family: dict[str, list] = defaultdict(list)
    for task in tasks:
        score = score_answer(task.expected, policy(task), task.family)
        per_family[task.family].append(score)
    out = {}
    for family, scores in sorted(per_family.items()):
        out[family] = {
            "n": len(scores),
            "strict": round(sum(score.strict for score in scores) / len(scores), 6),
            "dense": round(sum(score.dense for score in scores) / len(scores), 6),
        }
    flat = [score for scores in per_family.values() for score in scores]
    out["all"] = {
        "n": len(flat),
        "strict": round(sum(score.strict for score in flat) / len(flat), 6),
        "dense": round(sum(score.dense for score in flat) / len(flat), 6),
    }
    return out


def _report(tasks: list, assignments: list) -> dict:
    """The split and label statistics the writeup and the contamination check both need."""
    split_of = {item.task_id: item for item in assignments}
    components = openfga_components(tasks)
    by_split: dict[str, Counter] = defaultdict(Counter)
    for task in tasks:
        by_split[split_of[task.task_id].split][task.family] += 1

    component_sizes = Counter(len(members) for members in components.values())
    splits_per_component: dict[str, set[str]] = defaultdict(set)
    for item in assignments:
        if item.partitionable:
            splits_per_component[item.component].add(item.split)
    cut = {component: sorted(splits) for component, splits in splits_per_component.items() if len(splits) > 1}

    return {
        "tasks": len(tasks),
        "families": dict(sorted(Counter(task.family for task in tasks).items())),
        "splits": {split: dict(sorted(counts.items())) for split, counts in sorted(by_split.items())},
        "openfga_components": {
            "count": len(components),
            "size_histogram": dict(sorted(component_sizes.items())),
            "largest": max(component_sizes) if component_sizes else 0,
            "components_cut_by_a_split": cut,
        },
        "cedar_partitionable": False,
        "cedar_group_id_is_unique_per_task": len({t.group_id for t in tasks if t.family == "cedar_authorization"})
        == sum(1 for t in tasks if t.family == "cedar_authorization"),
        "difficulty_measurement_coverage": dict(
            sorted(Counter(task.family for task in tasks if task.difficulty is not None).items())
        ),
        "reference_policies": {
            "blind_constant": _trivial_scores(tasks, lambda task: degenerate_answer(task.family)),
            "majority_at_correct_shape": _trivial_scores(
                tasks, lambda task: majority_answer(task.expected, task.family)
            ),
        },
        "prompt_characters": {
            "min": min(len(task.prompt) for task in tasks),
            "mean": round(sum(len(task.prompt) for task in tasks) / len(tasks), 1),
            "max": max(len(task.prompt) for task in tasks),
        },
    }


def _write_sft(path: Path, tasks: list, split_of: dict) -> int:
    """The training split as chat rows whose assistant turn is the answer key, canonical and compact.

    The grader compares canonical JSON, so the whitespace the base model emits earns nothing.
    Training on the canonical form teaches the schema and removes that cost at the same time.
    """
    written = 0
    with path.open("w") as handle:
        for task in tasks:
            if split_of[task.task_id].split != "train":
                continue
            handle.write(
                json.dumps(
                    {
                        "prompt": [
                            {"role": "user", "content": task.prompt},
                            {"role": "assistant", "content": task.answer},
                        ],
                        "family": task.family,
                        "task_id": task.task_id,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="bundles/cyber-authorization.tar.gz")
    parser.add_argument("--catalog", type=Path, required=True, help="data/cyber.jsonl of harness-hub/UltraTerminal")
    parser.add_argument("--out", type=Path, required=True, help="output directory for the dataset and the report")
    parser.add_argument(
        "--extract-to", type=Path, default=None, help="where to unpack the bundle (default: <out>/bundle)"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    verify_archive(args.archive)
    root = args.extract_to or args.out / "bundle"
    if not (root / "index.jsonl").exists():
        _extract(args.archive, root)
    verify_extracted(root)

    tasks = read_tasks(root, args.catalog)
    assignments = assign(tasks, seed=args.seed)
    split_of = {item.task_id: item for item in assignments}

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "tasks.jsonl").open("w") as handle:
        for task in tasks:
            item = split_of[task.task_id]
            trivial = score_answer(task.expected, degenerate_answer(task.family), task.family)
            handle.write(
                json.dumps(
                    {
                        "prompt": task.prompt,
                        "answer": task.answer,
                        "family": task.family,
                        "task_id": task.task_id,
                        "group_id": task.group_id,
                        "source_scenario": task.source_scenario,
                        "split": item.split,
                        "component": item.component,
                        "difficulty": task.difficulty,
                        "shipped_pass_rate": task.pass_rate,
                        "trivial_strict": trivial.strict,
                        "trivial_dense": round(trivial.dense, 6),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    sft_rows = _write_sft(args.out / "sft.jsonl", tasks, split_of)

    (args.out / "splits.json").write_text(
        json.dumps(
            {item.task_id: {"split": item.split, "component": item.component} for item in assignments},
            indent=1,
            sort_keys=True,
        )
    )
    report = _report(tasks, assignments)
    report["sft_rows"] = sft_rows
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
