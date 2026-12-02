"""Owns the join between the task bundle and the catalog.

The bundle (`bundles/cyber-authorization.tar.gz` in `harness-hub/agent-tasks`) carries
each task's prompt and answer key; the catalog (`data/cyber.jsonl` in
`harness-hub/UltraTerminal`) carries the provenance a split needs. One `Task` per
task_id joins them, after checking the bundle against the digests it ships.
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BUNDLE_SHA256 = "6720c802b48f5c15b9952370f527408c4672cfd0ea5e50c16833f59e4d317cbd"
GRADING_SHA256 = "bf150529ff01d35841cbb0dafef914615060e929251a1556f78accb00907f0fc"
EXPECTED_TASK_COUNT = 1000
EXPECTED_FAMILY_COUNTS = {"cedar_authorization": 610, "openfga-list-objects": 250, "openfga-check": 140}

# The prompt's last line tells the model to write a file, which is how Harbor's
# sandbox collects the answer. We score the text the model emits, so the line is
# replaced rather than left to invite a tool call the environment has no tool for.
_SANDBOX_LINE = "Save your final JSON response to /tmp/answer.json. Harbor grades the contents of this file."
_ANSWER_LINE = "Reply with that JSON object and nothing else."


@dataclass(frozen=True)
class Task:
    """One authorization task: its prompt, its answer key, and the provenance a split reads."""

    task_id: str
    family: str
    prompt: str
    expected: dict[str, Any]
    group_id: str
    source_scenario: str | None
    source_group: tuple[str, ...]
    difficulty: float | None
    pass_rate: float | None

    @property
    def answer(self) -> str:
        """The answer key as the canonical JSON text the shipped metric compares."""
        return json.dumps(self.expected, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _literal(text: Any) -> Any:
    """A catalog cell that holds a Python repr of a list or dict, as the value itself."""
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return ast.literal_eval(text)


def verify_archive(archive: Path) -> None:
    """Raise when the archive is not the bundle this code was written against."""
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != BUNDLE_SHA256:
        raise ValueError(
            f"{archive} has sha256 {digest}, not the expected {BUNDLE_SHA256}. "
            "Re-download bundles/cyber-authorization.tar.gz from harness-hub/agent-tasks."
        )


def verify_extracted(root: Path) -> None:
    """Raise when the extracted tree does not match the digests in its own index.jsonl."""
    index = [json.loads(line) for line in (root / "index.jsonl").read_text().splitlines() if line.strip()]
    if len(index) != EXPECTED_TASK_COUNT:
        raise ValueError(f"index.jsonl lists {len(index)} tasks, expected {EXPECTED_TASK_COUNT}")
    for row in index:
        task_dir = root / "tasks" / row["task_id"]
        for relative, want in row["files"].items():
            got = hashlib.sha256((task_dir / relative).read_bytes()).hexdigest()
            if got != want:
                raise ValueError(f"{task_dir / relative} has sha256 {got}, index.jsonl says {want}")
        if row["files"]["tests/grading.py"] != GRADING_SHA256:
            raise ValueError(f"{row['task_id']} ships a grading.py we have not vendored")


def read_tasks(root: Path, catalog: Path) -> list[Task]:
    """Every task of the bundle, joined to its catalog row. Raises when either side is incomplete."""
    rows = {}
    for line in catalog.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["task_id"]] = row
    if len(rows) != EXPECTED_TASK_COUNT:
        raise ValueError(f"{catalog} holds {len(rows)} rows, expected {EXPECTED_TASK_COUNT}")

    tasks = [_build_task(root, rows) for rows in _joined(root, rows)]
    counts: dict[str, int] = {}
    for task in tasks:
        counts[task.family] = counts.get(task.family, 0) + 1
    if counts != EXPECTED_FAMILY_COUNTS:
        raise ValueError(f"family counts {counts} differ from the bundle's {EXPECTED_FAMILY_COUNTS}")
    return tasks


def _joined(root: Path, rows: dict[str, dict]) -> Iterator[tuple[str, dict]]:
    for task_id in sorted(path.name for path in (root / "tasks").iterdir() if path.is_dir()):
        row = rows.get(task_id)
        if row is None:
            raise ValueError(f"{task_id} is in the bundle but not in the catalog")
        yield task_id, row


def _build_task(root: Path, joined: tuple[str, dict]) -> Task:
    task_id, row = joined
    record = json.loads(row["source_record_json"])
    expected = json.loads((root / "tasks" / task_id / "tests" / "expected.json").read_text())
    prompt = (root / "tasks" / task_id / "instruction.md").read_text().strip()
    if _SANDBOX_LINE not in prompt:
        raise ValueError(f"{task_id} does not end with the sandbox line this code rewrites")
    prompt = prompt.replace(_SANDBOX_LINE, _ANSWER_LINE).strip()

    measurement = record.get("difficulty_measurement")
    measured = _literal(measurement) if measurement is not None else {}
    source_group = _literal(record.get("source_group", []))
    return Task(
        task_id=task_id,
        family=record["family"],
        prompt=prompt,
        expected=expected,
        group_id=record["group_id"],
        source_scenario=record.get("source_scenario"),
        source_group=tuple(source_group),
        difficulty=measured.get("difficulty"),
        pass_rate=measured.get("pass_rate"),
    )
