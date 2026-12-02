"""Owns the leak-free partition of the task set.

OpenFGA splits by connected component of `group_id` and `source_scenario`, which
cross-cut each other, so neither alone keeps related tasks together. Cedar cannot
be split at all: `group_id` equals `structural_key` and is unique per task, and
union-find over its `source_group` fixtures leaves one component of 609 tasks.
`competition/SUBMISSION.md` carries the measurement and what we do about it.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass

from ft_cyber_auth.bundle import Task

CEDAR_FAMILY = "cedar_authorization"
#: Fractions of the OpenFGA task count, not of the component count: components
#: range from 1 to 14 tasks, so quotas have to be filled by weight.
OPENFGA_QUOTAS = {"train": 0.60, "eval": 0.20, "heldout": 0.20}
CEDAR_PROBE_FRACTION = 0.10


@dataclass(frozen=True)
class Assignment:
    """Which split a task belongs to, and the component that decided it."""

    task_id: str
    split: str
    component: str
    partitionable: bool


class _Components:
    """Union-find over the keys that must not straddle a split boundary."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self._parent.setdefault(key, key)
        while self._parent[key] != key:
            self._parent[key] = self._parent[self._parent[key]]
            key = self._parent[key]
        return key

    def merge(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self._parent[left_root] = right_root


def openfga_components(tasks: list[Task]) -> dict[str, list[Task]]:
    """OpenFGA tasks grouped into components no split may cut, keyed by a stable component id."""
    union = _Components()
    openfga = [task for task in tasks if task.family != CEDAR_FAMILY]
    for task in openfga:
        union.merge(f"group:{task.group_id}", f"scenario:{task.source_scenario}")
    grouped: dict[str, list[Task]] = defaultdict(list)
    for task in openfga:
        grouped[union.find(f"group:{task.group_id}")].append(task)
    # Rename to the lexically smallest member so the id does not depend on iteration order.
    return {
        min(task.task_id for task in members): sorted(members, key=lambda t: t.task_id) for members in grouped.values()
    }


def assign(tasks: list[Task], seed: int = 0) -> list[Assignment]:
    """Every task's split. Deterministic in `seed`; OpenFGA components are never cut.

    Components are placed largest first into whichever split sits furthest below
    its quota, which keeps the task-count quotas tight despite 1-to-14-task
    components. Cedar is unpartitionable, so all of it trains, bar a probe slice
    kept for an in-distribution diagnostic that is never reported as held out.
    """
    components = openfga_components(tasks)
    total = sum(len(members) for members in components.values())
    targets = {split: fraction * total for split, fraction in OPENFGA_QUOTAS.items()}
    filled = dict.fromkeys(OPENFGA_QUOTAS, 0)

    out: list[Assignment] = []
    ordered = sorted(components.items(), key=lambda item: (-len(item[1]), item[0]))
    for component, members in ordered:
        split = max(filled, key=lambda name: (targets[name] - filled[name], name))
        filled[split] += len(members)
        for task in members:
            out.append(Assignment(task.task_id, split, component, partitionable=True))

    cedar = sorted((task for task in tasks if task.family == CEDAR_FAMILY), key=lambda t: t.task_id)
    probe_size = round(len(cedar) * CEDAR_PROBE_FRACTION)
    probe = {task.task_id for task in _stable_sample(cedar, probe_size, seed)}
    for task in cedar:
        split = "cedar_probe" if task.task_id in probe else "train"
        out.append(Assignment(task.task_id, split, f"cedar:{task.group_id}", partitionable=False))
    return sorted(out, key=lambda item: item.task_id)


def _stable_sample(tasks: list[Task], size: int, seed: int) -> list[Task]:
    """`size` tasks picked by a hash of the task id and the seed, so the pick needs no RNG state."""
    keyed = sorted(tasks, key=lambda task: hashlib.sha256(f"{seed}:{task.task_id}".encode()).hexdigest())
    return keyed[:size]
