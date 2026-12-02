"""No OpenFGA component may straddle a split, and Cedar must stay out of the leak-free evals.
These fail if the split key drifts back to `group_id` alone, which is unique per Cedar task."""

import pytest

from ft_cyber_auth.bundle import Task
from ft_cyber_auth.splits import CEDAR_FAMILY, assign, openfga_components


def _task(task_id: str, family: str, group_id: str, scenario: str | None) -> Task:
    return Task(
        task_id=task_id,
        family=family,
        prompt="p",
        expected={},
        group_id=group_id,
        source_scenario=scenario,
        source_group=(),
        difficulty=None,
        pass_rate=None,
    )


def _corpus(openfga_groups: int = 60, cedar: int = 40) -> list[Task]:
    tasks = []
    for index in range(openfga_groups):
        scenario = f"scenario{index // 2}"  # two groups share every scenario, as upstream does
        tasks.append(_task(f"openfga-check-{index:04d}", "openfga-check", f"openfga-{index:04d}", scenario))
        tasks.append(
            _task(f"openfga-list-objects-{index:04d}", "openfga-list-objects", f"openfga-{index:04d}", scenario)
        )
    for index in range(cedar):
        tasks.append(_task(f"cedar_authorization-{index:04d}", CEDAR_FAMILY, f"structural{index:04d}", None))
    return tasks


def test_a_component_merges_groups_that_share_a_scenario():
    components = openfga_components(_corpus())
    assert len(components) == 30, "two group_ids per scenario must land in one component"
    assert all(len(members) == 4 for members in components.values())


def test_no_component_is_cut_by_a_split():
    tasks = _corpus()
    split_of = {item.task_id: item.split for item in assign(tasks)}
    for members in openfga_components(tasks).values():
        splits = {split_of[task.task_id] for task in members}
        assert len(splits) == 1, f"a component spans {sorted(splits)}; that is the leak the card warns about"


def test_a_check_task_never_parts_from_its_list_objects_sibling():
    tasks = _corpus()
    split_of = {item.task_id: item.split for item in assign(tasks)}
    for index in range(60):
        assert split_of[f"openfga-check-{index:04d}"] == split_of[f"openfga-list-objects-{index:04d}"]


def test_cedar_is_never_placed_in_a_leak_free_split():
    tasks = _corpus()
    for item in assign(tasks):
        if item.task_id.startswith("cedar_"):
            assert item.split in ("train", "cedar_probe")
            assert not item.partitionable, "Cedar must be marked unpartitionable, so no report calls it held out"


def test_every_openfga_split_is_populated():
    counts: dict[str, int] = {}
    for item in assign(_corpus()):
        if item.partitionable:
            counts[item.split] = counts.get(item.split, 0) + 1
    assert set(counts) == {"train", "eval", "heldout"}
    assert min(counts.values()) > 0


def test_the_assignment_is_the_same_on_every_run():
    tasks = _corpus()
    first = [(item.task_id, item.split) for item in assign(tasks, seed=7)]
    assert first == [(item.task_id, item.split) for item in assign(list(reversed(tasks)), seed=7)]


def test_every_task_is_assigned_exactly_once():
    tasks = _corpus()
    assignments = assign(tasks)
    assert len(assignments) == len(tasks)
    assert len({item.task_id for item in assignments}) == len(tasks)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
