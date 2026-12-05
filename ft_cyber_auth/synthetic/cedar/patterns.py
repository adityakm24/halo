"""The policy catalogue a scenario's policy set is drawn from.

Each pattern writes one Cedar policy against a `World` and declares the features it
uses, so `audit.py` can report the batch against the gaps measured in the shipped
corpus: `unless` 0%, attribute access on the principal 0%, `containsAny` 3%,
arithmetic 6%, `containsAll` 7%, `!` 7.5%, and 1 to 2 policies per task.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from ft_cyber_auth.synthetic.cedar.world import World

#: Feature tags. `audit.py` counts these; they never reach the prompt.
UNLESS = "unless"
PRINCIPAL_ATTRIBUTE = "principal_attribute"
RESOURCE_ATTRIBUTE = "resource_attribute"
CONTAINS_ANY = "contains_any"
CONTAINS_ALL = "contains_all"
ARITHMETIC = "arithmetic"
NEGATION = "negation"
EVALUATION_ERROR = "evaluation_error"
DEEP_HIERARCHY = "deep_hierarchy"
CONTEXT = "context"
OWNERSHIP = "ownership"
TYPE_TEST = "type_test"
ACTION_GROUP = "action_group"


@dataclass(frozen=True)
class Pattern:
    """One way to write a policy, what it exercises, and how often it is drawn.

    `weight` is relative, and only the always-erroring pattern sits below 1: a policy that
    can never apply is worth representing, not worth a third of the corpus.
    """

    name: str
    features: tuple[str, ...]
    write: Callable[[World, random.Random], str]
    weight: float = 1.0


def _permit(scope: str, condition: str = "", clause: str = "when") -> str:
    head = f"permit(\n{scope}\n)"
    return f"{head};" if not condition else f"{head} {clause} {{\n  {condition}\n}};"


def _forbid(scope: str, condition: str = "", clause: str = "when") -> str:
    head = f"forbid(\n{scope}\n)"
    return f"{head};" if not condition else f"{head} {clause} {{\n  {condition}\n}};"


def _team_permit(world: World, rng: random.Random) -> str:
    team = rng.choice(world.teams)
    folder = rng.choice(world.folders)
    actions = rng.sample(world.action_uids(), 2)
    listed = ", ".join(action.as_cedar() for action in sorted(actions))
    scope = f"  principal in {team.as_cedar()},\n  action in [{listed}],\n  resource in {folder.as_cedar()}"
    return _permit(scope)


def _division_permit(world: World, rng: random.Random) -> str:
    division = rng.choice(world.divisions)
    vault = rng.choice(world.vaults)
    action = rng.choice(world.action_uids())
    scope = (
        f"  principal in {division.as_cedar()},\n"
        f"  action == {action.as_cedar()},\n"
        f"  resource in {vault.as_cedar()}"
    )
    return _permit(scope)


def _action_group_permit(world: World, rng: random.Random) -> str:
    group = rng.choice(world.action_groups)
    team = rng.choice(world.teams)
    scope = f"  principal in {team.as_cedar()},\n  action in [{group.as_cedar()}],\n  resource"
    return _permit(scope)


def _clearance_permit(world: World, rng: random.Random) -> str:
    attr = world.domain.clearance_attr
    scope = f"  principal is {world.domain.principal_type},\n  action,\n  resource"
    return _permit(scope, f"principal.{attr} >= {rng.randint(2, 4)}")


def _unless_classified_permit(world: World, rng: random.Random) -> str:
    team = rng.choice(world.teams)
    vault = rng.choice(world.vaults)
    scope = f"  principal in {team.as_cedar()},\n  action,\n  resource in {vault.as_cedar()}"
    return _permit(scope, f"resource.{world.domain.classified_attr}", clause="unless")


def _sensitivity_forbid(world: World, rng: random.Random) -> str:
    group = rng.choice(world.action_groups)
    scope = f"  principal,\n  action in [{group.as_cedar()}],\n  resource"
    return _forbid(scope, f"resource.{world.domain.sensitivity_attr} > {rng.randint(2, 4)}")


def _unless_on_call_forbid(world: World, rng: random.Random) -> str:
    action = rng.choice(world.action_uids())
    folder = rng.choice(world.folders)
    scope = f"  principal,\n  action == {action.as_cedar()},\n  resource in {folder.as_cedar()}"
    return _forbid(scope, f"principal.{world.domain.on_call_attr}", clause="unless")


def _ownership_permit(world: World, rng: random.Random) -> str:
    scope = "  principal,\n  action,\n  resource"
    return _permit(scope, f"resource.{world.domain.owner_attr} == principal")


def _context_flag_permit(world: World, rng: random.Random) -> str:
    team = rng.choice(world.teams)
    flag = world.domain.context_flag
    scope = f"  principal in {team.as_cedar()},\n  action,\n  resource"
    return _permit(scope, f"context has {flag} && context.{flag}")


def _regions_any_permit(world: World, rng: random.Random) -> str:
    wanted = sorted(rng.sample(world.domain.region_values, 2))
    listed = ", ".join(f'"{value}"' for value in wanted)
    group = rng.choice(world.action_groups)
    scope = f"  principal is {world.domain.principal_type},\n  action in [{group.as_cedar()}],\n  resource"
    return _permit(scope, f"principal.{world.domain.regions_attr}.containsAny([{listed}])")


def _regions_all_permit(world: World, rng: random.Random) -> str:
    wanted = rng.choice(world.domain.region_values)
    scope = f"  principal is {world.domain.principal_type},\n  action,\n  resource"
    return _permit(scope, f'principal.{world.domain.regions_attr}.containsAll(["{wanted}"])')


def _amount_limit_permit(world: World, rng: random.Random) -> str:
    action = rng.choice(world.action_uids())
    amount, limit = world.domain.context_amount, world.domain.limit_attr
    scope = f"  principal,\n  action == {action.as_cedar()},\n  resource"
    return _permit(scope, f"context has {amount} && context.{amount} <= principal.{limit}")


def _unit_match_permit(world: World, rng: random.Random) -> str:
    attr = world.domain.unit_attr
    scope = f"  principal is {world.domain.principal_type},\n  action,\n  resource"
    return _permit(scope, f"principal.{attr} == resource.{attr}")


def _negated_on_call_forbid(world: World, rng: random.Random) -> str:
    team = rng.choice(world.teams)
    group = rng.choice(world.action_groups)
    scope = f"  principal in {team.as_cedar()},\n  action in [{group.as_cedar()}],\n  resource"
    return _forbid(scope, f"!(principal.{world.domain.on_call_attr})")


def _absent_attribute_permit(world: World, rng: random.Random) -> str:
    """Reads an attribute no entity carries, so the engine errors and skips the policy."""
    scope = "  principal,\n  action,\n  resource"
    return _permit(scope, f'principal.{world.domain.absent_attr} == "issued"')


PATTERNS: tuple[Pattern, ...] = (
    Pattern("team_permit", (), _team_permit),
    Pattern("division_permit", (DEEP_HIERARCHY,), _division_permit),
    Pattern("action_group_permit", (ACTION_GROUP,), _action_group_permit),
    Pattern("clearance_permit", (PRINCIPAL_ATTRIBUTE, TYPE_TEST, EVALUATION_ERROR), _clearance_permit),
    Pattern("unless_classified_permit", (UNLESS, RESOURCE_ATTRIBUTE, DEEP_HIERARCHY), _unless_classified_permit),
    Pattern("sensitivity_forbid", (RESOURCE_ATTRIBUTE, ACTION_GROUP), _sensitivity_forbid),
    Pattern("unless_on_call_forbid", (UNLESS, PRINCIPAL_ATTRIBUTE), _unless_on_call_forbid),
    Pattern("ownership_permit", (OWNERSHIP, RESOURCE_ATTRIBUTE), _ownership_permit),
    Pattern("context_flag_permit", (CONTEXT,), _context_flag_permit),
    Pattern("regions_any_permit", (CONTAINS_ANY, PRINCIPAL_ATTRIBUTE, TYPE_TEST, ACTION_GROUP), _regions_any_permit),
    Pattern("regions_all_permit", (CONTAINS_ALL, PRINCIPAL_ATTRIBUTE, TYPE_TEST), _regions_all_permit),
    Pattern("amount_limit_permit", (ARITHMETIC, CONTEXT, PRINCIPAL_ATTRIBUTE), _amount_limit_permit),
    Pattern("unit_match_permit", (PRINCIPAL_ATTRIBUTE, RESOURCE_ATTRIBUTE, TYPE_TEST), _unit_match_permit),
    Pattern("negated_on_call_forbid", (NEGATION, PRINCIPAL_ATTRIBUTE, ACTION_GROUP), _negated_on_call_forbid),
    Pattern("absent_attribute_permit", (EVALUATION_ERROR,), _absent_attribute_permit, weight=0.2),
)

#: Patterns that deny rather than permit. A scenario draws at least one permit so the
#: task is not a foregone default deny, and often a forbid so overrides are exercised.
FORBID_PATTERNS = tuple(pattern for pattern in PATTERNS if pattern.name.endswith("forbid"))
PERMIT_PATTERNS = tuple(pattern for pattern in PATTERNS if not pattern.name.endswith("forbid"))
