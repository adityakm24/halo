"""Draws a whole OpenFGA check task: a model, the tuples that populate it, and the checks.

Aimed at the two axes the external corpus is bigger on, which the shipped corpus is not:
size and traversal depth. External OpenFGA runs 2-11 types, 1-57 relation definitions and
1-25 stored tuples against the shipped corpus's 2-5, 1-19 and 0-43 with medians of 3, 4
and 4; `X from Y` appears in 96.9% of external rows, so multi-hop is the norm out there
rather than an advanced case. The draw spans both ends rather than sitting at either
median, so a batch gives a size axis to plot accuracy against instead of one point.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ft_cyber_auth.synthetic.domains import DOMAINS, Domain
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
    Userset,
)
from ft_cyber_auth.synthetic.openfga.prompt import CHECK_FAMILY, LIST_OBJECTS_FAMILY
from ft_cyber_auth.synthetic.openfga.scenario import OpenFgaScenario

SUBJECT_TYPE = "user"
GROUP_RELATION = "member"
#: Roles come from the domain, so two models in different subject areas do not read alike.
#: A role that only ever subtracts, so `but not` has something to mean.
BLOCKING_ROLES = ("suspended", "withheld", "barred")
#: Share of a task's checks drawn from a subject that holds a grant on that object.
#: Drawn uniformly instead, 86% of decisions came back false: a model with many relations
#: and few tuples is mostly empty, so a uniform question is nearly always a no. Which
#: questions get asked is ours to choose; every answer is still the engine's.
GRANTED_CHECK_SHARE = 0.55


@dataclass(frozen=True)
class Draw:
    """The size envelope a batch is drawn from. Inclusive bounds."""

    types: tuple[int, int] = (3, 11)
    definitions: tuple[int, int] = (4, 57)
    stored_tuples: tuple[int, int] = (2, 25)
    checks: tuple[int, int] = (3, 10)
    wildcard_share: float = 0.0
    #: Lifts how often a capability is an intersection, a union or an exclusion rather than a plain
    #: computed role. 0 keeps the composer's own mix; 1 makes composed definitions the norm. The
    #: held-out failures concentrate on exactly these: intersection fails 30.8% of the tasks
    #: carrying it and exclusion 28.6%, against a 16.7% baseline and 6.9% for traversal.
    operator_bias: float = 0.0

    def validate(self) -> None:
        """Raises when a bound is inverted or below what a task needs."""
        for name, (low, high) in (
            ("types", self.types),
            ("definitions", self.definitions),
            ("stored_tuples", self.stored_tuples),
            ("checks", self.checks),
        ):
            if low < 1 or high < low:
                raise ValueError(f"{name}={low, high} is not a non-empty range of positive counts")
        if self.types[0] < 3:
            raise ValueError("a task needs at least a subject type, a group type and one container")


@dataclass
class _Layout:
    """The type names a scenario uses, decided before any relation is written."""

    groups: list[str]
    chain: list[str]
    leaves: list[str]

    @property
    def containers(self) -> list[str]:
        return [*self.chain, *self.leaves]

    @property
    def type_count(self) -> int:
        return 1 + len(self.groups) + len(self.containers)


def compose(
    rng: random.Random,
    draw: Draw = Draw(),
    domain: Domain | None = None,
    domains: tuple[Domain, ...] = DOMAINS,
    family: str = CHECK_FAMILY,
) -> OpenFgaScenario:
    """One unlabelled OpenFGA check or list-objects task. Deterministic in `rng`'s state."""
    chosen = domain or rng.choice(domains)
    target = _skewed(rng, *draw.definitions)
    layout = _draw_layout(chosen, rng, draw, target)
    model, assignable, parents = _build_model(
        chosen, layout, rng, target, wildcard_share=draw.wildcard_share, operator_bias=draw.operator_bias
    )
    objects = _draw_objects(chosen, layout, rng, multi_object=(family == LIST_OBJECTS_FAMILY))
    tuples, granted = _build_tuples(layout, assignable, parents, objects, rng, draw)
    depth = len(layout.chain) - 1 + (1 if layout.leaves else 0)
    if family == LIST_OBJECTS_FAMILY:
        list_req = _draw_list_objects(model, layout, objects, set(parents.values()), granted, rng)
        return OpenFgaScenario(
            domain=chosen.name,
            model=model,
            tuples=tuples,
            checks=(),
            depth=depth,
            family=LIST_OBJECTS_FAMILY,
            list_request=list_req,
        )
    checks = _draw_checks(model, layout, objects, set(parents.values()), granted, rng, draw)
    return OpenFgaScenario(
        domain=chosen.name,
        model=model,
        tuples=tuples,
        checks=checks,
        depth=depth,
        family=CHECK_FAMILY,
    )


def _skewed(rng: random.Random, low: int, high: int) -> int:
    """A draw over the whole range whose mass sits in its upper half.

    The external corpus is median 38 relation definitions and 18 stored tuples where the
    shipped one is 4 and 4, so a uniform draw over 4-57 spans the right range but leaves
    the median near 30. Taking the larger of two draws keeps both ends reachable and puts
    the median near 0.7 of the way up, which is where the external mass is.
    """
    return max(rng.randint(low, high), rng.randint(low, high))


def _lower(name: str) -> str:
    """A Cedar-style type name as OpenFGA writes one."""
    return name.lower().replace("-", "_")


def _draw_layout(domain: Domain, rng: random.Random, draw: Draw, target: int) -> _Layout:
    """How many group types, chain levels and sibling leaves this task carries.

    Each container costs at least a parent pointer and a role, so the type count is
    capped by the definition target as well as by `draw.types`: without that, a small
    target is overshot by the per-type minimum alone.
    """
    budget = min(rng.randint(*draw.types), 1 + len(domain.action_groups) + max(1, target // 2))
    groups = [_lower(domain.team_type)]
    if budget >= 5 and rng.random() < 0.6:
        groups.append(_lower(domain.division_type))
    spine = [_lower(domain.vault_type), _lower(domain.folder_type), _lower(domain.resource_type)]
    room = budget - 1 - len(groups)
    chain = spine[: max(1, min(len(spine), rng.randint(1, room)))] if room > 0 else spine[:1]
    room -= len(chain)
    leaves = list(domain.extra_types[: max(0, min(len(domain.extra_types), room))])
    if len(chain) == 1 and not leaves:
        leaves = [domain.extra_types[0]]
    return _Layout(groups=groups, chain=chain, leaves=leaves)


def _build_model(
    domain: Domain,
    layout: _Layout,
    rng: random.Random,
    target: int,
    *,
    wildcard_share: float = 0.0,
    operator_bias: float = 0.0,
) -> tuple[Model, dict[str, list[tuple[str, tuple[Restriction, ...]]]], dict[str, str]]:
    """The model, which relations a tuple may be written against, and each type's parent.

    Relations are added until the definition target is met or the types run out, so a
    batch spans the size range instead of clustering at one shape.
    """
    group_restrictions = tuple(
        Restriction(group, relation=GROUP_RELATION) for group in layout.groups
    )
    types: list[TypeDef] = [TypeDef(SUBJECT_TYPE)]
    assignable: dict[str, list[tuple[str, tuple[Restriction, ...]]]] = {}
    parents: dict[str, str] = {}

    for group in layout.groups:
        # A group whose members may themselves be a group: the recursive userset the
        # external corpus leans on and the shipped corpus has little of.
        restrictions = (Restriction(SUBJECT_TYPE), Restriction(group, relation=GROUP_RELATION))
        types.append(TypeDef(group, ((GROUP_RELATION, Direct(restrictions)),)))
        assignable[group] = [(GROUP_RELATION, restrictions)]

    capabilities = [f"can_{_lower(action)}" for action in _actions(domain)]
    remaining = target
    declared: dict[str, list[str]] = {}
    for position, name in enumerate(layout.containers):
        parent = _parent_of(layout, position, name)
        if parent is not None:
            parents[name] = parent
        relations, grantable, roles = _build_relations(
            name,
            parent,
            declared.get(parent or "", []),
            domain.role_names,
            group_restrictions,
            capabilities,
            rng,
            remaining,
            wildcard_share=wildcard_share,
            operator_bias=operator_bias,
        )
        declared[name] = roles
        types.append(TypeDef(name, tuple(relations)))
        assignable[name] = grantable
        remaining -= len(relations)
    return Model(tuple(_trimmed(types, target))), assignable, parents


def _trimmed(types: list[TypeDef], target: int) -> list[TypeDef]:
    """Drop trailing capability relations until the model is within its definition target.

    Only the derived ones go: a parent pointer or a role may carry a stored tuple, and
    removing one would leave a tuple that names a relation the model no longer declares.
    """
    total = sum(len(definition.relations) for definition in types)
    if total <= target:
        return types
    out = list(types)
    for index in range(len(out) - 1, -1, -1):
        if total <= target:
            break
        kept = list(out[index].relations)
        while total > target and kept and kept[-1][0].startswith("can_"):
            kept.pop()
            total -= 1
        out[index] = TypeDef(out[index].name, tuple(kept))
    return out


def _actions(domain: Domain) -> list[str]:
    return [action for _, members in domain.action_groups for action in members]


def _parent_of(layout: _Layout, position: int, name: str) -> str | None:
    """The type this one points at, or None for the top of the chain."""
    if position < len(layout.chain):
        return layout.chain[position - 1] if position > 0 else None
    return layout.chain[-1]


def _build_relations(
    name: str,
    parent: str | None,
    parent_roles: list[str],
    role_names: tuple[str, ...],
    group_restrictions: tuple[Restriction, ...],
    capabilities: list[str],
    rng: random.Random,
    remaining: int,
    *,
    wildcard_share: float = 0.0,
    operator_bias: float = 0.0,
) -> tuple[list[tuple[str, Userset]], list[tuple[str, tuple[Restriction, ...]]], list[str]]:
    """One type's relations, which a tuple may be written against, and the roles it declares.

    A role is inherited only where the parent type declares it too: `role from parent`
    is rejected at model-write time unless the type that relation points at defines
    `role`, so the roles are drawn from the parent's where there is one.
    """
    relations: list[tuple[str, Userset]] = []
    grantable: list[tuple[str, tuple[Restriction, ...]]] = []

    if parent is not None:
        restrictions = (Restriction(parent),)
        relations.append((parent, Direct(restrictions)))
        grantable.append((parent, restrictions))

    role_count = max(1, min(len(role_names), rng.randint(1, max(1, remaining - len(relations) - 1))))
    # Favour the parent's roles so inheritance is available; top up with fresh ones.
    inheritable = [role for role in parent_roles if role in role_names]
    rng.shuffle(inheritable)
    roles = inheritable[:role_count]
    spare = [role for role in role_names if role not in roles]
    roles += list(rng.sample(spare, min(len(spare), role_count - len(roles))))
    direct = (Restriction(SUBJECT_TYPE), *group_restrictions)
    shared = [role for role in roles if role in parent_roles]
    inherits = roles.index(rng.choice(shared)) if parent is not None and shared else -1
    for position, role in enumerate(roles):
        # Inherited where there is a parent to inherit from: `[user, team#member] or role
        # from parent` is the construct a 2-type, 4-tuple task cannot express at all. One
        # role always inherits, so traversal is not left to chance.
        role_direct = (
            (Restriction(SUBJECT_TYPE), Restriction(SUBJECT_TYPE, wildcard=True), *group_restrictions)
            if wildcard_share > 0.0 and rng.random() < wildcard_share
            else direct
        )
        if parent is not None and role in parent_roles and (position == inherits or rng.random() < 0.7):
            userset: Userset = Union((Direct(role_direct), Traverse(role, parent)))
        else:
            userset = Direct(role_direct)
        relations.append((role, userset))
        grantable.append((role, role_direct))

    blocker: str | None = None
    if len(relations) < remaining and rng.random() < 0.55 + 0.4 * operator_bias:
        blocker = rng.choice(BLOCKING_ROLES)
        blocked_restrictions = (Restriction(SUBJECT_TYPE),)
        relations.append((blocker, Direct(blocked_restrictions)))
        grantable.append((blocker, blocked_restrictions))

    for capability in rng.sample(capabilities, min(len(capabilities), max(0, remaining - len(relations)))):
        relations.append((capability, _derive(roles, blocker, rng, bias=operator_bias)))
    return relations, grantable, roles


def _derive(roles: list[str], blocker: str | None, rng: random.Random, *, bias: float = 0.0) -> Userset:
    """A capability computed from the roles already defined on this type.

    `bias` lifts the composed forms toward being the norm, leaving the shapes themselves unchanged.
    """
    if len(roles) >= 2 and rng.random() < 0.3 + 0.6 * bias:
        pair = rng.sample(roles, 2)
        combined: Userset = Intersection((Computed(pair[0]), Computed(pair[1])))
    elif len(roles) >= 2 and rng.random() < 0.5 + 0.4 * bias:
        pair = rng.sample(roles, 2)
        combined = Union((Computed(pair[0]), Computed(pair[1])))
    else:
        combined = Computed(rng.choice(roles))
    if blocker is not None and rng.random() < 0.45 + 0.5 * bias:
        return Difference(combined, Computed(blocker))
    return combined


def _draw_objects(
    domain: Domain, layout: _Layout, rng: random.Random, *, multi_object: bool = False
) -> dict[str, list[str]]:
    """Object ids per type, drawn from the domain's own vocabulary."""
    pools = {
        _lower(domain.vault_type): domain.vault_ids,
        _lower(domain.folder_type): domain.folder_ids,
        _lower(domain.resource_type): domain.resource_ids,
    }
    objects: dict[str, list[str]] = {
        SUBJECT_TYPE: list(rng.sample(domain.principal_ids, rng.randint(3, 6)))
    }
    for group in layout.groups:
        objects[group] = list(rng.sample(domain.team_ids, rng.randint(1, 2)))
    for name in layout.chain:
        pool = pools.get(name, domain.resource_ids)
        lo, hi = (2, 4) if multi_object else (1, 2)
        objects[name] = list(rng.sample(pool, min(len(pool), rng.randint(lo, hi))))
    for leaf in layout.leaves:
        lo, hi = (2, 3) if multi_object else (1, 1)
        objects[leaf] = list(rng.sample(domain.resource_ids, min(len(domain.resource_ids), rng.randint(lo, hi))))
    return objects


def _build_tuples(
    layout: _Layout,
    assignable: dict[str, list[tuple[str, tuple[Restriction, ...]]]],
    parents: dict[str, str],
    objects: dict[str, list[str]],
    rng: random.Random,
    draw: Draw,
) -> tuple[tuple[tuple[str, str, str], ...], list[tuple[str, str, str]]]:
    """Tuples that populate the model, and the checks those tuples plausibly make true.

    A tuple naming a computed relation, or a subject the restriction does not admit, is
    refused at write time, so only `assignable` entries are ever emitted.
    """
    wanted = _skewed(rng, *draw.stored_tuples)
    stored: list[tuple[str, str, str]] = []

    # Group membership first: without it, every userset grant below is inert.
    for group in layout.groups:
        for member in rng.sample(objects[SUBJECT_TYPE], rng.randint(1, max(1, len(objects[SUBJECT_TYPE]) - 1))):
            stored.append((f"{group}:{objects[group][0]}", GROUP_RELATION, f"{SUBJECT_TYPE}:{member}"))

    # Then the chain, so traversal has somewhere to go.
    for child, parent in parents.items():
        for obj in objects[child]:
            stored.append((f"{child}:{obj}", parent, f"{parent}:{objects[parent][0]}"))

    candidates: list[tuple[str, str, str]] = []
    for name in layout.containers:
        for relation, restrictions in assignable.get(name, []):
            if relation in parents.values() or relation == parents.get(name):
                continue
            for obj in objects[name]:
                for entry in restrictions:
                    if entry.type == SUBJECT_TYPE and entry.wildcard:
                        subject = f"{SUBJECT_TYPE}:*"
                    elif entry.type == SUBJECT_TYPE and not entry.relation:
                        subject = f"{SUBJECT_TYPE}:{rng.choice(objects[SUBJECT_TYPE])}"
                    elif entry.relation and entry.type in objects:
                        subject = f"{entry.type}:{objects[entry.type][0]}#{entry.relation}"
                    else:
                        continue
                    candidates.append((f"{name}:{obj}", relation, subject))
    rng.shuffle(candidates)
    for candidate in candidates:
        if len(stored) >= wanted:
            break
        if candidate not in stored:
            stored.append(candidate)

    members: dict[str, list[str]] = {}
    for obj, relation, subject in stored:
        if relation == GROUP_RELATION and subject.startswith(f"{SUBJECT_TYPE}:"):
            members.setdefault(obj, []).append(subject)
    granted: list[tuple[str, str, str]] = []
    for obj, relation, subject in stored:
        if relation == GROUP_RELATION:
            continue
        if subject == f"{SUBJECT_TYPE}:*":
            for u in objects[SUBJECT_TYPE]:
                granted.append((obj, relation, f"{SUBJECT_TYPE}:{u}"))
        elif subject.startswith(f"{SUBJECT_TYPE}:"):
            granted.append((obj, relation, subject))
        elif subject.endswith(f"#{GROUP_RELATION}"):
            for member in members.get(subject.rsplit("#", 1)[0], []):
                granted.append((obj, relation, member))
    return tuple(stored), granted


def _draw_checks(
    model: Model,
    layout: _Layout,
    objects: dict[str, list[str]],
    pointers: set[str],
    granted: list[tuple[str, str, str]],
    rng: random.Random,
    draw: Draw,
) -> tuple[tuple[str, str, str], ...]:
    """Checks across the model's relations, on both sides of each one where it can be.

    Parent pointers are left out. A pointer's type restriction admits only the parent
    type, so asking whether a user holds one is false whatever the tuples say — a free
    win for a constant answer rather than a question about the policy.
    """
    by_type = {
        definition.name: [name for name, _ in definition.relations if name not in pointers]
        for definition in model.types
    }
    # A capability computed straight from a role is true wherever that role is, so a grant
    # on the role is a grant on the capability. Intersections and differences are left out:
    # they may not hold, and the engine is what decides.
    follows: dict[tuple[str, str], list[str]] = {}
    for definition in model.types:
        for name, userset in definition.relations:
            sources = []
            if isinstance(userset, Computed):
                sources = [userset.relation]
            elif isinstance(userset, Union):
                sources = [child.relation for child in userset.children if isinstance(child, Computed)]
            for source in sources:
                follows.setdefault((definition.name, source), []).append(name)

    likely: list[tuple[str, str, str]] = []
    for obj, relation, subject in granted:
        type_name = obj.split(":", 1)[0]
        if relation not in pointers:
            likely.append((obj, relation, subject))
        for derived in follows.get((type_name, relation), []):
            likely.append((obj, derived, subject))

    pairs: list[tuple[str, str, str]] = []
    for name in layout.containers:
        for relation in by_type.get(name, []):
            for obj in objects[name]:
                pairs.append((f"{name}:{obj}", relation, f"{SUBJECT_TYPE}:{rng.choice(objects[SUBJECT_TYPE])}"))
    rng.shuffle(pairs)
    rng.shuffle(likely)
    wanted = min(rng.randint(*draw.checks), len(pairs))
    from_granted = min(len(likely), round(wanted * GRANTED_CHECK_SHARE))
    chosen: list[tuple[str, str, str]] = []
    for pair in likely[:from_granted]:
        if pair not in chosen:
            chosen.append(pair)
    for pair in pairs:
        if len(chosen) >= wanted:
            break
        if pair not in chosen:
            chosen.append(pair)
    rng.shuffle(chosen)
    return tuple(chosen)


def _draw_list_objects(
    model: Model,
    layout: _Layout,
    objects: dict[str, list[str]],
    pointers: set[str],
    granted: list[tuple[str, str, str]],
    rng: random.Random,
) -> tuple[str, str, str]:
    """Picks one `(type, relation, user)` ListObjects query.

    Biased ~65% toward a `(type, relation, user)` that has a direct or derived grant so the
    batch gets a realistic mix of ~30-35% empty `[]` and ~65-70% non-empty object lists
    (matching the shipped corpus's 36% empty share) while every answer is still the engine's.
    """
    by_type = {
        definition.name: [name for name, _ in definition.relations if name not in pointers]
        for definition in model.types
    }
    follows: dict[tuple[str, str], list[str]] = {}
    for definition in model.types:
        for name, userset in definition.relations:
            sources = []
            if isinstance(userset, Computed):
                sources = [userset.relation]
            elif isinstance(userset, Union):
                sources = [child.relation for child in userset.children if isinstance(child, Computed)]
            for source in sources:
                follows.setdefault((definition.name, source), []).append(name)

    likely: list[tuple[str, str, str]] = []
    for obj, relation, subject in granted:
        type_name = obj.split(":", 1)[0]
        if type_name not in layout.containers:
            continue
        if relation not in pointers:
            likely.append((type_name, relation, subject))
        for derived in follows.get((type_name, relation), []):
            if derived not in pointers:
                likely.append((type_name, derived, subject))

    all_queries: list[tuple[str, str, str]] = []
    for name in layout.containers:
        for relation in by_type.get(name, []):
            for user in objects[SUBJECT_TYPE]:
                all_queries.append((name, relation, f"{SUBJECT_TYPE}:{user}"))

    if likely and rng.random() < 0.65:
        return rng.choice(likely)
    return rng.choice(all_queries)
