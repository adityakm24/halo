"""Draws the entity snapshot a scenario's policies and requests are written against.

The snapshot is two three-deep chains — principal in team in division, resource in
folder in vault — plus the action entities and their groups. The shipped corpus has
flat parents and no attributes, so depth and attributes are the point of this module.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ft_cyber_auth.synthetic.domains import Domain
from ft_cyber_auth.synthetic.cedar.scenario import Entity, Uid

ACTION_TYPE = "Action"
#: How much of a domain's vocabulary one snapshot draws. Fixed counts where the shape of
#: the task depends on them, a range where variety costs nothing.
DIVISIONS = (1, 3)
TEAMS = (2, 4)
PRINCIPALS = (3, 8)
RESOURCES = (3, 7)
VAULTS = (1, 2)
FOLDERS = (2, 4)
#: How often an optional attribute is recorded at all. A snapshot that records everything
#: for everyone is both unrealistic and near-identical to the next one; a policy that
#: reads an attribute an entity lacks errors and is skipped, which the task's own rules
#: cover and the shipped corpus almost never exercises.
RECORDED_SHARE = 0.93
#: One principal in three has no clearance recorded, so a policy reading it errors for
#: that principal alone. Non-empty `errors` is 0.37% of the shipped corpus; the dense
#: reward prices getting it wrong, so the generated set has to contain the case.
UNRECORDED_CLEARANCE_SHARE = 0.18


@dataclass(frozen=True)
class World:
    """The entity snapshot, with the parts a pattern needs to refer to kept to hand."""

    domain: Domain
    divisions: tuple[Uid, ...]
    teams: tuple[Uid, ...]
    principals: tuple[Entity, ...]
    vaults: tuple[Uid, ...]
    folders: tuple[Uid, ...]
    resources: tuple[Entity, ...]
    actions: tuple[Entity, ...]
    action_groups: tuple[Uid, ...]

    @property
    def entities(self) -> tuple[Entity, ...]:
        """Every row of the snapshot, in the order the prompt lists them."""
        containers = [Entity(uid=uid) for uid in (*self.divisions, *self.vaults)]
        teams = [Entity(uid=uid, parents=(self.divisions[index % len(self.divisions)],))
                 for index, uid in enumerate(self.teams)]
        folders = [Entity(uid=uid, parents=(self.vaults[index % len(self.vaults)],))
                   for index, uid in enumerate(self.folders)]
        groups = [Entity(uid=uid) for uid in self.action_groups]
        return (*containers, *teams, *folders, *groups, *self.principals, *self.resources, *self.actions)

    def principal_uids(self) -> tuple[Uid, ...]:
        return tuple(entity.uid for entity in self.principals)

    def resource_uids(self) -> tuple[Uid, ...]:
        return tuple(entity.uid for entity in self.resources)

    def action_uids(self) -> tuple[Uid, ...]:
        return tuple(entity.uid for entity in self.actions)


def build_world(domain: Domain, rng: random.Random) -> World:
    """One snapshot for `domain`, drawn from `rng`.

    Each part is a sample from the domain's vocabulary rather than all of it. Taking the
    whole vocabulary every time made two tasks in one domain 0.80 similar by character
    shingle — above the shipped corpus's own 0.73 — because the snapshot is about 70% of
    the prompt and would have been the same text each time.
    """
    picked = rng.sample(domain.division_ids, rng.randint(*DIVISIONS))
    divisions = tuple(Uid(domain.division_type, name) for name in picked)
    teams = tuple(Uid(domain.team_type, name) for name in rng.sample(domain.team_ids, rng.randint(*TEAMS)))
    vaults = tuple(Uid(domain.vault_type, name) for name in rng.sample(domain.vault_ids, rng.randint(*VAULTS)))
    folders = tuple(Uid(domain.folder_type, name) for name in rng.sample(domain.folder_ids, rng.randint(*FOLDERS)))

    principals = tuple(
        _build_principal(domain, Uid(domain.principal_type, name), teams[index % len(teams)], rng)
        for index, name in enumerate(rng.sample(domain.principal_ids, rng.randint(*PRINCIPALS)))
    )
    owners = tuple(entity.uid for entity in principals)
    resources = tuple(
        _build_resource(domain, Uid(domain.resource_type, name), folders[index % len(folders)], owners, rng)
        for index, name in enumerate(rng.sample(domain.resource_ids, rng.randint(*RESOURCES)))
    )
    action_groups = tuple(Uid(ACTION_TYPE, name) for name, _ in domain.action_groups)
    actions = tuple(
        Entity(uid=Uid(ACTION_TYPE, action), parents=(Uid(ACTION_TYPE, group),))
        for group, members in domain.action_groups
        for action in members
    )
    return World(
        domain=domain,
        divisions=divisions,
        teams=teams,
        principals=principals,
        vaults=vaults,
        folders=folders,
        resources=resources,
        actions=actions,
        action_groups=action_groups,
    )


def _build_principal(domain: Domain, uid: Uid, team: Uid, rng: random.Random) -> Entity:
    optional = {
        domain.limit_attr: rng.choice((5000, 25000, 100000)),
        domain.unit_attr: rng.choice(domain.unit_values),
        domain.regions_attr: sorted(rng.sample(domain.region_values, rng.randint(1, 2))),
        domain.on_call_attr: rng.random() < 0.5,
    }
    attrs = {name: value for name, value in optional.items() if rng.random() < RECORDED_SHARE}
    if rng.random() >= UNRECORDED_CLEARANCE_SHARE:
        attrs[domain.clearance_attr] = rng.randint(1, 5)
    return Entity(uid=uid, attrs=dict(sorted(attrs.items())), parents=(team,))


def _build_resource(
    domain: Domain, uid: Uid, folder: Uid, owners: tuple[Uid, ...], rng: random.Random
) -> Entity:
    optional = {
        domain.classified_attr: rng.random() < 0.4,
        domain.sensitivity_attr: rng.randint(1, 5),
        domain.unit_attr: rng.choice(domain.unit_values),
    }
    attrs = {name: value for name, value in optional.items() if rng.random() < RECORDED_SHARE}
    # The owner is always recorded: the ownership pattern is about who it is, never whether
    # the snapshot says.
    attrs[domain.owner_attr] = rng.choice(owners).as_attr()
    return Entity(uid=uid, attrs=dict(sorted(attrs.items())), parents=(folder,))
