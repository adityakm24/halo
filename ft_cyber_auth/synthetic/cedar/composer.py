"""Draws a whole scenario: a snapshot, a policy set and the requests that probe it.

Policy and request counts deliberately exceed the shipped corpus's, which carries 1 to
2 policies and 3 to 4 requests and nothing else. Requests are drawn to land on both
sides of each policy's condition, because a task whose every request decides the same
way teaches a constant; the engine still decides what each one is.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ft_cyber_auth.synthetic.domains import DOMAINS, Domain
from ft_cyber_auth.synthetic.cedar.patterns import FORBID_PATTERNS, PATTERNS, PERMIT_PATTERNS, Pattern
from ft_cyber_auth.synthetic.cedar.scenario import Request, Scenario
from ft_cyber_auth.synthetic.cedar.world import World, build_world

#: Inclusive bounds. The shipped corpus is 1-2 policies and 3-4 requests, both as two
#: discrete values; widening these is half of what the generated set is for.
POLICY_COUNT = (2, 5)
REQUEST_COUNT = (3, 6)
#: How often a scenario carries a forbid at all, so that forbid-overrides-permit is
#: exercised without making every task a deny.
FORBID_SHARE = 0.55


@dataclass(frozen=True)
class Draw:
    """How one batch is drawn. Held apart from `compose` so a run records its settings."""

    policy_count: tuple[int, int] = POLICY_COUNT
    request_count: tuple[int, int] = REQUEST_COUNT
    forbid_share: float = FORBID_SHARE

    def validate(self) -> None:
        """Raises when a bound is inverted or a share sits outside [0, 1]."""
        for name, (low, high) in (("policy_count", self.policy_count), ("request_count", self.request_count)):
            if low < 1 or high < low:
                raise ValueError(f"{name}={low, high} is not a non-empty range of positive counts")
        if not 0.0 <= self.forbid_share <= 1.0:
            raise ValueError(f"forbid_share must be in [0, 1], got {self.forbid_share}")


def compose(rng: random.Random, draw: Draw = Draw(), domain: Domain | None = None) -> Scenario:
    """One unlabelled scenario. Deterministic in `rng`'s state."""
    chosen = domain or rng.choice(DOMAINS)
    world = build_world(chosen, rng)
    patterns = _draw_patterns(rng, draw)
    policies = tuple((f"policy{index}", pattern.write(world, rng)) for index, pattern in enumerate(patterns))
    requests = _draw_requests(world, rng, draw)
    return Scenario(
        domain=chosen.name,
        entities=world.entities,
        policies=policies,
        requests=requests,
        patterns=tuple(pattern.name for pattern in patterns),
    )


def _draw_patterns(rng: random.Random, draw: Draw) -> tuple[Pattern, ...]:
    """A policy set with at least one permit, and a forbid at `draw.forbid_share` of the time."""
    count = rng.randint(*draw.policy_count)
    wants_forbid = rng.random() < draw.forbid_share and count >= 2
    permits = max(1, count - 1) if wants_forbid else count
    chosen = _weighted_sample(PERMIT_PATTERNS, min(permits, len(PERMIT_PATTERNS)), rng)
    if wants_forbid:
        chosen.extend(_weighted_sample(FORBID_PATTERNS, 1, rng))
    if len(chosen) < count:
        remaining = tuple(pattern for pattern in PATTERNS if pattern not in chosen)
        chosen.extend(_weighted_sample(remaining, min(count - len(chosen), len(remaining)), rng))
    rng.shuffle(chosen)
    return tuple(chosen[:count])


def _weighted_sample(patterns: tuple[Pattern, ...], count: int, rng: random.Random) -> list[Pattern]:
    """`count` distinct patterns, each drawn with probability proportional to its weight."""
    pool = list(patterns)
    weights = [pattern.weight for pattern in pool]
    drawn: list[Pattern] = []
    while pool and len(drawn) < count:
        pick = rng.choices(range(len(pool)), weights=weights, k=1)[0]
        drawn.append(pool.pop(pick))
        weights.pop(pick)
    return drawn


def _draw_requests(world: World, rng: random.Random, draw: Draw) -> tuple[Request, ...]:
    """Requests across the snapshot, with contexts that sometimes satisfy a guard and sometimes do not."""
    count = rng.randint(*draw.request_count)
    principals, resources, actions = world.principal_uids(), world.resource_uids(), world.action_uids()
    requests = []
    for index in range(count):
        requests.append(
            Request(
                label=f"R{index + 1}",
                principal=rng.choice(principals),
                action=rng.choice(actions),
                resource=rng.choice(resources),
                context=_draw_context(world.domain, rng),
            )
        )
    return tuple(requests)


def _draw_context(domain: Domain, rng: random.Random) -> dict[str, object]:
    """A request context: empty, or carrying the domain's flag, its amount, or both."""
    context: dict[str, object] = {}
    roll = rng.random()
    if roll < 0.35:
        context[domain.context_flag] = rng.random() < 0.5
    if roll > 0.55:
        context[domain.context_amount] = rng.choice((1000, 20000, 60000, 250000))
    return dict(sorted(context.items()))
