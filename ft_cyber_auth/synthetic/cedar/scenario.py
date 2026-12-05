"""The data model of one generated Cedar task.

A scenario is an entity snapshot, a policy set and a list of requests — the three
parts `prompt.py` renders. It carries no answer: the engine supplies that, and
nothing here may guess at it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from ft_cyber_auth.synthetic.cedar.prompt import TaskText


@dataclass(frozen=True, order=True)
class Uid:
    """An entity's type and id, as Cedar writes it and as the entity JSON carries it."""

    type: str
    id: str

    def as_json(self) -> dict[str, str]:
        return {"id": self.id, "type": self.type}

    def as_cedar(self) -> str:
        """The `Type::"id"` literal a policy refers to this entity by."""
        return f'{self.type}::"{self.id}"'

    def as_attr(self) -> dict[str, Any]:
        """This entity as an attribute value, escaped because no schema is applied."""
        return {"__entity": self.as_json()}


@dataclass(frozen=True)
class Entity:
    """One row of the entity snapshot."""

    uid: Uid
    attrs: dict[str, Any] = field(default_factory=dict)
    parents: tuple[Uid, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "attrs": self.attrs,
            "parents": [parent.as_json() for parent in self.parents],
            "uid": self.uid.as_json(),
        }


@dataclass(frozen=True)
class Request:
    """One authorization request, under the label the answer must echo."""

    label: str
    principal: Uid
    action: Uid
    resource: Uid
    context: dict[str, Any] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "action": self.action.as_json(),
            "context": self.context,
            "principal": self.principal.as_json(),
            "request": self.label,
            "resource": self.resource.as_json(),
        }


@dataclass(frozen=True)
class Scenario:
    """A whole task before it is labelled.

    `patterns` and `domain` are kept so the audit can report what the batch is made
    of; they never reach the prompt.
    """

    domain: str
    entities: tuple[Entity, ...]
    policies: tuple[tuple[str, str], ...]
    requests: tuple[Request, ...]
    patterns: tuple[str, ...]

    def as_task_text(self) -> TaskText:
        return TaskText(
            policies=dict(self.policies),
            entities=[entity.as_json() for entity in self.entities],
            requests=[request.as_json() for request in self.requests],
        )

    @property
    def fingerprint(self) -> str:
        """A stable identity for this scenario's content, used to name the task and to dedupe."""
        payload = json.dumps(
            {
                "policies": list(self.policies),
                "entities": [entity.as_json() for entity in self.entities],
                "requests": [request.as_json() for request in self.requests],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:20]
