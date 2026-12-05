"""The authorization model, in the one form that can render both faces of a task.

A task shows the model as OpenFGA's DSL and the engine is given it as the JSON API's
`type_definitions`. Those must describe the same model or the answer key would not be
the answer to the question asked, so both come from the structure here and neither is
written by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = "1.1"
#: The relation a `X from Y` definition walks. Kept as a name so composer and renderer agree.
WILDCARD = "*"


@dataclass(frozen=True)
class Restriction:
    """One entry of a direct relation's type restriction: `user`, `user:*` or `team#member`."""

    type: str
    relation: str | None = None
    wildcard: bool = False

    def __post_init__(self) -> None:
        if self.relation is not None and self.wildcard:
            raise ValueError(f"{self.type} cannot be both a userset and a wildcard")

    def as_dsl(self) -> str:
        if self.wildcard:
            return f"{self.type}:{WILDCARD}"
        return f"{self.type}#{self.relation}" if self.relation else self.type

    def as_json(self) -> dict[str, Any]:
        if self.wildcard:
            return {"type": self.type, "wildcard": {}}
        return {"type": self.type, "relation": self.relation} if self.relation else {"type": self.type}


class Userset:
    """How a relation is computed. Subclasses render the DSL and the API's JSON."""

    def as_dsl(self, *, nested: bool = False) -> str:
        raise NotImplementedError

    def as_json(self) -> dict[str, Any]:
        raise NotImplementedError

    @property
    def restrictions(self) -> tuple[Restriction, ...]:
        """The type restrictions anywhere beneath this userset, which the metadata must declare."""
        return ()


@dataclass(frozen=True)
class Direct(Userset):
    """`[user, team#member]`: assignable directly by a stored tuple."""

    types: tuple[Restriction, ...]

    def as_dsl(self, *, nested: bool = False) -> str:
        return "[" + ", ".join(entry.as_dsl() for entry in self.types) + "]"

    def as_json(self) -> dict[str, Any]:
        return {"this": {}}

    @property
    def restrictions(self) -> tuple[Restriction, ...]:
        return self.types


@dataclass(frozen=True)
class Computed(Userset):
    """`viewer`: whoever holds another relation on this same object."""

    relation: str

    def as_dsl(self, *, nested: bool = False) -> str:
        return self.relation

    def as_json(self) -> dict[str, Any]:
        return {"computedUserset": {"relation": self.relation}}


@dataclass(frozen=True)
class Traverse(Userset):
    """`viewer from parent`: follow `tupleset` to other objects and read `relation` there.

    This is the one form that makes a graph deep rather than wide, so it is what a
    multi-hop task is built from.
    """

    relation: str
    tupleset: str

    def as_dsl(self, *, nested: bool = False) -> str:
        return f"{self.relation} from {self.tupleset}"

    def as_json(self) -> dict[str, Any]:
        return {
            "tupleToUserset": {
                "tupleset": {"relation": self.tupleset},
                "computedUserset": {"relation": self.relation},
            }
        }


@dataclass(frozen=True)
class Union(Userset):
    """`a or b`."""

    children: tuple[Userset, ...]

    def as_dsl(self, *, nested: bool = False) -> str:
        return _joined(self.children, " or ", nested)

    def as_json(self) -> dict[str, Any]:
        return {"union": {"child": [child.as_json() for child in self.children]}}

    @property
    def restrictions(self) -> tuple[Restriction, ...]:
        return _gathered(self.children)


@dataclass(frozen=True)
class Intersection(Userset):
    """`a and b`."""

    children: tuple[Userset, ...]

    def as_dsl(self, *, nested: bool = False) -> str:
        return _joined(self.children, " and ", nested)

    def as_json(self) -> dict[str, Any]:
        return {"intersection": {"child": [child.as_json() for child in self.children]}}

    @property
    def restrictions(self) -> tuple[Restriction, ...]:
        return _gathered(self.children)


@dataclass(frozen=True)
class Difference(Userset):
    """`a but not b`."""

    base: Userset
    subtract: Userset

    def as_dsl(self, *, nested: bool = False) -> str:
        text = f"{self.base.as_dsl(nested=True)} but not {self.subtract.as_dsl(nested=True)}"
        return f"({text})" if nested else text

    def as_json(self) -> dict[str, Any]:
        return {"difference": {"base": self.base.as_json(), "subtract": self.subtract.as_json()}}

    @property
    def restrictions(self) -> tuple[Restriction, ...]:
        return _gathered((self.base, self.subtract))


@dataclass(frozen=True)
class TypeDef:
    """One `type` block: its name and the relations defined on it, in declaration order."""

    name: str
    relations: tuple[tuple[str, Userset], ...] = ()

    def as_dsl(self) -> str:
        if not self.relations:
            return f"type {self.name}"
        lines = [f"type {self.name}", "  relations"]
        lines += [f"    define {name}: {userset.as_dsl()}" for name, userset in self.relations]
        return "\n".join(lines)

    def as_json(self) -> dict[str, Any]:
        relations = {name: userset.as_json() for name, userset in self.relations}
        metadata = {
            name: {"directly_related_user_types": [entry.as_json() for entry in userset.restrictions]}
            for name, userset in self.relations
        }
        payload: dict[str, Any] = {"type": self.name, "relations": relations}
        if relations:
            payload["metadata"] = {"relations": metadata}
        return payload


@dataclass(frozen=True)
class Model:
    """A whole authorization model: the DSL a task shows, and the JSON the engine is given."""

    types: tuple[TypeDef, ...]

    def as_dsl(self) -> str:
        """The model as the prompt prints it, under its `model` heading."""
        return "\n".join([f"  schema {SCHEMA_VERSION}", *(definition.as_dsl() for definition in self.types)])

    def as_json(self) -> dict[str, Any]:
        """The body of `POST /stores/{id}/authorization-models`."""
        return {
            "schema_version": SCHEMA_VERSION,
            "type_definitions": [definition.as_json() for definition in self.types],
        }

    @property
    def definition_count(self) -> int:
        """How many `define` lines the model carries, which is the size axis worth growing."""
        return sum(len(definition.relations) for definition in self.types)


def tuple_as_json(stored: list[str]) -> dict[str, str]:
    """A `[object, relation, subject]` triple as the write API's tuple key."""
    if len(stored) != 3:
        raise ValueError(f"a stored relationship is a 3-element [object, relation, subject], got {stored!r}")
    obj, relation, user = stored
    return {"object": obj, "relation": relation, "user": user}


def _joined(children: tuple[Userset, ...], operator: str, nested: bool) -> str:
    text = operator.join(child.as_dsl(nested=True) for child in children)
    return f"({text})" if nested else text


def _gathered(children: tuple[Userset, ...]) -> tuple[Restriction, ...]:
    """Every type restriction beneath these children, in order, without repeats."""
    seen: list[Restriction] = []
    for child in children:
        for entry in child.restrictions:
            if entry not in seen:
                seen.append(entry)
    return tuple(seen)
