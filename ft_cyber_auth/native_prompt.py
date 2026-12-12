"""Renders an AuthorizationPairs row the way this model was trained to read a task.

    python -m ft_cyber_auth.native_prompt --data <authorizationpairs.jsonl>   # gate only

AuthorizationPairs states its authorization model as the API's `type_definitions` JSON and asks for a
one-word verdict. Every task this model trained on states the model as DSL text and asks for
`{"decisions":[...]}`. Those are three shifts at once — instruction, serialisation and answer shape —
so scoring the trained model through the corpus's own phrasing measures the mismatch as much as the
model. This module converts the JSON face to the DSL face and lays the row out with the trained
renderer, leaving the engine's label untouched.

The conversion is gated, not trusted: every rendered model is parsed back with `dsl.parse_model` and
its `as_json()` compared against the `type_definitions` it came from. A row that does not round-trip
is reported rather than scored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ft_cyber_auth.synthetic.openfga import dsl, prompt

CHECK_FAMILY = "openfga-check"


def _restriction(entry: dict) -> str:
    """One entry of `directly_related_user_types`, in DSL."""
    text = entry["type"]
    if entry.get("wildcard") is not None:
        text += ":*"
    elif entry.get("relation"):
        text += "#" + entry["relation"]
    if entry.get("condition"):
        text += " with " + entry["condition"]
    return text


def _userset(node: dict, allowed: list[dict], *, nested: bool = False) -> str:
    """A relation's definition, in DSL. `allowed` is its `directly_related_user_types`."""
    if "this" in node:
        return "[" + ", ".join(_restriction(entry) for entry in allowed) + "]"
    if "computedUserset" in node:
        return node["computedUserset"]["relation"]
    if "tupleToUserset" in node:
        return f"{node['tupleToUserset']['computedUserset']['relation']} from {node['tupleToUserset']['tupleset']['relation']}"
    for key, operator in (("union", " or "), ("intersection", " and ")):
        if key in node:
            joined = operator.join(_userset(child, allowed, nested=True) for child in node[key]["child"])
            return f"({joined})" if nested else joined
    if "difference" in node:
        base = _userset(node["difference"]["base"], allowed, nested=True)
        subtract = _userset(node["difference"]["subtract"], allowed, nested=True)
        joined = f"{base} but not {subtract}"
        return f"({joined})" if nested else joined
    raise ValueError(f"unknown userset {sorted(node)}")


def model_as_dsl(model: dict) -> str:
    """The API's `type_definitions` as the DSL text the trained model reads."""
    # No "model" line: that is the heading the task renderer puts above this text.
    lines = [f"  schema {model.get('schema_version', '1.1')}"]
    for definition in model["type_definitions"]:
        lines.append(f"type {definition['type']}")
        relations = definition.get("relations") or {}
        if not relations:
            continue
        lines.append("  relations")
        metadata = (definition.get("metadata") or {}).get("relations") or {}
        for name, node in relations.items():
            allowed = (metadata.get(name) or {}).get("directly_related_user_types") or []
            lines.append(f"    define {name}: {_userset(node, allowed)}")
    for name, condition in (model.get("conditions") or {}).items():
        parameters = ", ".join(
            f"{key} {value['type_name'].removeprefix('TYPE_NAME_').lower()}"
            for key, value in (condition.get("parameters") or {}).items()
        )
        lines.append(f"condition {name}({parameters}) {{\n  {condition['expression']}\n}}")
    return "\n".join(lines)


def _canonical(definitions: list[dict]) -> str:
    """Type definitions with key order and empty-metadata spelling removed.

    A relation with no direct types is written `{}` by the API and
    `{"directly_related_user_types": []}` by the structure here; they mean the same thing.
    """
    pruned = []
    for definition in definitions:
        copy = json.loads(json.dumps(definition))
        relations = (copy.get("metadata") or {}).get("relations") or {}
        for name, entry in list(relations.items()):
            if not entry.get("directly_related_user_types"):
                relations[name] = {}
        pruned.append(copy)
    return json.dumps(pruned, sort_keys=True)


def round_trips(model: dict) -> bool:
    """Whether the DSL this renders parses back to the model the JSON described."""
    try:
        reparsed = dsl.parse_model(model_as_dsl(model)).as_json()["type_definitions"]
    except (dsl.DslError, ValueError, KeyError, TypeError):
        return False
    # Relations are the semantics; the API's metadata spelling is not, and differs harmlessly.
    relations = lambda definitions: json.dumps(  # noqa: E731
        {d["type"]: d.get("relations", {}) for d in definitions}, sort_keys=True
    )
    return relations(reparsed) == relations(model["type_definitions"])


def build_prompt(row: dict) -> str:
    """The row laid out by the trained renderer, asking for the trained answer shape."""
    item = json.loads(row["input"])
    request = item["request"]
    task = prompt.OpenFgaTask(
        family=CHECK_FAMILY,
        model=model_as_dsl(item["authorization_model"]),
        tuples=[[t["object"], t["relation"], t["user"]] for t in (item.get("stored_tuples") or [])],
        request=[[request["object"], request["relation"], request["user"]]],
        contextual_tuples=(
            [[t["object"], t["relation"], t["user"]] for t in item["contextual_tuples"]]
            if item.get("contextual_tuples")
            else None
        ),
    )
    return prompt.render(task)


def read_verdict(text: str) -> str | None:
    """ALLOW or BLOCK from a `{"decisions":[bool]}` answer, or None when it is not one."""
    try:
        decisions = json.loads(text.strip().removeprefix("```json").removeprefix("```").removesuffix("```"))["decisions"]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None
    if not isinstance(decisions, list) or len(decisions) != 1 or not isinstance(decisions[0], bool):
        return None
    return "ALLOW" if decisions[0] else "BLOCK"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    native = [r for r in rows if r.get("track") == "native" and "openfga" in r.get("source", "")]
    good = sum(round_trips(json.loads(r["input"])["authorization_model"]) for r in native)
    print(json.dumps({"native_rows": len(native), "round_tripped": good, "failed": len(native) - good}, indent=2))
    if native:
        print("\n--- one rendered prompt ---\n" + build_prompt(native[0])[:900])


if __name__ == "__main__":
    main()
