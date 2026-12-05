"""Reads OpenFGA's model DSL back into the structure `model.py` renders.

A shipped task states its model as DSL text, and the engine is given JSON, so gating our
labels against the shipped answer keys needs the DSL understood rather than copied. The
parser is checked without any engine: parse each shipped model, render it again from the
structure, and compare — anything misread shows up as a difference.
"""

from __future__ import annotations

import re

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

_SCHEMA = re.compile(r"^\s*schema\s+(?P<version>[\d.]+)\s*$")
_TYPE = re.compile(r"^type\s+(?P<name>[\w-]+)\s*$")
_RELATIONS = re.compile(r"^\s+relations\s*$")
_DEFINE = re.compile(r"^\s+define\s+(?P<name>[\w-]+)\s*:\s*(?P<body>.+?)\s*$")
_NAME = r"[\w-]+"


class DslError(ValueError):
    """The DSL could not be read, so the model it describes is unknown."""


def parse_model(text: str) -> Model:
    """A model's DSL as the structure both faces render from. Raises `DslError` on anything unread."""
    types: list[TypeDef] = []
    relations: list[tuple[str, Userset]] = []
    name: str | None = None
    saw_schema = False

    def flush() -> None:
        if name is not None:
            types.append(TypeDef(name, tuple(relations)))

    for raw in text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            continue
        if not saw_schema and _SCHEMA.match(line):
            saw_schema = True
            continue
        matched = _TYPE.match(line)
        if matched:
            flush()
            name, relations = matched.group("name"), []
            continue
        if _RELATIONS.match(line):
            if name is None:
                raise DslError("a `relations` block appears before any `type`")
            continue
        matched = _DEFINE.match(line)
        if matched:
            if name is None:
                raise DslError(f"`define {matched.group('name')}` appears before any `type`")
            relations.append((matched.group("name"), parse_userset(matched.group("body"))))
            continue
        raise DslError(f"unreadable DSL line: {line!r}")

    flush()
    if not saw_schema:
        raise DslError("the model states no schema version")
    if not types:
        raise DslError("the model declares no type")
    return Model(tuple(types))


def parse_userset(text: str) -> Userset:
    """One `define` body. Raises `DslError` when it is not a userset this module knows."""
    tokens = _tokenize(text)
    userset, rest = _parse_expression(tokens)
    if rest:
        raise DslError(f"trailing tokens in {text!r}: {rest}")
    return userset


def _tokenize(text: str) -> list[str]:
    """The body split into brackets, parentheses, operators and names."""
    pattern = re.compile(
        r"\s*(?P<token>\[[^\]]*\]|\(|\)|but\s+not\b|from\b|or\b|and\b|" + _NAME + r")",
    )
    tokens: list[str] = []
    position = 0
    while position < len(text):
        if text[position].isspace():
            position += 1
            continue
        matched = pattern.match(text, position)
        if not matched:
            raise DslError(f"unreadable DSL at {text[position:]!r}")
        token = matched.group("token")
        tokens.append(re.sub(r"\s+", " ", token))
        position = matched.end()
    return tokens


def _parse_expression(tokens: list[str]) -> tuple[Userset, list[str]]:
    """`a but not b` sits below `or`/`and`, which bind the terms beside them."""
    left, tokens = _parse_series(tokens)
    if tokens and tokens[0] == "but not":
        right, tokens = _parse_series(tokens[1:])
        return Difference(left, right), tokens
    return left, tokens


def _parse_series(tokens: list[str]) -> tuple[Userset, list[str]]:
    """A run of terms joined by one operator. OpenFGA does not mix `or` and `and` unbracketed."""
    first, tokens = _parse_term(tokens)
    if not tokens or tokens[0] not in ("or", "and"):
        return first, tokens
    operator = tokens[0]
    children = [first]
    while tokens and tokens[0] == operator:
        child, tokens = _parse_term(tokens[1:])
        children.append(child)
    if tokens and tokens[0] in ("or", "and"):
        raise DslError(f"`or` and `and` are mixed without brackets before {tokens}")
    combined = Union(tuple(children)) if operator == "or" else Intersection(tuple(children))
    return combined, tokens


def _parse_term(tokens: list[str]) -> tuple[Userset, list[str]]:
    if not tokens:
        raise DslError("the definition ends where a term was expected")
    token, tokens = tokens[0], tokens[1:]
    if token == "(":
        inner, tokens = _parse_expression(tokens)
        if not tokens or tokens[0] != ")":
            raise DslError("a bracket is never closed")
        return inner, tokens[1:]
    if token.startswith("["):
        return Direct(_parse_restrictions(token)), tokens
    if token in ("or", "and", "but not", "from", ")"):
        raise DslError(f"{token!r} appears where a term was expected")
    if tokens and tokens[0] == "from":
        if len(tokens) < 2:
            raise DslError(f"`{token} from` names no relation to follow")
        return Traverse(token, tokens[1]), tokens[2:]
    return Computed(token), tokens


def _parse_restrictions(token: str) -> tuple[Restriction, ...]:
    """The `[user, team#member, user:*]` of a direct relation."""
    body = token[1:-1].strip()
    if not body:
        raise DslError("a direct relation lists no type")
    entries = []
    for piece in body.split(","):
        piece = piece.strip()
        if piece.endswith(":*"):
            entries.append(Restriction(piece[:-2], wildcard=True))
        elif "#" in piece:
            type_name, _, relation = piece.partition("#")
            entries.append(Restriction(type_name, relation=relation))
        elif re.fullmatch(_NAME, piece):
            entries.append(Restriction(piece))
        else:
            raise DslError(f"unreadable type restriction {piece!r}")
    return tuple(entries)
