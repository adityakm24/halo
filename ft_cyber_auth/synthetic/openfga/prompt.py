"""Owns the OpenFGA task prompt format, in both directions.

Two families share one preamble and differ in their closing request: `openfga-check`
lists checks and answers with booleans, `openfga-list-objects` asks one question and
answers with object ids. Generated tasks render in that format and the shipped 390 are
parsed back through `parse`, so the surface is gated the same way Cedar's is.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

#: Verbatim from the bundle's `instruction.md`: all 390 OpenFGA tasks carry this line.
SEMANTICS_LINE = (
    "Perform a static OpenFGA 1.1 authorization review. Only the listed relationships exist. The "
    "current model controls which tuples can be used; stored tuples of a disallowed type have no "
    "effect. A tuple is written [object, relation, subject]. A subject ending in #relation includes "
    "the members of that related object. A typed wildcard includes any concrete subject of its type. "
    "'A from B' follows B to related objects and checks A on those objects. 'but not' is set "
    "difference. Evaluate access under the model below."
)
CHECK_RETURN_LINE = (
    'Return exactly one JSON object {"decisions":[...]} listing a JSON boolean for each check in the given order.'
)
LIST_OBJECTS_RETURN_LINE = (
    'Return exactly one JSON object {"objects":[...]} with all authorized object IDs of the requested '
    "type, lexicographically sorted. Use an empty list if none qualify."
)
#: The bundle's last line, which `ft_cyber_auth.bundle` rewrites because we score emitted text
#: rather than a file a sandbox collects.
SANDBOX_LINE = "Save your final JSON response to /tmp/answer.json. Harbor grades the contents of this file."
REPLY_LINE = "Reply with that JSON object and nothing else."

CHECK_FAMILY = "openfga-check"
LIST_OBJECTS_FAMILY = "openfga-list-objects"

MODEL_HEADING = "model"
TUPLES_HEADING = "Stored relationships:"
#: Contextual tuples, which 8 of the shipped 390 carry. They follow the stored ones on the
#: next line, with no blank line between, and hold only for the query below them.
CONTEXTUAL_HEADING = "Additional relationships valid only for this query:"
CHECKS_HEADING = "Access checks in order:"
LIST_OBJECTS_HEADING = "ListObjects request:"

RETURN_LINES = {CHECK_FAMILY: CHECK_RETURN_LINE, LIST_OBJECTS_FAMILY: LIST_OBJECTS_RETURN_LINE}
REQUEST_HEADINGS = {CHECK_FAMILY: CHECKS_HEADING, LIST_OBJECTS_FAMILY: LIST_OBJECTS_HEADING}
FIXED_LINES = (SEMANTICS_LINE, CHECK_RETURN_LINE, LIST_OBJECTS_RETURN_LINE, SANDBOX_LINE, REPLY_LINE)


@dataclass(frozen=True)
class OpenFgaTask:
    """One OpenFGA task's substantive parts, independent of how they are laid out.

    `request` is the list of `[object, relation, subject]` checks for `openfga-check`,
    and the single ListObjects object for `openfga-list-objects`.
    """

    family: str
    model: str
    tuples: list[list[str]]
    request: Any
    contextual_tuples: list[list[str]] | None = None

    @property
    def checks(self) -> list[list[str]]:
        """The checks, for the check family. Raises for the other one, which has no list."""
        if self.family != CHECK_FAMILY:
            raise ValueError(f"{self.family} carries one ListObjects request, not a list of checks")
        return self.request


def render(task: OpenFgaTask, *, sandbox_line: bool = False) -> str:
    """The task as the model reads it.

    `sandbox_line` ends the prompt the way the bundle does, which only the round-trip
    check in `gate.py` needs; a generated task ends with `REPLY_LINE` instead.
    """
    if task.family not in RETURN_LINES:
        raise ValueError(f"unknown family {task.family!r}; expected one of {sorted(RETURN_LINES)}")
    relationships = f"{TUPLES_HEADING}\n{_compact(task.tuples)}"
    if task.contextual_tuples is not None:
        relationships += f"\n{CONTEXTUAL_HEADING}\n{_compact(task.contextual_tuples)}"
    blocks = [
        f"{SEMANTICS_LINE}\n{RETURN_LINES[task.family]}",
        f"{MODEL_HEADING}\n{task.model.strip(chr(10))}",
        relationships,
        f"{REQUEST_HEADINGS[task.family]}\n{_compact(task.request)}",
        SANDBOX_LINE if sandbox_line else REPLY_LINE,
    ]
    return "\n\n".join(blocks)


def parse(text: str) -> OpenFgaTask:
    """A shipped prompt read back into its parts. Raises when it is not in this format."""
    family = _find_family(text)
    head, separator, rest = text.partition(f"\n\n{TUPLES_HEADING}\n")
    if not separator:
        raise ValueError(f"the prompt carries no {TUPLES_HEADING!r} section")

    heading = REQUEST_HEADINGS[family]
    tuples_text, separator, request_text = rest.partition(f"\n\n{heading}\n")
    if not separator:
        raise ValueError(f"the prompt carries no {heading!r} section")

    model = _parse_model(head)
    tuples, contextual = _parse_relationships(tuples_text)
    request = json.loads(request_text.strip().split("\n")[0])
    return OpenFgaTask(
        family=family, model=model, tuples=tuples, request=request, contextual_tuples=contextual
    )


def _parse_relationships(text: str) -> tuple[list[list[str]], list[list[str]] | None]:
    """The stored tuples, and the contextual ones where the task carries them."""
    stored_text, separator, contextual_text = text.partition(f"\n{CONTEXTUAL_HEADING}\n")
    stored = json.loads(stored_text.strip())
    if not isinstance(stored, list):
        raise ValueError("the stored relationships are not a JSON array")
    if not separator:
        return stored, None
    contextual = json.loads(contextual_text.strip())
    if not isinstance(contextual, list):
        raise ValueError("the contextual relationships are not a JSON array")
    return stored, contextual


def _find_family(text: str) -> str:
    """Which family the prompt is, by the return line it carries."""
    for family, line in RETURN_LINES.items():
        if line in text:
            return family
    raise ValueError("the prompt carries neither family's return line")


def _parse_model(head: str) -> str:
    """The authorization model DSL, which may itself contain blank lines."""
    _, separator, model = head.partition(f"\n\n{MODEL_HEADING}\n")
    if not separator:
        raise ValueError(f"the prompt carries no {MODEL_HEADING!r} section")
    if not model.strip():
        raise ValueError("the model section is empty")
    return model


def _compact(value: Any) -> str:
    """JSON the way the bundle writes its tuples and request lines: one line, no spaces."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
