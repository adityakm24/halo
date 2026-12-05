"""Owns the Cedar task prompt format, in both directions.

The shipped bundle states the semantics, then lists each policy under its id, the
entity snapshot and the requests. Generated tasks are rendered in that same format
so a model reads one surface, and the shipped prompts are parsed back through
`parse` so the oracle can be gated against their answer keys.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

#: Verbatim from the bundle's `instruction.md`: all 610 Cedar tasks carry these two lines.
SEMANTICS_LINE = (
    "Review these authorization requests using Cedar semantics. Evaluate each independently against "
    "the same policies and entity snapshot. A matching forbid overrides all permits. With no matching "
    "permit the decision is deny. A policy whose evaluation errors is skipped. For an allow list all "
    "matching permits as determining; for an explicit deny list all matching forbids; for default deny "
    "use an empty list. Include all policy IDs that errored separately. The entity \"in\" operation "
    "includes the entity itself and transitive parents. No authorization schema is applied."
)
ANSWER_LINE = (
    'Return one JSON object with key "results". Its value is an array in request order. Each entry has '
    '"request" (the displayed ID), "decision" ("allow" or "deny"), "determining" (array of IDs), and '
    '"errors" (array of IDs). Sort each ID array lexicographically.'
)
#: The bundle's last line, which `ft_cyber_auth.bundle` rewrites because we score emitted text
#: rather than a file a sandbox collects. Generated prompts carry the rewritten line directly.
SANDBOX_LINE = "Save your final JSON response to /tmp/answer.json. Harbor grades the contents of this file."
REPLY_LINE = "Reply with that JSON object and nothing else."

ENTITIES_HEADING = "Entities"
REQUESTS_HEADING = "Requests"

_POLICY_ID = re.compile(r"^(policy\d+)$", flags=re.MULTILINE)


def _compact(value: Any) -> str:
    """JSON the way the bundle writes its snapshot and request lines: one line, no spaces."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class TaskText:
    """A Cedar task's three substantive parts, independent of how they are laid out."""

    policies: dict[str, str]
    entities: list[dict[str, Any]]
    requests: list[dict[str, Any]]

    @property
    def labels(self) -> list[str]:
        """The displayed request ids, in request order, as the answer must echo them."""
        return [str(request["request"]) for request in self.requests]


def render(task: TaskText, *, sandbox_line: bool = False) -> str:
    """The task as the model reads it.

    `sandbox_line` ends the prompt the way the bundle does, which only the round-trip
    test of this module needs; a generated task ends with `REPLY_LINE` instead.
    """
    blocks = [f"{SEMANTICS_LINE}\n{ANSWER_LINE}"]
    for policy_id, text in task.policies.items():
        blocks.append(f"{policy_id}\n{text.strip()}")
    blocks.append(f"{ENTITIES_HEADING}\n{_compact(task.entities)}")
    requests = "\n".join(_compact(request) for request in task.requests)
    blocks.append(f"{REQUESTS_HEADING}\n{requests}")
    blocks.append(SANDBOX_LINE if sandbox_line else REPLY_LINE)
    return "\n\n".join(blocks)


def parse(text: str) -> TaskText:
    """A shipped prompt read back into its parts. Raises when it is not in this format."""
    head, separator, rest = text.partition(f"\n{ENTITIES_HEADING}\n")
    if not separator:
        raise ValueError(f"the prompt carries no {ENTITIES_HEADING!r} section")
    entities_text, separator, requests_text = rest.partition(f"\n{REQUESTS_HEADING}\n")
    if not separator:
        raise ValueError(f"the prompt carries no {REQUESTS_HEADING!r} section")

    policies = _parse_policies(head)
    if not policies:
        raise ValueError("the prompt lists no policy under a `policyN` heading")
    entities = json.loads(entities_text.strip())
    if not isinstance(entities, list):
        raise ValueError("the entity snapshot is not a JSON array")

    requests = []
    for line in requests_text.strip().split("\n"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        request = json.loads(line)
        if not isinstance(request, dict) or "request" not in request:
            raise ValueError(f"a request line carries no `request` label: {line[:80]}")
        requests.append(request)
    if not requests:
        raise ValueError("the prompt lists no request")
    return TaskText(policies=policies, entities=entities, requests=requests)


def _parse_policies(head: str) -> dict[str, str]:
    """Each `policyN` heading mapped to the policy text below it, in the order they appear."""
    matches = list(_POLICY_ID.finditer(head))
    policies: dict[str, str] = {}
    for position, match in enumerate(matches):
        end = matches[position + 1].start() if position + 1 < len(matches) else len(head)
        body = head[match.end() : end].strip()
        if not body:
            raise ValueError(f"{match.group(1)} has no policy text")
        policies[match.group(1)] = body
    return policies
