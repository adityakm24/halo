"""One generated OpenFGA task before it is labelled.

Carries the authorization model, the stored tuples and the checks. No answer: the
engine supplies that, and nothing here may guess at it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from ft_cyber_auth.synthetic.openfga.model import Model
from ft_cyber_auth.synthetic.openfga.prompt import CHECK_FAMILY, LIST_OBJECTS_FAMILY, OpenFgaTask


@dataclass(frozen=True)
class OpenFgaScenario:
    """A whole `openfga-check` or `openfga-list-objects` task, plus audit provenance."""

    domain: str
    model: Model
    tuples: tuple[tuple[str, str, str], ...]
    checks: tuple[tuple[str, str, str], ...]
    #: How deep the longest `X from Y` chain in this model runs, in hops.
    depth: int
    family: str = CHECK_FAMILY
    list_request: tuple[str, str, str] | None = None  # (type, relation, user)

    @property
    def stored(self) -> list[list[str]]:
        return [list(entry) for entry in self.tuples]

    def as_task_text(self) -> OpenFgaTask:
        if self.family == LIST_OBJECTS_FAMILY:
            if self.list_request is None:
                raise ValueError("openfga-list-objects scenario requires list_request")
            obj_type, relation, user = self.list_request
            return OpenFgaTask(
                family=LIST_OBJECTS_FAMILY,
                model=self.model.as_dsl(),
                tuples=self.stored,
                request={"relation": relation, "type": obj_type, "user": user},
            )
        return OpenFgaTask(
            family=CHECK_FAMILY,
            model=self.model.as_dsl(),
            tuples=self.stored,
            request=[list(check) for check in self.checks],
        )

    @property
    def fingerprint(self) -> str:
        """A stable identity for this scenario's content, used to name the task and to dedupe."""
        req: object = (
            {"type": self.list_request[0], "relation": self.list_request[1], "user": self.list_request[2]}
            if self.family == LIST_OBJECTS_FAMILY and self.list_request is not None
            else [list(check) for check in self.checks]
        )
        payload = json.dumps(
            {
                "family": self.family,
                "model": self.model.as_dsl(),
                "tuples": self.stored,
                "request": req,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:20]
