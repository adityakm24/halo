"""The OpenFGA engine as the only source of an OpenFGA label.

Talks to a running `openfga` server over HTTP. The server is expected on localhost — the
generator makes thousands of calls, so it runs beside the engine rather than across a
network, and `ft_cyber_auth/modal_openfga_oracle.py` is what stands one up.

Each task gets its own store, so no task can see another's tuples.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from types import TracebackType
from typing import Any

from ft_cyber_auth.synthetic.openfga.dsl import parse_model
from ft_cyber_auth.synthetic.openfga.model import Model, tuple_as_json
from ft_cyber_auth.synthetic.openfga.prompt import CHECK_FAMILY, LIST_OBJECTS_FAMILY, OpenFgaTask

REQUEST_TIMEOUT_SECONDS = 60
#: Tuples per write call. The server caps a write, so a large snapshot goes in batches.
WRITE_BATCH = 20


class OpenFgaError(RuntimeError):
    """The engine could not answer, so the task it came from has no label."""


class OpenFgaOracle:
    """One server, one store per task, answers read straight off `/check`.

    Used as a context manager for symmetry with `CedarOracle`, though it holds no process:

        with OpenFgaOracle("http://127.0.0.1:8080") as oracle:
            expected = oracle.answer(task)
    """

    def __init__(self, base_url: str) -> None:
        self._base = base_url.rstrip("/")
        #: Tuples the engine refused on the last `answer`, which the task says have no
        #: effect. Non-zero on a generated task means its composer wrote something the
        #: model does not admit, so the generator reads this rather than ignoring it.
        self.skipped_tuples: list[list[str]] = []

    def __enter__(self) -> OpenFgaOracle:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def answer(self, task: OpenFgaTask) -> dict[str, Any]:
        """The engine's answer key for one task, in the shape the shipped grader compares.

        Raises `OpenFgaError` when the engine refuses the model, the tuples or the request,
        which means the task is malformed and must be discarded rather than labelled.
        """
        model = parse_model(task.model)
        self.skipped_tuples = []
        store = self._create_store()
        try:
            model_id = self._write_model(store, model)
            self._write_tuples(store, task.tuples, model_id)
            # Contextual tuples hold only for the query that carries them, so they ride on
            # each request rather than going into the store.
            contextual = _contextual(task.contextual_tuples)
            if task.family == CHECK_FAMILY:
                return {
                    "decisions": [self._check(store, check, model_id, contextual) for check in task.checks]
                }
            if task.family == LIST_OBJECTS_FAMILY:
                return {"objects": self._list_objects(store, task.request, model_id, contextual)}
            raise OpenFgaError(f"unknown family {task.family!r}")
        finally:
            self._delete_store(store)

    def _list_objects(
        self, store: str, request: dict[str, str], model_id: str, contextual: dict[str, Any] | None
    ) -> list[str]:
        """The authorized object ids, sorted lexicographically as the task asks."""
        for key in ("type", "relation", "user"):
            if key not in request:
                raise OpenFgaError(f"a ListObjects request needs {key!r}: {request}")
        body: dict[str, Any] = {
            "type": request["type"],
            "relation": request["relation"],
            "user": request["user"],
            "authorization_model_id": model_id,
        }
        if contextual is not None:
            body["contextual_tuples"] = contextual
        reply = self._post(f"/stores/{store}/list-objects", body)
        if "objects" not in reply:
            raise OpenFgaError(f"the server returned no objects: {reply}")
        return sorted(str(entry) for entry in reply["objects"])

    def _create_store(self) -> str:
        reply = self._post("/stores", {"name": "ft-cyber-auth-synthetic"})
        store = reply.get("id")
        if not store:
            raise OpenFgaError(f"the server created no store: {reply}")
        return str(store)

    def _write_model(self, store: str, model: Model) -> str:
        reply = self._post(f"/stores/{store}/authorization-models", model.as_json())
        model_id = reply.get("authorization_model_id")
        if not model_id:
            raise OpenFgaError(f"the server accepted no authorization model: {reply}")
        return str(model_id)

    def _write_tuples(
        self,
        store: str,
        stored: list[list[str]],
        model_id: str,
    ) -> None:
        """Writes what the model admits and drops what it does not, as the task states.

        The task's own rules say "stored tuples of a disallowed type have no effect", and
        the shipped corpus relies on it: some tasks list tuples whose relation the model
        never declares. The write API refuses a whole batch over one such tuple, so a
        refused batch is retried one tuple at a time and the rejected ones are recorded
        rather than guessed at — the engine decides what is admissible, not us.
        """
        for start in range(0, len(stored), WRITE_BATCH):
            batch = stored[start : start + WRITE_BATCH]
            if not batch:
                continue
            try:
                self._write_batch(store, batch, model_id)
            except OpenFgaError:
                for entry in batch:
                    try:
                        self._write_batch(store, [entry], model_id)
                    except OpenFgaError:
                        self.skipped_tuples.append(entry)

    def _write_batch(self, store: str, batch: list[list[str]], model_id: str) -> None:
        self._post(
            f"/stores/{store}/write",
            {
                "writes": {"tuple_keys": [tuple_as_json(entry) for entry in batch]},
                "authorization_model_id": model_id,
            },
        )

    def _check(
        self, store: str, check: list[str], model_id: str, contextual: dict[str, Any] | None
    ) -> bool:
        body: dict[str, Any] = {
            "tuple_key": tuple_as_json(check),
            "authorization_model_id": model_id,
        }
        if contextual is not None:
            body["contextual_tuples"] = contextual
        reply = self._post(f"/stores/{store}/check", body)
        if "allowed" not in reply:
            raise OpenFgaError(f"the server returned no decision: {reply}")
        return bool(reply["allowed"])

    def _delete_store(self, store: str) -> None:
        try:
            self._request("DELETE", f"/stores/{store}", None)
        except OpenFgaError:
            # A store left behind costs nothing and the task is already answered.
            return

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", path, body)

    def _request(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            f"{self._base}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                payload = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:400]
            raise OpenFgaError(f"{method} {path} failed {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise OpenFgaError(f"{method} {path} could not reach the engine: {error}") from error
        if not payload:
            return {}
        try:
            parsed = json.loads(payload)
        except ValueError as error:
            raise OpenFgaError(f"{method} {path} returned no JSON: {payload[:200]!r}") from error
        return parsed if isinstance(parsed, dict) else {"value": parsed}


def _contextual(tuples: list[list[str]] | None) -> dict[str, Any] | None:
    """Contextual tuples as the request carries them, or None when the task has none."""
    if not tuples:
        return None
    return {"tuple_keys": [tuple_as_json(entry) for entry in tuples]}
