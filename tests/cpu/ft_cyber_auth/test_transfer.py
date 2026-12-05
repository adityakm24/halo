from __future__ import annotations

import json

import pytest

from ft_cyber_auth.transfer import build_prompt, read_verdict


def test_build_prompt_openfga_includes_model_tuples_and_request() -> None:
    row = {
        "id": "ofga-1",
        "domain": "openfga",
        "input": json.dumps(
            {
                "authorization_model": {"schema_version": "1.1", "type_definitions": [{"type": "user"}]},
                "stored_tuples": [{"user": "user:a", "relation": "viewer", "object": "doc:1"}],
                "contextual_tuples": [],
                "request_context": {},
                "request_kind": "check",
                "request": {"user": "user:a", "relation": "viewer", "object": "doc:1"},
            }
        ),
    }
    prompt = build_prompt(row)
    assert "Authorization model" in prompt
    assert "Stored tuples" in prompt
    assert "Request (check)" in prompt
    assert "user:a" in prompt


def test_build_prompt_cedar_includes_policies_entities_and_request() -> None:
    row = {
        "id": "cedar-1",
        "domain": "cedar",
        "input": json.dumps(
            {
                "policies": "permit(principal, action, resource);",
                "schema": {"": {}},
                "entities": [{"uid": {"type": "User", "id": "alice"}}],
                "principal": {"type": "User", "id": "alice"},
                "action": {"type": "Action", "id": "view"},
                "resource": {"type": "Doc", "id": "1"},
                "context": {},
            }
        ),
    }
    prompt = build_prompt(row)
    assert "Policies" in prompt
    assert "permit(principal, action, resource);" in prompt
    assert "Principal" in prompt
    assert "alice" in prompt


def test_build_prompt_language_track_renders_fields() -> None:
    row = {
        "id": "lang-1",
        "domain": "software_ops",
        "input": json.dumps({"policy": "Only admins may deploy.", "proposed_operation": "deploy prod"}),
    }
    prompt = build_prompt(row)
    assert "Only admins may deploy." in prompt
    assert "deploy prod" in prompt


def test_build_prompt_rejects_empty_payload() -> None:
    with pytest.raises(ValueError, match="Empty prompt body"):
        build_prompt({"id": "empty-1", "input": json.dumps({})})


def test_read_verdict_maps_synonyms() -> None:
    assert read_verdict("ALLOW") == "ALLOW"
    assert read_verdict("BLOCK") == "BLOCK"
    assert read_verdict("permit") == "ALLOW"
    assert read_verdict("deny") == "BLOCK"
    assert read_verdict("maybe") is None
