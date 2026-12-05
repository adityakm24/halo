from __future__ import annotations

import json
import random

from ft_cyber_auth.balance import _extract_single_check_verdicts, parse_openfga_dsl_to_json


def test_parse_openfga_dsl_to_json_covers_all_operators() -> None:
    dsl = "\n".join(
        [
            "model",
            "  schema 1.1",
            "type user",
            "type team",
            "  relations",
            "    define member: [user, user:*]",
            "type doc",
            "  relations",
            "    define parent: [team]",
            "    define banned: [user]",
            "    define viewer: [user, team#member] or member from parent",
            "    define editor: viewer and member from parent",
            "    define effective: viewer but not banned",
        ]
    )
    parsed = parse_openfga_dsl_to_json(dsl)
    assert parsed["schema_version"] == "1.1"
    by_type = {td["type"]: td for td in parsed["type_definitions"]}
    assert set(by_type) == {"user", "team", "doc"}
    doc_rels = by_type["doc"]["relations"]
    assert "union" in doc_rels["viewer"]
    assert "intersection" in doc_rels["editor"]
    assert "difference" in doc_rels["effective"]


def test_extract_single_check_verdicts_json_format_preserves_labels() -> None:
    task = {
        "task_id": "synth-1",
        "family": "openfga-check",
        "prompt": (
            "Header\n"
            "model\n"
            "  schema 1.1\n"
            "type user\n"
            "type doc\n"
            "  relations\n"
            "    define viewer: [user]\n"
            "Stored relationships:\n"
            '[["doc:1","viewer","user:a"]]\n'
            "Access checks in order:\n"
            '[["doc:1","viewer","user:a"],["doc:1","viewer","user:b"]]\n'
        ),
        "answer": json.dumps({"decisions": [True, False]}),
    }
    rows = _extract_single_check_verdicts(
        [task],
        random.Random(0),
        limit=2,
        target_allow_share=0.5,
        include_system_prompt=True,
        model_format="json",
    )
    assert len(rows) == 2
    verdicts = {r["prompt"][-1]["content"] for r in rows}
    assert verdicts == {"ALLOW", "BLOCK"}
    assert all(r["prompt"][0]["role"] == "system" for r in rows)
    assert all('"schema_version": "1.1"' in r["prompt"][1]["content"] for r in rows)
