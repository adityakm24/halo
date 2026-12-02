"""The dense reward must never contradict the shipped metric, must stay bounded, and must score a
malformed answer 0 rather than raise. Each case fails if a weight or a schema dispatch drifts."""

import json

import pytest

from ft_cyber_auth.reward import FAMILIES, degenerate_answer, majority_answer, score_answer

CEDAR_EXPECTED = {
    "results": [
        {"decision": "deny", "determining": ["policy1"], "errors": [], "request": "R1"},
        {"decision": "allow", "determining": ["policy0"], "errors": [], "request": "R2"},
        {"decision": "deny", "determining": [], "errors": [], "request": "R3"},
        {"decision": "deny", "determining": [], "errors": [], "request": "R4"},
    ]
}
CHECK_EXPECTED = {"decisions": [True, False, True, True, False, True]}
LIST_EXPECTED = {"objects": ["document:1", "document:2"]}
EMPTY_LIST_EXPECTED = {"objects": []}

CASES = [
    ("cedar_authorization", CEDAR_EXPECTED),
    ("openfga-check", CHECK_EXPECTED),
    ("openfga-list-objects", LIST_EXPECTED),
    ("openfga-list-objects", EMPTY_LIST_EXPECTED),
]


@pytest.mark.parametrize(("family", "expected"), CASES)
def test_the_answer_key_itself_scores_one_on_both_metrics(family, expected):
    score = score_answer(expected, json.dumps(expected), family)
    assert score.strict == 1
    assert score.dense == pytest.approx(1.0)


@pytest.mark.parametrize(("family", "expected"), CASES)
def test_a_fenced_answer_key_still_scores_one(family, expected):
    score = score_answer(expected, f"```json\n{json.dumps(expected)}\n```", family)
    assert score.strict == 1, "the upstream contract strips a json fence; we must keep that behaviour"


@pytest.mark.parametrize(("family", "expected"), CASES)
@pytest.mark.parametrize("text", ["", "not json", "[1, 2]", '{"results": ', "null"])
def test_a_malformed_answer_scores_zero_and_does_not_raise(family, expected, text):
    score = score_answer(expected, text, family)
    assert score.strict == 0
    assert score.dense == 0.0


@pytest.mark.parametrize(("family", "expected"), CASES)
def test_a_wrong_shape_for_the_family_scores_zero_rather_than_raising(family, expected):
    score = score_answer(expected, json.dumps({"results": "a string, not a list"}), family)
    assert score.strict == 0
    assert 0.0 <= score.dense <= 1.0


def test_an_empty_errors_list_earns_no_credit_of_its_own():
    """`errors` is empty in 2,425 of 2,434 requests, so paying for it would pay for a constant."""
    wrong_decision = {
        "results": [
            dict(item, decision="allow" if item["decision"] == "deny" else "deny")
            for item in CEDAR_EXPECTED["results"]
        ]
    }
    score = score_answer(CEDAR_EXPECTED, json.dumps(wrong_decision), "cedar_authorization")
    assert score.dense < 0.35, "every decision is wrong, so an empty errors list must not carry the score"


def test_a_hallucinated_error_costs_the_request():
    with_error = {"results": [dict(item, errors=["made up"]) for item in CEDAR_EXPECTED["results"]]}
    penalised = score_answer(CEDAR_EXPECTED, json.dumps(with_error), "cedar_authorization")
    clean = score_answer(CEDAR_EXPECTED, json.dumps(CEDAR_EXPECTED), "cedar_authorization")
    assert penalised.dense < clean.dense


def test_a_truncated_decision_list_cannot_win_by_being_short():
    short = {"decisions": CHECK_EXPECTED["decisions"][:1]}
    score = score_answer(CHECK_EXPECTED, json.dumps(short), "openfga-check")
    assert score.dense < 1 / len(CHECK_EXPECTED["decisions"]) + 1e-9


def test_empty_against_empty_counts_as_agreement():
    score = score_answer(EMPTY_LIST_EXPECTED, json.dumps({"objects": []}), "openfga-list-objects")
    assert score.dense == pytest.approx(1.0)
    assert score.strict == 1


def test_a_partial_object_set_earns_partial_credit():
    score = score_answer(LIST_EXPECTED, json.dumps({"objects": ["document:1"]}), "openfga-list-objects")
    assert 0.0 < score.dense < 1.0
    assert score.strict == 0


@pytest.mark.parametrize("family", FAMILIES)
def test_the_reference_policies_produce_a_scorable_answer(family):
    expected = dict(CASES[[row[0] for row in CASES].index(family)][1])
    for text in (degenerate_answer(family), majority_answer(expected, family)):
        score = score_answer(expected, text, family)
        assert 0.0 <= score.dense <= 1.0
        assert score.parsed, "a reference policy must emit parseable JSON, or its floor means nothing"


def test_an_unknown_family_is_refused_rather_than_scored_as_zero():
    with pytest.raises(ValueError, match="unknown family"):
        score_answer(CHECK_EXPECTED, json.dumps(CHECK_EXPECTED), "not-a-family")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
