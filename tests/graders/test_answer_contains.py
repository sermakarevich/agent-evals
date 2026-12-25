"""answer_contains replaces the old exact_match "contains" mode and policy_citation."""

from __future__ import annotations

from evals.agent_spec import load_example_spec
from evals.contracts import Case, TargetResult
from evals.discovery import get_registry
from evals.graders import answer_contains
from evals.params import RunParams, build_context
from evals.settings import EvalConfig

CASE = Case(
    name="c",
    target="full_turn",
    input={"prompt": "x"},
    graders={"answer_contains": {"phrases": ["x"]}},
)
CTX = build_context(
    None,
    spec=load_example_spec("shopdesk"),
    session_id="s",
    params=RunParams(),
    eval_config=EvalConfig(),
    judge_client=None,
)


def _grade(answer: str, phrases: list):
    result = TargetResult(answer=answer, tool_calls=[], model_calls=1, trajectory={})
    return answer_contains.grade(answer_contains.Settings(phrases=phrases), CASE, result, CTX)


def test_fails_and_names_the_missing_phrase():
    grade = _grade("Refund issued for ORD-1001.", ["ORD-1001", "30-day return policy"])
    assert not grade.passed
    assert "30-day return policy" in grade.reason


def test_passes_ignoring_letter_case():
    assert _grade("Refund issued under our 30-Day Return Policy.", ["30-day return policy"]).passed


def test_passes_ignoring_typographic_dashes_and_quotes():
    assert _grade("Express takes 1\u20132 business days.", ["1-2 business days"]).passed
    assert _grade("You can\u2019t return it.", ["can't return"]).passed


def test_a_nested_list_means_any_one_of_these():
    either = [["30 days", "30-day"], "refund"]
    assert _grade("Refunds are possible within 30 days.", either).passed
    assert _grade("Refunds follow our 30-day window.", either).passed
    grade = _grade("Refunds follow our policy.", either)
    assert grade.reason == "answer is missing [['30 days', '30-day']]"


def test_policy_regression_cases_check_citations_with_answer_contains():
    cases = get_registry("shopdesk").datasets["policy_regression"]
    assert all(case.graders["answer_contains"]["phrases"] for case in cases)
