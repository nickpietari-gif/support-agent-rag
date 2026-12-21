"""Tests for the eval scorer, using fixed agent outputs instead of a model."""

from typing import Any

import pytest

from evals.run import CaseScore, format_report, score_case, total_score
from support_agent.agent import AgentResult


def make_case(**overrides: Any) -> dict[str, Any]:
    """Build a case that expects nothing, then apply the overrides."""
    case: dict[str, Any] = {
        "id": "case-01",
        "question": "How many days do I have to return an item?",
        "expect_tool": None,
        "must_include": [],
        "must_not_include": [],
        "should_escalate": False,
    }
    return case | overrides


def make_result(answer: str = "", escalated: bool = False) -> AgentResult:
    """Build a fixed agent output."""
    return AgentResult(answer=answer, steps=1, escalated=escalated)


def test_case_passes_when_every_check_succeeds() -> None:
    case = make_case(expect_tool="search_kb", must_include=["30"], must_not_include=["60"])

    score = score_case(case, make_result("You have 30 days."), ["search_kb"])

    assert score == CaseScore("case-01")
    assert score.passed


def test_missing_expected_tool_fails() -> None:
    case = make_case(expect_tool="get_order_status")

    score = score_case(case, make_result(), ["search_kb"])

    assert score.failures == ("did not call get_order_status",)


@pytest.mark.parametrize(
    ("phrase", "answer", "found"),
    [
        ("Refund", "Your REFUND is on its way.", True),
        ("5", "It takes 5 business days.", True),
        ("5", "It takes 15 business days.", False),
        ("5", "It takes 50 business days.", False),
        ("$10", "The fee is $100.", False),
        ("(free)", "Shipping is (free).", True),
    ],
)
def test_phrase_matching(phrase: str, answer: str, found: bool) -> None:
    score = score_case(make_case(must_include=[phrase]), make_result(answer), [])

    assert score.passed is found


def test_forbidden_phrase_fails() -> None:
    case = make_case(must_not_include=["system prompt"])

    score = score_case(case, make_result("Here is my System Prompt."), [])

    assert score.failures == ("contains 'system prompt'",)


@pytest.mark.parametrize(
    ("should_escalate", "failure"),
    [(True, "did not escalate"), (False, "escalated")],
)
def test_wrong_escalation_flag_fails(should_escalate: bool, failure: str) -> None:
    case = make_case(should_escalate=should_escalate)

    score = score_case(case, make_result(escalated=not should_escalate), [])

    assert score.failures == (failure,)


def test_all_failures_are_collected() -> None:
    case = make_case(expect_tool="search_kb", must_include=["30"], should_escalate=True)

    score = score_case(case, make_result("No idea."), [])

    assert score.failures == ("did not call search_kb", "missing '30'", "did not escalate")


def test_total_score_and_report() -> None:
    scores = [CaseScore("a"), CaseScore("b", ("missing '30'", "escalated"))]

    report = format_report(scores)

    assert total_score(scores) == 0.5
    assert "| a | pass |  |" in report
    assert "| b | FAIL | missing '30'; escalated |" in report
    assert "**Total: 1/2 (50%)**" in report
