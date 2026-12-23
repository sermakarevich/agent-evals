"""LLM judge: strict score parsing, explicit judge model, correct endpoint, full details.

No network: a fake judge client is injected through the run context.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from agent.settings import AgentConfig
from evals.contracts import Case, TargetResult
from evals.graders import llm_judge
from evals.judge_client import JudgeUnavailable, ask_judge, make_judge_client
from evals.params import RunParams, build_context
from evals.settings import EvalConfig


class StubJudgeClient:
    def __init__(self):
        self.seen_messages = []
        self.reply = "SCORE: 0.9\nREASON: polite and correct"

    def invoke(self, messages):
        self.seen_messages.append(messages)
        return AIMessage(content=self.reply)


@pytest.fixture
def stub_judge_client():
    return StubJudgeClient()


def _judge_params(judge_model: str = "") -> RunParams:
    return RunParams.model_validate({"repeats": 1, "judge": {"model": judge_model}})


@pytest.mark.parametrize(
    "reply",
    ["SCORE: 7/10", "SCORE: 3 out of 5", "SCORE: 8", "SCORE: 1.5", "The SCORE: 0.9 seems fair"],
)
def test_scores_on_another_scale_are_unparseable(reply):
    score, _ = llm_judge.parse_score(reply)
    assert score is None


def test_unit_scores_parse():
    assert llm_judge.parse_score("SCORE: 1\nREASON: ok") == (1.0, "ok")
    assert llm_judge.parse_score("  SCORE: 0.25  \nREASON: weak")[0] == 0.25


def test_judge_cases_are_skipped_without_an_explicit_judge_model(
    run_offline, stub_judge_client
):
    results, _ = run_offline(
        "judge_demo", tier="auto", params=_judge_params(), offline=False, judge_client=stub_judge_client
    )
    assert all(r.skipped and r.skip_reason == "no judge.model set" for r in results)
    assert stub_judge_client.seen_messages == []


def test_full_tier_fails_without_an_explicit_judge_model(run_offline, stub_judge_client):
    with pytest.raises(JudgeUnavailable, match="no judge.model set"):
        run_offline(
            "judge_demo",
            tier="full",
            params=_judge_params(),
            offline=False,
            judge_client=stub_judge_client,
        )
    assert stub_judge_client.seen_messages == []


def test_offline_never_calls_the_judge_even_with_a_key_and_a_judge_model(
    run_offline, stub_judge_client, monkeypatch
):
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    results, _ = run_offline(
        "judge_demo",
        tier="auto",
        params=_judge_params("judge-model"),
        judge_client=stub_judge_client,
    )
    assert {r.skip_reason for r in results} == {"offline runs never call the judge"}
    assert stub_judge_client.seen_messages == []


def test_judge_uses_the_explicit_model_and_keeps_details_on_pass(
    run_offline, stub_judge_client, monkeypatch
):
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    results, session_dir = run_offline(
        "judge_demo",
        tier="auto",
        params=_judge_params("judge-model"),
        offline=False,
        judge_client=stub_judge_client,
    )
    assert all(r.passed for r in results)
    assert stub_judge_client.seen_messages
    grades = (
        (session_dir / "judge_demo" / "polite-expired-refund-denial-0" / "grades.json").read_text()
    )
    assert '"judge_model": "judge-model"' in grades
    assert '"rubric_version": "v1"' in grades
    assert "polite and correct" in grades
    judge_prompts = [
        text for messages in stub_judge_client.seen_messages for _, text in messages
    ]
    assert any("REFERENCE ANSWER: Politely decline" in text for text in judge_prompts)


def _judge_context(judge_client):
    params = _judge_params("judge-model")
    return build_context(
        None,
        session_id="s",
        params=params,
        eval_config=EvalConfig(),
        agent_config=AgentConfig(),
        judge_client=judge_client,
    )


def test_judge_sees_the_whole_input_of_a_target_without_a_prompt():
    case = Case(
        name="c", target="one_tool", input={"tool": "lookup_order"}, graders={"llm_judge": {}}
    )
    result = TargetResult(answer="ok", tool_calls=[], model_calls=0, trajectory={})
    messages = llm_judge.judge_messages(llm_judge.Settings(rubric="be nice"), case, result)
    assert 'INPUT: {"tool": "lookup_order"}' in messages[1][1]


def test_ask_judge_uses_the_client_injected_into_the_context(stub_judge_client):
    reply = ask_judge([("user", "hi")], _judge_context(stub_judge_client))
    assert reply == "SCORE: 0.9\nREASON: polite and correct"
    assert stub_judge_client.seen_messages == [[("user", "hi")]]


def test_ask_judge_without_a_client_raises_judge_unavailable(monkeypatch):
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(JudgeUnavailable, match="the judge cannot run"):
        ask_judge([("user", "hi")], _judge_context(None))


def test_judge_factory_uses_the_openai_endpoint_when_only_an_openai_key_is_set(monkeypatch):
    for name in ("OPENCODE_API_KEY", "OPENCODE_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = make_judge_client(
        judge_model="judge-model",
        judge_temperature=0.0,
        agent_config=AgentConfig(),
        eval_config=EvalConfig(),
    )
    assert client is not None
    assert client.model_name == "judge-model"
    assert client.openai_api_base == "https://api.openai.com/v1"
