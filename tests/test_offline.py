"""Offline harness tests: every eval level with zero network calls."""

from __future__ import annotations

import json

import pytest

from evals.judge_client import JudgeUnavailable
from evals.params import RunParams, resolve_params
from evals.registry import get_registry


def test_registry_discovers_builtin_components_but_not_the_templates():
    reg = get_registry()
    assert set(reg.targets) >= {"full_turn", "one_node", "one_tool"}
    assert set(reg.graders) >= {
        "answer_contains",
        "atif_valid",
        "exact_match",
        "llm_judge",
        "outcome_label",
        "refund_ledger",
        "step_budget",
        "tool_discipline",
        "tool_output",
    }
    assert "multi_turn_example" not in reg.targets
    assert "latency_budget_example" not in reg.graders


@pytest.mark.parametrize("dataset", ["end_to_end", "node_only", "tool_only", "policy_regression"])
def test_builtin_datasets_pass_offline(run_offline, dataset):
    results, session_dir = run_offline(dataset)
    assert results
    assert all(r.passed for r in results), [(r.case, r.failures) for r in results if not r.passed]
    assert (session_dir / "params.json").is_file()
    assert (session_dir / "summary.md").is_file()


def test_every_step_budget_is_tighter_than_the_agents_own_cap():
    agent_cap = RunParams().agent.max_steps
    cannot_fail = [
        case.name
        for case in get_registry().all_cases()
        if "step_budget" in case.graders
        and case.graders["step_budget"]["max_steps"] >= case.agent.get("max_steps", agent_cap)
    ]
    assert cannot_fail == [], "the agent stops at its cap, so these step budgets can never fail"


def test_run_wide_toolset_none_fails_tool_requiring_cases(run_offline):
    params = RunParams.model_validate({"repeats": 1, "agent": {"toolset": "none"}})
    results, _ = run_offline("end_to_end", cases="eligible-refund", params=params)
    assert results[0].grades["tool_discipline"] is False


def test_dotted_params_override_reaches_the_run(run_offline):
    """Plumbing only: the fake model ignores the system prompt, so this proves
    `--set` values reach the run and its artifacts, not that v2 behaves better."""
    params = resolve_params(
        None, None, ["agent.system_version=v2", "agent.max_steps=4", "repeats=1"]
    )
    results, session_dir = run_offline("end_to_end", params=params)
    assert all(r.passed for r in results)
    saved = json.loads((session_dir / "params.json").read_text())
    assert saved["agent"] == {"system_version": "v2", "toolset": "full", "max_steps": 4}


@pytest.mark.parametrize(
    ("sets", "message"),
    [
        (["agent.toolset=nope"], "unknown toolset"),
        (["agent.system_version=v9"], "unknown system_version"),
        (["agent.max_steps=0"], "greater than 0"),
        (["repeats=0"], "greater than 0"),
        (["agent.max_step=3"], "Extra inputs are not permitted"),
        (["toolset=readonly"], "Extra inputs are not permitted"),
        (["no-equals-sign"], "key.path=value"),
    ],
)
def test_bad_params_are_rejected(sets, message):
    with pytest.raises(ValueError, match=message):
        resolve_params(None, None, sets)


def test_an_unknown_prompt_version_in_the_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("PROMPT_VERSION", "v9")
    with pytest.raises(ValueError, match="unknown system_version 'v9'"):
        resolve_params(None, None, [])
    monkeypatch.setenv("PROMPT_VERSION", " ")
    assert resolve_params(None, None, []).agent.system_version == "v1"


def test_judge_cases_skip_in_fast_and_fail_in_full_without_key(run_offline, monkeypatch):
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    fast, _ = run_offline("judge_demo")
    assert all(r.skipped for r in fast)
    with pytest.raises(JudgeUnavailable):
        run_offline("judge_demo", tier="full")
