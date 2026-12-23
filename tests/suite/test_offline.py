"""Offline harness tests: every eval level with zero network calls."""

from __future__ import annotations

import importlib
import json
import sys

import pytest

from agent.model import make_model
from agent.settings import AgentConfig, load_settings
from evals.contracts import Case
from evals.discovery import _modules_in, get_registry
from evals.judge_client import JudgeUnavailable
from evals.params import RunParams, agent_config_for, default_run_params, resolve_params
from evals.settings import EvalConfig


def test_registry_discovers_builtin_components_but_not_the_templates():
    reg = get_registry()
    assert set(reg.targets) >= {"full_turn", "multi_turn", "one_node", "one_tool"}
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
    assert "shouting_customer_example" not in reg.targets
    assert "latency_budget_example" not in reg.graders


def test_recursive_discovery_imports_only_leaf_modules_outside_private_segments(
    tmp_path, monkeypatch
):
    package = tmp_path / "recursive_plugins_probe"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "top.py").write_text("NAME = 'top'\n")
    subject = package / "subject"
    subject.mkdir()
    (subject / "__init__.py").write_text("")
    (subject / "nested.py").write_text("NAME = 'nested'\n")
    (subject / "_private.py").write_text("raise RuntimeError('must not be imported')\n")
    (package / "_skip_me.py").write_text("raise RuntimeError('must not be imported')\n")
    hidden = package / "_hidden"
    hidden.mkdir()
    (hidden / "__init__.py").write_text("")
    (hidden / "secret.py").write_text("raise RuntimeError('must not be imported')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    try:
        modules = _modules_in("recursive_plugins_probe")
        assert {module.__name__ for module in modules} == {
            "recursive_plugins_probe.top",
            "recursive_plugins_probe.subject.nested",
        }
    finally:
        for name in [name for name in sys.modules if name.startswith("recursive_plugins_probe")]:
            del sys.modules[name]


@pytest.mark.parametrize(
    "dataset", ["end_to_end", "multi_turn", "node_only", "tool_only", "policy_regression"]
)
def test_builtin_datasets_pass_offline(run_offline, dataset):
    results, session_dir = run_offline(dataset)
    assert results
    assert all(r.passed for r in results), [(r.case, r.failures) for r in results if not r.passed]
    assert (session_dir / "params.json").is_file()
    assert (session_dir / "summary.md").is_file()


def _most_model_calls_possible(case: Case) -> int:
    turns = case.input.get("turns", ["the prompt"])
    return case.agent.get("max_steps", RunParams().agent.max_steps) * len(turns)


def test_every_step_budget_is_tighter_than_the_agents_own_cap():
    cannot_fail = [
        case.name
        for case in get_registry().all_cases()
        if "step_budget" in case.graders
        and case.graders["step_budget"]["max_steps"] >= _most_model_calls_possible(case)
    ]
    assert cannot_fail == [], "the agent stops at its cap, so these step budgets can never fail"


def test_run_wide_toolset_none_fails_tool_requiring_cases(run_offline):
    params = RunParams.model_validate({"repeats": 1, "agent": {"toolset": "none"}})
    results, _ = run_offline("end_to_end", cases=("eligible-refund",), params=params)
    assert results[0].grades["tool_discipline"] is False


def test_dotted_params_override_reaches_the_run(run_offline):
    """Plumbing only: the fake model ignores the system prompt, so this proves
    `--set` values reach the run and its artifacts, not that v2 behaves better."""
    params = resolve_params(
        None,
        None,
        ["agent.system_version=v2", "agent.max_steps=4", "repeats=1"],
        eval_config=EvalConfig(),
        agent_config=AgentConfig(),
    )
    results, session_dir = run_offline("end_to_end", params=params)
    assert all(r.passed for r in results)
    saved = json.loads((session_dir / "params.json").read_text())
    assert saved["agent"] == {
        "system_version": "v2",
        "toolset": "full",
        "max_steps": 4,
        "temperature": 0.0,
    }


def test_params_file_says_which_cases_ran(run_offline):
    _, session_dir = run_offline("tool_only", cases=("lookup-valid-order",))
    saved = json.loads((session_dir / "params.json").read_text())
    assert saved["dataset"] == "tool_only"
    assert saved["cases"] == ["lookup-valid-order"]
    assert (saved["target"], saved["tier"], saved["offline"]) == (None, "fast", True)


def test_temperature_is_a_run_setting_that_reaches_the_live_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    params = resolve_params(
        None, None, ["agent.temperature=0.7"], eval_config=EvalConfig(), agent_config=AgentConfig()
    )
    model = make_model(load_settings(agent_config_for(params, AgentConfig())))
    assert model.temperature == 0.7


def test_run_param_defaults_come_from_the_supplied_configs():
    eval_config = EvalConfig(default_repeats=1, default_judge_temperature=0.5)
    agent_config = AgentConfig(max_steps=9)
    params = resolve_params(
        None, None, [], eval_config=eval_config, agent_config=agent_config
    )
    assert params.repeats == 1
    assert params.judge.temperature == 0.5
    assert params.agent.max_steps == 9
    defaults = default_run_params(eval_config=eval_config, agent_config=agent_config)
    assert defaults.repeats == 1
    assert defaults.agent.max_steps == 9


@pytest.mark.parametrize(
    ("sets", "message"),
    [
        (["agent.toolset=nope"], "unknown toolset"),
        (["agent.system_version=v9"], "unknown system_version"),
        (["agent.max_steps=0"], "greater than 0"),
        (["repeats=0"], "greater than 0"),
        (["agent.temperature=-1"], "greater than or equal to 0"),
        (["agent.max_step=3"], "Extra inputs are not permitted"),
        (["toolset=readonly"], "Extra inputs are not permitted"),
        (["no-equals-sign"], "key.path=value"),
    ],
)
def test_bad_params_are_rejected(sets, message):
    with pytest.raises(ValueError, match=message):
        resolve_params(
            None, None, sets, eval_config=EvalConfig(), agent_config=AgentConfig()
        )


def test_an_unknown_prompt_version_in_the_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("PROMPT_VERSION", "v9")
    with pytest.raises(ValueError, match="unknown system_version 'v9'"):
        resolve_params(None, None, [], eval_config=EvalConfig(), agent_config=AgentConfig())
    monkeypatch.setenv("PROMPT_VERSION", " ")
    params = resolve_params(
        None, None, [], eval_config=EvalConfig(), agent_config=AgentConfig()
    )
    assert params.agent.system_version == "v1"


def test_judge_cases_skip_in_fast_and_fail_in_full_without_key(run_offline, monkeypatch):
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    fast, _ = run_offline("judge_demo")
    assert all(r.skipped for r in fast)
    with pytest.raises(JudgeUnavailable):
        run_offline("judge_demo", tier="full")
