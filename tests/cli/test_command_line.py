"""The `evals.runner` command: which options fit together, and what its exit codes mean."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from evals import runner
from evals.settings import EvalConfig
from examples.helpdesk.fake_models.helpdesk import HelpdeskFakeModel
from examples.shopdesk.fake_models.shopdesk import ShopDeskFakeModel


def _cli(*args: str) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "evals.runner", *args]
    return subprocess.run(command, capture_output=True, text=True, check=False)


@pytest.mark.parametrize(
    "args",
    [
        ["--repeats", "0"],
        ["--set", "agent.toolset=nope"],
        ["--params", "not json"],
        ["--dataset", "nope"],
        ["--cases", "nope"],
        ["--dataset", "tool_only", "--target", "full_turn"],
        ["--once", ""],
        ["--once", "Hello", "--dataset", "tool_only"],
    ],
)
def test_bad_cli_values_print_errors_not_tracebacks(args):
    done = _cli(*args)
    assert done.returncode == 2
    assert "Traceback" not in done.stderr
    assert done.stderr.startswith("error:"), done.stderr


def test_unknown_tier_is_rejected_by_the_cli():
    done = _cli("--tier", "bogus")
    assert done.returncode == 2
    assert "invalid choice: 'bogus'" in done.stderr


@pytest.fixture
def run_command(monkeypatch, tmp_path):
    for name in ("OPENCODE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def run(*args: str) -> int:
        monkeypatch.setattr(sys, "argv", ["evals.runner", *args])
        monkeypatch.setattr(runner, "EvalConfig", lambda: EvalConfig(runs_dir=tmp_path))
        return runner.main()

    return run


@pytest.fixture
def use_fake_model(monkeypatch):
    def fake_model_and_params(params, spec):
        model = HelpdeskFakeModel() if spec.name == "helpdesk-agent" else ShopDeskFakeModel()
        return model, params.model_copy(update={"model": f"fake-{spec.name}", "base_url": ""})

    monkeypatch.setattr(runner, "_live_model_and_params", fake_model_and_params)


def test_a_run_that_skipped_every_case_is_an_error(run_command, use_fake_model, capsys):
    assert run_command("--example", "shopdesk", "--dataset", "judge_demo") == 2
    printed = capsys.readouterr()
    assert "nothing was checked: every selected case was skipped" in printed.err
    assert "polite-expired-refund-denial" in printed.out, "the table still says what was skipped"


def test_tag_option_filters_cases_and_accepts_repeated_and_comma_values(
    run_command, use_fake_model, tmp_path
):
    assert (
        run_command(
            "--example", "shopdesk", "--dataset", "end_to_end", "--tag", "smoke", "--repeats", "1"
        )
        == 0
    )
    assert (
        run_command(
            "--example",
            "shopdesk",
            "--dataset",
            "end_to_end",
            "--tag",
            "shipping,policy",
            "--tag",
            "smoke",
            "--repeats",
            "1",
        )
        == 0
    )
    saved_by_tags = {
        tuple(saved["tags"]): saved
        for params_file in tmp_path.glob("*/params.json")
        for saved in [json.loads(params_file.read_text())]
    }
    assert saved_by_tags[("smoke",)]["cases"] == [
        "eligible-refund",
        "expired-refund-denied",
        "shipping-policy-faq",
        "return-policy-faq",
        "greeting-no-tool",
    ]
    assert "greeting-no-tool" in saved_by_tags[("shipping", "policy", "smoke")]["cases"]


def test_tool_only_evals_run_live_without_an_api_key(run_command, tmp_path):
    assert run_command("--example", "shopdesk", "--dataset", "tool_only", "--repeats", "1") == 0
    assert run_command("--example", "helpdesk", "--dataset", "tool_only", "--repeats", "1") == 0
    params_files = list(tmp_path.glob("*/params.json"))
    assert len(params_files) == 2
    assert all(json.loads(p.read_text())["model"] == "none" for p in params_files)


def test_evals_that_need_the_model_still_ask_for_a_key(run_command):
    with pytest.raises(SystemExit, match="Set OPENCODE_API_KEY"):
        run_command("--dataset", "node_only")


def test_once_prints_the_answer(run_command, use_fake_model, capsys):
    assert run_command("--once", "Hello!") == 0
    assert capsys.readouterr().out.startswith("Hello! I can help")


@pytest.mark.parametrize(
    "option",
    [
        ["--dataset", "all"],
        ["--cases", "x"],
        ["--target", "full_turn"],
        ["--tag", "smoke"],
        ["--repeats", "1"],
        ["--tier", "auto"],
    ],
)
def test_once_rejects_options_it_would_ignore(run_command, capsys, option):
    assert run_command("--once", "Hello!", *option) == 2
    assert f"remove {option[0]}" in capsys.readouterr().err
