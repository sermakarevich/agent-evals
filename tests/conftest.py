from __future__ import annotations

import pytest

from agent.settings import AgentConfig
from evals.cases.selection import select_cases
from evals.contracts import RunOptions
from evals.discovery import DATASETS_DIR, discover, get_registry
from evals.fake_models.shopdesk import ShopDeskFakeModel
from evals.judge_client import make_judge_client
from evals.params import RunParams, agent_config_for
from evals.registry import Registry
from evals.settings import EvalConfig
from evals.suite import new_session_id, run_suite


@pytest.fixture(autouse=True)
def _ignore_the_shells_prompt_version(monkeypatch):
    monkeypatch.delenv("PROMPT_VERSION", raising=False)


def fresh_registry() -> Registry:
    return discover(DATASETS_DIR)


@pytest.fixture
def run_offline(tmp_path):
    def run(
        dataset: str,
        *,
        model: object | None = None,
        registry: Registry | None = None,
        params: RunParams | None = None,
        tier: str = "fast",
        cases: tuple[str, ...] | None = None,
        target: str | None = None,
        tags: tuple[str, ...] | None = None,
        offline: bool = True,
        judge_client: object | None = None,
    ):
        used_registry = registry if registry is not None else get_registry()
        run_params = params if params is not None else RunParams(repeats=1)
        run_params = run_params.model_copy(update={"model": "fake-shopdesk"})
        eval_config = EvalConfig()
        agent_config = AgentConfig()
        used_judge_client = (
            judge_client
            if judge_client is not None
            else make_judge_client(
                judge_model=run_params.judge.model,
                judge_temperature=run_params.judge.temperature,
                agent_config=agent_config_for(run_params, agent_config),
                eval_config=eval_config,
            )
        )
        options = RunOptions(
            dataset, tier=tier, offline=offline, cases=cases, target=target, tags=tags
        )
        if model is not None:
            used_model = model
        else:
            used_model = ShopDeskFakeModel(
                return_window_days=agent_config_for(run_params, agent_config).return_window_days
            )
        return run_suite(
            select_cases(options, used_registry),
            used_model,
            options=options,
            registry=used_registry,
            eval_config=eval_config,
            agent_config=agent_config,
            judge_client=used_judge_client,
            runs_dir=tmp_path,
            params=run_params,
            session_id=new_session_id(),
        )

    return run
