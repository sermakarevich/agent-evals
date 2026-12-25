from __future__ import annotations

import pytest

from evals.agent_spec import load_example_spec
from evals.cases.selection import select_cases
from evals.contracts import RunOptions
from evals.discovery import discover, get_registry
from evals.judge_client import make_judge_client
from evals.params import RunParams, llm_config_for
from evals.registry import Registry
from evals.settings import EvalConfig
from evals.suite import new_session_id, run_suite
from examples.helpdesk.fake_models.helpdesk import HelpdeskFakeModel
from examples.shopdesk.fake_models.shopdesk import ShopDeskFakeModel

_DEFAULT_FAKE_MODELS = {
    "shopdesk": ShopDeskFakeModel,
    "helpdesk": HelpdeskFakeModel,
}


@pytest.fixture(autouse=True)
def _ignore_the_shells_prompt_version(monkeypatch):
    monkeypatch.delenv("PROMPT_VERSION", raising=False)
    monkeypatch.delenv("EVAL_EXAMPLE", raising=False)


def fresh_registry(example: str = "shopdesk") -> Registry:
    return discover(load_example_spec(example))


@pytest.fixture
def run_offline(tmp_path):
    def run(
        dataset: str,
        *,
        example: str = "shopdesk",
        model: object | None = None,
        registry: Registry | None = None,
        params: RunParams | None = None,
        tier: str = "fast",
        cases: tuple[str, ...] | None = None,
        target: str | None = None,
        tags: tuple[str, ...] | None = None,
        judge_client: object | None = None,
    ):
        used_registry = registry if registry is not None else get_registry(example)
        spec = used_registry.spec or load_example_spec(example)
        run_params = params if params is not None else RunParams(repeats=1)
        run_params = run_params.model_copy(update={"model": f"fake-{example}"})
        eval_config = EvalConfig()
        used_judge_client = (
            judge_client
            if judge_client is not None
            else make_judge_client(
                judge_model=run_params.judge.model,
                judge_temperature=run_params.judge.temperature,
                llm_config=llm_config_for(run_params, spec),
                eval_config=eval_config,
            )
        )
        options = RunOptions(dataset, tier=tier, cases=cases, target=target, tags=tags)
        used_model = model if model is not None else _DEFAULT_FAKE_MODELS[example]()
        return run_suite(
            select_cases(options, used_registry),
            used_model,
            spec=spec,
            options=options,
            registry=used_registry,
            eval_config=eval_config,
            judge_client=used_judge_client,
            runs_dir=tmp_path,
            params=run_params,
            session_id=new_session_id(),
        )

    return run
