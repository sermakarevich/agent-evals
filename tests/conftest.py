from __future__ import annotations

import pytest

from evals.fake_model import ShopDeskFakeModel
from evals.params import RunParams
from evals.registry import Registry, get_registry
from evals.settings import EvalConfig
from evals.suite import new_session_id, run_suite


@pytest.fixture(autouse=True)
def _ignore_the_shells_prompt_version(monkeypatch):
    monkeypatch.delenv("PROMPT_VERSION", raising=False)


def fresh_registry() -> Registry:
    registry = Registry()
    registry.discover()
    return registry


@pytest.fixture
def run_offline(tmp_path):
    def run(
        dataset: str,
        *,
        model: object | None = None,
        registry: Registry | None = None,
        params: RunParams | None = None,
        tier: str = "fast",
        cases: str | None = None,
        target: str | None = None,
        offline: bool = True,
    ):
        run_params = params if params is not None else RunParams(repeats=1)
        return run_suite(
            model if model is not None else ShopDeskFakeModel(),
            registry=registry if registry is not None else get_registry(),
            eval_config=EvalConfig(),
            runs_dir=tmp_path,
            params=run_params.model_copy(update={"model": "fake-shopdesk"}),
            dataset=dataset,
            tier=tier,
            offline=offline,
            session_id=new_session_id(),
            cases=cases,
            target=target,
        )

    return run
