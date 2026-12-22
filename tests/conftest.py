from __future__ import annotations

import pytest

from evals.cases.selection import select_cases
from evals.contracts import RunOptions
from evals.discovery import DATASETS_DIR, discover, get_registry
from evals.fake_models.shopdesk import ShopDeskFakeModel
from evals.params import RunParams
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
        offline: bool = True,
    ):
        used_registry = registry if registry is not None else get_registry()
        run_params = params if params is not None else RunParams(repeats=1)
        options = RunOptions(dataset, tier=tier, offline=offline, cases=cases, target=target)
        return run_suite(
            select_cases(options, used_registry),
            model if model is not None else ShopDeskFakeModel(),
            options=options,
            registry=used_registry,
            eval_config=EvalConfig(),
            runs_dir=tmp_path,
            params=run_params.model_copy(update={"model": "fake-shopdesk"}),
            session_id=new_session_id(),
        )

    return run
