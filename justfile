set dotenv-load := true

# Install dependencies (including dev tools: pytest, ruff)
setup:
	uv sync --group dev

# Inspect all auto-discovered datasets, targets, graders, checks, and default params
list:
	uv run python -m evals.runner --list

# Run one prompt live through the agent
run prompt="I want a refund for order ORD-1001 because the headphones arrived scratched.":
	uv run python -m evals.runner --once {{quote(prompt)}}

# Offline unit & harness tests (no network, zero cost, fast CI gate)
test:
	uv run pytest -q

# Harness smoke test: full eval CLI on the scripted fake model (proves plumbing, not agent quality)
eval-offline:
	uv run python -m evals.runner --offline --dataset all --tier fast --repeats 1

# Live evals across all datasets (3 repeats per case; needs an API key; judge cases skip loudly without a judge model)
eval:
	uv run python -m evals.runner --dataset all

# Run prompt v2 on the same end-to-end dataset; diff its run against a v1 run with `just compare <v1-session> <v2-session>`
eval-v2:
	uv run python -m evals.runner --dataset end_to_end --set agent.system_version=v2

# Diff two runs' results.json case by case (session folder name under runs/, or a path); exits 1 on any regression
compare baseline candidate:
	uv run python -m evals.reporting.compare {{quote(baseline)}} {{quote(candidate)}}

# Run the LLM-as-judge dataset with an explicit judge model (fails loudly without an API key)
eval-judge judge_model:
	uv run python -m evals.runner --dataset judge_demo --tier full --set {{quote("judge.model=" + judge_model)}}

# Prove the graders have teeth: each scripted "bad agent" must fail its named graders
eval-negative:
	uv run python -m evals.negative_controls

# Show a run's summary.md (default: the newest suite run, not a negative control)
show-run session="latest":
	uv run python -m rich.markdown "$(if [ {{quote(session)}} = latest ]; then ls -td runs/suite-*/ | head -1; else echo runs/{{quote(session)}}/; fi)summary.md"

# Create a new grader, target, check or dataset from its template, e.g. `just new grader latency_budget`
new kind name:
	uv run python -m evals.scaffold {{quote(kind)}} {{quote(name)}}

fmt:
	uv run ruff format src tests

lint:
	uv run ruff check src tests

# Same checks as CI: sync, lint, tests, then offline evals (no API key needed)
ci:
	uv sync --group dev
	uv run ruff check src tests
	uv run pytest -q
	uv run python -m evals.runner --offline --dataset all --tier fast --repeats 1
	uv run python -m evals.negative_controls
