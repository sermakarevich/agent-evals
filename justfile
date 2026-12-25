set dotenv-load := true

# Install dependencies (including dev tools: pytest, ruff)
setup:
	uv sync --group dev

# Inspect discovered targets, graders, checks, datasets, and defaults for an example
list example="shopdesk":
	uv run python -m evals.runner --example {{quote(example)}} --list

# Run one prompt live through an example agent
run prompt example="shopdesk":
	uv run python -m evals.runner --example {{quote(example)}} --once {{quote(prompt)}}

# Unit & harness tests (no network, zero cost, fast CI gate)
test:
	uv run pytest -q

# Live evals across all datasets for an example (3 repeats per case; needs an API key)
eval example="shopdesk":
	uv run python -m evals.runner --example {{quote(example)}} --dataset all

# Run multi-eval with N repeats and report stability metrics
eval-multi repeats="5" example="shopdesk":
	uv run python -m evals.runner --example {{quote(example)}} --dataset all --repeats {{quote(repeats)}}

# Run prompt v2 on end_to_end; diff against v1 with `just compare <v1-session> <v2-session>`
eval-v2 example="shopdesk":
	uv run python -m evals.runner --example {{quote(example)}} --dataset end_to_end --set agent.system_version=v2

# Diff two runs' results.json case by case (exits 1 on any regression)
compare baseline candidate:
	uv run python -m evals.reporting.compare {{quote(baseline)}} {{quote(candidate)}}

# Run LLM-as-judge cases with an explicit judge model
eval-judge judge_model example="shopdesk":
	uv run python -m evals.runner --example {{quote(example)}} --dataset judge_demo --tier full --set {{quote("judge.model=" + judge_model)}}

# Verify graders catch deliberately misbehaving agents across examples
eval-negative example="all":
	uv run python -m evals.negative_controls --example {{quote(example)}}

# Show a run's summary.md in the terminal
show-run session="latest":
	uv run python -m rich.markdown "$(if [ {{quote(session)}} = latest ]; then ls -td runs/suite-*/ | head -1; else echo runs/{{quote(session)}}/; fi)summary.md"

# Scaffold a new grader, target, check, or dataset from its template
new kind name example="shopdesk":
	uv run python -m evals.scaffold {{quote(kind)}} {{quote(name)}} {{quote(example)}}

fmt:
	uv run ruff format src examples tests

lint:
	uv run ruff check src examples tests

# Same checks as CI: sync, lint, tests, and negative controls
ci:
	uv sync --group dev
	uv run ruff check src examples tests
	uv run pytest -q
	uv run python -m evals.negative_controls --example all
