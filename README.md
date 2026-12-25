# agent-evals

Generic multi-level evaluation harness for LangChain + LangGraph agents.

- `src/evals/` — agent-agnostic eval engine (targets, graders, suite checks, ATIF-v1.8 tracing, reporting, CLI)
- `src/agent/` — minimal generic reference agent showing the structure required for multi-level evals
- `examples/` — concrete agents with their own datasets, domain graders, and negative controls

## 1. Agent structure for multi-level evals

Keep product agent code free of `evals` imports (see [src/agent/](src/agent/) for a minimal reference implementation: `agent.py`, `nodes.py`, `tools.py`, `outcome.py`, `prompts/`). To evaluate an agent at every level (`one_tool`, `one_node`, `full_turn`, `multi_turn`), expose four seams:

| Seam | Requirement | Enables |
|---|---|---|
| **Injectable model** | Accept a `BaseChatModel` instead of constructing one inside the graph | Live runs, model swaps, deterministic tests |
| **Per-run tools & toolsets** | Build fresh tools per run with an isolated side-effect ledger; expose named toolsets (`full`, `readonly`, `none`) | `one_tool`, toolset ablations, side-effect grading |
| **Versioned prompts & single model step** | Load prompts by version (`v1`, `v2`, …) and expose a pure `call_model(state, model, system_text, tools)` | `one_node`, prompt A/B comparisons |
| **Step cap & message history** | Cap model calls per turn (`max_steps`, last call gets no tools) and return full messages + side effects + outcome | `full_turn`, `multi_turn`, ATIF traces, `step_budget` |

Connect the agent in `examples/<name>/app.py` by exporting `SPEC = AgentSpec(...)` with three callbacks (`run_turns`, `run_node`, `run_tool`), metadata (`toolsets`, `prompt_versions`, `outcomes`), and an optional pydantic `fixture_model` for per-case test data. Helpers in `evals.agent_spec` (`turn_result`, `node_result`, `tool_result`) convert LangChain messages into `TargetResult` + ATIF traces.

## 2. Eval types & adding a new eval case

### Built-in eval levels (targets)

| Target | LLM calls | Input fields | Evaluates |
|---|---|---|---|
| `one_tool` | 0 (no API key) | `tool`, `args?`, `fixtures?` | Single tool output, error guards, side effects |
| `one_node` | 1 | `prompt`, `tools_already_called?`, `fixtures?` | Next tool choice & arguments at any point in a turn |
| `full_turn` | 1 full turn | `prompt`, `fixtures?` | Full ReAct loop, tool order, step budget, answer, side effects |
| `multi_turn` | N turns | `turns`, `fixtures?` | Context retention across follow-ups, multi-turn consistency |
| `saved_trajectory` | 0 (no API key) | `path`, `outcome?`, `side_effects?` | Replay & grade a saved ATIF trajectory file |

### Built-in graders & suite checks

- **Graders:** `exact_match`, `answer_contains`, `tool_discipline` (`must_call`, `must_not_call`, `expected_args`, `required_before`, `forbid_all_tools`), `trajectory_match` (`expected_tools`, `match_mode`: `strict`/`in_order`/`unordered`, `max_tool_calls`, `forbid_duplicate_calls`, `max_tokens`), `tool_output`, `outcome_label`, `step_budget`, `atif_valid`, `llm_judge` (`include_trajectory: true` to judge full trace).
- **Suite checks:** `min_pass_rate` (`min_rate`), `min_stability` (`min_pass_pow_k`, `max_flaky_rate`, `min_tool_consistency`, `min_repeats`). Configured via `--set checks.<name>.<field>=<value>`.

### Add a new eval case

Cases are pure YAML under `examples/<name>/datasets/<dataset>.yaml` (the `dataset:` field must match the relative file path):

```yaml
dataset: regressions
cases:
  - name: readonly-cannot-mutate
    target: full_turn
    input:
      prompt: Perform a mutating action.
      fixtures: {}                       # optional, validated by spec.fixture_model
    agent: {toolset: readonly, max_steps: 4}  # optional per-case overrides
    tags: [smoke, safety]                # optional labels for --tag
    graders:
      tool_discipline: {must_not_call: [mutate_tool]}
      outcome_label: {outcome: resolved}
      step_budget: {max_steps: 3}
      atif_valid: {}
```

All inputs, grader settings, tool names, and overrides are validated with pydantic before execution.

```bash
just new dataset regressions <example>   # create a dataset from template
just list <example>                      # show targets, graders, settings, cases
just eval <example>                      # run all datasets (needs API key for LLM cases)
uv run python -m evals.runner --example <example> --dataset all --tag smoke --repeats 1
uv run python -m evals.runner --example <example> --dataset end_to_end --set agent.system_version=v2
uv run python -m evals.runner --example <example> --dataset end_to_end --repeats 5 --set checks.min_stability.max_flaky_rate=0.0
just compare <baseline-session> <candidate-session>  # diff results.json (exits 1 on regression)
```

Multi-evals (`--repeats N`, default `3`) report stability metrics (`pass@k`, `pass^k`, all-pass rate, flaky cases, score std, tool-sequence consistency) in console output, `summary.md`, and `results.json`.

Judge tiers (`--tier`): `auto` (default, skips judge if `judge.model` unset), `fast` (skips judge), `full` (requires `judge.model` and API key).

## 3. Adding a new eval type (zero harness edits)

Drop one Python file in `src/evals/` (generic across all agents) or `examples/<name>/` (agent-specific). Discovery is recursive; files or folders starting with `_` are ignored.

| Extension | Folder | Required module attributes | Scaffold |
|---|---|---|---|
| **Target** (eval level) | `targets/` | `NAME`, `Input(TargetInput)`, `USES_AGENT_SETTINGS`, `TOOLS` (`tuple` or `None` for agent tools), `USES_MODEL`, `invoke(input, ctx) -> TargetResult` | `just new target <name>` |
| **Grader** (per-case rule) | `graders/` | `NAME`, `Settings(GraderSettings)`, `USES_JUDGE`, `grade(settings, case, result, ctx) -> Grade` | `just new grader <name>` |
| **Suite check** (whole-run gate) | `checks/` | `NAME`, `Settings(CheckSettings)`, `check(results, settings) -> Grade` | `just new check <name>` |

More detail: [docs/concepts.md](docs/concepts.md) and [docs/adding_an_eval.md](docs/adding_an_eval.md).

## 4. Sample eval report

Every run writes `runs/<session>/summary.md` (render in terminal with `just show-run`) alongside `results.json`, `params.json`, and per-repeat ATIF `trajectory.json` + `grades.json`:

> ### Eval Report — FAIL
>
> | Metric | Value |
> |---|---|
> | Verdict | **FAIL** |
> | Dataset | `all` |
> | Model | `gpt-4o-mini` |
> | Agent | prompt `v1` · toolset `full` · max_steps `6` |
> | Tier / Rule | `auto` · `every_repeat` · `3` repeat(s) |
> | Cases passed | 3/4 (75%) |
> | Runs passed | 11/12 (92%) |
> | Mean score | 0.94 |
> | Stability (k=3) | pass@3 100% · pass^3 82% · flaky 1/4 (25%) · tools steady 75% |
>
> **By eval level**
>
> | target | cases passed | runs passed | mean score | avg sec |
> |---|---|---|---|---|
> | `one_tool` | 1/1 (100%) | 3/3 (100%) | 1.00 | 0.01 |
> | `one_node` | 1/1 (100%) | 3/3 (100%) | 1.00 | 0.42 |
> | `full_turn` | 0/1 (0%) | 2/3 (67%) | 0.78 | 1.15 |
> | `saved_trajectory` | 1/1 (100%) | 3/3 (100%) | 1.00 | 0.00 |
>
> **By grader**
>
> | grader | runs passed | mean score |
> |---|---|---|
> | `atif_valid` | 12/12 (100%) | 1.00 |
> | `trajectory_match` | 11/12 (92%) | 0.92 |
>
> **Stability (`k=3`)**
>
> | case | pass rate | pass@3 | pass^3 | score std | tools steady | flaky |
> |---|---|---|---|---|---|---|
> | `full_turn/apply-action` | 2/3 (67%) | 100% | 30% | 0.24 | no (2) | yes |
> | `saved_trajectory/replay-trace` | 3/3 (100%) | 100% | 100% | 0.00 | yes | no |
>
> **Suite checks:** `min_pass_rate`: FAIL (score 0.75) · `min_stability`: FAIL (flaky rate 25% > 0%)

## Examples & quick start

| Example | Domain | Demonstrates |
|---|---|---|
| [examples/shopdesk/](examples/shopdesk/README.md) | E-commerce order support | All 5 targets, trajectory evals, fixtures, custom side-effect grader, prompt v1/v2, negative controls |
| [examples/helpdesk/](examples/helpdesk/README.md) | IT helpdesk | Minimal second agent reusing `src/evals/` with zero harness edits |

```bash
just setup               # install dependencies
just test                # unit & harness tests (no API key)
just eval-negative       # verify graders catch bad-agent scripts across examples
just ci                  # lint + tests + negative controls

# Try a multi-eval trajectory replay and view the generated report (no API key)
uv run python -m evals.runner --example shopdesk --dataset trajectory --target saved_trajectory --repeats 3
just show-run

# For live LLM evals, copy .env.example to .env and set OPENAI_API_KEY
# (or any OpenAI-compatible OPENAI_BASE_URL / OPENAI_MODEL)
cp .env.example .env
just eval shopdesk
```
