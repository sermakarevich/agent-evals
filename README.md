# agent-evals

Generic multi-level evaluation harness for LangChain + LangGraph agents.

- `src/evals/` — agent-agnostic eval engine (targets, graders, suite checks, ATIF-v1.8 tracing, reporting, CLI)
- `examples/` — concrete agents with their own datasets, domain graders, and negative controls

## 1. Agent structure for multi-level evals

Keep product agent code free of `evals` imports. To evaluate an agent at every level (`one_tool`, `one_node`, `full_turn`, `multi_turn`), expose four seams:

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

### Built-in graders & suite checks

- **Graders:** `exact_match`, `answer_contains`, `tool_discipline` (`must_call`, `must_not_call`, `expected_args`, `required_before`, `forbid_all_tools`), `tool_output`, `outcome_label`, `step_budget`, `atif_valid`, `llm_judge`.
- **Suite checks:** `min_pass_rate` (whole-run gate configured via `--set checks.min_pass_rate.min_rate=0.9`).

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
just compare <baseline-session> <candidate-session>  # diff results.json (exits 1 on regression)
```

Judge tiers (`--tier`): `auto` (default, skips judge if `judge.model` unset), `fast` (skips judge), `full` (requires `judge.model` and API key).

## 3. Adding a new eval type (zero harness edits)

Drop one Python file in `src/evals/` (generic across all agents) or `examples/<name>/` (agent-specific). Discovery is recursive; files or folders starting with `_` are ignored.

| Extension | Folder | Required module attributes | Scaffold |
|---|---|---|---|
| **Target** (eval level) | `targets/` | `NAME`, `Input(TargetInput)`, `USES_AGENT_SETTINGS`, `TOOLS` (`tuple` or `None` for agent tools), `USES_MODEL`, `invoke(input, ctx) -> TargetResult` | `just new target <name>` |
| **Grader** (per-case rule) | `graders/` | `NAME`, `Settings(GraderSettings)`, `USES_JUDGE`, `grade(settings, case, result, ctx) -> Grade` | `just new grader <name>` |
| **Suite check** (whole-run gate) | `checks/` | `NAME`, `Settings(CheckSettings)`, `check(results, settings) -> Grade` | `just new check <name>` |

More detail: [docs/concepts.md](docs/concepts.md) and [docs/adding_an_eval.md](docs/adding_an_eval.md).

## Examples & quick start

| Example | Domain | Demonstrates |
|---|---|---|
| [examples/shopdesk/](examples/shopdesk/README.md) | E-commerce order support | All 4 targets, fixtures, custom side-effect grader, prompt v1/v2, negative controls |
| [examples/helpdesk/](examples/helpdesk/README.md) | IT helpdesk | Minimal second agent reusing `src/evals/` with zero harness edits |

```bash
just setup               # install dependencies
just test                # unit & harness tests (no API key)
just eval-negative       # verify graders catch bad-agent scripts across examples
just ci                  # lint + tests + negative controls
```
