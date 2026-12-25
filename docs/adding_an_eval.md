# Extending the Harness

Add a dataset, grader, target, or suite check by adding one file. Never edit `runner.py` or `suite.py`.

Discovery loads every non-`_` leaf file recursively from:
- Generic plugins: `src/evals/{targets,graders,checks}/`
- Agent-specific plugins & data: `examples/<name>/{targets,graders,checks,datasets}/`

## 1. Add a dataset (eval cases)

```bash
just new dataset my_suite <example>
```

Each case specifies `target`, `input`, and `graders`:

```yaml
dataset: my_suite                   # must match relative path under datasets/
cases:
  - name: check-tool-order
    target: full_turn
    input:
      prompt: Perform action X.
      fixtures: {}                  # optional, validated by spec.fixture_model
    agent: {max_steps: 5}           # optional: system_version, toolset, max_steps
    tags: [smoke]                   # optional labels for --tag
    graders:
      tool_discipline:
        must_call: [tool_a, tool_b]
        required_before: {tool_b: [tool_a]}
      answer_contains: {phrases: [[expected, phrase]]}
      atif_valid: {}
```

Validation runs before execution and rejects unknown targets/graders/tools, bad input or fixture fields, `agent:` on non-agent targets, and duplicate case names within a dataset. Use `target: saved_trajectory` (`input: {path: ...}`) to replay and grade a saved ATIF JSON trace without calling a model.

## 2. Add a grader

```bash
just new grader latency_budget
```

Define `NAME`, `USES_JUDGE`, `Settings(GraderSettings)`, and `grade(settings, case, result, ctx) -> Grade`:

```python
from pydantic import PositiveInt
from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "latency_budget"
USES_JUDGE = False

class Settings(GraderSettings):
    max_ms: PositiveInt = 5000

def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    over = result.elapsed_ms > settings.max_ms
    reason = f"took {result.elapsed_ms}ms, budget {settings.max_ms}ms" if over else ""
    return pass_or_fail(NAME, reason, {"elapsed_ms": result.elapsed_ms})
```

- Set `USES_JUDGE = True` only when calling `evals.judge_client.ask_judge`.
- Fail explicitly if the target did not report the required field (`outcome`, `side_effects`, etc.).
- Put domain-specific graders in `examples/<name>/graders/`.

## 3. Add a target (eval level)

```bash
just new target uppercase_user
```

Define `NAME`, `Input(TargetInput | FixtureInput)`, `USES_AGENT_SETTINGS`, `TOOLS` (`tuple[str, ...]` or `None` to inherit `spec.all_tools`), `USES_MODEL`, and `invoke(case_input, ctx) -> TargetResult`:

```python
from evals.contracts import FixtureInput, RunContext, TargetResult

NAME = "uppercase_user"
USES_AGENT_SETTINGS = True
TOOLS = None
USES_MODEL = True

class Input(FixtureInput):
    prompt: str

def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    return ctx.spec.run_turns([case_input.prompt.upper()], case_input.fixtures, ctx)
```

## 4. Add a suite check

```bash
just new check no_errors
```

Define `NAME`, `Settings(CheckSettings)`, and `check(results: list[RunResult], settings: Settings) -> Grade`. Activate per run with `--set checks.<name>.<field>=<value>`; a failing check exits `1`.

## 5. Wire a new example agent

Create `examples/<name>/` with:
1. `agent/` — pure agent code (no `evals` imports; follow `src/agent/`) exposing model injection, per-run tools/toolsets, versioned prompts, `call_model`, and `max_steps`.
2. `app.py` — export `SPEC = AgentSpec(...)` using `turn_result`, `node_result`, and `tool_result` from `evals.agent_spec`.
3. `datasets/` — YAML datasets.
4. Optional `graders/`, `targets/`, `checks/`, and `negative_controls.py`.

Verify with:

```bash
just list <name>
just eval-negative <name>
just test
```
