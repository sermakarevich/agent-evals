# Adding an eval (no harness edits)

You add an eval by adding one file. You never edit `runner.py` or `suite.py`.
New to the words used here? Read [concepts.md](concepts.md) first.

The registry scans three folders and loads every file whose name does not
start with `_`. Files starting with `_` are working templates.

| Folder | What it holds | Create one with |
| --- | --- | --- |
| `src/evals/graders/` | Checks (one rule each) | `just new grader <name>` |
| `src/evals/datasets/` | Test cases (YAML, data only) | `just new dataset <name>` |
| `src/evals/targets/` | Ways to run the agent (eval levels) | `just new target <name>` |

`just new` copies the template, renames it, and refuses to overwrite an
existing file. The copy runs as-is, so you can start from something that works.

## 1. Add a dataset (the most common case)

A dataset is a `dataset` name plus a list of `cases`. Each case says what to
run and which graders check it. Each kind of setting has exactly one place:

```yaml
dataset: policy_regression          # must equal the file name
cases:
  - name: eligible-refund-cites-return-policy
    target: full_turn               # what to run
    input:                          # what the target receives
      prompt: Please refund my order ORD-1001, the headphones arrived scratched.
    agent:                          # optional: per-case agent settings
      max_steps: 6
    graders:                        # grader name -> its settings
      tool_discipline:
        must_call: [lookup_order, read_policy, issue_refund]
        required_before:            # check first, then refund
          issue_refund: [lookup_order, read_policy]
      answer_contains:
        phrases: [[30 days, 30-day]]  # a nested list: any one of these
      atif_valid: {}                # {} = no settings
```

Steps:

1. `just new dataset regressions` creates `src/evals/datasets/regressions.yaml`.
2. Replace the example cases with yours. `just list` shows every target's input
   fields and every grader's settings (`?` means optional).
3. Run it: `uv run python -m evals.runner --offline --dataset regressions --repeats 1`.
4. If the run says `the offline fake model has no script for ...`, add
   `live_only: true` to the case (it is then skipped offline), or teach
   `src/evals/fake_model.py` to answer it.

### What is checked before anything runs

Every case is checked when the registry loads it. A broken file blocks only
itself and `--dataset all`. All its problems are reported together in one error, each with its path (for example
`cases.0.graders.tool_discipline.must_cal: Extra inputs are not permitted`):

- the YAML shape is wrong (missing `name`, `graders` not a mapping, an unknown key);
- the `target` or a grader does not exist;
- `input` misses a field the target needs, or has one it does not read;
- a grader setting is unknown, missing, or the wrong type (catches typos like
  `must_cal`, tool names like `lookup_ordr`, outcomes like `refundd`);
- a grader has nothing to check (for example `tool_discipline: {}`);
- a `one_tool` case names a tool that does not exist;
- the case name could not be a folder name (spaces, `/`, a leading `.`);
- `agent:` is set on a target that does not run the agent (`one_tool`), where
  it would be silently ignored;
- two cases share a name.

### Built-in graders

| Grader | Settings | Checks |
| --- | --- | --- |
| `exact_match` | `answer` | the answer equals this text (ignoring case and outer spaces) |
| `answer_contains` | `phrases` | every phrase appears in the answer (ignoring case, curly quotes and long dashes); a nested list means any one of its phrases |
| `tool_discipline` | `must_call?`, `must_not_call?`, `expected_args?`, `required_before?`, `forbid_all_tools?` (at least one) | which tools were called, with which arguments, in which order |
| `outcome_label` | `outcome` | the agent's outcome label (e.g. `refunded`, `denied`) |
| `refund_ledger` | `refunded_orders` | exactly these refunds really happened |
| `step_budget` | `max_steps` | the run needed at most this many model calls |
| `tool_output` | `exact?`, `contains` | the tool's raw output (for `one_tool`) |
| `atif_valid` | — | the trajectory is valid ATIF-v1.8 |
| `llm_judge` | `rubric`, `rubric_version?`, `reference_answer?`, `threshold?` | an LLM scores the answer against a rubric (`--tier full`) |

Tips:

- `answer_contains` looks for exact text, and a real model words things its own
  way. Check short facts (`ORD-1002`), and list the usual wordings together:
  `[30 days, 30-day]`.
- `required_before` counts model calls. Two tools called in the same model call
  do not count as one before the other, because the model had not yet seen the
  first result.
- Keep `step_budget` below the agent's own cap (`agent.max_steps`, 6 by
  default). The agent always stops at its cap, so a budget that is equal or
  higher can never fail. A test checks this for every dataset.

## 2. Add a grader

A grader is one rule: "did this result pass?" A grader module defines three
things:

```python
NAME = "latency_budget"                  # the key cases use under graders:


class Settings(GraderSettings):          # this grader's per-case settings
    max_ms: PositiveInt = 5000


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    over = result.elapsed_ms > settings.max_ms
    failure = f"took {result.elapsed_ms}ms, budget {settings.max_ms}ms" if over else ""
    return pass_or_fail(NAME, failure, {"elapsed_ms": result.elapsed_ms})
```

Steps:

1. `just new grader latency_budget` creates `src/evals/graders/latency_budget.py`.
2. Describe the settings as pydantic fields. Pydantic rejects unknown keys, so a
   typo in a case can never pass silently. Use a validator for rules such as
   "set at least one of ...".
3. Write `grade`. `pass_or_fail(NAME, failure_reason)` passes when the reason is
   empty. Put anything useful for debugging in `details`; it lands in
   `grades.json`. If the target did not report what you need, fail: a check
   with no data must never pass.
4. Use it in a case: `graders: {latency_budget: {max_ms: 2000}}`.

If your grader crashes, only its own grade fails (`grader crashed: ...`); the
other graders and cases still run.

A grader that asks an LLM also sets `USES_JUDGE = True` and calls
`evals.judge_client.ask_judge`. Offline and fast runs then skip its cases.

## 3. Add a target

A target is a new way to run the thing under test (for example a multi-turn
chat or a retrieval step). A target module defines four things:

- `NAME`: the value cases use in `target:`.
- `Input`: a pydantic model of `case.input`.
- `USES_AGENT_SETTINGS`: `True` if it runs the agent, so a case's `agent:`
  block applies (it reaches you already merged into `ctx`).
- `invoke(case_input, ctx) -> TargetResult`.

Steps:

1. `just new target multi_turn` creates `src/evals/targets/multi_turn.py`.
2. Return a valid ATIF `trajectory` (build it with `agent.trace.to_atif`) so
   `atif_valid` and `step_budget` work unchanged. Get `tool_calls` and
   `model_calls` from `agent.message_reading`. Put anything the run changed in
   the outside world in `side_effects`, so graders can check it.

If `invoke` raises, that case becomes a `crashed` row with the error and its
traceback saved to `grades.json`; the rest of the suite still runs.

## Check it worked

```bash
just list            # your component and its fields appear
just eval-offline    # every dataset on the scripted fake model
just eval-negative   # the bad agents are still caught
just test
```

If a name is missing: check the file name has no leading `_`, and that `NAME`
(or `dataset:`) matches what cases and the command line use.

## Prove a new grader has teeth

A grader that never fails is useless. Add a negative control in
`src/evals/negative_controls.py`: a fake model from `src/evals/bad_models.py`
that misbehaves on purpose, a case, and the graders that must fail.
`just eval-negative` (and CI) fails if any of them passes by mistake.

See [tests/test_extensions.py](../tests/test_extensions.py) for a runnable test
that plugs in a custom target, dataset and grader end-to-end.
