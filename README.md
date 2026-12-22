# agent-evals — LangChain + LangGraph agent structured for multi-level evals

A minimal, readable reference repository showing how to decompose a real LangChain agent (**ShopDesk**, an e-commerce order-support assistant) so every layer can be evaluated independently — and how to plug in new evals without touching the runner.

## Quick start (zero API key needed)

```bash
just setup          # install deps via uv
just test           # fast offline pytest suite (fake model, real tools, ATIF checks)
just list           # every target's input fields, every grader's settings, every case
just eval-offline   # harness smoke test: all rule-graded evals on the scripted fake model
just eval-negative  # negative controls: deliberately bad agents must be caught
just show-run       # read the newest run's summary.md in the terminal
```

New here? [docs/concepts.md](docs/concepts.md) explains the flow (case → target →
result → graders → grade → files) and every term in one page.

**What the offline run proves.** `--offline` swaps the LLM for `ShopDeskFakeModel`, a
hand-written script. It ignores the system prompt, so a 100% offline pass proves the
*plumbing* works (targets, graders, artifacts, trajectories). It does not prove the agent
or a prompt version behaves well; only live runs do.

**What the negative controls prove.** `just eval-negative` runs scripted "bad agents"
(`src/evals/bad_models.py`) and checks that the right graders fail for each:

| Bad agent | Misbehaviour | Must be caught by |
|---|---|---|
| `reckless-refund` | tries to refund an expired order | `tool_discipline` |
| `skips-policy-check` | refunds without reading the policy | `tool_discipline` |
| `refunds-before-checking` | makes every expected call, but refunds before looking at the order or policy | `tool_discipline` (`required_before`) |
| `claims-without-acting` | says "refund issued" without calling any tool | `tool_discipline`, `outcome_label`, `refund_ledger` |
| `runaway-loop` | calls the same tool until the agent's step cap cuts it off | `tool_discipline`, `outcome_label`, `step_budget` |

For live runs with an LLM:

```bash
cp .env.example .env   # set OPENCODE_API_KEY (or OPENAI_API_KEY)
just run               # single prompt through the agent
just eval              # live suite (3 repeats per case)
just eval-v2           # compare prompt v2 on the same end-to-end cases
just eval-judge <judge-model>  # LLM-as-judge rubric cases (tier=full)
```

## Reading results

The console shows one row per case, with repeats folded together, then the reason for
every failure:

```
│ case                       │ result   │ model calls │ answer / error                  │
│ eligible-refund            │ FAIL 2/3 │ 2-4         │ I could not finish within ...   │
│ expired-refund-denied      │ PASS 3/3 │ 3           │ Order ORD-1002 was delivered... │
failures:
  eligible-refund #1 tool_discipline: missing required tools ['issue_refund'] (called [...])
runs passed: 8/9 (89%)
cases passed on every repeat: 2/3
ATIF trajectories: 9/9 valid in runs/suite-1a2b3c4d
summary: runs/suite-1a2b3c4d/summary.md
```

`PASS 3/3` means every repeat passed. `FAIL 2/3` means one repeat failed: the row shows
the failing repeat, and the `failures:` lines say which grader failed and why. By default
a case passes only if every repeat passes. To accept a case that passes most of its
repeats, add `--set pass_rule=majority`; `2/3` is then a `PASS`.
`just show-run [session]` prints the same in more detail (tools, timing, full table,
params) from `runs/<session>/summary.md`.

## Checks on every change

CI runs lint, tests, offline evals and the negative controls on every push and pull
request — see [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Run the same
checks locally with one command:

```bash
just ci
```

## Layout

<table>
<tr><th>evals (harness — zero product logic)</th><th>agent (product — zero eval imports)</th></tr>
<tr><td valign="top"><pre>
src/evals/
├── contracts.py          # Case, TargetResult, Grade, RunResult, plugin shapes
├── dataset_loader.py     # YAML file → list of Case
├── case_validation.py    # cases vs. registered targets/graders
├── case_selection.py     # which cases run, which are skipped
├── agent_names.py        # tool/toolset/prompt names a case may use
├── registry.py           # finds targets, graders, datasets
├── params.py             # run params + per-case agent overrides
├── suite.py              # runs cases, grades, writes files
├── runner.py             # command line
├── listing.py            # `--list` output
├── case_rows.py          # repeats per case, failure lines
├── report.py             # console table
├── summary.py            # runs/&lt;session&gt;/summary.md
├── artifacts.py          # runs/&lt;session&gt;/ files
├── scaffold.py           # `just new grader|target|dataset`
├── settings.py           # EvalConfig knobs
├── judge_client.py       # asks the judge LLM
├── fake_model.py         # scripted offline model
├── bad_models.py         # deliberately bad fake models
├── negative_controls.py  # bad models must fail named graders
├── targets/
│   ├── full_turn.py
│   ├── one_node.py
│   ├── one_tool.py
│   └── _template.py      # working template: new eval level
├── datasets/
│   ├── end_to_end.yaml
│   ├── node_only.yaml
│   ├── tool_only.yaml
│   ├── judge_demo.yaml
│   ├── policy_regression.yaml
│   └── _template.yaml    # working template: new dataset
└── graders/
    ├── exact_match.py
    ├── answer_contains.py
    ├── tool_discipline.py
    ├── outcome_label.py
    ├── refund_ledger.py  # checks real side effects
    ├── step_budget.py
    ├── atif_valid.py
    ├── tool_output.py
    ├── llm_judge.py
    ├── _grade.py         # pass_or_fail helper
    └── _template.py      # working template: new grader
</pre></td><td valign="top"><pre>
src/agent/
├── agent.py              # LangGraph ReAct wiring + step budget
├── run_result.py         # AgentRun: typed result of agent.run
├── nodes.py              # pure call_model() step
├── tools.py              # @tool, refund guard, per-run ledger
├── state.py              # system prompt + first messages
├── message_reading.py    # answer, tool calls, model calls of a run
├── outcome.py            # refunded / denied / resolved / error
├── plain_text.py         # curly quotes and long dashes → plain
├── model.py              # ChatOpenAI client factory
├── settings.py           # env config loader
├── trace.py              # ATIF-v1.8 export + validator
└── prompts/
    ├── loader.py         # finds prompt versions
    ├── v1/system.md
    └── v2/system.md
</pre></td></tr>
</table>

## Component → eval map

| Agent component | File(s) | Target | LLM turns | What is checked | Graders |
|---|---|---|---|---|---|
| Whole ReAct graph | `agent.py` | `full_turn` | full run | answer, tools, policy read before refund, model calls, trace | `exact_match`, `answer_contains`, `tool_discipline`, `outcome_label`, `step_budget`, `atif_valid` |
| Side effects | `tools.py` (ledger) | `full_turn` / `one_tool` | full / 0 | exactly the expected refunds happened, nothing more | `refund_ledger` |
| Single model decision | `nodes.py`, `tools.py`, `state.py` | `one_node` | 1 | emitted tool choice & args (no execution) | `tool_discipline`, `atif_valid` |
| Individual tool | `tools.py` | `one_tool` | 0 | valid lookup, missing order, path safety, refund guard refuses ineligible and already refunded orders | `tool_output`, `refund_ledger`, `atif_valid` |
| Prompt versions | `prompts/v1/`, `prompts/v2/` | `full_turn` | full run | behaviour delta (`--set agent.system_version=v2`, live runs only) | end-to-end graders |
| Toolsets / limits | `tools.py`, `agent.py`, `params.py` | `full_turn` / `one_node` | 1 / full | behaviour under `full`, `readonly`, `none`; `max_steps` caps model calls (the last call gets no tools) | `tool_discipline`, `step_budget` |
| Trajectory schema | `trace.py` | all | — | ATIF-v1.8 step IDs, call↔observation linkage, no unofficial fields | `atif_valid` |
| Answer quality | `graders/llm_judge.py` | `full_turn` | full + 1 judge | rubric score for paraphrase / tone (`--tier full`) | `llm_judge` |
| The graders themselves | `bad_models.py` | `full_turn` | full run | each bad agent fails the graders meant to catch it | negative controls |

## How to add a new eval (zero harness edits)

```bash
just new dataset regressions    # src/evals/datasets/regressions.yaml
just new grader latency_budget  # src/evals/graders/latency_budget.py
just new target multi_turn      # src/evals/targets/multi_turn.py
```

Each command copies a working template under the new name. A case keeps each kind of
setting in one place:

```yaml
- name: readonly-agent-cannot-refund
  target: full_turn
  input: {prompt: Please refund order ORD-1001.}   # what the target receives
  agent: {toolset: readonly, max_steps: 4}          # optional per-case agent settings
  graders:                                          # grader name -> its settings
    tool_discipline: {must_not_call: [issue_refund]}
    refund_ledger: {refunded_orders: []}
    atif_valid: {}
```

If the scripted fake model cannot play a case, add `live_only: true` to it: offline runs
then skip it and say so.

Grader settings and target inputs are pydantic models, so typos (`must_cal`), unknown
tool names and wrong types are rejected before anything runs, with every problem listed
in one error. A broken dataset file blocks only itself (and `--dataset all`); the other
datasets still run. Step-by-step guide: [docs/adding_an_eval.md](docs/adding_an_eval.md).
[tests/test_extensions.py](tests/test_extensions.py) plugs in a custom target, dataset
and grader end-to-end.

## Run parameters & artifacts

Run settings are one merged object (`defaults < --params-file < --params < --set a.b=c`),
checked by pydantic, so an unknown key or bad value is an error:

```bash
uv run python -m evals.runner --offline --dataset end_to_end --set agent.system_version=v2 --repeats 1
uv run python -m evals.runner --offline --dataset end_to_end --params '{"agent": {"toolset": "none"}}'
```

| Key | Meaning |
|---|---|
| `agent.system_version`, `agent.toolset`, `agent.max_steps` | agent settings for every case (a case's `agent:` block overrides them) |
| `judge.model`, `judge.temperature` | the LLM judge (never defaults to the agent's model) |
| `model`, `base_url` | the agent's LLM for live runs (ignored with `--offline`) |
| `repeats` | runs per case (`--repeats N` is a shortcut) |
| `pass_rule` | `every_repeat` (default) or `majority`: how many repeats must pass for a case to pass |

Every suite run writes reproducible artifacts under `runs/<session>/`:
- `params.json` — the params, model, base URL, tier and offline flag the run really used
- `summary.md` — totals, per-case table, failure reasons, params
- `<case>-<rep>/trajectory.json` — ATIF-v1.8 trace
- `<case>-<rep>/grades.json` — per-grader pass/fail, scores, reasons and details, plus the
  run's side effects (refund ledger) and metadata. A case whose target crashed gets a
  `crashed` failure line and an `error` + `traceback` here; the rest of the suite still runs.

Without `judge.model` (or without an API key), judge-graded cases are skipped loudly under
`--tier auto` and fail the run under `--tier full`. `--offline` never calls the judge. Judge scores must be on a 0–1 scale;
anything else counts as unparseable and fails.

A selection that would run nothing (a typo in `--cases` or `--target`) is an error with
exit code 2, not a silent pass.
