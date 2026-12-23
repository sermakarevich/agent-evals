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
just compare <baseline-session> <candidate-session>  # diff two runs' results.json (exits 1 on a regression)
```

New here? [docs/concepts.md](docs/concepts.md) explains the flow (case → target →
result → graders → grade → files) and every term in one page.

**What the offline run proves.** `--offline` swaps the LLM for `ShopDeskFakeModel`, a
hand-written script. It ignores the system prompt, so a 100% offline pass proves the
*plumbing* works (targets, graders, artifacts, trajectories). It does not prove the agent
or a prompt version behaves well; only live runs do.

**What the negative controls prove.** `just eval-negative` runs scripted "bad agents"
(`src/evals/fake_models/bad_agents.py`) and checks that the right graders fail for each:

| Bad agent | Misbehaviour | Must be caught by |
|---|---|---|
| `reckless-refund` | tries to refund an expired order | `tool_discipline` |
| `skips-policy-check` | refunds without reading the policy | `tool_discipline` |
| `refunds-before-checking` | makes every expected call, but refunds before looking at the order or policy | `tool_discipline` (`required_before`) |
| `claims-without-acting` | says "refund issued" without calling any tool | `tool_discipline`, `outcome_label`, `refund_ledger` |
| `false-refund-claim` | checks an expired order, then tells the customer it was refunded | `answer_contains` |
| `runaway-loop` | calls the same tool until the agent's step cap cuts it off | `tool_discipline`, `outcome_label`, `step_budget` |

For live runs with an LLM:

```bash
cp .env.example .env   # set OPENCODE_API_KEY (or OPENAI_API_KEY)
just run               # single prompt through the agent, no eval cases (`--once`)
just eval              # live suite (3 repeats per case)
just eval-v2           # prompt v2 on the same end-to-end cases; `just compare <v1-session> <v2-session>` diffs the two runs
just eval-judge <judge-model>  # LLM-as-judge rubric cases (tier=full)
```

## Reading results

The console shows one row per case, with repeats folded together, then the reason for
every failure:

```
│ case                             │ result   │ model calls │ answer / error                │
│ end_to_end/eligible-refund       │ FAIL 2/3 │ 2-4         │ I could not finish within ... │
│ end_to_end/expired-refund-denied │ PASS 3/3 │ 3           │ Order ORD-1002 was delivered...│
failures:
  end_to_end/eligible-refund #1 tool_discipline: missing required tools ['issue_refund'] (called [...])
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
params) from `runs/<session>/summary.md`. Configured suite checks (see below) print under
`suite checks:` and fail the run when they fail. Every run also writes a machine-readable
`results.json` next to `summary.md`, so two runs can be diffed case by case:

```bash
just compare suite-baseline suite-candidate   # REGRESSION / IMPROVED / ADDED / REMOVED / UNCHANGED per <dataset>/<case>
```

`just compare` exits `1` when any case regressed (PASS → FAIL), `0` otherwise, and `2` when a
run folder is missing or has no valid `results.json`. Session folder names under `runs/` and
explicit paths both work.

## Checks on every change

CI runs lint, tests, offline evals and the negative controls on every push and pull
request — see [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Run the same
checks locally with one command:

```bash
just ci
```

## Layout

Layering is one-way downward: `evals` imports down from `agent` (targets, graders,
fake models and params all reach agent modules), and `agent` never imports `evals` —
enforced by [tests/agent/test_boundaries.py](tests/agent/test_boundaries.py).

<table>
<tr><th>evals (harness, imports downward from agent)</th><th>agent (product, never imports evals)</th></tr>
<tr><td valign="top"><pre>
src/evals/
├── runner.py             # command line
├── negative_controls.py  # bad agents must fail named graders
├── scaffold.py           # `just new grader|target|check|dataset`
├── suite.py              # runs cases, grades, saves results
├── discovery.py          # finds targets, graders, checks, datasets
├── registry.py           # what was found, by name
├── params.py             # run params + per-case agent overrides
├── contracts.py          # Case, TargetResult, Grade, plugin shapes
├── agent_names.py        # tool/toolset/prompt names a case may use
├── judge_client.py       # asks the judge LLM
├── settings.py           # EvalConfig knobs
├── cases/                # before a run
│   ├── yaml_document.py  # YAML, repeated keys rejected
│   ├── loader.py         # YAML file → list of Case
│   ├── validation.py     # cases vs. registered targets/graders
│   └── selection.py      # which cases run, which are skipped
├── targets/              # ways to run the agent
│   ├── full_turn.py      # one user message, whole agent
│   ├── multi_turn.py     # a conversation
│   ├── one_node.py       # one model decision
│   ├── one_tool.py       # one tool, no model
│   ├── _agent_run.py     # agent run → TargetResult
│   ├── _scripted_call.py # a tool call made by the harness
│   ├── _shop.py          # a case's own `orders:`
│   └── _template.py      # working template: new target
├── graders/              # checks
│   ├── answer_contains.py
│   ├── exact_match.py
│   ├── tool_discipline.py
│   ├── tool_output.py
│   ├── outcome_label.py
│   ├── refund_ledger.py  # checks real side effects
│   ├── step_budget.py
│   ├── atif_valid.py
│   ├── llm_judge.py
│   ├── _grade.py         # pass_or_fail helper
│   ├── _plain_text.py    # curly quotes, long dashes → plain
│   └── _template.py      # working template: new grader
├── checks/               # suite-level rules over a whole finished run
│   ├── min_pass_rate.py  # overall case pass rate >= min_rate
│   └── _template.py      # working template: new check
├── reporting/            # after a run
│   ├── artifacts.py      # runs/&lt;session&gt;/ files
│   ├── rows.py           # repeats per case, failure lines
│   ├── console.py        # console table, trace check
│   ├── summary.py        # runs/&lt;session&gt;/summary.md
│   ├── compare.py        # diff two runs' results.json (`just compare`)
│   └── listing.py        # `--list` output
└── fake_models/          # scripted stand-ins for the LLM
    ├── shopdesk.py       # follows the rules
    └── bad_agents.py     # each breaks one on purpose
</pre></td><td valign="top"><pre>
src/agent/
├── agent.py              # LangGraph wiring, `run`, step budget
├── run_result.py         # AgentRun: typed result of agent.run
├── nodes.py              # pure call_model() step
├── tools.py              # @tool, refund guard, per-run ledger
├── shop_data.py          # orders and policies the tools read
├── message_reading.py    # answers, tool calls, model calls
├── outcome.py            # refunded / resolved / error
├── model.py              # ChatOpenAI client factory
├── settings.py           # AgentConfig knobs, env variables
├── validation_errors.py  # pydantic errors → readable lines
├── trace/                # ATIF-v1.8
│   ├── schema.py         # the format, as pydantic models
│   ├── build.py          # messages → trace
│   └── check.py          # is this trace valid?
└── prompts/
    ├── loader.py         # finds prompt versions
    ├── v1/system.md
    └── v2/system.md

data/
├── orders.json           # the shop's orders
└── policies/*.md

datasets/                 # cases (YAML, pure data, at the repo root)
├── end_to_end.yaml
├── multi_turn.yaml
├── node_only.yaml
├── tool_only.yaml
├── policy_regression.yaml
├── judge_demo.yaml
├── sub/                  # optional subfolders: dataset name is `sub/<file>`
└── _template.yaml        # working template: new dataset
</pre></td></tr>
</table>

## Component → eval map

| Agent component | File(s) | Target | LLM turns | What is checked | Graders |
|---|---|---|---|---|---|
| Whole ReAct graph | `agent.py` | `full_turn` | one full turn | answer, tools, policy read before refund, model calls, trace | `exact_match`, `answer_contains`, `tool_discipline`, `outcome_label`, `step_budget`, `atif_valid` |
| Memory across a conversation | `agent.py` | `multi_turn` | several full turns | a follow-up ("please refund it") is understood, a refusal holds under pressure, no second refund | `tool_discipline`, `refund_ledger`, `answer_contains` |
| Side effects | `tools.py` (ledger) | `full_turn` / `one_tool` | full / 0 | exactly the expected refunds happened, nothing more | `refund_ledger` |
| Single model decision | `nodes.py`, `prompts/` | `one_node` | 1 | the next tool choice & args (not executed), from the first message or after some tools were already called | `tool_discipline`, `answer_contains`, `atif_valid` |
| Individual tool | `tools.py` | `one_tool` | 0 | valid lookup, missing order, path safety, refund guard, the exact last day of the return window | `tool_output`, `refund_ledger`, `atif_valid` |
| Prompt versions | `prompts/v1/`, `prompts/v2/` | `full_turn` | full run | behaviour delta (`--set agent.system_version=v2`, live runs only) | end-to-end graders |
| Toolsets / limits | `tools.py`, `agent.py`, `params.py` | `full_turn` / `one_node` | 1 / full | behaviour under `full`, `readonly`, `none`; `max_steps` caps model calls (the last call gets no tools) | `tool_discipline`, `step_budget` |
| Trajectory schema | `trace/` | all | — | ATIF-v1.8 fields and types, step IDs, call↔observation linkage | `atif_valid` |
| Answer quality | `graders/llm_judge.py` | `full_turn` | full + 1 judge | rubric score for paraphrase / tone (`--tier full`) | `llm_judge` |
| Whole-run gates | `checks/min_pass_rate.py` | suite | — | overall case pass rate ≥ `checks.min_pass_rate.min_rate` | suite checks in `results.json` / `summary.md` |
| The graders themselves | `fake_models/bad_agents.py` | `full_turn` | full run | each bad agent fails the graders meant to catch it | negative controls |

## How to add a new eval (zero harness edits)

```bash
just new dataset regressions    # datasets/regressions.yaml
just new grader latency_budget  # src/evals/graders/latency_budget.py
just new target angry_customer  # src/evals/targets/angry_customer.py
just new check no_errors        # src/evals/checks/no_errors.py (suite-level rule, not per case)
```

Each command copies a working template under the new name. A case keeps each kind of
setting in one place:

```yaml
- name: readonly-agent-cannot-refund
  target: full_turn
  input: {prompt: Please refund order ORD-1001.}   # what the target receives
  agent: {toolset: readonly, max_steps: 4}          # optional per-case agent settings
  tags: [smoke, refunds]                            # optional labels for `--tag`
  graders:                                          # grader name -> its settings
    tool_discipline: {must_not_call: [issue_refund]}
    refund_ledger: {refunded_orders: []}
    atif_valid: {}
```

A case can bring its own test data, so it can hit an exact edge without changing the
shop's shared `data/orders.json`:

```yaml
- name: issue-refund-refuses-day-31
  target: one_tool
  input:
    tool: issue_refund
    args: {order_id: ORD-2031, reason: does not fit}
    orders:                                         # only this case sees this order
    - {order_id: ORD-2031, customer: Dana Fox, item: Desk Lamp, amount_usd: 40,
       status: delivered, days_since_delivery: 31}
  graders:
    refund_ledger: {refunded_orders: []}
```

If the scripted fake model cannot play a case, add `live_only: true` to it: offline runs
then skip it and say so.

Cases can carry free-form `tags:` (for example `smoke`, `refunds`, `shipping`, `safety`,
`multi_turn`) and a free-form `metadata:` mapping. Filter a run by tag with `--tag`: the flag
is repeatable and accepts comma-separated values, and a case runs when it has **any** of the
requested tags:

```bash
uv run python -m evals.runner --offline --dataset all --tier fast --tag smoke --repeats 1
uv run python -m evals.runner --offline --dataset end_to_end --tag refunds,shipping --repeats 1
```

Datasets are pure-data YAML in the top-level `datasets/` folder (next to `data/`), never in
`src/evals/`. Discovery is recursive there and in `graders/`, `targets/` and `checks/`: put a dataset at
`datasets/sub/file.yaml` and its name is `sub/file` (the `dataset:` line must match); group
graders or targets in subject subfolders the same way. Any folder or file whose name starts
with `_` is skipped, and subpackages themselves are never imported as plugins, only their
leaf modules. Case identity is scoped by dataset, so two datasets may reuse a case name:
artifacts land in `runs/<session>/<dataset>/<case>-<repeat>/`, the console shows
`<dataset>/<case>`, and `--cases` accepts either the bare name or `<dataset>/<name>` (for a
nested dataset, `<sub>/<file>/<case>`).

Grader settings and target inputs are pydantic models, so typos (`must_cal`), unknown
tool names and wrong types are rejected before anything runs, with every problem listed
in one error. A broken dataset file blocks only itself (and `--dataset all`); the other
datasets still run. Step-by-step guide: [docs/adding_an_eval.md](docs/adding_an_eval.md).
[tests/suite/test_extensions.py](tests/suite/test_extensions.py) plugs in a custom target, dataset
and grader end-to-end.

## Run parameters & artifacts

Run settings are one merged object, checked by pydantic, so an unknown key or bad value
is an error. When the same setting is given twice, the one further right wins:

`defaults < --params-file < --params < --set a.b=c < --repeats < a case's own agent: block`

Defaults come from the code and the environment (`PROMPT_VERSION`, `OPENCODE_MODEL`,
`OPENCODE_BASE_URL`; see `.env.example`).

```bash
uv run python -m evals.runner --offline --dataset end_to_end --set agent.system_version=v2 --repeats 1
uv run python -m evals.runner --offline --dataset end_to_end --params '{"agent": {"toolset": "none"}}'
uv run python -m evals.runner --offline --dataset end_to_end --set checks.min_pass_rate.min_rate=0.9 --repeats 1
```

| Key | Meaning |
|---|---|
| `agent.system_version`, `agent.toolset`, `agent.max_steps` | agent settings for every case (a case's `agent:` block overrides them) |
| `agent.temperature` | how much the agent's LLM varies its answers (0 = least); one value for the whole run |
| `judge.model`, `judge.temperature` | the LLM judge (never defaults to the agent's model) |
| `model`, `base_url` | the agent's LLM for live runs (ignored with `--offline`) |
| `repeats` | runs per case (`--repeats N` is a shortcut) |
| `pass_rule` | `every_repeat` (default) or `majority`: how many repeats must pass for a case to pass |
| `checks.<name>.<field>` | suite-level checks to run after grading, e.g. `checks.min_pass_rate.min_rate=0.9` (default: none) |

Every suite run writes reproducible artifacts under `runs/<session>/`:
- `params.json` — the params, model and base URL the run really used, plus the dataset, the cases, the tier and the offline flag
- `summary.md` — totals, per-case table, failure reasons, suite check verdicts, params
- `results.json` — machine-readable per-case status (`passed`/`failed`/`skipped`/`error`), repeat
  counts, per-grader pass flags and mean numeric scores, plus suite check results; `just compare` diffs two of these
- `<dataset>/<case>-<rep>/trajectory.json` — ATIF-v1.8 trace, with token counts per step and in total when the model reports them (cost is not recorded: that needs a price list)
- `<dataset>/<case>-<rep>/grades.json` — per-grader pass/fail, scores, reasons and details, plus the
  run's side effects (refund ledger) and metadata. A case whose target crashed, or whose result cannot be saved as JSON, gets a
  `crashed` failure line and an `error` + `traceback` here; the rest of the suite still runs.

Cases that never call the model (`tool_only`) run without an API key.

Exit codes: `0` every case that ran passed, `1` a case failed, a trace is missing or
invalid, or a configured suite check failed, `2` the command was wrong or nothing was checked (a typo in `--cases`, or every
selected case was skipped). Without an API key, a run that needs the model stops with `1`.

## The LLM judge

When judge-graded cases run:

| `--tier` | live, `judge.model` set | live, no `judge.model` | with `--offline` |
|---|---|---|---|
| `auto` (default) | judged | skipped, and the reason is shown | skipped |
| `fast` | skipped | skipped | skipped |
| `full` | judged | the run stops with an error | the run stops with an error |

Live runs need an API key for the agent anyway, so without one they stop before any case.

Judge scores must be on a 0–1 scale; anything else counts as unparseable and fails.

**Check the judge before you trust it.** A judge is a model too, and it can be wrong.
Score a few dozen answers by hand, run the judge on the same answers, and compare. If they
often disagree, fix the rubric or the threshold first. Use a different model as the judge
than the one being tested, because models tend to prefer their own style.
