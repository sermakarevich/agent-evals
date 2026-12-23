# Concepts: how one eval run flows

Read this first. It names every moving part once, so the rest of the code and
docs make sense.

## The flow

```mermaid
flowchart LR
    D["dataset<br/>(YAML file)"] -->|holds many| C[case]
    P["params<br/>(defaults < --params-file < --params < --set < --repeats)"] --> X[RunContext]
    C -->|"agent: overrides"| X
    C -->|"input:"| T[target]
    X --> T
    T -->|runs the agent or one piece of it| R[TargetResult]
    R --> G1[grader]
    R --> G2[grader]
    C -->|"graders: {name: settings}"| G1
    C --> G2
    G1 --> GR[Grade]
    G2 --> GR
    GR --> RR["RunResult<br/>(one per case per repeat)"]
    RR --> A["runs/&lt;session&gt;/<br/>params.json, summary.md,<br/>&lt;dataset&gt;/&lt;case&gt;-&lt;repeat&gt;/trajectory.json + grades.json"]
    RR --> CON[console table + failures]
```

In words:

1. Discovery finds every **target**, **grader** and **dataset** on start-up, recursively
   (any folder or file starting with `_` is skipped; datasets live in the top-level
   `datasets/` folder, and a file at `datasets/sub/file.yaml` is dataset `sub/file`), and
   checks every case against them. A broken dataset file blocks only itself and
   `--dataset all`.
2. **Params** (the run-wide settings) are merged and turned into a
   **RunContext**. A case's `agent:` block can override the agent settings for
   that case only.
3. The case's **target** gets the case's `input:` plus the context, runs the
   thing under test, and returns a **TargetResult**: the answer, tool calls,
   model-call count, outcome label, side effects and an ATIF trajectory.
4. Each **grader** named under the case's `graders:` receives its own settings
   and the result, and returns a **Grade** (pass/fail, score, reason).
5. The run is repeated `repeats` times. Each repeat is one **RunResult**. The
   **pass rule** decides how many repeats must pass.
6. Everything is written to `runs/<session>/` and summarised in the console and
   in `summary.md`.

## Glossary

| Term | Meaning | Where |
| --- | --- | --- |
| **Agent** | The product being tested (ShopDesk). It never imports eval code. | `src/agent/` |
| **Target** | One way to run the agent: a whole turn, a conversation, one model decision, or one tool. Defines `NAME`, `Input`, `USES_AGENT_SETTINGS`, `TOOLS`, `USES_MODEL`, and `invoke`. | `src/evals/targets/` |
| **Dataset** | A YAML file with a name and a list of cases. Its name must match its path under `datasets/` (for example `sub/file`). | `datasets/` |
| **Case** | One test: `name`, `target`, `input`, `graders`, and optional `agent`, `live_only`, `tags` and `metadata`. Case names are scoped by dataset, so two datasets may reuse one. | YAML |
| **Live only** | `live_only: true` on a case skips it offline, because the scripted fake model cannot play it. | `case.live_only` |
| **Input** | What the target receives (e.g. `prompt`). Each target defines its own fields. | `case.input` |
| **Orders** | Optional `orders:` in a case's input: test data only this case sees, added to `data/orders.json`. | `src/evals/targets/_shop.py` |
| **Agent overrides** | Per-case `system_version`, `toolset`, `max_steps`. Only allowed on targets that run the agent. | `case.agent` |
| **Grader** | One rule that checks a result. Defines `NAME`, `Settings`, `grade`, and `USES_JUDGE`. | `src/evals/graders/` |
| **Grader settings** | The facts a grader checks for this case, e.g. `must_call: [lookup_order]`. Typos are rejected. | `case.graders.<name>` |
| **Params** | Run-wide settings: `model`, `base_url`, `agent.*`, `judge.*`, `repeats`, `pass_rule`. Saved to `params.json`. | `src/evals/params.py` |
| **RunContext** | The final settings one case runs with (params plus that case's agent overrides). | `src/evals/contracts.py` |
| **TargetResult** | What a target returns: answer, tool calls, model calls, outcome, side effects, trajectory. What a target cannot know stays empty, and a grader that needs it fails. | `src/evals/contracts.py` |
| **Outcome** | One label for how the turn ended: `refunded` (from the ledger, not the wording), `resolved` (answered, no refund) or `error` (no answer). Whether a refusal was right is checked by `refund_ledger`, `answer_contains` and the judge. | `src/agent/outcome.py` |
| **Grade** | One grader's verdict: pass/fail, score, reason, details. | `src/evals/contracts.py` |
| **RunResult** | One case, one repeat: all grades, failure reasons, or the crash error. | `src/evals/contracts.py` |
| **Repeat** | Running the same case again. LLMs vary, so a case shows `PASS 3/3` or `FAIL 2/3`. | `params.repeats` |
| **Pass rule** | `every_repeat` (default) or `majority`: how many repeats must pass for the case to pass. | `params.pass_rule` |
| **Tier** | Which graders may run: `fast` skips the LLM judge, `full` requires it, `auto` runs it when possible. Offline runs never call it. [README](../README.md#the-llm-judge) has the full table. | `--tier` |
| **Session** | One suite run and its folder `runs/<session>/`. | `src/evals/reporting/artifacts.py` |
| **Trajectory (ATIF)** | A standard JSON record of every step the agent took, with token counts when the model reports them. Checked by `atif_valid`. | `src/agent/trace/` |
| **Side effects** | What the run changed outside the answer, e.g. the refund ledger. Checked by `refund_ledger`. | `TargetResult.side_effects` |
| **Fake model** | A scripted stand-in for the LLM, so the harness runs offline. Proves the plumbing, not agent quality. | `src/evals/fake_models/shopdesk.py` |
| **Negative control** | A deliberately bad fake model that must fail named graders. It proves the graders can catch real mistakes. | `src/evals/negative_controls.py` |

## Which file does what (harness)

| Step | File |
| --- | --- |
| Find components, keep them by name | `discovery.py`, `registry.py` |
| Read and check cases | `cases/yaml_document.py`, `cases/loader.py`, `cases/validation.py` |
| Shapes of cases, results, plugins | `contracts.py` |
| Names from the agent that cases may use | `agent_names.py` |
| Merge params, build the context | `params.py` |
| Pick the cases to run or skip | `cases/selection.py` |
| Ask the judge LLM | `judge_client.py` |
| Run cases, grade them, write files | `suite.py`, `reporting/artifacts.py` |
| Group repeats per case, failure lines | `reporting/rows.py` |
| Console output / `summary.md` | `reporting/console.py` / `reporting/summary.py` |
| Command line | `runner.py` (evals), `reporting/listing.py` (`--list`) |
| New component from a template | `scaffold.py` (`just new ...`) |
| Prove the graders have teeth | `fake_models/bad_agents.py`, `negative_controls.py` |
