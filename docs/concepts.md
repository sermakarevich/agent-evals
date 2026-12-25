# Concepts

## Execution flow

```mermaid
flowchart LR
    S[AgentSpec] --> R[Registry]
    D[YAML dataset] --> C[Case]
    P["RunParams<br/>(defaults < file < json < --set)"] --> X[RunContext]
    C -->|agent overrides| X
    C -->|input| T[Target]
    X --> T
    T --> TR[TargetResult]
    TR --> G[Graders]
    G --> RR[RunResult]
    RR --> CH[Suite Checks]
    RR --> A["runs/&lt;session&gt;/<br/>params.json, results.json, summary.md,<br/>&lt;dataset&gt;/&lt;case&gt;-&lt;rep&gt;/trajectory.json + grades.json"]
```

## Core terms

| Term | Meaning | Where |
|---|---|---|
| **AgentSpec** | Adapter connecting an agent (`run_turns`, `run_node`, `run_tool`, toolsets, prompts, outcomes, fixtures) to the harness. | `src/evals/contracts.py` |
| **Target** | Eval level (`one_tool`, `one_node`, `full_turn`, `multi_turn`, `saved_trajectory`, or custom). | `src/evals/targets/` |
| **Dataset / Case** | YAML file holding cases (`name`, `target`, `input`, `graders`, optional `agent`, `tags`, `metadata`). | `examples/<name>/datasets/` |
| **Fixtures** | Optional per-case test data under `input.fixtures`, validated by `spec.fixture_model`. | `TargetInput` / `FixtureInput` |
| **Grader** | Per-case rule returning a `Grade` (passed, score, reason, details). | `src/evals/graders/` or `examples/<name>/graders/` |
| **Suite check** | Whole-run rule over all `RunResult`s (`min_pass_rate`, `min_stability`, or custom). | `src/evals/checks/` |
| **RunParams** | Merged run settings: `model`, `base_url`, `agent.*`, `judge.*`, `repeats`, `pass_rule`, `checks.*`. | `src/evals/params.py` |
| **Pass rule** | `every_repeat` (default) or `majority` across `repeats`. | `params.pass_rule` |
| **Stability (multi-eval)** | Per-case and suite metrics across `repeats > 1`: `pass@k`, `pass^k`, flaky rate, score std, and tool-sequence consistency. | `src/evals/reporting/stability.py` |
| **Trajectory (ATIF)** | ATIF-v1.8 JSON record of steps, tool calls, observations, and token counts; checked by `atif_valid`, `trajectory_match`, and `llm_judge` (`include_trajectory: true`). | `src/evals/trace/` |
| **Negative control** | Deliberately misbehaving scripted model that must fail named graders. | `src/evals/negative_controls.py` |

## Boundaries

- `src/evals/` never imports `examples/` or `agent`.
- `src/agent/` and `examples/<name>/agent/` never import `evals` or `pytest`.
- Enforced automatically by `tests/agent/test_boundaries.py`.
