"""Eval harness over the agent layer.

Layering is one-way downward: `evals` imports from `agent` below it, and
`agent` never imports `evals`, enforced by test_boundaries.py. Start at
runner.py. Lives below: suite.py (runs cases), discovery.py and registry.py (what can
run), params.py, contracts.py, and the folders cases/, targets/, graders/, checks/,
reporting/ and fake_models/. Pure-data YAML datasets live in the top-level
`datasets/` folder at the repo root.
"""
