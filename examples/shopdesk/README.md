# ShopDesk Example

E-commerce order-support agent (`lookup_order`, `read_policy`, `issue_refund`) wired to `src/evals/` via `app.py`.

## Contents

- `agent/` — pure LangGraph agent, versioned prompts (`v1`, `v2`), refund guard, per-run ledger (zero `evals` imports)
- `app.py` — `AgentSpec` adapter + `ShopDeskFixtures` (`orders`)
- `graders/refund_ledger.py` — domain grader checking real ledger side effects
- `datasets/` — `tool_only`, `node_only`, `end_to_end`, `multi_turn`, `policy_regression`, `trajectory`, `judge_demo`
- `negative_controls.py` — 7 bad-agent scripts verifying graders catch misbehaviour

## Commands

```bash
just list shopdesk
just eval shopdesk
just eval-v2 shopdesk
just eval-negative shopdesk
```
