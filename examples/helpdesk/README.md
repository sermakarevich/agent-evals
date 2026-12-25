# Helpdesk Example

Minimal IT helpdesk agent (`search_kb`, `create_ticket`) showing the same generic `src/evals/` harness running on a second domain with zero harness edits.

## Contents

- `agent/` — pure LangGraph agent, KB data, ticket ledger, prompts (`v1`, `v2`)
- `app.py` — `AgentSpec` adapter + `HelpdeskFixtures` (`articles`)
- `graders/ticket_ledger.py` — domain grader checking created tickets
- `datasets/` — `tool_only`, `node_only`, `end_to_end`, `multi_turn`, `trajectory`, `judge_demo`
- `negative_controls.py` — 2 bad-agent scripts verifying graders catch misbehaviour

## Commands

```bash
just list helpdesk
just eval helpdesk
just eval-negative helpdesk
```
