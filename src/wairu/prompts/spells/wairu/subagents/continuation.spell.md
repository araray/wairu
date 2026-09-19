---
id: wairu/subagents/continuation
name: Subagent worker continuation
version: 1.0.0
tags: [wairu.core, subagents]
description: Per-turn nudge driving a worker toward completion.
attributes:
  contract: goal_complete_v1
variables:
  goal_complete_token:
    type: string
    required: false
    default: "GOAL_COMPLETE"
    description: Completion sentinel (wairu.sessions.signals.GOAL_COMPLETE)
  needs_escalation_token:
    type: string
    required: false
    default: "NEEDS_ESCALATION"
    description: Escalation sentinel (wairu.sessions.signals.NEEDS_ESCALATION)
---

# USER
Continue working toward the task. If it is already complete, provide your concise summary and end with {{ goal_complete_token }}.
