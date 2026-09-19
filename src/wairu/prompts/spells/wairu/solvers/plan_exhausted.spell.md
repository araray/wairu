---
id: wairu/solvers/plan_exhausted
name: Plan-exhausted verification push
version: 1.0.0
tags: [wairu.core, solvers]
description: Injected when all plan steps ran but the goal is unverified.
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
IMPORTANT: All plan steps have been executed, but the goal has NOT been verified as complete.
You MUST now provide a concrete answer or result for the original goal. If you have the answer, present it clearly and say {{ goal_complete_token }}. If you cannot fulfill the goal with available tools, explain what you tried, why it failed, and say {{ goal_complete_token }} with your best available answer.
