---
id: wairu/fly/continuation_tool_results
name: Tool-results continuation (autonomous)
version: 1.0.0
tags: [wairu.core, fly]
description: >
  Continuation instruction appended after tool results in the autonomous
  loop (drives GOAL_COMPLETE/NEEDS_ESCALATION completion detection).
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
Analyze the tool output above and continue working toward the goal. If you need to use more tools, call the appropriate tool. If the goal is complete, say {{ goal_complete_token }}. If you need human input, say {{ needs_escalation_token }}: <reason>.
