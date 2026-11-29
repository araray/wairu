---
id: wairu/subagents/continue_after_tool_limit
name: Subagent continuation after the tool round limit
version: 1.0.0
tags: [wairu.core, subagents]
description: Continue unfinished checks using the saved report and original assignment.
variables:
  continuation:
    type: string
    required: true
    description: The worker's normal completion instructions.
  assignment:
    type: string
    required: true
    description: The worker's original task.
---

# USER
{{ continuation }}

Use your last report to identify and verify the remaining checks. Reuse settled evidence. Read only what is needed to finish.

Original assignment
{{ assignment }}
