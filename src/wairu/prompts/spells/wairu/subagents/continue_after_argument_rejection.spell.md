---
id: wairu/subagents/continue_after_argument_rejection
name: Subagent continuation after an argument rejection
version: 1.0.0
tags: [wairu.core, subagents]
description: Resume a worker from a settled proposal rejection at the iteration boundary.
variables:
  continuation:
    type: string
    required: true
    description: The worker's normal completion instructions.
  assignment:
    type: string
    required: true
    description: The worker's original task.
  diagnosis:
    type: string
    required: true
    description: The host's validated diagnostic without rejected argument values.
---

# USER
{{ continuation }}

The last tool group reached the iteration boundary and was rejected before any of its calls ran.
{{ diagnosis }}

Continue from the settled tool results. If a tool is still needed, make one small complete call matching its advertised argument schema. Use a fresh call ID. If the saved evidence is sufficient, finish the report in the requested format.

Original assignment
{{ assignment }}
