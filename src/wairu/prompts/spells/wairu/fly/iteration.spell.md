---
id: wairu/fly/iteration
name: Fly iteration prompt
version: 1.0.0
tags: [wairu.core, fly]
description: Per-iteration user prompt for the autonomous lite loop.
variables:
  augmentation_section:
    type: multiline
    required: false
    default: ""
    description: Solver/retry augmentation block incl. trailing blank line (else empty)
  goal:
    type: multiline
    required: true
  iteration:
    type: string
    required: true
  max_iterations:
    type: string
    required: true
  plan_block:
    type: multiline
    required: false
    default: ""
    description: Pre-formatted "Current plan:" block incl. trailing blank line (else empty)
---

# USER
{{ augmentation_section }}Goal: {{ goal }}

Iteration: {{ iteration }} of {{ max_iterations }}
{{ plan_block }}Analyze the goal and decide what action to take next. If tools are available, call the appropriate tool. Be specific and actionable.
