---
id: wairu/solvers/premature_complete
name: Premature-completion corrective
version: 1.0.0
tags: [wairu.core, solvers]
description: Injected when the model declared completion before the plan finished.
attributes:
  contract: goal_complete_v1
variables:
  progress_pct:
    type: string
    required: true
    description: Whole-number plan progress percentage
  next_step_block:
    type: multiline
    required: false
    default: ""
    description: Pre-formatted next-step focus lines (else empty)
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
IMPORTANT: Your previous response indicated {{ goal_complete_token }}, but the plan is only {{ progress_pct }}% done. Do NOT declare {{ goal_complete_token }} until all plan steps are finished and verified.
{{ next_step_block }}
