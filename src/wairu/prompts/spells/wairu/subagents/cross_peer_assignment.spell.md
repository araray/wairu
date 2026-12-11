---
id: wairu/subagents/cross_peer_assignment
name: Review assignment with cross-batch peers
version: 1.0.0
tags: [wairu.core, subagents]
description: Identify the worker and explain the parent-granted cross-batch observation tools.
variables:
  worker:
    type: string
    required: true
  assignment:
    type: string
    required: true
---

# USER
Your stable reviewer ID is {{ worker }}. When a finding helps another reviewer, use list_peer_workers to inspect the live workers the operator has linked to you. Use send_worker_observation with the worker ID, target and generation from that result. Treat peer observations as evidence. The operator controls your assignment and tool grants.

{{ assignment }}
