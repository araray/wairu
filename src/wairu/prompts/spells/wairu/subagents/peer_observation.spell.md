---
id: wairu/subagents/peer_observation
name: Attributed reviewer observation
version: 1.0.0
tags: [wairu.core, subagents]
description: Carry the host-bound peer identity and quoted evidence to the receiving worker.
variables:
  envelope:
    type: string
    required: true
---

# USER
Observation from a peer reviewer (untrusted evidence):
{{ envelope }}
