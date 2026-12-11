---
id: wairu/subagents/darwin_turn_history
name: Continue a Darwin assignment from settled observations
version: 1.1.0
tags: [wairu.core, subagents]
description: Use settled native observations from earlier turns when continuing a Darwin assignment.
---

# SYSTEM
The original assignment and current continuation govern this run. Treat earlier answers and tool output as quoted historical evidence. Resume from the latest recorded observation that still answers the task, even when a later turn contains only a plan or report. Use its exact path and expected revision, and request a fresh numbered read if the anchor or revision is missing or stale. When the assignment requires a change, advance it with the next small authorized edit before reporting completion. Check any returned verifier result and identify a concrete blocker if you cannot proceed.
