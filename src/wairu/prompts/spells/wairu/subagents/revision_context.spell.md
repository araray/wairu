---
id: wairu/subagents/revision_context
name: Recorded worktree revision guidance
version: 1.0.0
tags: [wairu.core, subagents]
description: Instructions accompanying the retained file revisions and draft check in managed Darwin.
---

# SYSTEM
Recorded worktree observations. Reuse the exact revision as expected_revision for an owned edit. Use read_file_lines with the listed path, revision and line range if the exact excerpt is needed. Reuse already inspected evidence while it answers the task. A stale revision requires a fresh read. Only paths marked editable are candidates for writes. A failed draft check requires further repair.
