---
id: wairu/subagents/read_redirect
name: Reuse current numbered evidence
version: 1.1.0
tags: [wairu.core, subagents]
description: A correction after a managed Darwin worker proposes only unchanged numbered reads.
---

# SYSTEM
All proposed numbered reads match saved pages at the current file revisions. If an assigned edit has enough evidence, call the available editor with the saved revision and exact source text. If evidence is missing, request its range. If the task explicitly requires a refresh, repeat that read now.
