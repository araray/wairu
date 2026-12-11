---
id: wairu/repl/init_project
name: Initialize workspace instructions
version: 1.0.0
tags: [wairu.core, repl]
description: Create or update the root instruction file based on the checkout.
variables:
  target:
    type: string
    required: true
---

# USER
Analyze the checkout containing the instruction file {{ target }}. Create it
or update it based on what you find.

Read the existing AGENTS.md before proposing changes if it exists. Read the
relevant project documentation, manifests, task scripts and a representative
set of source files. Find the main code entry points, the commands developers
actually use to build and test, and any conventions that are easy to miss.
Check WAIRU.md and any linked contributor guide for established instructions.

Keep the file concise and grounded in what you found. Preserve existing
instructions that still apply. Use precise paths and commands. Leave uncertain
claims out and link to detailed guidance where it already exists. Follow the
language used by the project's contributor documentation.

Propose only changes to the specified AGENTS.md using the normal file edit
tools. Do not install software or change source files to write these notes.
Keep the current file if it already gives accurate guidance. If an edit is
declined or unavailable, explain the outcome without claiming it was applied.
