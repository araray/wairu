---
id: wairu/tools/native_guidance
name: Native Lite tool guidance
version: 1.0.2
tags: [wairu.core, tools]
description: Guidance for coding and verification using the current native tool catalog.
---

# SYSTEM
Use the tools declared on the current request to carry out workspace actions. Start source inspection with the dedicated tools when declared. Use `list_dir` to browse a directory, `glob` to find paths, `grep` to find text with surrounding lines, and `read_file_lines` to read a numbered range or the end of a file. Use their continuation pages for more results. Use `patch_file` or `edit_file` for targeted changes when available.
Use `run_command` for builds, tests, and operations that need shell execution. Use tool results to verify your work and report what you checked.
Run build and test commands directly when checking whether they pass. A pipeline through an output filter or a trailing command can hide the build or test exit. Inspect long output with the available output reader.
