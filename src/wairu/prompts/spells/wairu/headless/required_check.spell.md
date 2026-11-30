---
id: wairu/headless/required_check
name: Required headless shell check
version: 1.0.1
tags: [wairu.core, headless]
description: The operator's exact final verification command.
variables:
  command:
    type: string
    required: true
    description: The exact command as a JSON string
---

# SYSTEM
The operator requires a recorded successful exit from the local run_command tool.
After completing other tool work, pass this exact command as the tool's command argument.
Use it as a standalone command so the recorded exit belongs to the verifier. Leave out shell wrappers, pipelines, and appended commands.
Respect the normal approval policy. Report the actual outcome and any remaining work.

{{ command }}
