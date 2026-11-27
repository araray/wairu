---
id: wairu/headless/required_check
name: Required headless shell check
version: 1.0.0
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
Respect the normal approval policy. Report the actual outcome and any remaining work.

{{ command }}
