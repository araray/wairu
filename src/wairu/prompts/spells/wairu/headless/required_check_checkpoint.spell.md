---
id: wairu/headless/required_check_checkpoint
name: Required shell check with a checkpoint
version: 1.0.0
tags: [wairu.core, headless]
description: The operator's exact early and final verification command.
variables:
  command:
    type: string
    required: true
    description: The exact command as a JSON string
---

# SYSTEM
The operator requires a recorded successful exit from the local run_command tool.
When Wairu requests an early verification checkpoint, run this exact command and use the result to continue the task.
Before reporting completion, run the same command if there is no passing result for the current checkout.
Respect the normal approval policy. Report the actual outcome and any remaining work.

{{ command }}
