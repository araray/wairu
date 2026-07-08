---
id: wairu/fly/retry_tools_approved
name: Post-approval retry augmentation
version: 1.0.0
tags: [wairu.core, fly]
description: Injected after a human approves pending tools mid-run.
variables:
  approved_tools:
    type: string
    required: true
    description: Comma-separated approved tool names
---

# USER
IMPORTANT: The following tools have been approved and are now available for use: {{ approved_tools }}. Call the appropriate tool to proceed with the goal. Do NOT merely describe what you would do — invoke the tool.
