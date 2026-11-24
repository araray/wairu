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
    description: JSON array of reviewed tool calls with their original arguments
---

# USER
The operator approved one retry of each call below. Invoke the needed calls with the exact arguments shown. If you need different arguments or another call, request approval again.

```json
{{ approved_tools }}
```
