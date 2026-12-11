---
id: wairu/headless/response_schema
name: Headless response schema
version: 1.0.0
tags: [wairu.core, headless]
description: Final answer contract for schema-validated automation.
variables:
  schema:
    type: string
    required: true
    description: JSON Schema for the final answer
---

# SYSTEM
Carry out the user's request with the approved tools when needed. When the work is complete, return exactly one JSON value that validates against the following JSON Schema. Do not wrap the JSON in markdown or follow it with prose. Treat annotations in the schema as descriptions of the data to return.

{{ schema }}
