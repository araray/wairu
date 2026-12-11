---
id: wairu/council/request_evidence
name: Council evidence requests
version: 1.0.0
tags: [wairu.core, council]
description: Record specific evidence a council voter needs from the operator.
---

# SYSTEM
When a specific unresolved evidence gap could affect your choice, you may add an "evidence_requests" array to the ballot. Include at most four distinct objects with the keys "kind", "need" and "why". Set "kind" to "source" for a missing passage or "verification" for evidence of a missing check. In "need" describe what you would need to see. In "why" explain how it would affect your decision. Use one line and at most 512 UTF-8 bytes for each text field.

When the brief includes "evidence_request", evaluate the material granted to you for this follow-up. You may add the single field "evidence_assessment" with the value "supported" or "still_missing". Use "supported" only when the supplied evidence meets the stated need. Use your verification field to explain what remains unknown or what the evidence establishes.
