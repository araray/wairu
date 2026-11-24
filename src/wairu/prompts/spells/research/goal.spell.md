---
id: research/goal
name: Deep-research goal template
version: 1.0.0
tags: [wairu.core, research]
description: The structured-report research goal handed to the autonomous loop.
variables:
  topic:
    type: multiline
    required: true
---

# USER
Research the following topic and produce a structured report with citations and confidence levels. Use web_search to find sources, web_fetch to read them, and cross-reference multiple sources before stating a claim. Topic: {{ topic }}

Sources you discover are tracked and deduplicated automatically; call get_sources to review what has been gathered, and format_citations to produce the numbered reference list for the report.

Before writing the final report, call research_verify with your key claims. Use its quoted evidence to cite supported claims and explain contradictory evidence. Describe claims marked insufficient as unresolved.

Your final response MUST be a markdown report with:
- a concise summary (2-3 sentences)
- key findings (bulleted, each citing a source by its [n] number)
- areas of disagreement or uncertainty
- open questions for further research
- a '## References' section produced by format_citations
Cite every claim. Prefer primary sources over secondary ones.
