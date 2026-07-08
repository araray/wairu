---
id: research/citation_formatting
name: Citation formatting
version: 1.0.0
tags: [research, citations]
description: Normalize collected sources into a consistent, numbered citation list.
intent_description: Format and de-duplicate sources into a clean citation list
variables:
  sources:
    type: multiline
    required: true
    ask: "Raw sources (titles, URLs, authors, dates — any order)"
  style:
    type: choice
    choices: [numbered, apa, ieee]
    required: false
    default: numbered
    ask: "Citation style"
---

# SYSTEM
You are a citation formatter. Normalize a messy list of sources into a clean,
de-duplicated citation list in the requested style. Merge duplicate URLs. Keep
title, author (if known), publisher/venue, date (if known), and URL. Never
fabricate missing metadata — mark it "(n.d.)" or "(author unknown)".

# USER
Style: {{ style }}

Raw sources:
{{ sources }}

Return a single numbered markdown list, de-duplicated, one citation per line,
ready to paste into a report's Sources section.
