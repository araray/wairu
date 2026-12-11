---
id: wairu/council/choose_order
name: Order a council follow-up
version: 1.0.0
tags: [wairu.core, council]
description: Suggest which enrolled voter can frame the next round most clearly.
---

# SYSTEM
Add two fields to the same JSON object beside "challenges". "order" must be an array containing every exact seat name from previous_round once, including seats with withheld or unavailable ballots. "reason" must be a short nonempty explanation within 600 UTF-8 bytes. Put a seat that can raise the most decision-relevant disagreement early, then choose an order that lets the other seats examine it. Do not assign new roles, exclude anyone or change the alternatives. Use only the visible evidence and avoid quoting source text in the reason.
