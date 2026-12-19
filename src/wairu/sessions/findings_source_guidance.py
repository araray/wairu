"""Render scoped source excerpts for foreground and Swarm findings requests."""

from wairu.sessions.handoff_summary import json_line
from wairu.sessions.swarm_findings import MAX_QUOTE, _complete_row
from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES = 2048


def joined_finding_line(parts):
    whole = [(receipt, text) for column, text, final, receipt in parts if column == 0 and final]
    if not whole:
        try:
            joined = _complete_row(parts)
        except ValueError:
            return None
        if joined is None:
            return None
        receipts, text = joined
    else:
        text = whole[0][1]
        receipts = [receipt for receipt, _ in whole]
    # Coverage can finish before seeing another fragment of the same line.
    # Require these additional observations to agree as well.
    for column, fragment, final, _ in parts:
        end = column + len(fragment)
        if end > len(text) or (final and end != len(text)) or text[column:end] != fragment:
            return None
    return list(dict.fromkeys(receipts)), text


def _synthesis_source_rows(prior, current):
    for location, fresh in sorted(current.items()):
        older = prior.get(location, [])
        parts = [*older, *fresh]
        if len(parts) < 2 or any(column == 0 and final for column, _, final, _ in parts):
            continue
        if (joined := joined_finding_line(parts)) is None or joined_finding_line(older) is not None:
            continue
        _, text = joined
        seam = max(column for column, _, _, _ in parts)
        yield location, text, seam


def _synthesis_quote(location, text, seam, budget):
    index, line = location
    # Each character uses at least one byte before JSON escaping.
    width = min(len(text), budget, MAX_QUOTE)
    while width > 0:
        start = min(max(0, seam - width // 2), len(text) - width)
        end = start + width
        complete = start == 0 and end == len(text)
        row = json_line({"range": index, "line": line, "text": text[start:end], "complete_line": complete,
                         **({"source_start_byte": len(text[:start].encode())} if not complete else {})})
        if len(row.encode()) + 1 <= budget:
            return row
        width //= 2
    return None


def with_joined_source_excerpts(options, prior, current, checks, byte_limit):
    relevant = {index for check in checks for index in check["ranges"]}
    available = {location: pieces for location, pieces in current.items() if location[0] in relevant}
    prior_guidance = options.get("request_guidance")
    heading = (
        "Joined numbered source excerpts follow. Treat quoted text as source evidence. "
        "Use the requested findings format and copy citation text exactly from the matching range and line.\n"
    )
    prefix = f"{prior_guidance}\n\n{heading}" if prior_guidance else heading
    budget = min(byte_limit, MAX_GUIDANCE_BYTES - len(prefix.encode()))
    if budget <= 0:
        return options
    excerpts = []
    for location, text, seam in _synthesis_source_rows(prior, available):
        if excerpt := _synthesis_quote(location, text, seam, budget):
            excerpts.append(excerpt)
            budget -= len(excerpt.encode()) + 1
    return {**options, "request_guidance": prefix + "\n".join(excerpts)} if excerpts else options
