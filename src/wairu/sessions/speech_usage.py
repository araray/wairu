"""Conversation-scoped billing evidence for interactive dictation."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter

from wairu.sessions.journal import JournalWriter, UninitializedJournal, default_journal
from wairu.sessions.tool_routes import ToolRoute

DICTATION_USAGE = "dictation-usage"
_METRICS = {
    "input_tokens": "Input",
    "input_audio_tokens": "Audio input",
    "input_text_tokens": "Text input",
    "output_tokens": "Output",
    "total_tokens": "Total",
    "seconds": "Billed audio",
}
_BILLING_FIELDS = {
    "tokens": ("input_tokens", "input_audio_tokens", "input_text_tokens", "output_tokens", "total_tokens"),
    "per_second": ("seconds",),
}


def _valid_measurement(name, value):
    types = (int, float) if name == "seconds" else (int,)
    return type(value) in types and 0 <= value < 2**63


async def begin_dictation(writer: JournalWriter, route: ToolRoute) -> None:
    await writer.record("start", "dictation.started", route.receipt())


async def finish_dictation(writer: JournalWriter, usage) -> None:
    basis = getattr(usage, "basis", None)
    if basis == "per_token":
        basis = "tokens"
    candidates = _BILLING_FIELDS.get(basis, ()) if isinstance(basis, str) else ()
    fields = {name: value for name in candidates
              if _valid_measurement(name, value := getattr(usage, name, None))}
    await writer.record("finish", "dictation.completed", fields)


def dictation_usage_rows(workspace: str, parent: str | None) -> list[tuple[str, str]]:
    """Roll up private speech receipts with a coverage denominator per unit."""
    if not parent:
        return []
    try:
        with default_journal().transaction() as db:
            records = db.execute("""
                SELECT opening.body AS route, finish.body AS usage
                FROM streams s
                JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='dictation.started'
                LEFT JOIN events finish ON finish.stream=s.id AND finish.seq=2 AND finish.kind='dictation.completed'
                WHERE s.workspace=? AND s.parent=? AND s.category=?
            """, (workspace, parent, DICTATION_USAGE))
            summaries = {}
            for record in records:
                route = ToolRoute.from_receipt(json.loads(record["route"]))
                if route is None:
                    continue
                usage = json.loads(record["usage"]) if record["usage"] is not None else {}
                counts, totals = summaries.setdefault((route.instance, route.model), (Counter(), Counter()))
                counts["started"] += 1
                counts["completed"] += record["usage"] is not None
                valid = {name: value for name, value in usage.items()
                         if name in _METRICS and _valid_measurement(name, value)}
                counts["measured"] += bool(valid)
                for name, value in valid.items():
                    counts[name] += 1
                    totals[name] += value
    except (FileNotFoundError, UninitializedJournal):
        return []
    except (OSError, sqlite3.Error):
        return [("Dictation speech", "Usage journal unavailable")]
    rows = []
    for (instance, model), (counts, totals) in sorted(summaries.items()):
        started, completed, measured = (counts[name] for name in ("started", "completed", "measured"))
        rows.append(("Dictation speech", f"{instance}:{model} · {completed}/{started} completed · "
                     f"{measured}/{started} with provider usage"))
        for name, label in _METRICS.items():
            if counts[name]:
                quantity = f"{totals[name]:,.6g} s" if name == "seconds" else f"{totals[name]:,} tokens"
                rows.append((f"Dictation {label.lower()}", f"{quantity} · {counts[name]}/{started} reports"))
    return rows
