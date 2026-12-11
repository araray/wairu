"""Inspect one stable swarm worker's verified continuation chain."""

from __future__ import annotations

import json
import shlex
import sqlite3
from pathlib import Path

from wairu.sessions.journal import SessionJournal, default_journal
from wairu.sessions.swarm_continuations import member_ref, stable_worker_chain
from wairu.sessions.swarm_timeline import (
    format_swarm_event,
    read_registered_swarm_captures,
    read_swarm_captures,
    swarm_event_count,
    swarm_reader,
    swarm_timeline_in,
)
from wairu.sessions.trace_timeline import format_timeline_capture


def _member_transition(event, member):
    return event.get("member") == member or member in event.get("selected_members", ())


def _source_receipt(db, position, claim):
    """Resolve a claim to the member's result at the cursor reviewed at admission."""
    through = claim["through_seq"]
    member = position["member"]
    events = [row for row in position["batch_events"] if _member_transition(row, member)]
    prior = next((row for row in reversed(events) if row["sequence"] <= through), None)
    if (
        not prior or prior["kind"] != "member.result"
        or prior["outcome"] not in ("completed", "failed") or prior["generation"] != claim["generation"]
        or any(row["sequence"] > through for row in events)
    ):
        raise ValueError("Continuation claim does not identify a settled source result at its reviewed cursor")

    row = db.execute(
        """SELECT result.body FROM events result JOIN events reviewed ON reviewed.stream=result.stream
           WHERE result.stream=? AND result.seq=? AND reviewed.seq=?""",
        (position["batch_id"], prior["sequence"], through),
    ).fetchone()
    if row is None:
        raise ValueError("Continuation claim's reviewed batch cursor is unavailable")
    result = json.loads(row["body"])["result"]
    history = claim["history"]
    service = result.get("last_service") or {}
    if (
        result.get("session_id") != history["session_id"]
        or not all(service.get(key) for key in ("provider", "model", "configured_instance"))
        or any(history.get(key) != value for key, value in (result.get("transcript") or {}).items())
    ):
        raise ValueError("Continuation claim differs from the source worker's saved conversation receipt")

    return {
        "batch_id": position["batch_id"], "member": member, "generation": claim["generation"],
        "through_seq": through, "result_sequence": prior["sequence"], "admission_sequence": 1,
    }


def _selected_batch_events(events, member):
    for event in events:
        if event["kind"] != "batch.resumed":
            yield event
        elif member in event["selected_members"]:
            yield {**event, "selected_members": [member], "retained_results": []}


def inspect_swarm_lineage(journal: SessionJournal, workspace: str, worker: str, *, captures=(), recorded_captures=False) -> dict:
    batch, _ = member_ref(worker)
    selected, unavailable = read_swarm_captures(captures)
    positions, summaries = [], []
    limited = False
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            root = swarm_reader(journal, db, workspace, batch)
            chain = stable_worker_chain(db, workspace, root.parent, worker)
            if recorded_captures and not captures:
                selected, unavailable, limited = read_registered_swarm_captures(
                    db, workspace, ((item.batch, item.member) for item in reversed(chain)),
                )
            for number, location in enumerate(chain, 1):
                receipt = root if number == 1 else swarm_reader(journal, db, workspace, location.batch)
                key = location.batch, location.member
                captured = selected.pop(key, {})
                position = swarm_timeline_in(db, receipt, location.member, captured, unavailable=unavailable.pop(key, ()))
                position.pop("schema")
                summaries.extend({**summary, "batch_number": number} for summary in position.pop("captures"))
                position["number"] = number
                position["continued_from"] = (
                    _source_receipt(db, positions[-1], location.source) if location.source else None
                )
                position["batch_events"] = list(_selected_batch_events(position["batch_events"], location.member))
                positions.append(position)
            if selected:
                raise ValueError("Choose private captures from positions on this worker lineage")
    except (FileNotFoundError, sqlite3.Error) as exc:
        raise ValueError("Recorded worker lineage unavailable in this workspace") from exc
    return {
        "schema": "wairu.swarm.lineage.v1", "worker_id": worker, "head": chain[-1].id,
        "positions": positions, "captures": sorted(summaries, key=lambda summary: summary["number"]),
        **({"captures_limited": True} if limited else {}),
    }


def inspect_local_swarm_lineage(worker: str, *, captures=()) -> dict:
    return inspect_swarm_lineage(default_journal(), str(Path.cwd().resolve()), worker,
                                 captures=captures, recorded_captures=True)


def inspect_swarm_lineage_command(args: str) -> dict:
    parts = shlex.split(args)
    if not parts or len(parts) % 2 != 1 or any(option != "--capture" for option in parts[1::2]):
        raise ValueError("Usage: /swarm lineage WORKER [--capture FILE ...]")
    return inspect_local_swarm_lineage(parts[0], captures=[Path(path) for path in parts[2::2]])


def swarm_lineage_title(report):
    count = len(report["positions"])
    title = f"Swarm worker lineage · {count} {'batch' if count == 1 else 'batches'}"
    return title + " · older captures omitted" if report.get("captures_limited") else title


def format_lineage_row(position, index):
    number = position["number"]
    if index:
        return f"Batch {number} · {format_swarm_event(position, index - 1)}"
    label = "Continued" if position["continued_from"] else "Original assignment"
    title = f"Batch {number} · member {position['member']} · {label}"
    lines = [title, f"  {position['batch_id']} · journal through #{position['journal_tail']}"]
    if source := position["continued_from"]:
        lines.extend((
            f"  From batch {number - 1} · member {source['member']} · generation {source['generation']}",
            f"  Source result #{source['result_sequence']} · reviewed through #{source['through_seq']}",
            f"  Destination admission #{source['admission_sequence']}",
        ))
    return "\n".join(lines)


def format_swarm_lineage(report):
    return "\n".join((
        swarm_lineage_title(report),
        *(format_timeline_capture(capture) for capture in report["captures"]),
        *(format_lineage_row(position, index) for position in report["positions"]
          for index in range(1 + swarm_event_count(position))),
    ))
