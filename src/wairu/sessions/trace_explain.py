"""Explain one observed tool call and its verified workspace receipts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.sessions.tool_stall import tool_stall_steps
from wairu.sessions.trace_context import PUBLIC_TOOLS
from wairu.sessions.trace_export import SHAREABLE_HTTP_SCHEMA, SHAREABLE_SCHEMA, read_trace_report
from wairu.sessions.trace_follow import open_capture
from wairu.sessions.trace_links import _cursor, effect_link, proposal_link, verify_effect_link
from wairu.sessions.trace_timeline import project_coding_timeline
from wairu.sessions.trace_tool_calls import TOOL_CALL_LABELS, ToolTraceCall, observed_call, tool_call_timings

_RECEIPT_EVENTS = {
    "approval.requested": "Approval requested",
    "approval.decided": "Approval decision",
    "effect.started": "Invocation start committed",
    "tool.result": "Result committed",
}
_CATALOG_LABELS = {
    "advertised": "Present in the dispatcher's advertised catalog",
    "not_advertised": "Resolved locally and absent from the advertised catalog",
    "resolved": "Resolved locally with advertisement unobserved",
    "not_resolved": "Tool lookup did not resolve a definition",
    "unavailable": "Catalog observation unavailable",
    "redacted": "Catalog observation redacted",
}
_INDEX_SIZE = 100


def _call_number(selector):
    if not (selector.isascii() and selector.isdecimal() and len(selector) <= 19 and _cursor(int(selector))):
        raise ValueError("Choose a call number from trace explain FILE")
    return int(selector)


def _selected_call(rows):
    proposals = [row for row in rows if row["kind"] == "call.proposed"]
    if len(proposals) > 1:
        raise ValueError("Capture contains multiple proposals for the selected call number")
    return proposals[0] if proposals else None


def _read_calls(path, selected):
    calls, rows = {}, []
    timing = ToolTraceCall(selected) if selected is not None else None
    seen = 0

    def observe(row):
        nonlocal seen
        seen += 1
        call = observed_call(row)
        if call is None:
            return
        if selected is not None:
            if call == selected:
                rows.append(row)
                timing.observe(row, row["seq"] - seen)
            return
        kind = row["kind"]
        tool = row.get("tool")
        if call not in calls:
            calls[call] = {"call": call, "proposal_observed": False, "tool": "other"}
        if isinstance(tool, str) and tool in PUBLIC_TOOLS:
            calls[call]["tool"] = tool
        if kind == "call.proposed":
            calls[call]["proposal_observed"] = True
        calls[call]["last_observation"] = kind

    with open_capture(path) as (stream, info):
        report = read_trace_report(stream, on_record=observe, extent=info.st_size)
    if report["schema"] in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA):
        for event in report["events"]:
            observe({**event, "seq": event["sequence"]})
    elif not report.get("run"):
        raise ValueError("The file has no verified trace header")
    return report, calls, rows, timing


def _verified_proposal(binding, proposal_row, entries, receipts, links):
    def event(sequence):
        try:
            return receipts[sequence]
        except KeyError:
            raise ValueError("A referenced receipt is unavailable") from None

    for link in links:
        verify_effect_link(event, link)
        linked = entries[link["journal_seq"]]
        identity = {key: linked.get(key) for key in ("proposal_sequence", "step", "invocation")}
        if identity["invocation"] is None or (binding is not None and identity != binding):
            raise ValueError("Trace links describe different proposed invocations")
        binding = identity
    if binding is None:
        raise ValueError("No proposal receipt referenced")
    kind, proposal = event(binding["proposal_sequence"])
    position = binding["invocation"]
    if (kind not in ("attempt.settled", "attempt.reconciled") or type(proposal.get("step")) is not int
            or proposal["step"] != binding["step"]
            or not isinstance(calls := proposal.get("calls"), list) or not 1 <= position <= len(calls)):
        raise ValueError("The trace proposal differs from the journal")
    call = calls[position - 1]
    name = call.get("name") if isinstance(call, dict) else None
    if not isinstance(name, str):
        raise ValueError("The proposed tool is unavailable")
    label = name if name in PUBLIC_TOOLS else "other"
    if proposal_row is not None and proposal_row.get("tool") != label:
        raise ValueError("The trace label differs from the journal proposal")
    return {**binding, "tool": label, "adopted": kind == "attempt.reconciled"}


def _disposition(events):
    if not events:
        return "proposed"
    last = events[-1]
    if last["kind"] == "tool.result":
        if last.get("outcome") == "skipped" and any(
            item.get("outcome") == "denied" for item in events if item["kind"] == "approval.decided"
        ):
            return "denied"
        return last.get("outcome", "result_recorded")
    if last["kind"] == "effect.started":
        return "invocation_unsettled"
    if last["kind"] == "approval.decided":
        return last.get("outcome", "decision_recorded")
    return "approval_pending"


def _journal_call(report, proposition, links, *, journal, workspace):
    turn = report.get("turn_id")
    if turn is None:
        return {"state": "unrecorded"}
    binding = proposal_link(proposition, turn_bound=True) if proposition else None
    if binding is None and not links:
        return {"state": "unlinked"}
    worker = report.get("worker")
    category = "swarm-turn" if worker else "coding"
    needed = {link[field] for link in links for field in (
        "journal_seq", "proposal_sequence", "approval_sequence", "effect_sequence",
    ) if field in link}
    if binding:
        needed.add(binding["proposal_sequence"])
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category=?",
                          (turn, workspace, category)).fetchone() is None:
                return {"state": "unavailable"}
            if worker:
                from wairu.sessions.swarm_timeline import swarm_reader, swarm_timeline_in

                owner = swarm_reader(journal, db, workspace, worker["batch"])
                swarm_timeline_in(db, owner, worker["member"], {turn: [(1, report, ())]})
            entries, receipts, tail = project_coding_timeline(journal.replay_in(db, workspace, category, turn), needed)
        proposal = _verified_proposal(binding, proposition, entries, receipts, links)
    except (FileNotFoundError, UninitializedJournal, sqlite3.Error):
        return {"state": "unavailable"}
    except (KeyError, ValueError):
        return {"state": "evidence_mismatch"}
    events = [entry for entry in entries.values() if entry["kind"] in _RECEIPT_EVENTS and all(
        entry.get(field) == proposal[field] for field in ("proposal_sequence", "invocation", "step")
    )]
    turn_state = next((entry["kind"] for entry in reversed(entries.values()) if entry["kind"] in (
        "turn.cancelled", "turn.closed", "turn.archived", "archive.requested", "recovery.blocked",
    )), "turn.open")
    stalls = []
    for entry in entries.values():
        if entry["kind"] != "tools.stalled" or "step" not in entry:
            continue
        stop = {"step": entry["step"], "reason": entry.get("stall_reason"), "cycle_length": entry.get("cycle_length")}
        if proposal["step"] in tool_stall_steps(stop):
            stalls.append(entry["sequence"])
    return {"state": "verified", "proposal": proposal, "events": events, "disposition": _disposition(events),
            "journal_tail": tail, "turn_state": turn_state, "related_stall_sequences": stalls}


def explain_trace_call(path, selector=None, *, journal=None, workspace=None):
    selected = _call_number(selector) if selector is not None else None
    path = Path(path).expanduser()
    report, calls, rows, timing = _read_calls(path, selected)
    portable = report["schema"] in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA)
    result = {
        "schema": "wairu.trace.explain.v1", "capture_closed": report["closed"],
        "missing_trace_records": report["capture"]["missing_file_events"] if portable else report["missing_events"],
    }
    if selected is None:
        index = sorted(calls)[-_INDEX_SIZE:]
        return {**result, "calls": [calls[call] for call in index], "observed_calls": len(calls)}
    if not rows:
        raise ValueError("Choose a call number from trace explain FILE")
    proposition = _selected_call(rows)
    turn_bound = bool(report.get("turn_id"))
    links = [] if portable else [link for row in rows if (link := effect_link(row, turn_bound=turn_bound)) is not None]
    label = (proposition or {}).get("tool") or next((link["tool"] for link in links), "other")
    label = label if isinstance(label, str) and label in PUBLIC_TOOLS else "other"
    catalog = "redacted" if portable else (proposition or {}).get("catalog", "unavailable")
    saved = {"state": "redacted"} if portable else _journal_call(
        report, proposition, links, journal=journal or default_journal(),
        workspace=str((Path.cwd() if workspace is None else Path(workspace)).resolve()),
    )
    return {
        **result, "call": selected, "tool": label, "catalog": catalog,
        "observations": [{"kind": row["kind"], "trace_sequence": row["seq"]} for row in rows], "journal": saved,
        **({"timings": timing.timings()} if not portable else {}),
    }


def format_trace_explanation(report):
    lines = [f"Tool call trace · {report['missing_trace_records']} missing trace records"]
    if not report["capture_closed"]:
        lines.append("Capture is open or interrupted")
    if "calls" in report:
        total = report["observed_calls"]
        lines.append(f"Showing {len(report['calls'])} of {total} observed calls")
        lines.extend(f"  Call {row['call']} · {row['tool']} · {TOOL_CALL_LABELS[row['last_observation']]}"
                     for row in report["calls"])
        return "\n".join(lines)
    lines.extend([f"Call {report['call']} · {report['tool']}", _CATALOG_LABELS[report["catalog"]]])
    lines.extend(tool_call_timings(report["timings"]) if "timings" in report else ())
    lines.extend(f"  Trace #{event['trace_sequence']} · {TOOL_CALL_LABELS[event['kind']]}" for event in report["observations"])
    saved = report["journal"]
    if saved["state"] != "verified":
        lines.append(f"Journal evidence · {saved['state'].replace('_', ' ')}")
        return "\n".join(lines)
    proposal = saved["proposal"]
    lines.append(f"Journal #{proposal['proposal_sequence']} · Step {proposal['step']} · Proposal {proposal['invocation']}")
    for event in saved["events"]:
        detail = f"  Journal #{event['sequence']} · {_RECEIPT_EVENTS[event['kind']]}"
        if outcome := event.get("outcome"):
            detail += f" · {outcome}"
        if "exit_code" in event:
            detail += f" · exit {event['exit_code']}"
        lines.append(detail)
    for sequence in saved["related_stall_sequences"]:
        lines.append(f"  Journal #{sequence} · Related tool round stalled")
    lines.append(f"Recorded disposition · {saved['disposition'].replace('_', ' ')}")
    lines.append(f"Journal through #{saved['journal_tail']} · {saved['turn_state'].replace('.', ' ')}")
    return "\n".join(lines)
