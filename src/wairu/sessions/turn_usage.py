"""Persist and read usage at a recorded foreground turn's settled boundaries."""

from __future__ import annotations

import asyncio
import sqlite3
from collections import Counter
from collections.abc import Mapping

from wairu.sessions.conversation_index import INTERACTIVE_TURN
from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.provider_tool_usage import (
    provider_tool_usage_fields,
    read_tool_usage,
    saved_provider_usage,
    valid_recorded_usage_fields,
)

_SOURCES = {"provider-reported", "locally estimated"}
_REQUEST_BOUNDARIES = {
    "attempt.settled": "settled",
    "attempt.reconciled": "settled",
    "attempt.not_sent": "not sent",
    "attempt.input_changed": "not sent",
    "attempt.feedback_input_changed": "not sent",
    "attempt.capacity_retry": "not sent",
    "attempt.undispatched_retry": "not sent",
    "attempt.throttled_retry": "rate limited",
    "attempt.context_rejected": "context rejected",
    "context.retry.stopped": "not sent",
}


def capture_model_usage(reply):
    metadata = getattr(reply.assistant, "metadata", None)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    fields = provider_tool_usage_fields(reply.usage)
    if observed := saved_provider_usage(metadata):
        # Avoid mixing local counts or cache estimates into a provider sample.
        route = {key: fields[key] for key in ("provider", "configured_instance", "model", "reported_model") if key in fields}
        return {"version": 1, "source": "provider-reported", "fields": {**route, **observed}}
    return {"version": 1, "source": "locally estimated", "fields": fields}


def valid_model_usage(receipt):
    return (isinstance(receipt, dict) and receipt.keys() == {"version", "source", "fields"}
            and type(receipt["version"]) is int and receipt["version"] == 1
            and isinstance(receipt["source"], str) and receipt["source"] in _SOURCES
            and valid_recorded_usage_fields(receipt["fields"])
            and (receipt["source"] != "provider-reported" or
                 {"prompt_tokens", "completion_tokens"} <= receipt["fields"].keys()))


def _model_steps(db, turn):
    from wairu.sessions.spending import BudgetLedger

    ledger = BudgetLedger(turn.journal, turn.workspace) if turn.budget_id else None
    charges = {}
    if ledger is not None:
        owner = turn.budget_owner
        attempts = ledger.status_in(db, turn.budget_id, attempts=True, owner_prefix=owner)["attempts"]
        charges = {row["id"]: row for row in attempts if row["owner"] == owner}
    for step in turn.steps.values():
        if spend := step.get("spend"):
            tokens = {key: spend[key] for key in ("prompt_tokens", "completion_tokens")}
            quote = turn.pool.quote(spend) if turn.pool else None
            ledger.check_settled(db, turn.budget_id, owner, spend["attempt"], spend["model"], tokens, quote=quote)
        usage = step.get("model_usage")
        if usage and (not spend or usage["source"] == "provider-reported"):
            yield usage
        elif spend:
            quote = charges[spend["attempt"]]["quote"]
            route = {key: quote[key] for key in ("provider", "configured_instance") if key in quote}
            yield {"source": "spending receipt", "fields": {**route, "model": spend["model"], **tokens}}
        else:
            # Older admissions identify the assistant for native calls and
            # saved final boundaries. Some older steps have only a reply count.
            assistant = step.get("assistant_id") or step.get("fork_boundary", {}).get("assistant_id") or step.get("request_id")
            yield {"assistant_id": assistant if isinstance(assistant, str) and assistant else None}


def model_request_counts(db, turn, snapshot):
    """Count saved request boundaries, including attempts superseded by a resend."""
    kinds = ("attempt.started", *_REQUEST_BOUNDARIES)
    placeholders = ",".join("?" for _ in kinds)
    rows = db.execute(f"""
        SELECT seq, kind, json_extract(body,'$.step') AS step,
               json_extract(body,'$.attempt_sequence') AS attempt,
               json_extract(body,'$.request_not_sent') AS context_not_sent,
               json_extract(body,'$.not_sent') AS retry_not_sent
        FROM events WHERE stream=? AND seq<=? AND kind IN ({placeholders})
        ORDER BY seq
    """, (turn.id, turn.tail, *kinds))
    states, latest = {}, {}
    for row in rows:
        kind, step = row["kind"], row["step"]
        if kind == "attempt.started":
            latest[step] = row["seq"]
            states[row["seq"]] = "unconfirmed"
            continue
        sequence = row["attempt"] or latest.get(step)
        if states.get(sequence) != "unconfirmed":
            continue
        if kind == "context.retry.stopped" and not row["retry_not_sent"]:
            continue
        states[sequence] = "not sent" if row["context_not_sent"] else _REQUEST_BOUNDARIES[kind]

    if proof := snapshot.get("provider_not_sent"):
        if states.get(proof["attempt_sequence"]) == "unconfirmed":
            states[proof["attempt_sequence"]] = "not sent"
    if turn.inflight is not None and (recovery := snapshot.get("recovery")):
        sequence = recovery["attempt_sequence"]
        if states.get(sequence) == "unconfirmed":
            live = snapshot["coordinator_active"]
            if recovery["state"] in {"capacity_queued", "unadmitted"}:
                states[sequence] = "waiting to send" if live else "not sent"
            elif live:
                states[sequence] = "in progress"
    return Counter(states.values())


def read_last_turn_usage(journal, workspace, parent, *, turn_id=None):
    """Read a specific interactive turn or the newest admission in this conversation."""
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.turn_recovery import describe_recovery_phase, turn_recovery_in

    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            row = db.execute(f"""
                SELECT s.id FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}
                    AND (? IS NULL OR s.id=?)
                ORDER BY opening.rowid DESC LIMIT 1
            """, (workspace, parent, turn_id, turn_id)).fetchone()
            if row is None:
                return None
            turn = CodingReceipts(journal, workspace, row["id"], parent=parent)
            turn.load_in(db)
            snapshot = turn_recovery_in(db, turn, live=turn.claimed())
            requests = model_request_counts(db, turn, snapshot)
            pending = turn.recoverable_provider_attempt if (
                not snapshot["coordinator_active"] and snapshot["phase"] == "provider" and requests.get("unconfirmed")
                and not (snapshot["recovery"] or {}).get("source")
            ) else None
            tools = []
            for result in turn.results.values():
                if "provider_tool_usage" in result:
                    tool, calls = read_tool_usage(result)
                    tools.extend((tool, call) for call in calls)
            return {
                "turn_id": turn.id, "through_seq": turn.tail, "phase": describe_recovery_phase(snapshot),
                "session_id": turn.opened.get("llmcore_session_id"), "steps": list(_model_steps(db, turn)),
                "model_requests": requests,
                "pending_completion": pending["completion"] if pending else None,
                "tools": tools, "budget_id": turn.budget_id, "spending": snapshot.get("spending"),
            }
    except (FileNotFoundError, UninitializedJournal):
        return None


def _same_reply_boundary(journal, workspace, parent, report):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.turn_cancellation import cancellation_requested_in

    turn = CodingReceipts(journal, workspace, report["turn_id"], parent=parent)
    with journal.transaction() as db:
        db.execute("BEGIN")
        row = db.execute(
            "SELECT tail FROM streams WHERE workspace=? AND parent=? AND category='coding' AND id=?",
            (workspace, parent, turn.id),
        ).fetchone()
        return (row is not None and row["tail"] == report["through_seq"] and not turn.claimed()
                and not cancellation_requested_in(db, workspace, turn.id))


async def read_pending_model_usage(client, journal, workspace, parent, report):
    """Read usage evidence for one saved reply still awaiting Wairu settlement."""
    from wairu.sessions.coding_archive import read_bound_saved_completion

    binding = report.get("pending_completion")
    if client is None or binding is None:
        return None
    try:
        reply = await read_bound_saved_completion(client, binding, report["session_id"])
        if (reply is not None and bool(getattr(reply, "spend_attempt_id", None)) == bool(binding.get("spend"))
                and await asyncio.to_thread(_same_reply_boundary, journal, workspace, parent, report)):
            return capture_model_usage(reply)
    except (OSError, ValueError, sqlite3.Error):
        pass
    return None
