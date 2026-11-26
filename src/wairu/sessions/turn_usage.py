"""Persist and read usage at a recorded foreground turn's settled boundaries."""

from __future__ import annotations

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
            tools = []
            for result in turn.results.values():
                if "provider_tool_usage" in result:
                    tool, calls = read_tool_usage(result)
                    tools.extend((tool, call) for call in calls)
            return {
                "turn_id": turn.id, "through_seq": turn.tail, "phase": describe_recovery_phase(snapshot),
                "session_id": turn.opened.get("llmcore_session_id"), "steps": list(_model_steps(db, turn)),
                "tools": tools, "budget_id": turn.budget_id, "spending": snapshot.get("spending"),
            }
    except (FileNotFoundError, UninitializedJournal):
        return None
