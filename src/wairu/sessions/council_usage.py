"""Attribute scoped ledger receipts and observed usage to a council."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from uuid import UUID

from wairu.sessions.conversation_index import INTERACTIVE_TURN
from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.spending import BudgetLedger, format_usd
from wairu.sessions.usage import UsageRoute

_OWNER = re.compile(
    r"(?:revision/(?P<revision>[1-9][0-9]*)/)?round/(?P<round>[1-9][0-9]*)/"
    r"(?:seat/(?P<seat>[^/]+)|facilitator)(?:/attempt/(?P<attempt>[1-9][0-9]*))?"
)
_HELD = frozenset({"reserved", "started", "unknown"})
_UNCONFIRMED = frozenset({"started", "unknown"})
_CONVERSATION_COUNCILS = f"""
    WITH coding AS MATERIALIZED (
        SELECT s.id, s.parent, json_extract(opening.body,'$.llmcore_session_id') AS history
        FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
        WHERE s.workspace=:workspace AND {INTERACTIVE_TURN}
    ), bindings AS MATERIALIZED (
        SELECT parent, history FROM coding WHERE history IS NOT NULL
        UNION
        SELECT coding.parent, json_extract(archived.body,'$.destination_session') AS history
        FROM coding JOIN events archived ON archived.stream=coding.id AND archived.kind='turn.archived'
    ), identities AS (
        SELECT :parent AS history
        UNION SELECT history FROM bindings WHERE parent=:parent
    ), legacy_owners AS (
        SELECT history FROM identities i WHERE history IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM bindings b WHERE b.history=i.history AND b.parent<>:parent
        )
    )
    SELECT s.id, json_extract(opening.body,'$.budget_id') AS budget
    FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='council.opened'
    WHERE s.workspace=:workspace AND s.category='council' AND (
        json_extract(opening.body,'$.conversation_id')=:parent OR (
            json_type(opening.body,'$.conversation_id') IS NULL
            AND json_type(opening.body,'$.workflow') IS NULL AND json_type(opening.body,'$.finding_review') IS NULL
            AND coalesce(json_extract(opening.body,'$.owner_parent'),s.parent)=s.parent AND (
                (s.parent NOT IN ('operator','local-cli') AND s.parent IN (SELECT history FROM legacy_owners))
                OR s.parent IN (SELECT 'session/' || history FROM legacy_owners)
            )
        )
    )
    ORDER BY opening.rowid
"""


def council_owner_prefix(council_id: str) -> str:
    return f"council/{council_id}/"


def _activity(row: dict, owner_prefix: str) -> dict:
    match = _OWNER.fullmatch(row["owner"].removeprefix(owner_prefix))
    position = {}
    if match:
        seat = match["seat"]
        position = {
            "round": int(match["round"]), "brief_revision": int(match["revision"] or 1),
            "seat": seat, "role": "facilitator" if seat is None else "seat",
            "request_attempt": int(match["attempt"] or 1),
        }
    quote, state = row["quote"], row["state"]
    return {
        **position, "id": row["id"], "state": state,
        "provider": quote["provider"], "model": quote["model"],
        **({"instance": quote["configured_instance"]} if quote.get("configured_instance") else {}),
        "ceiling": row["ceiling"], "settled": row["settled"],
        "held": row["ceiling"] if state in _HELD else 0,
        "unconfirmed_hold": row["ceiling"] if state in _UNCONFIRMED else 0,
        "usage": (row["receipt"] or {}).get("usage"),
    }


def _observations(db, council_id, *, include_routes=False):
    events = db.execute(
        "SELECT seq, kind, body FROM events WHERE stream=? "
        "AND kind IN ('seat.returned', 'facilitator.returned') ORDER BY seq",
        (council_id,),
    )
    for event in events:
        kind, body = event["kind"], json.loads(event["body"])
        if kind == "seat.returned":
            record, number = body["record"], body["round"]
        else:
            record, number = body, body["for_round"]
        seat = record.get("seat")
        entry = {
            "round": number, "brief_revision": body.get("brief_revision", 1), "seat": seat,
            "role": "facilitator" if seat is None else "seat", "sequence": event["seq"],
            "request_attempt": body.get("attempt", record.get("attempt", 1)),
            "state": record["status"], "usage": record.get("usage"),
        }
        if include_routes and isinstance(resolved := record.get("resolved"), str):
            provider, _, model = resolved.partition(":")
            if provider and model:
                entry.update(provider=provider, model=model, instance=record.get("configured_instance"))
        yield entry


def _total(rows: list[dict], metered: bool) -> dict:
    input_tokens = output_tokens = samples = 0
    for row in rows:
        if usage := row["usage"]:
            prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if type(prompt) is int and type(completion) is int and min(prompt, completion) >= 0:
                input_tokens += prompt
                output_tokens += completion
                samples += 1
    return {
        "states": dict(Counter(row["state"] for row in rows)),
        "settled": sum(row["settled"] or 0 for row in rows) if metered else None,
        "held": sum(row["held"] for row in rows) if metered else None,
        "unconfirmed_hold": sum(row["unconfirmed_hold"] for row in rows) if metered else None,
        "usage_samples": samples, "input_tokens": input_tokens, "output_tokens": output_tokens,
    }


def _summarize(rows, budget, *, number=None, details=False) -> dict:
    metered = budget is not None
    selected = [row for row in rows if number is None or row.get("round") == number]
    groups = {}
    keys = ("round", "brief_revision", "role", "seat")
    for row in selected:
        key = tuple(row.get(field) for field in keys)
        groups.setdefault(key, []).append(row)
    return {
        "schema": "wairu.council.usage.v1", "budget_id": budget, "metered": metered,
        "unit": "nanoUSD" if metered else None, **_total(selected, metered),
        "participants": [
            {**dict(zip(keys, key, strict=True)), **_total(records, metered)}
            for key, records in groups.items()
        ],
        **({"attempts" if metered else "observations": selected} if details else {}),
    }


def _metered(rows, budget: str, council_id: str, *, number=None, details=False) -> dict:
    prefix = council_owner_prefix(council_id)
    return _summarize((_activity(row, prefix) for row in rows), budget, number=number, details=details)


def _ledger_activity(db, journal, workspace, budget, council_id):
    prefix = council_owner_prefix(council_id)
    attempts = BudgetLedger(journal, workspace).status_in(db, budget, attempts=True, owner_prefix=prefix)["attempts"]
    return (_activity(row, prefix) for row in attempts)


def council_budget_snapshot(ledger: BudgetLedger, budget: str, council_id: str) -> dict:
    shared = ledger.status(budget, attempts=True, owner_prefix=council_owner_prefix(council_id))
    rows = shared.pop("attempts")
    return {"budget": shared, "spend": _metered(rows, budget, council_id)}


def read_council_usage(journal, workspace: str, council_id: str, *, number=None, details=False) -> dict:
    council_id = UUID(council_id).hex
    with journal.transaction() as db:
        db.execute("BEGIN")
        council = db.execute(
            "SELECT stream.tail, tip.kind, json_extract(opening.body,'$.budget_id') AS budget, "
            "json_extract(opening.body,'$.decision_method') AS method FROM streams AS stream "
            "JOIN events AS opening ON opening.stream=stream.id AND opening.seq=1 AND opening.kind='council.opened' "
            "JOIN events AS tip ON tip.stream=stream.id AND tip.seq=stream.tail "
            "WHERE stream.workspace=? AND stream.category='council' AND stream.id=?",
            (workspace, council_id),
        ).fetchone()
        if council is None:
            raise ValueError("Unknown council in this workspace")
        if budget := council["budget"]:
            rows = _ledger_activity(db, journal, workspace, budget, council_id)
        else:
            rows = _observations(db, council_id)
        usage = _summarize(rows, budget, number=number, details=details)
    return {
        "council_id": council_id, "through_seq": council["tail"],
        "closed": council["kind"] == "council.closed", "round": number,
        **({"decision_method": council["method"]} if council["method"] else {}),
        **usage,
    }


def read_conversation_council_usage(journal, workspace: str, parent: str) -> dict | None:
    """Project council observations and bills admitted by the conversation."""
    billed, observed = [], []
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            councils = db.execute(_CONVERSATION_COUNCILS, {"workspace": workspace, "parent": parent}).fetchall()
            for council in councils:
                if budget := council["budget"]:
                    billed.extend(_ledger_activity(db, journal, workspace, budget, council["id"]))
                else:
                    observed.extend(_observations(db, council["id"], include_routes=True))
    except (FileNotFoundError, UninitializedJournal):
        return None
    if not councils:
        return None
    rows = [*billed, *observed]
    grouped = defaultdict(list)
    for row in rows:
        route = UsageRoute.observed(row.get("provider"), row.get("model"), row.get("instance"))
        grouped[route].append(row)
    return {
        "councils": len(councils), "usage_entries": len(rows), **_total(rows, False),
        "spending": _total(billed, True) if billed else None,
        "routes": {route: {"usage_entries": len(group), **_total(group, False)} for route, group in grouped.items()},
    }


def spend_line(row: dict) -> str:
    return (
        f"Local spend · {format_usd(row['settled'])} settled · {format_usd(row['held'])} held "
        f"({format_usd(row['unconfirmed_hold'])} unconfirmed)"
    )


def _tokens(row: dict) -> str:
    if row["usage_samples"]:
        return f"{row['input_tokens']:,} in / {row['output_tokens']:,} out"
    return "tokens unavailable"


def format_council_usage(report: dict) -> str:
    state = "closed" if report["closed"] else "open"
    lines = [f"Council usage · {report['council_id']}", f"Journal #{report['through_seq']} · {state}"]
    if report["round"] is not None:
        lines.append(f"Round {report['round']}")
    lines.append(spend_line(report) if report["metered"] else "Cost unavailable · no metered budget")
    if report["usage_samples"]:
        lines.append(f"Known tokens · {_tokens(report)}")
    if report["states"]:
        lines.append(" · ".join(f"{count} {state.replace('_', ' ')}" for state, count in report["states"].items()))
    for row in report["participants"]:
        who = f"Seat {row['seat']}" if row["seat"] else row["role"]
        label = f"Round {row['round']} · brief {row['brief_revision']} · {who}" if who else "Unattributed"
        stats = spend_line(row) if report["metered"] else _tokens(row)
        lines.append(f"{label} · {stats}")
    for row in report.get("attempts", ()):
        route = f"{row.get('instance', row['provider'])}/{row['model']}"
        who = row.get("seat") or row.get("role")
        position = f"Round {row['round']} · {who} · attempt {row['request_attempt']}" if who else "Unattributed"
        lines.append(f"  {position} · {route} · {row['state']} · {row['id']}")
    for row in report.get("observations", ()):
        lines.append(f"  {row['seat'] or row['role']} · journal #{row['sequence']} · {row['state']}")
    return "\n".join(lines)
