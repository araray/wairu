"""Join one private Council memo to its recorded parent invocation."""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from wairu.plugins.council_consult import CouncilConsultAdmission, _consultation_result, _parse_arguments
from wairu.sessions.journal import contract_digest


class CouncilDeliveryRevoked(ValueError):
    """The live grant closed before the parent delivery was authorized."""


def admission_from_scope(scope):
    if not isinstance(scope, dict) or not isinstance(scope.get("activation"), str) or not re.fullmatch(
        r"[0-9a-f]{32}", scope["activation"],
    ):
        raise ValueError("Invalid private Council scope")
    fields = {k: v for k, v in scope.items() if k != "activation"}
    try:
        admission = CouncilConsultAdmission(expires_at=0.0, **fields)
    except TypeError as exc:
        raise ValueError("Invalid private Council scope") from exc
    if fields != {k: v for k, v in asdict(admission).items() if k != "expires_at"}:
        raise ValueError("Incomplete private Council scope")
    return admission


def council_effect(turn, step, call):
    scope = turn.opened["private_council_scope"]
    position = next(i for i, proposed in enumerate(turn.steps[step]["calls"], 1) if proposed["id"] == call["id"])
    identity = {
        "schema": "wairu.private-council.v1", "parent": turn.opened["parent_session"], "turn": turn.id,
        "step": step, "position": position, "arguments": contract_digest(call["arguments"]),
        "scope": contract_digest(scope), "activation": scope["activation"],
    }
    return {**identity, "call_id": call["id"], "child": contract_digest(identity)[:32]}


def require_parent_effect(db, workspace, effect):
    original = db.execute(
        """SELECT e.body FROM streams AS s JOIN events AS e ON e.stream=s.id
           WHERE s.id=? AND s.workspace=? AND s.category='coding' AND s.parent=?
             AND e.kind='effect.started' AND json_extract(e.body, '$.step')=?
             AND json_extract(e.body, '$.call_id')=?""",
        (effect["turn"], workspace, effect["parent"], effect["step"], effect["call_id"]),
    ).fetchone()
    if original is None or json.loads(original["body"]).get("proof") != {"private_council": effect}:
        raise ValueError("The private Council child has no matching parent effect")


def parent_accepts_delivery(db, workspace, effect):
    from wairu.sessions.turn_cancellation import cancellation_requested_in

    return not cancellation_requested_in(db, workspace, effect["turn"]) and db.execute(
        """SELECT 1 FROM events WHERE stream=?
           AND kind IN ('turn.closed', 'turn.cancelled', 'archive.requested', 'turn.archived') LIMIT 1""",
        (effect["turn"],),
    ).fetchone() is None


def recorded_council_result(turn, step, call, effect):
    """Return the exact authorized memo projection, or an explicit incomplete state."""
    if effect != council_effect(turn, step, call):
        raise ValueError("The saved private Council invocation changed")
    scope = turn.opened["private_council_scope"]
    admission = admission_from_scope(scope)
    question, options = _parse_arguments(call["arguments"], admission)
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        require_parent_effect(db, turn.workspace, effect)
        stream = db.execute("SELECT workspace, category, parent FROM streams WHERE id=?", (effect["child"],)).fetchone()
        if stream is None:
            return "unopened", None
        if tuple(stream) != (turn.workspace, "council", f"session/{effect['parent']}"):
            raise ValueError("The private Council stream belongs to a different workspace or session")
        first = db.execute("SELECT kind, body FROM events WHERE stream=? ORDER BY seq LIMIT 1", (effect["child"],)).fetchone()
        last = db.execute("SELECT kind, body FROM events WHERE stream=? ORDER BY seq DESC LIMIT 1", (effect["child"],)).fetchone()
    opened = json.loads(first["body"]) if first is not None else {}
    if (first is None or first["kind"] != "council.opened" or opened.get("private_council") != effect
            or opened.get("question") != question or opened.get("options") != list(options)
            or opened.get("budget_id") != admission.budget_id
            or (opened.get("preset") or {}).get("sha256") != admission.preset_sha256
            or (opened.get("roster_preview") or {}).get("sha256") != admission.roster_sha256):
        raise ValueError("The saved private Council opening differs from its parent admission")
    if last["kind"] != "council.closed":
        return "open", None
    memo = json.loads(last["body"])
    if memo.get("council_id") != effect["child"]:
        raise ValueError("The saved private Council memo has a different identity")
    if memo.get("private_delivery") != "authorized":
        return "withheld", None
    return "delivered", _consultation_result(memo, options, admission)
