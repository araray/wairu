"""Join one private Council memo to its recorded parent invocation."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

from wairu.plugins.council_consult import CouncilConsultAdmission, _consultation_result, _parse_arguments
from wairu.sessions.journal import contract_digest


class CouncilDeliveryRevoked(ValueError):
    """The live grant closed before the parent delivery was authorized."""


@dataclass(frozen=True)
class PrivateCouncilCall:
    effect: dict
    authorize: Callable[[], bool] | None = None
    resumed_from: int | None = None

    def __post_init__(self):
        if (self.authorize is None) == (self.resumed_from is None):
            raise ValueError("A private Council requires either a live grant or an owner resume cursor")

    def require_current(self, db, workspace):
        require_parent_effect(db, workspace, self.effect)
        if not parent_accepts_delivery(db, workspace, self.effect) or (
            self.authorize is not None and not self.authorize()
        ):
            raise CouncilDeliveryRevoked("The private Council admission closed")

    def with_owner_resume(self, body):
        return body if self.resumed_from is None else {**body, "private_resumed_from": self.resumed_from}

    async def seal(self, writer, body, *, before_insert=None, deliver=True):
        def settle(db):
            require_parent_effect(db, writer.workspace, self.effect)
            if before_insert:
                before_insert(db)

        def authorize_delivery(db):
            self.require_current(db, writer.workspace)
            if before_insert:
                before_insert(db)

        body = self.with_owner_resume(body)
        if deliver:
            try:
                return await writer.record("memo", "council.closed", {**body, "private_delivery": "authorized"},
                                           before_insert=authorize_delivery)
            except CouncilDeliveryRevoked:
                pass
        return await writer.record("memo", "council.closed", {**body, "private_delivery": "withheld"},
                                   before_insert=settle)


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
        """SELECT 1 FROM events WHERE stream=? AND (
             kind IN ('turn.closed', 'turn.cancelled', 'archive.requested', 'turn.archived')
             OR (kind='tool.result' AND json_extract(body, '$.step')=?
                 AND json_extract(body, '$.result.call_id')=?)
           ) LIMIT 1""",
        (effect["turn"], effect["step"], effect["call_id"]),
    ).fetchone() is None


def _check_opening(turn, call, effect, opened):
    admission = admission_from_scope(turn.opened["private_council_scope"])
    question, options = _parse_arguments(call["arguments"], admission)
    if (opened.get("private_council") != effect
            or opened.get("question") != question or opened.get("options") != list(options)
            or opened.get("budget_id") != admission.budget_id
            or (opened.get("preset") or {}).get("sha256") != admission.preset_sha256
            or (opened.get("roster_preview") or {}).get("sha256") != admission.roster_sha256):
        raise ValueError("The saved private Council opening differs from its parent admission")
    return admission, options


def admit_owner_resume(writer, saved):
    """Join an explicit owner command to the still-pending parent and pinned brief."""
    from wairu.sessions.coding_receipts import CodingReceipts

    effect = saved.opened["private_council"]
    if effect["child"] != writer.id or writer.parent != f"session/{effect['parent']}":
        raise ValueError("Resume the private Council from its original conversation")
    turn = CodingReceipts(writer.journal, writer.workspace, effect["turn"], parent=effect["parent"])
    grant = PrivateCouncilCall(effect, resumed_from=saved.events[-1]["seq"])
    with writer.journal.transaction() as db:
        db.execute("BEGIN")
        grant.require_current(db, writer.workspace)
        turn.load_in(db)
    step = effect["step"]
    call = next((row for row in turn.steps[step]["calls"] if row["id"] == effect["call_id"]), None)
    if call is None or effect != council_effect(turn, step, call):
        raise ValueError("The saved private Council invocation changed")
    _check_opening(turn, call, effect, saved.opened)
    if saved.active_question() != saved.opened["question"]:
        raise ValueError("A private Council uses its original question and evidence")
    return grant


def recorded_council_result(turn, step, call, effect):
    """Return the exact authorized memo projection, or an explicit incomplete state."""
    if effect != council_effect(turn, step, call):
        raise ValueError("The saved private Council invocation changed")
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
    if first is None or first["kind"] != "council.opened":
        raise ValueError("The private Council has no opening")
    admission, options = _check_opening(turn, call, effect, json.loads(first["body"]))
    if last["kind"] != "council.closed":
        return "open", None
    memo = json.loads(last["body"])
    if memo.get("council_id") != effect["child"]:
        raise ValueError("The saved private Council memo has a different identity")
    if memo.get("private_delivery") != "authorized":
        return "withheld", None
    return "delivered", _consultation_result(memo, options, admission)
