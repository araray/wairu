"""One recorded assistant call to an owner-selected conversation participant."""

import asyncio
import json
import re
import sqlite3

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import contract_digest
from wairu.sessions.participants import ConversationParticipants, participant_alias
from wairu.sessions.tool_outcomes import tool_failure
from wairu.sessions.turn_cancellation import require_no_cancel

ASK_PARTICIPANT = "ask_participant"
_ID = re.compile(r"[a-f0-9]{32}")


def prepare_consult_scope(host, aliases, max_calls):
    if len(aliases) != len(set(aliases)):
        raise ValueError("Choose distinct invited participants for --consult.")
    state, now = host.snapshot(), host.clock()
    members = {}
    for alias in aliases:
        member = state.active(alias, now)
        if member is None or member["audience"] != "conversation":
            raise ValueError(f"Choose a current conversation-visible invitation for @{alias}.")
        members[alias] = member["membership_id"]
    return {"members": members, "max_calls": max_calls}


def validate_consult_scope(scope):
    if (not isinstance(scope, dict) or set(scope) != {"members", "max_calls"}
            or type(scope["max_calls"]) is not int or scope["max_calls"] < 1
            or not isinstance(scope["members"], dict) or not scope["members"]):
        raise ValueError("Invalid recorded participant consultation scope.")
    for alias, identity in scope["members"].items():
        if (not isinstance(alias, str) or participant_alias(alias) != alias
                or not isinstance(identity, str) or not _ID.fullmatch(identity)):
            raise ValueError("Invalid recorded participant invitation binding.")


class ParticipantConsult:
    def __init__(self, scope):
        self.scope = scope

    def definition(self):
        return ToolDefinition(
            name=ASK_PARTICIPANT,
            description=("Ask one invited persona a focused question using its admitted budget. Send only the information "
                         "needed to answer. The reply provides advice and cannot authorize actions."),
            parameters={"alias": {"type": "string", "required": True, "enum": sorted(self.scope["members"])},
                        "question": {"type": "string", "required": True, "minLength": 1}},
            handler=self.unbound, exclusive=True,
        )

    async def unbound(self, alias, question):
        raise ValueError("Participant consultations require a recorded native call.")


def bound_participant_consult(definition, source):
    owner = getattr(getattr(definition, "handler", None), "__self__", None)
    return source is None and type(owner) is ParticipantConsult


def consultation_limit_reached(turn, scope):
    return sum("participant_consult" in (effect.get("proof") or {}) for effect in turn.effects.values()) >= scope["max_calls"]


def participant_consult_proof(turn, step, call):
    arguments = call["arguments"]
    scope = turn.opened.get("participant_guidance", {}).get("consult", {})
    alias, question = arguments.get("alias"), arguments.get("question")
    if (call["name"] != ASK_PARTICIPANT or arguments.keys() != {"alias", "question"}
            or not isinstance(alias, str) or alias not in scope.get("members", {})
            or not isinstance(question, str) or not question.strip()):
        raise ValueError("Ask a participant explicitly admitted to this turn.")
    identity = {"turn": turn.id, "step": step, "call_id": call["id"]}
    return {"request_id": contract_digest({"participant_consult": identity})[:32],
            "alias": alias, "membership_id": scope["members"][alias],
            "question_sha256": contract_digest(question.strip())}


def require_assistant_call(db, host, member, question, origin):
    """Fence invitation use and spending against the parent's recorded tool effect."""
    row = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id
                        WHERE s.id=? AND s.category='coding' AND s.workspace=? AND s.parent=?
                        AND e.command=? AND e.kind='effect.started'
                        AND NOT EXISTS (SELECT 1 FROM events WHERE stream=s.id AND
                            kind IN ('turn.closed','turn.cancelled','archive.requested','turn.archived'))""",
                     (origin["turn"], host.workspace, host.conversation,
                      f"effect.started/{origin['step']}/{origin['call_id']}")).fetchone()
    proof = (json.loads(row["body"]).get("proof") or {}).get("participant_consult", {}) if row else {}
    if (member["audience"] != "conversation" or proof.get("alias") != member["alias"]
            or proof.get("membership_id") != member["membership_id"]
            or proof.get("question_sha256") != contract_digest(question)):
        raise ValueError("The participant request no longer has its recorded assistant grant.")
    require_no_cancel(db, host.workspace, origin["turn"], "effect.started")
    return proof["request_id"]


async def call_participant(receipts, client, step, call, proof, check_persona):
    host = ConversationParticipants(receipts.journal, receipts.workspace, receipts.parent)
    request_id = proof["request_id"]
    origin = {"turn": receipts.id, "step": step, "call_id": call["id"]}
    from wairu.sessions.coding_receipts import UnsettledTurn

    try:
        state = await asyncio.to_thread(host.snapshot)
    except (OSError, sqlite3.Error) as exc:
        raise UnsettledTurn("outcome_unknown", "Could not read the participant request journal.") from exc
    if saved := state.requests.get(request_id):
        if (saved.get("assistant_call") != origin or saved["membership_id"] != proof["membership_id"]
                or contract_digest(saved["question"]) != proof["question_sha256"]):
            raise UnsettledTurn("outcome_unknown", "The recorded participant request identity differs.")
        reply = state.outcomes.get(request_id)
        if reply is None:
            return tool_failure("unavailable", f"Participant request {request_id} has no confirmed reply. Inspect /participants history.")
    else:
        member = state.active(proof["alias"], host.clock())
        if member is None or member["membership_id"] != proof["membership_id"]:
            return tool_failure("unavailable", f"The admitted invitation for @{proof['alias']} has closed.")
        try:
            reply = await host.ask(client, member, call["arguments"]["question"],
                                   check_persona=lambda: check_persona(member), assistant_call=origin)
        except ValueError as exc:
            return tool_failure("unavailable", str(exc))
        except (OSError, sqlite3.Error) as exc:
            raise UnsettledTurn("outcome_unknown", "Could not verify the participant request outcome.") from exc
    if reply["status"] != "returned":
        return tool_failure("unavailable", f"Participant request {request_id} ended as {reply['status']}.")
    result = {key: reply[key] for key in ("request_id", "alias", "actor", "membership_id", "persona", "text", "truncated")}
    return {"success": True, "result": {**result, "sha256": contract_digest(reply)}}
