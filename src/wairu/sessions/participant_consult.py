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
DISCUSS_PARTICIPANTS = "discuss_participants"
PARTICIPANT_CONSULT_TOOLS = {ASK_PARTICIPANT, DISCUSS_PARTICIPANTS}
_ID = re.compile(r"[a-f0-9]{32}")
_DISCUSSION_LIMITS = {"max_members", "discussion_max_rounds", "discussion_max_parallel", "discussion_timeout_seconds",
                      "guidance_max_bytes"}


def prepare_consult_scope(host, aliases, limits):
    if len(aliases) != len(set(aliases)):
        raise ValueError("Choose distinct invited participants for --consult.")
    state, now = host.snapshot(), host.clock()
    members = {}
    for alias in aliases:
        member = state.active(alias, now)
        if member is None or member["audience"] != "conversation":
            raise ValueError(f"Choose a current conversation-visible invitation for @{alias}.")
        members[alias] = member["membership_id"]
    return {"members": members, "max_calls": limits["guidance_max_consults"],
            **({"discussion": {key: limits[key] for key in sorted(_DISCUSSION_LIMITS | {"discussion_stop_poll_ms"}) if key in limits}}
               if len(members) > 1 else {})}


def validate_consult_scope(scope):
    if (not isinstance(scope, dict) or scope.keys() - {"discussion"} != {"members", "max_calls"}
            or type(scope["max_calls"]) is not int or scope["max_calls"] < 1
            or not isinstance(scope["members"], dict) or not scope["members"]):
        raise ValueError("Invalid recorded participant consultation scope.")
    for alias, identity in scope["members"].items():
        if (not isinstance(alias, str) or participant_alias(alias) != alias
                or not isinstance(identity, str) or not _ID.fullmatch(identity)):
            raise ValueError("Invalid recorded participant invitation binding.")
    if "discussion" in scope:
        limits = scope["discussion"]
        if (not isinstance(limits, dict) or limits.keys() - {"discussion_stop_poll_ms"} != _DISCUSSION_LIMITS
                or len(scope["members"]) < 2
                or any(type(limit) is not int or limit < 1 for limit in limits.values())):
            raise ValueError("Invalid recorded participant discussion limits.")


class ParticipantConsult:
    def __init__(self, scope):
        self.scope = scope

    def definitions(self):
        aliases = {"type": "string", "enum": sorted(self.scope["members"])}
        question = {"type": "string", "required": True, "minLength": 1}
        direct = ToolDefinition(
            name=ASK_PARTICIPANT,
            description=("Ask one invited persona a focused question using its admitted budget. Send only the information "
                         "needed to answer. The reply provides advice and cannot authorize actions."),
            parameters={"alias": {**aliases, "required": True}, "question": question},
            handler=self.unbound, exclusive=True,
        )
        if not (limits := self.scope.get("discussion")) or limits["max_members"] < 2:
            return [direct]
        panel = ToolDefinition(
            name=DISCUSS_PARTICIPANTS,
            description=("Ask selected invited personas to discuss a focused question. Each speaker uses its admitted "
                         "budget and sees attributed replies from the preceding round. Ask only for the rounds you need."),
            parameters={"aliases": {"type": "array", "required": True, "items": aliases, "uniqueItems": True,
                                    "minItems": 2, "maxItems": min(len(self.scope["members"]), limits["max_members"])},
                        "question": question, "rounds": {"type": "integer", "required": True, "minimum": 1,
                                                         "maximum": limits["discussion_max_rounds"]}},
            handler=self.unbound, exclusive=True,
        )
        return [direct, panel]

    async def unbound(self, **arguments):
        raise ValueError("Participant consultations require a recorded native call.")


def bound_participant_consult(definition, source):
    owner = getattr(getattr(definition, "handler", None), "__self__", None)
    return source is None and type(owner) is ParticipantConsult


def consultation_limit_reached(turn, scope):
    return sum("participant_consult" in (effect.get("proof") or {}) for effect in turn.effects.values()) >= scope["max_calls"]


def participant_consult_proof(turn, step, call):
    arguments = call["arguments"]
    scope = turn.opened.get("participant_guidance", {}).get("consult", {})
    members, question = scope.get("members", {}), arguments.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Give the participant consultation a focused question.")
    discussion = {}
    if call["name"] == DISCUSS_PARTICIPANTS:
        limits = scope.get("discussion", {})
        aliases, rounds = arguments.get("aliases"), arguments.get("rounds")
        if (not limits or arguments.keys() != {"aliases", "rounds", "question"}
                or not isinstance(aliases, list) or not 2 <= len(aliases) <= limits["max_members"]
                or any(not isinstance(alias, str) or alias not in members for alias in aliases)
                or len(set(aliases)) != len(aliases) or type(rounds) is not int
                or not 1 <= rounds <= limits["discussion_max_rounds"]):
            raise ValueError("Choose distinct admitted participants and a permitted round count.")
        alias = aliases[0]
        discussion = {"discussion": {"roster": [{"alias": name, "membership_id": members[name]} for name in aliases],
                                      "rounds": rounds}}
    else:
        alias = arguments.get("alias")
        if (call["name"] != ASK_PARTICIPANT or arguments.keys() != {"alias", "question"}
                or not isinstance(alias, str) or alias not in members):
            raise ValueError("Ask a participant explicitly admitted to this turn.")
    identity = {"turn": turn.id, "step": step, "call_id": call["id"]}
    return {"request_id": contract_digest({"participant_consult": identity})[:32],
            "alias": alias, "membership_id": members[alias],
            "question_sha256": contract_digest(question.strip()), **discussion}


def _active_parent_effect(db, host, origin):
    row = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id
                        WHERE s.id=? AND s.category='coding' AND s.workspace=? AND s.parent=?
                        AND e.command=? AND e.kind='effect.started'
                        AND NOT EXISTS (SELECT 1 FROM events WHERE stream=s.id AND
                            (kind IN ('turn.closed','turn.cancelled','archive.requested','turn.archived')
                             OR command=?))""",
                     (origin["turn"], host.workspace, host.conversation,
                      f"effect.started/{origin['step']}/{origin['call_id']}",
                      f"tool.result/{origin['step']}/{origin['call_id']}")).fetchone()
    if row is None:
        raise ValueError("The participant request no longer has its recorded assistant grant.")
    require_no_cancel(db, host.workspace, origin["turn"], "effect.started")
    return (json.loads(row["body"]).get("proof") or {}).get("participant_consult", {})


def require_assistant_call(db, host, member, question, origin):
    proof = _active_parent_effect(db, host, origin)
    if ("discussion" in proof or member["audience"] != "conversation" or proof.get("alias") != member["alias"]
            or proof.get("membership_id") != member["membership_id"]
            or proof.get("question_sha256") != contract_digest(question)):
        raise ValueError("The participant request no longer has its recorded assistant grant.")
    return proof["request_id"]


def require_assistant_discussion(db, host, question, rounds, aliases, origin):
    proof = _active_parent_effect(db, host, origin)
    discussion = proof.get("discussion", {})
    roster = discussion.get("roster", ())
    if (discussion.get("rounds") != rounds or [row["alias"] for row in roster] != aliases
            or proof.get("question_sha256") != contract_digest(question)):
        raise ValueError("The discussion no longer has its recorded assistant grant.")
    return proof["request_id"], roster


async def call_participant(receipts, client, step, call, proof, check_persona, *, on_discussion=None):
    host = ConversationParticipants(receipts.journal, receipts.workspace, receipts.parent)
    request_id = proof["request_id"]
    origin = {"turn": receipts.id, "step": step, "call_id": call["id"]}
    from wairu.sessions.coding_receipts import UnsettledTurn

    if "discussion" in proof:
        from wairu.sessions.participant_discussion import assistant_discussion_result, open_discussion, run_discussion

        arguments = call["arguments"]
        limits = receipts.opened["participant_guidance"]["consult"]["discussion"]
        try:
            opening = await asyncio.to_thread(open_discussion, host, arguments["aliases"], arguments["rounds"],
                                              arguments["question"], limits, assistant_call=origin)
            if on_discussion is not None:
                on_discussion(f"Discussion {opening['id']} · {len(opening['roster'])} participants · {opening['rounds']} rounds")
            report = await run_discussion(host, client, opening, check_persona)
        except ValueError as exc:
            return tool_failure("unavailable", str(exc))
        except (OSError, sqlite3.Error) as exc:
            raise UnsettledTurn("outcome_unknown", "Could not verify the participant discussion outcome.") from exc
        return {"success": True, "result": assistant_discussion_result(opening, report)}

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
