"""Operator commands for invited conversation personas."""

from __future__ import annotations

import asyncio
import shlex
from pathlib import Path

from wairu.config import load_default_config
from wairu.sessions.coordination_roles import (
    ROLE_REFERENCE,
    bind_coordination_role,
    catalog_personas,
    persona_catalog,
    persona_receipt,
)
from wairu.sessions.council import Seat
from wairu.sessions.journal import default_journal
from wairu.sessions.participant_guidance import live_participant_guidance, prepare_participant_guidance
from wairu.sessions.participant_inbox import enqueue_participant_input, live_target
from wairu.sessions.participants import ADVICE, ConversationParticipants, participant_alias
from wairu.sessions.spending import BudgetLedger, require_guarded_chat

_HELP = (
    "/participants list | personas | history [@NAME]\n"
    "/participants invite NAME persona:ID[@SHA256] --route INSTANCE:MODEL --budget ID\n"
    "/participants ask @NAME [--deliver] [--reply-to REPLY_ID] QUESTION | leave @NAME\n"
    "/participants use REPLY_ID[,REPLY_ID...] QUESTION | use --live QUESTION\n"
    "/participants deliver REPLY_ID[,REPLY_ID...]"
)


def _conversation(session):
    return ConversationParticipants(default_journal(), str(Path.cwd().resolve()), session.session_id)


def _limits(session):
    defaults = load_default_config()["wairu"]["coordination"]["participants"]
    overrides = session._wairu_config_section("coordination").get("participants", {})
    if not isinstance(overrides, dict) or set(overrides) - set(defaults):
        raise ValueError("Use the supported settings in [wairu.coordination.participants].")
    limits = {**defaults, **overrides}
    if any(type(value) is not type(defaults[key]) or (type(value) is int and value < 1)
           for key, value in limits.items()):
        raise ValueError("Participant settings require positive integer limits and explicit booleans.")
    return limits


def _runtime(session):
    return session._require_grimoire_runtime()


def _client(session):
    client = session._llmcore
    if client is None:
        raise ValueError("Select a working model before inviting or addressing a participant.")
    require_guarded_chat(client)
    return client


async def _invite(session, participants, arguments):
    try:
        alias, selector, route_flag, route, budget_flag, budget = shlex.split(arguments)
    except ValueError:
        raise ValueError("Use /participants invite NAME persona:ID --route INSTANCE:MODEL --budget ID") from None
    if (route_flag, budget_flag) != ("--route", "--budget") or not selector.startswith("persona:") or not ROLE_REFERENCE.fullmatch(selector):
        raise ValueError("Use /participants invite NAME persona:ID --route INSTANCE:MODEL --budget ID")
    alias = participant_alias(alias)
    client = _client(session)
    limits = _limits(session)
    runtime = _runtime(session)
    bound = await asyncio.to_thread(bind_coordination_role, runtime, runtime.grimoire, selector, "conversation")
    role = bound.descriptor
    if (role.output != ADVICE or role.effects or role.required_runes or role.suggested_runes
            or role.output_contract_sha256 is not None or role.rune_export_sha256 is not None):
        raise ValueError(f"Conversation advice requires {ADVICE} and a role with no tools or effects.")
    seat = Seat.from_spec(f"{alias}={route}")
    if seat.pool_name:
        raise ValueError("Choose a direct model route for this participant.")
    ledger = BudgetLedger(participants.journal, participants.workspace)
    balance = await asyncio.to_thread(ledger.status, budget)
    limits["output_tokens"] = min(limits["output_tokens"], balance["output_token_limit"])
    seat = await asyncio.to_thread(seat.pin, client, limits["output_tokens"], bind_destinations=True)
    system = runtime.render_system("wairu/participants/advice") + "\n\n" + bound.instructions
    persona = persona_receipt(bound)["persona"]
    member = await asyncio.to_thread(participants.invite, alias, persona, seat, budget, system, limits)
    return (f"Invited @{alias} · {persona['name']} · persona revision {persona['revision']}\n"
            f"Model {seat.target} · Lite · budget {budget} · up to {limits['output_tokens']} tokens per reply\n"
            f"Ask @{member['alias']} QUESTION. This invitation covers read-only advice on the question you send.")


def _reply_text(result):
    label = f"@{result['alias']} · {result['persona']['name']} · persona revision {result['persona']['revision']}"
    if result["status"] != "returned":
        return f"{label} · {result['status'].replace('_', ' ')} · {result['request_id']}"
    suffix = "\n[Reply clipped at the admitted limit]" if result["truncated"] else ""
    if result.get("delivery_state") == "queued":
        suffix += "\nAdvice queued for the main assistant's next request."
    elif result.get("delivery_state") == "saved":
        suffix += "\nAdvice saved. " + result["delivery_detail"]
    relation = f" · reply to {result['reply_to']}" if "reply_to" in result else ""
    return f"{label}\nReply {result['request_id']}{relation}\n{result['text']}{suffix}"


async def participant_main_turn(session, arguments):
    fields = arguments.split(maxsplit=1)
    if len(fields) != 2 or fields[1].startswith(("/", "!")):
        raise ValueError("Use /participants use REPLY_ID[,REPLY_ID...] QUESTION.")
    limits = _limits(session)
    allowance = {"max_replies": limits["guidance_max_replies"], "max_bytes": limits["guidance_max_bytes"]}
    guidance = (live_participant_guidance(**allowance) if fields[0] == "--live" else await asyncio.to_thread(
        prepare_participant_guidance, _conversation(session), fields[0].split(","), **allowance,
    ))
    return await session._chat(fields[1], participant_guidance=guidance)


def live_participant_command(text):
    fields = text.split()
    if fields[0:2] == ["/participants", "deliver"] or (fields[0:2] == ["/participants", "ask"]
                                                        and fields[3:4] == ["--deliver"]):
        return text.split(maxsplit=1)[1]
    if text.startswith("@") and fields[1:2] == ["--deliver"]:
        return "ask " + text
    return None


async def participants_command(session, arguments):
    verb, rest = (arguments.split(maxsplit=1) + ["", ""])[:2]
    if verb in {"help", "--help"}:
        return _HELP
    if verb == "use":
        await participant_main_turn(session, rest)
        return None
    participants = _conversation(session)
    if verb == "invite":
        return await _invite(session, participants, rest)
    if verb == "personas" and not rest:
        rows = await asyncio.to_thread(catalog_personas, _runtime(session))
        return "\n".join(
            f"{row.draft.display_name} · persona:{row.persona_id}@{row.sha256}"
            for row in rows if any(mode.purpose == "conversation" and mode.output == ADVICE for mode in row.draft.modes)
        ) or "No conversation personas found. Publish a Grimoire persona with a conversation mode."
    if verb == "leave":
        alias = participant_alias(rest.strip())
        await asyncio.to_thread(participants.leave, alias)
        return f"@{alias} left this conversation."
    if verb == "deliver":
        limits = _limits(session)

        def deliver():
            journal, workspace, conversation = participants.journal, participants.workspace, participants.conversation
            target = live_target(journal, workspace, conversation)
            selection = prepare_participant_guidance(
                participants, rest.split(","), max_replies=limits["guidance_max_replies"],
                max_bytes=limits["guidance_max_bytes"],
            )
            with journal.transaction(write=True) as db:
                return enqueue_participant_input(db, workspace, conversation, target, selection["replies"])

        count = await asyncio.to_thread(deliver)
        return f"Queued {count} participant replies." if count else "Those replies are already queued or delivered."

    state = await asyncio.to_thread(participants.snapshot)
    if verb in {"", "list"} and not rest:
        return "\n".join(
            f"@{alias} · {member['persona']['name']} · revision {member['persona']['revision']} "
            f"· {member['limits']['calls'] - state.calls[member['membership_id']]} calls left"
            for alias in sorted(state.members) if (member := state.active(alias, participants.clock()))
        ) or "No invited participants. Use /participants personas to list available personas."
    if verb == "history":
        alias = participant_alias(rest.strip()) if rest.strip() else None
        limit = _limits(session)["history_entries"]
        rows = [
            _reply_text(state.outcomes[key]) if key in state.outcomes else f"@{call['alias']} · unsettled · {key}"
            for key, call in state.requests.items() if alias is None or call["alias"] == alias
        ]
        return "\n\n".join(rows[-limit:]) or "No participant replies recorded."
    if verb == "ask":
        target, question = (rest.split(maxsplit=1) + ["", ""])[:2]
        reply_to = None
        delivery_turn = None
        if question.split(maxsplit=1)[:1] == ["--deliver"]:
            fields = question.split(maxsplit=1)
            if len(fields) != 2:
                raise ValueError("Supply a question after --deliver.")
            question = fields[1]
            delivery_turn = await asyncio.to_thread(
                live_target, participants.journal, participants.workspace, participants.conversation,
            )
        if question.split(maxsplit=1)[:1] == ["--reply-to"]:
            fields = question.split(maxsplit=2)
            if len(fields) != 3:
                raise ValueError("Use /participants ask @NAME --reply-to REPLY_ID QUESTION.")
            _, reply_to, question = fields
        alias = participant_alias(target)
        member = state.active(alias, participants.clock())
        if member is None:
            raise ValueError(f"@{alias} has no active invitation.")
        runtime = _runtime(session)
        catalog = persona_catalog(runtime)

        def check_persona():
            current = catalog.get_persona(member["persona"]["id"])
            if catalog.origin != member["persona"]["origin"] or current.retired:
                raise ValueError(f"The persona for @{alias} is no longer available.")

        return _reply_text(await participants.ask(
            _client(session), member, question, check_persona=check_persona, reply_to=reply_to, delivery_turn=delivery_turn,
        ))
    raise ValueError(_HELP)


async def participant_mention(session, text):
    """Translate only a known owner-addressed mention at the interactive input boundary."""
    if not text.startswith("@"):
        return None
    fields = text.split(maxsplit=1)
    if len(fields) != 2:
        return None
    target, question = fields
    try:
        alias = participant_alias(target)
    except ValueError:
        return None
    snapshot = await asyncio.to_thread(_conversation(session).snapshot)
    if alias in snapshot.members:
        return f"/participants ask @{alias} {question}"
    return None
