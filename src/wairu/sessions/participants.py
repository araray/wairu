"""Scoped invitations and attributed read-only advice in a Wairu conversation."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from uuid import uuid4

from wairu.sessions.council import Seat, _ask
from wairu.sessions.journal import (
    JournalConflict,
    SessionJournal,
    UninitializedJournal,
    contract_digest,
    drain_write,
)
from wairu.sessions.participant_control import run_participant_work
from wairu.sessions.participant_training import (
    TRAINING_INSTRUCTIONS,
    TRAINING_QUESTION,
    require_training_space,
    stage_training_reply,
    training_request_id,
    validate_training,
)
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.sessions.spending import BudgetLedger, require_guarded_chat

ADVICE = "wairu.participant.advice.v1"
_CATEGORY = "conversation-participants"
_ALIAS = re.compile(r"[a-z][a-z0-9_.-]{0,31}")


def participant_alias(value):
    name = value.removeprefix("@")
    if not _ALIAS.fullmatch(name):
        raise ValueError("Use a lowercase participant name with letters, digits, dots, hyphens or underscores.")
    return name


def validate_participant_question(member, question):
    maximum = member["limits"]["question_chars"]
    if not question or len(question) > maximum:
        raise ValueError(f"Give the participant a question within {maximum} characters.")
    if redact_known_secrets(question) != question:
        raise ValueError("Remove credentials from the participant question.")


def check_participant_persona(catalog, member):
    from grimoire.exceptions import GrimoireError

    try:
        current = catalog.get_persona(member["persona"]["id"])
    except GrimoireError as exc:
        raise ValueError(f"The persona for @{member['alias']} is no longer available.") from exc
    if catalog.origin != member["persona"]["origin"] or current.retired:
        raise ValueError(f"The persona for @{member['alias']} is no longer available.")


@dataclass
class ParticipantState:
    tail: int = 0
    members: dict = field(default_factory=dict)
    invitations: dict = field(default_factory=dict)
    closed: set = field(default_factory=set)
    suspended: set = field(default_factory=set)
    requests: dict = field(default_factory=dict)
    request_sequences: dict = field(default_factory=dict)
    managed_phase_starts: dict = field(default_factory=dict)
    managed_phase_returns: dict = field(default_factory=dict)
    outcomes: dict = field(default_factory=dict)
    memory_admissions: dict = field(default_factory=dict)
    calls: Counter = field(default_factory=Counter)
    discussions: dict = field(default_factory=dict)
    stopped_discussions: set = field(default_factory=set)

    def admitted(self, alias, now):
        member = self.members.get(alias)
        if member and now < member["expires_at"]:
            identity = member["membership_id"]
            if identity not in self.closed or identity in self.suspended:
                return member
        return None

    def active(self, alias, now):
        member = self.admitted(alias, now)
        if member and member["membership_id"] not in self.suspended:
            return member
        return None


class ConversationParticipants:
    """The journal is the source of actor, invitation, and response identity."""

    def __init__(self, journal: SessionJournal, workspace: str, conversation: str, *, clock=time.time):
        if not conversation:
            raise ValueError("Participant commands require an open conversation.")
        self.journal = journal
        self.workspace = workspace
        self.conversation = conversation
        self.stream = contract_digest({"kind": _CATEGORY, "workspace": workspace, "conversation": conversation})[:32]
        self.clock = clock

    def _read(self, db) -> ParticipantState:
        state = ParticipantState()
        row = db.execute(
            "SELECT parent, workspace, category FROM streams WHERE id=?", (self.stream,),
        ).fetchone()
        if row is None:
            return state
        if tuple(row) != (self.conversation, self.workspace, _CATEGORY):
            raise ValueError("Participant journal belongs to a different conversation.")
        for event in self.journal.replay_in(db, self.workspace, _CATEGORY, self.stream):
            state.tail = event["seq"]
            body = event["body"]
            if event["kind"] in {"participant.invited", "participant.resumed", "participant.shared_invitation"}:
                state.members[body["alias"]] = body
                state.invitations[body["membership_id"]] = body
                if previous := body.get("resumed_from"):
                    state.suspended.discard(previous)
                    state.calls[body["membership_id"]] = state.calls[previous]
            elif event["kind"] == "participant.left":
                identity = body["membership_id"]
                state.closed.add(identity)
                if body.get("suspended") is True:
                    state.suspended.add(identity)
                else:
                    state.suspended.discard(identity)
            elif event["kind"] == "participant.asked":
                state.requests[body["request_id"]] = body
                state.request_sequences[body["request_id"]] = event["seq"]
                state.calls[body["membership_id"]] += 1
            elif event["kind"] == "participant.phase_started" and "budget_owner" in body:
                state.managed_phase_starts[(body["request_id"], body["model_call"])] = (event["seq"], body)
            elif event["kind"] == "participant.phase_returned" and "budget_owner" in body:
                state.managed_phase_returns[(body["request_id"], body["model_call"])] = body
            elif event["kind"] in {"participant.replied", "participant.discussion_slot_skipped"}:
                state.outcomes[body["request_id"]] = body
            elif event["kind"] == "participant.memory_admitted":
                state.memory_admissions[body["request_id"]] = body["lessons"]
            elif event["kind"] == "participant.discussion_opened":
                state.discussions[body["id"]] = body
            elif event["kind"] == "participant.discussion_stopped":
                state.stopped_discussions.add(body["id"])
        return state

    def snapshot(self) -> ParticipantState:
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                return self._read(db)
        except (FileNotFoundError, UninitializedJournal):
            return ParticipantState()

    def _append(self, db, state, command, kind, body):
        return self.journal.append_in_transaction(
            db, stream=self.stream, workspace=self.workspace, parent=self.conversation, category=_CATEGORY,
            expected_tail=state.tail, command=command, kind=kind, body=body,
        )

    def invite(self, alias, persona, seat, budget, system, limits, *, memory_space=None, shared_lessons=(),
               engine="lite", engine_descriptor=None):
        alias = participant_alias(alias)
        if engine not in ("lite", "darwin") or (engine == "darwin") != (engine_descriptor is not None):
            raise ValueError("A Darwin participant needs its hosted engine descriptor.")
        if seat.openrouter_quote:
            if not seat.destination_revision or seat.openrouter_quote["output_limit"] != limits["output_tokens"]:
                raise ValueError("Managed OpenRouter participants need a pinned route and output allowance.")
            if engine == "darwin" and engine_descriptor.get("recovery") != "phase_prefix":
                raise ValueError("Managed OpenRouter Darwin requires a replayable advice engine.")
        if shared_lessons and memory_space is None:
            raise ValueError("Choose a persona memory space for the lessons you share.")
        with self.journal.transaction(write=True) as db:
            state = self._read(db)
            now = self.clock()
            if state.admitted(alias, now):
                raise ValueError(f"@{alias} is already invited. Use /participants leave @{alias} first.")
            if sum(bool(state.admitted(name, now)) for name in state.members) >= limits["max_members"]:
                raise ValueError("This conversation reached its participant limit.")
            membership = {
                "version": 1, "membership_id": uuid4().hex, "alias": alias,
                "persona": persona, "seat": seat.record(), "budget": budget, "system": system,
                "engine": engine, "audience": "conversation", "input_scope": "explicit_question",
                "expires_at": now + limits["ttl_seconds"], "limits": limits,
                **({"engine_descriptor": engine_descriptor} if engine_descriptor is not None else {}),
            }
            if shared_lessons:
                from wairu.sessions.participant_memory import release_participant_lessons

                membership["shared_memory"] = release_participant_lessons(
                    db, self.workspace, persona, memory_space, shared_lessons, limits,
                )
            elif memory_space is not None:
                from wairu.sessions.participant_memory import bound_participant_memory

                bound_participant_memory(db, self.workspace, persona, memory_space)
                membership.update(memory_space=memory_space, audience="owner")
            kind = "participant.shared_invitation" if shared_lessons else "participant.invited"
            self._append(db, state, membership["membership_id"], kind, membership)
            return membership

    def leave(self, alias):
        with self.journal.transaction(write=True) as db:
            state = self._read(db)
            member = state.admitted(alias, self.clock())
            if member is None:
                raise ValueError(f"@{alias} has no active invitation.")
            identity = member["membership_id"]
            command = f"discard/{identity}" if identity in state.suspended else f"leave/{identity}"
            self._append(db, state, command, "participant.left", {"membership_id": identity})

    def suspend(self, alias):
        with self.journal.transaction(write=True) as db:
            state = self._read(db)
            member = state.active(alias, self.clock())
            if member is None:
                raise ValueError(f"@{alias} has no active invitation.")
            identity = member["membership_id"]
            self._append(db, state, f"leave/{identity}", "participant.left", {"membership_id": identity, "suspended": True})

    def resume(self, alias):
        """Preserve the invitation's limits and spend while fencing its prior generation."""
        with self.journal.transaction(write=True) as db:
            state = self._read(db)
            member = state.admitted(alias, self.clock())
            if member is None or member["membership_id"] not in state.suspended:
                raise ValueError(f"@{alias} has no suspended invitation to resume.")
            identity = member["membership_id"]
            resumed = {**member, "membership_id": uuid4().hex, "resumed_from": identity}
            kind = "participant.shared_invitation" if "shared_memory" in resumed else "participant.resumed"
            self._append(db, state, f"resume/{identity}", kind, resumed)
            return resumed

    def start(self, member, question, *, reply_to=None, delivery_turn=None, discussion=None, assistant_call=None,
              patch_review=None, training=None, dialogue=(), client=None):
        question = question.strip()
        validate_participant_question(member, question)
        with self.journal.transaction(write=True) as db:
            state = self._read(db)
            self._current(state, member)
            identity = member["membership_id"]
            if any(row["membership_id"] == identity and key not in state.outcomes
                   for key, row in state.requests.items()):
                raise ValueError("This participant has an unsettled request. Inspect /participants history.")
            if state.calls[identity] >= member["limits"]["calls"]:
                raise ValueError("This participant used its admitted request allowance.")
            call = {"request_id": uuid4().hex, "membership_id": identity, "alias": member["alias"],
                    "actor": "owner", "question": question, "audience": member["audience"],
                    **({"engine": member["engine"]} if member.get("engine", "lite") != "lite" else {})}
            if dialogue:
                from wairu.sessions.participant_dialogue import freeze_participant_dialogue, participant_dialogue_limits

                if any(value is not None for value in (discussion, assistant_call, patch_review, training)):
                    raise ValueError("A dialogue grant requires a direct question from the owner.")
                limits = participant_dialogue_limits(member)
                call["dialogue_evidence"] = freeze_participant_dialogue(db, self, dialogue, limits, client=client)
                call["dialogue_limits"] = limits
            if training is not None:
                if any(value is not None for value in (reply_to, delivery_turn, discussion, assistant_call, patch_review)):
                    raise ValueError("Model lesson extraction uses a private owner request.")
                if question != TRAINING_QUESTION:
                    raise ValueError("The persona training question changed.")
                validate_training(db, self, member, training)
                key = training_request_id(self, training["space"], training["operation"])
                if key in state.requests:
                    raise ValueError("This extraction already started. Reopen the original operation.")
                call.update(request_id=key, training=training, memory_selection=[])
            if patch_review is not None:
                from wairu.sessions.participant_review import require_patch_review

                if reply_to or delivery_turn or discussion or assistant_call or member["audience"] != "conversation":
                    raise ValueError("Patch review uses a conversation-visible invitation and a single pending offer.")
                key = require_patch_review(db, self, member, question, patch_review)
                if key in state.requests:
                    raise ValueError("The participant review has already started.")
                call.update(request_id=key, patch_review=patch_review)
            if assistant_call is not None:
                from wairu.sessions.participant_consult import require_assistant_call

                if reply_to or delivery_turn or discussion or member["audience"] != "conversation":
                    raise ValueError("Assistant consultations require a conversation-visible invitation.")
                key = require_assistant_call(db, self, member, question, assistant_call)
                if key in state.requests:
                    raise ValueError("The assistant consultation has already started.")
                call.update(request_id=key, actor="assistant", assistant_call=assistant_call)
            if discussion is not None:
                from wairu.sessions.participant_discussion import bind_discussion_call, require_discussion_parent

                if reply_to is not None or member["audience"] != "conversation":
                    raise ValueError("Discussion slots require conversation-visible advice.")
                call.update(bind_discussion_call(state, member, question, *discussion, self.clock(), delivery_turn))
                opening = state.discussions[discussion[0]]
                require_discussion_parent(db, self, opening)
                if origin := opening.get("assistant_call"):
                    call.update(actor="assistant", assistant_call=origin)
                if call["request_id"] in state.requests:
                    raise ValueError("This discussion slot already has a recorded request.")
            if training is None and "shared_memory" in member:
                from wairu.sessions.participant_memory import current_shared_lesson_pins

                call["memory_selection"] = current_shared_lesson_pins(db, self.workspace, member)
            elif training is None and "memory_space" in member:
                from wairu.sessions.participant_memory import recalled_lessons

                if delivery_turn is not None:
                    raise ValueError("This memory invitation returns advice privately to the owner.")
                call["memory_selection"] = [lesson.receipt() for lesson in recalled_lessons(db, self.workspace, member, question)]
            if delivery_turn is not None:
                from wairu.sessions.participant_inbox import require_live_target

                require_live_target(db, self.workspace, self.conversation, delivery_turn)
                call["delivery_turn"] = delivery_turn
            if reply_to is not None:
                earlier = state.outcomes.get(reply_to)
                if not earlier or earlier["status"] != "returned" or earlier["audience"] != "conversation":
                    raise ValueError("Choose a published participant reply from this conversation.")
                depth = earlier.get("reply_depth", 0) + 1
                if depth > member["limits"]["max_reply_depth"]:
                    raise ValueError("This reply chain reached the participant's admitted depth.")
                call.update(reply_to=reply_to, reply_depth=depth, reply_sha256=contract_digest(earlier))
            if member["seat"].get("openrouter_quote"):
                call["budget_owner"] = f"participant/{self.stream}/{call['request_id']}"
            self._append(db, state, call["request_id"], "participant.asked", call)
            return call

    def _brief(self, call, member=None):
        if training := call.get("training"):
            return json.dumps({"task": call["question"], "artifact_excerpt": training["excerpt"]}, ensure_ascii=False)
        pins = call.get("memory_selection")
        if "discussion_id" in call:
            material = {
                "owner_question": call["question"], "speaker": call["alias"], "round": call["discussion_round"],
                "previous_round": call["previous_round"],
            }
            if digest := call.get("source_evidence_sha256"):
                with self.journal.transaction() as db:
                    opening = db.execute(
                        "SELECT body FROM events WHERE stream=? AND command=? AND kind='participant.discussion_opened'",
                        (self.stream, call["discussion_id"]),
                    ).fetchone()
                evidence = json.loads(opening["body"]).get("source_evidence") if opening else None
                if not evidence or contract_digest(evidence) != digest:
                    raise ValueError("The recorded participant source evidence changed.")
                material["source_evidence"] = evidence
        else:
            if "reply_to" not in call and not pins and "dialogue_evidence" not in call:
                return call["question"]
            material = {"owner_question": call["question"]}
            if evidence := call.get("dialogue_evidence"):
                material["dialogue_evidence"] = evidence
        if "reply_to" not in call and not pins:
            return json.dumps(material, ensure_ascii=False)
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            if "reply_to" in call:
                earlier = self._read(db).outcomes.get(call["reply_to"])
                if earlier is None or contract_digest(earlier) != call["reply_sha256"]:
                    raise ValueError("The cited participant reply changed.")
                material["earlier_advice"] = {
                    "actor": earlier["actor"], "alias": earlier["alias"],
                    "request_id": earlier["request_id"], "text": earlier["text"],
                }
            if pins:
                from wairu.sessions.participant_memory import lesson_prompt_rows, member_memory

                lessons = member_memory(db, self.workspace, member).resolve_current(pins)
                key = "shared_owner_taught_lessons" if "shared_memory" in member else "private_owner_taught_lessons"
                material[key] = lesson_prompt_rows(lessons)
        return json.dumps(material, ensure_ascii=False)

    def _current(self, state, member):
        if state.active(member["alias"], self.clock()) != member:
            raise ValueError(f"The invitation for @{member['alias']} has closed.")

    @staticmethod
    def _instructions(member, call):
        system = member["system"]
        if "training" in call:
            system += "\n\n" + TRAINING_INSTRUCTIONS
        if call.get("assistant_call"):
            system += "\n\nThe main assistant asked this question under the owner's consultation grant. Answer as an adviser."
        if "patch_review" in call:
            from wairu.sessions.participant_review import REVIEW_INSTRUCTIONS

            system += "\n\n" + REVIEW_INSTRUCTIONS
        if "dialogue_evidence" in call:
            from wairu.sessions.participant_dialogue import DIALOGUE_INSTRUCTIONS

            system += "\n\n" + DIALOGUE_INSTRUCTIONS
        if "discussion_id" in call:
            from wairu.sessions.participant_discussion import DISCUSSION_INSTRUCTIONS, DISCUSSION_SOURCE_INSTRUCTIONS

            system += "\n\n" + DISCUSSION_INSTRUCTIONS
            if call.get("source_evidence_sha256"):
                system += "\n\n" + DISCUSSION_SOURCE_INSTRUCTIONS
        return system

    def permit(self, db, member, call):
        """Fence spend admission using the same SQLite transaction as reservation."""
        state = self._read(db)
        self._current(state, member)
        key = call["request_id"]
        if state.requests.get(key) != call or call["membership_id"] != member["membership_id"] or key in state.outcomes:
            raise ValueError("The participant request is no longer current.")
        if evidence := call.get("dialogue_evidence"):
            from wairu.sessions.participant_dialogue import require_participant_dialogue

            require_participant_dialogue(db, self, evidence, call["dialogue_limits"])
        if training := call.get("training"):
            require_training_space(db, self, member, training["space"])
        if review := call.get("patch_review"):
            from wairu.sessions.participant_review import require_patch_review

            if require_patch_review(db, self, member, call["question"], review) != key:
                raise ValueError("The participant patch review binding changed.")
        if (origin := call.get("assistant_call")) and "discussion_id" not in call:
            from wairu.sessions.participant_consult import require_assistant_call

            if require_assistant_call(db, self, member, call["question"], origin) != key:
                raise ValueError("The participant consultation binding changed.")
        if "discussion_id" in call:
            from wairu.sessions.participant_discussion import bind_discussion_call, require_discussion_parent

            fields = bind_discussion_call(state, member, call["question"], call["discussion_id"],
                                          call["discussion_round"], self.clock(), call.get("delivery_turn"))
            if any(call.get(key) != value for key, value in fields.items()):
                raise ValueError("The participant discussion input changed before admission.")
            require_discussion_parent(db, self, state.discussions[call["discussion_id"]])
        if turn := call.get("delivery_turn"):
            from wairu.sessions.participant_inbox import require_live_target

            require_live_target(db, self.workspace, self.conversation, turn)
        if pins := call.get("memory_selection"):
            from wairu.sessions.participant_memory import member_memory

            member_memory(db, self.workspace, member).resolve_current(pins)
            self._append(db, state, f"recall/{key}", "participant.memory_admitted", {"request_id": key, "lessons": pins})

    def finish(self, member, call, record):
        with self.journal.transaction(write=True) as db:
            state = self._read(db)
            key = call["request_id"]
            owner = call.get("budget_owner")
            if state.requests.get(key) != call or call["membership_id"] != member["membership_id"]:
                raise ValueError("The participant request already settled or was replaced.")
            if key in state.outcomes:
                if owner:
                    return state.outcomes[key]
                raise ValueError("The participant request already settled or was replaced.")
            status = record.get("status", "failed")
            reply, clipped = None, False
            now = self.clock()
            discussion = state.discussions.get(call.get("discussion_id"))
            if state.active(member["alias"], now) != member:
                status = "invitation_closed"
            elif call.get("discussion_id") in state.stopped_discussions:
                status = "discussion_stopped"
            elif discussion and any(slot["membership_id"] in state.closed for slot in discussion["roster"]):
                status = "discussion_invitation_closed"
            elif discussion and now >= discussion["deadline"]:
                status = "discussion_expired"
            elif status == "returned" and call.get("memory_selection") and (
                state.memory_admissions.get(key) != call["memory_selection"]
            ):
                status = "memory_unconfirmed"
            if status == "returned" and "shared_memory" in member:
                from wairu.sessions.participant_memory import current_shared_lesson_pins

                try:
                    current_shared_lesson_pins(db, self.workspace, member)
                except ValueError:
                    status = "memory_changed"
            if status == "returned" and owner and call.get("memory_selection") and "memory_space" in member:
                from wairu.sessions.participant_memory import member_memory

                try:
                    member_memory(db, self.workspace, member).resolve_current(call["memory_selection"])
                except ValueError:
                    status = "memory_changed"
            charge = {}
            if status == "returned" and owner:
                from wairu.sessions.openrouter_recovery import check_managed_text_charge

                try:
                    if call.get("engine") == "darwin":
                        from wairu.sessions.participant_darwin import verify_darwin_charges

                        charge = verify_darwin_charges(self, db, state, member, call, record)
                    else:
                        amount = check_managed_text_charge(
                            BudgetLedger(self.journal, self.workspace), db, member["budget"], owner, member["seat"], record,
                        )
                        charge = {"openrouter_spend": record["openrouter_spend"], "charged_nusd": amount,
                                  "budget_owner": owner, "completion_recovered": record.get("completion_recovered", False)}
                except (KeyError, TypeError, ValueError):
                    status = "budget_unconfirmed"
            if status == "returned":
                text = record.get("response")
                if not isinstance(text, str) or not text.strip():
                    status = "empty_response"
                else:
                    safe = redact_known_secrets(text).strip()
                    maximum = member["limits"]["response_chars"]
                    reply, clipped = safe[:maximum], len(safe) > maximum
                    if "training" in call and safe != text.strip():
                        status, reply = "training_invalid", None
            message = {
                "request_id": key, "actor": "persona", "membership_id": member["membership_id"],
                "persona": member["persona"], "alias": member["alias"], "audience": call["audience"],
                "status": status, "text": reply, "truncated": clipped,
                **{key: call[key] for key in ("discussion_id", "discussion_round", "source_evidence_sha256", "engine") if key in call},
                **({"assistant_call": call["assistant_call"]} if "assistant_call" in call else {}),
                **({"patch_review": call["patch_review"]} if "patch_review" in call else {}),
                **({key: call[key] for key in ("reply_to", "reply_depth", "reply_sha256")} if "reply_to" in call else {}),
                **{key: record[key] for key in ("requested", "resolved", "usage", "destination_revision") if key in record},
                **charge,
            }
            if "delivery_turn" in call:
                message["delivery_turn"] = call["delivery_turn"]
            if evidence := call.get("dialogue_evidence"):
                from wairu.sessions.participant_dialogue import dialogue_source_reference

                message["dialogue_sources"] = [dialogue_source_reference(row) for row in evidence]
            if "memory_selection" in call:
                message["memory_selection"] = call["memory_selection"]
                message["memory_admitted"] = state.memory_admissions.get(key, [])
            if "training" in call:
                message = stage_training_reply(db, self, member, call, message)
            self._append(db, state, f"reply/{key}", "participant.replied", message)
            if owner:
                ledger = BudgetLedger(self.journal, self.workspace)
                if call.get("engine") == "darwin":
                    ledger.discard_text_completions(db, member["budget"], f"{owner}/phase/", by_prefix=True)
                else:
                    ledger.discard_text_completions(db, member["budget"], owner)
            if status == "returned" and (turn := call.get("delivery_turn")):
                from wairu.sessions.participant_inbox import enqueue_participant_input

                try:
                    enqueue_participant_input(db, self, turn, [message["request_id"]])
                except (ValueError, JournalConflict) as exc:
                    return {**message, "delivery_state": "saved", "delivery_detail": str(exc)}
                return {**message, "delivery_state": "queued"}
            return message

    async def ask(self, client, member, question, *, check_persona, reply_to=None, delivery_turn=None, discussion=None,
                  assistant_call=None, patch_review=None, training=None, dialogue=()):
        require_guarded_chat(client)
        darwin = member.get("engine", "lite") == "darwin"
        ledger = BudgetLedger(self.journal, self.workspace)
        await asyncio.to_thread(check_persona)
        call, interrupted = await drain_write(asyncio.to_thread(
            self.start, member, question, reply_to=reply_to, delivery_turn=delivery_turn,
            **({"discussion": discussion} if discussion is not None else {}),
            **({"assistant_call": assistant_call} if assistant_call is not None else {}),
            **({"patch_review": patch_review} if patch_review is not None else {}),
            **({"training": training} if training is not None else {}),
            **({"dialogue": dialogue, "client": client} if dialogue else {}),
        ))

        if darwin and call.get("budget_owner"):
            if interrupted is not None:
                await drain_write(asyncio.to_thread(self.finish, member, call, {"status": "cancelled"}))
                raise interrupted
            return await self._execute_managed_darwin(
                client, member, call, check_persona=check_persona, allow_new=True, recovering=False,
            )

        def admit(db):
            self.permit(db, member, call)
            check_persona()

        def phase_event(kind, receipt):
            with self.journal.transaction(write=True) as db:
                state = self._read(db)
                if state.requests.get(call["request_id"]) != call or call["request_id"] in state.outcomes:
                    raise ValueError("The participant phase belongs to a closed request.")
                if kind == "started":
                    self._current(state, member)
                self._append(db, state, f"phase/{call['request_id']}/{receipt['attempt']}/{kind}",
                             f"participant.phase_{kind}", receipt)

        limits = member["limits"]
        try:
            if interrupted is not None:
                raise interrupted
            guard = await asyncio.to_thread(
                ledger.bind, member["budget"], f"participant/{self.stream}/{call['request_id']}",
                attempt_limit=limits["darwin_max_model_attempts"] if darwin else 1, check_admission=admit,
            )
            brief = await asyncio.to_thread(self._brief, call, member)
            system = self._instructions(member, call)
            seat = Seat.from_record(member["seat"])
            options = {
                "output_limit": min(limits["output_tokens"], guard.output_limit),
                "generation_policy": {key: limits[key] for key in (
                    "context_preflight", "count_reasoning_tokens", "reasoning_tokens",
                )},
            }
            if darwin:
                from wairu.sessions.participant_engine import ask_darwin

                request = partial(ask_darwin, client, member, call, seat, brief, system, guard, options, phase_event)
            else:
                if seat.openrouter_quote:
                    saved = await asyncio.to_thread(self.snapshot)
                    options["started_at"] = saved.request_sequences[call["request_id"]]
                request = partial(_ask, client, seat, brief, system, limits["timeout_seconds"], guard, **options)
            if discussion is not None:
                record = await request()
            else:
                record = await run_participant_work(self, [f"leave/{member['membership_id']}"],
                                                    limits.get("discussion_stop_poll_ms"), request)
                if record is None:
                    record = {"status": "invitation_closed"}
            if record["status"] == "returned":
                try:
                    await asyncio.to_thread(check_persona)
                except ValueError:
                    record = {**record, "status": "persona_unavailable"}
        except asyncio.CancelledError:
            await drain_write(asyncio.to_thread(self.finish, member, call, {"status": "cancelled"}))
            raise
        except (ValueError, OSError, sqlite3.Error):
            _, interrupted = await drain_write(asyncio.to_thread(self.finish, member, call, {"status": "failed"}))
            if interrupted is not None:
                raise interrupted
            raise
        if (call.get("budget_owner") and guard.openrouter_completion_staged
                and record["status"] in {"accounting_pending", "budget_unconfirmed"}):
            return _managed_pending(member, call)
        reply, interrupted = await drain_write(asyncio.to_thread(self.finish, member, call, record))
        if interrupted is not None:
            raise interrupted
        return reply

    async def _execute_managed_darwin(self, client, member, call, *, check_persona, allow_new, recovering):
        from wairu.sessions.participant_darwin import WAITING, run_managed_darwin

        work = partial(run_managed_darwin, self, client, member, call, check_persona=check_persona, allow_new=allow_new)
        commands = [f"leave/{member['membership_id']}"]
        if discussion := call.get("discussion_id"):
            commands.append(f"stop/{discussion}")
        try:
            record = await run_participant_work(self, commands, member["limits"].get("discussion_stop_poll_ms"), work)
            if record is None:
                record = {"status": "invitation_closed"}
            status = record["status"]
            if status in WAITING or (recovering and status in {"engine_changed", "replay_changed"}):
                return _managed_pending(member, call, status=status)
            if status == "returned":
                await asyncio.to_thread(check_persona)
                record["completion_recovered"] = recovering
        except asyncio.CancelledError:
            if not recovering:
                await drain_write(asyncio.to_thread(self.finish, member, call, {"status": "cancelled"}))
            raise
        except (ValueError, OSError, sqlite3.Error):
            if recovering:
                raise
            record = {"status": "failed"}
        reply, interrupted = await drain_write(asyncio.to_thread(self.finish, member, call, record))
        if interrupted is not None:
            raise interrupted
        return reply

    async def recover_managed(self, client, request_id, *, check_persona, allow_new=False, open_local_client=None):
        """Look up and publish the original managed reply without resending inference."""
        from wairu.sessions.openrouter_recovery import (
            OpenRouterReconciliationError, managed_recovery_provider, read_managed_text_reply,
        )

        state = await asyncio.to_thread(self.snapshot)
        call = state.requests.get(request_id)
        if not call or not (owner := call.get("budget_owner")):
            raise ValueError("Choose the ID of a managed participant request from this conversation.")
        if allow_new and call.get("engine") != "darwin":
            raise ValueError("--continue applies to managed Darwin participant requests.")
        if reply := state.outcomes.get(request_id):
            return reply
        member = state.invitations[call["membership_id"]]
        if state.active(member["alias"], self.clock()) != member:
            return await asyncio.to_thread(self.finish, member, call, {"status": "invitation_closed"})
        if call.get("engine") == "darwin":
            replay = partial(
                self._execute_managed_darwin, member=member, call=call, check_persona=partial(check_persona, member),
                allow_new=allow_new, recovering=True,
            )
            if client is None and open_local_client is not None:
                async with open_local_client() as local:
                    return await replay(local)
            return await replay(client)
        await asyncio.to_thread(check_persona, member)
        seat = Seat.from_record(member["seat"])
        ledger = BudgetLedger(self.journal, self.workspace)
        start = state.request_sequences[request_id]
        saved = await asyncio.to_thread(ledger.managed_text_completion, member["budget"], owner, start)
        if saved is None:
            return _managed_pending(member, call, status="reply_unconfirmed")
        charge, _ = saved
        lookup = {}
        if charge["state"] == "unknown" and (provider := managed_recovery_provider(client, seat.instance)) is not None:
            guard = await asyncio.to_thread(ledger.bind, member["budget"], owner)
            lookup = {"provider": provider,
                      "wait_seconds": min(member["limits"]["timeout_seconds"], guard.accounting_wait_seconds)}
        try:
            reply = await read_managed_text_reply(
                ledger, member["budget"], owner, start, seat.target, member["seat"],
                read_accounting=bool(lookup), **lookup,
            )
        except OpenRouterReconciliationError as exc:
            if exc.outcome != "pending":
                raise
            return _managed_pending(member, call)
        if reply is None:
            current, _ = await asyncio.to_thread(ledger.openrouter_attempt, member["budget"], charge["id"])
            if current["state"] == "overrun":
                return await asyncio.to_thread(self.finish, member, call, {"status": "budget_overrun"})
            return _managed_pending(member, call)
        await asyncio.to_thread(check_persona, member)
        return await asyncio.to_thread(self.finish, member, call, reply)


def _managed_pending(member, call, *, status="accounting_pending"):
    return {"request_id": call["request_id"], "alias": member["alias"], "persona": member["persona"],
            "audience": call["audience"], "status": status, "recoverable": True}
