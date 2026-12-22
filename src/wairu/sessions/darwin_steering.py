"""Bind editor corrections to the Darwin request that first carries them."""

import asyncio
import json
import re
from dataclasses import dataclass
from functools import partial

from wairu.sessions.darwin_retry import (
    PINNED_DECISION_PHASES,
    REQUEST_PIN,
    RESEND_OF,
    SHARED_PROVIDER_RETRY,
    discard_headless_request,
    encode_headless_request,
    headless_buffered_retry_limit,
    headless_stream_retry_limit,
    load_headless_request,
    provider_request_digest,
    save_headless_request,
    terminal_retry_limit,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.turn_steering import (
    MAX_GUIDANCE_BYTES,
    SteeringAdvanced,
    _eligible_command_id,
    bind_steering,
    has_steering_inbox,
    valid_steering_command_id,
    with_steering_guidance,
)

DARWIN_STEER_METHOD = "wairu.dev/darwinSteer"
DARWIN_TERMINAL = "SELECT 1 FROM events WHERE stream=? AND kind IN ('darwin.completed','darwin.abandoned') LIMIT 1"
STEERING_BINDING = "darwin_steering_binding"
STEERING_PLAN = "darwin_steering_plan"
_GUIDANCE_PHASES = frozenset({"plan", "think", "finalize"})


def carries_steering(phase):
    return phase in _GUIDANCE_PHASES


def valid_darwin_plan(plan):
    return (isinstance(plan, dict) and plan.keys() == {"attempt", "input", "text", "sha256"}
            and type(plan["attempt"]) is int and plan["attempt"] > 0
            and isinstance(plan["input"], str) and re.fullmatch(r"[0-9a-f]{64}", plan["input"]) is not None
            and isinstance(plan["text"], str) and 0 < len(plan["text"].encode()) <= MAX_GUIDANCE_BYTES
            and plan["sha256"] == contract_digest(plan["text"]))


def _binding(attempt, phase, selected):
    return {"attempt": attempt, "phase": phase, "commands": [item["command_id"] for item in selected],
            "sha256": contract_digest(selected)}


def validate_guarded_steering(binding, *, attempt, phase):
    if (not isinstance(binding, dict) or binding.keys() != {"attempt", "phase", "commands", "sha256"}
            or type(binding["attempt"]) is not int or binding["attempt"] != attempt or binding["phase"] != phase
            or not isinstance(binding["commands"], list)
            or not all(valid_steering_command_id(key) for key in binding["commands"])
            or len(set(binding["commands"])) != len(binding["commands"])
            or not isinstance(binding["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", binding["sha256"])):
        raise ValueError("Invalid recorded steering for a guarded Darwin phase.")


@dataclass(frozen=True)
class GuardedSteering:
    selected: list[dict[str, str]]
    queued: list[dict[str, str]] | None

    def receipt(self, attempt, phase):
        return _binding(attempt, phase, self.selected)


def install_darwin_steering_guard(db):
    # Earlier code can read the turn, but cannot silently drop accepted corrections.
    db.execute(f"""
        CREATE TRIGGER IF NOT EXISTS protect_darwin_steering BEFORE INSERT ON events
        WHEN ((NEW.kind='darwin.checkpoint'
          AND json_extract(NEW.body,'$.darwin_model_attempts.recent[#-1].outcome')='started'
          AND json_extract(NEW.body,'$.darwin_model_attempts.recent[#-1].phase') IN ('plan','think','finalize')
          AND json_type(NEW.body,'$.darwin_steering_binding') IS NULL)
          OR (NEW.kind='darwin.completed' AND json_type(NEW.body,'$.darwin_steering') IS NULL))
          AND EXISTS (SELECT 1 FROM coding_turn_steering m JOIN streams s ON s.id=m.turn_id
                      WHERE m.turn_id=NEW.stream AND s.workspace=m.workspace AND s.category='darwin-interactive'
                        AND {_eligible_command_id('m.command_id')})
        BEGIN SELECT RAISE(ABORT,'Recorded Darwin steering requires a compatible owner'); END
    """)


def _delivered_at(db, row, *, before_seq=None):
    if row["attempt_seq"] is None:
        return None
    delivered = db.execute("""
        SELECT settled.at FROM events admitted
        JOIN json_each(admitted.body,'$.darwin_steering_binding.commands') command
        JOIN events settled ON settled.stream=admitted.stream AND settled.seq>admitted.seq
        JOIN json_each(settled.body,'$.darwin_model_attempts.recent') result
        WHERE admitted.stream=? AND admitted.seq>=? AND command.value=?
          AND json_extract(admitted.body,'$.darwin_steering_binding.attempt')=json_extract(result.value,'$.number')
          AND json_extract(result.value,'$.outcome')='completed'
          AND (? IS NULL OR settled.seq<?) ORDER BY settled.seq LIMIT 1
    """, (row["turn_id"], row["attempt_seq"], row["command_id"], before_seq, before_seq)).fetchone()
    return delivered[0] if delivered else None


def review_darwin_steering(db, row):
    attempt = row["attempt_seq"]
    if _delivered_at(db, row) is not None:
        state = "delivered"
    elif db.execute(DARWIN_TERMINAL, (row["turn_id"],)).fetchone():
        state = "unconfirmed" if attempt is not None else "undelivered"
    else:
        state = "admitted" if attempt is not None else "queued"
    return {field: row[field] for field in ("turn_id", "command_id", "at", "position", "step", "attempt_seq")} | {
        "state": state,
    }


def delivered_darwin_steering(db, workspace, turn, *, before_seq=None):
    if not has_steering_inbox(db):
        return []
    return [{"command_id": row["command_id"], "text": row["text"], "timestamp": delivered_at}
            for row in db.execute("""
        SELECT * FROM coding_turn_steering WHERE workspace=? AND turn_id=? AND attempt_seq IS NOT NULL ORDER BY position
    """, (workspace, turn)) if (delivered_at := _delivered_at(db, row, before_seq=before_seq)) is not None]


class DarwinSteering:
    def __init__(self, recording, *, allow_request_evidence=None, source_history=None):
        self._recording = recording
        self.writer = recording.writer
        self.retry_at = recording.retry_provider_at
        self.retry_phase = recording.attempts.get(self.retry_at, {}).get("phase")
        self.plan = recording.extra.get(STEERING_PLAN)
        self._steering_enabled = recording.opening.get("darwin_steering") == 1
        self._pins_requests = recording.opening.get(SHARED_PROVIDER_RETRY) is True
        self._pins_headless_streams = recording.pins_headless_stream_requests
        self._pins_decision_requests = recording.pins_plan_and_decision_requests
        config = recording.opening.get("darwin_config", {})
        self._retry_bytes = (
            terminal_retry_limit(config) if recording.pins_terminal_requests else
            headless_buffered_retry_limit(config) if recording.pins_headless_buffered_requests else
            headless_stream_retry_limit(config) if self._pins_headless_streams else 0
        )
        self._allow_request_evidence = allow_request_evidence
        self._source_history = source_history
        self._source_fields = recording.resend_source_fields
        self._retry_pin = recording.provider_request_pins.get(self.retry_at)
        self._retry_sources = recording.resend_sources.get(self.retry_at)

    @property
    def matching_resend_pending(self) -> bool:
        return self.retry_at is not None and self._retry_pin is not None

    def _plan_input(self, provider, model, wire, state, instance):
        if self._pins_decision_requests:
            request = provider_request_digest(provider.get_name(), instance, model, "plan", wire)
            return contract_digest({"request": request, "iteration": state.iteration_count}) if request else None
        return contract_digest({"provider": provider.get_name(), "model": model, "iteration": state.iteration_count,
                                "messages": [message.model_dump(mode="json", include={"role", "content", "metadata"})
                                             for message in wire["context"]]})

    def replay_plan(self, provider, model, wire, state, *, instance=None):
        from wairu.sessions.darwin_stream import DarwinStop

        plan = self.plan
        if self.retry_at is None or self.retry_phase == "plan" or plan is None or state is None:
            return None
        if not valid_darwin_plan(plan):
            raise DarwinStop("steering_changed", "The saved Darwin plan failed its integrity check.")
        if self.retry_at <= plan["attempt"] or plan["input"] != self._plan_input(provider, model, wire, state, instance):
            return None
        reply = {"choices": [{"message": {"content": plan["text"]}, "finish_reason": "stop"}]}
        return reply if provider.extract_response_content(reply) == plan["text"] else None

    def record_plan(self, number, provider, model, wire, response, state, *, instance=None):
        from llmcore.agents.cognitive.models import PlanInput
        from llmcore.agents.cognitive.phases.plan import _parse_plan_response

        if state is None:
            return None
        content = provider.extract_response_content(response)
        if not content or len(content.encode()) > MAX_GUIDANCE_BYTES:
            return None
        plan = content
        if not self._pins_decision_requests:
            parsed = _parse_plan_response(content, PlanInput(goal=state.goal))
            plan = "PLAN:\n" + "\n".join(f"{index}. {step}" for index, step in enumerate(parsed.step_descriptions, 1))
        if len(plan.encode()) > MAX_GUIDANCE_BYTES or (
            self._allow_request_evidence is not None and not self._allow_request_evidence(plan)
        ):
            return None
        if not (plan_input := self._plan_input(provider, model, wire, state, instance)):
            return None
        return {STEERING_PLAN: {"attempt": number, "input": plan_input,
                                "text": plan, "sha256": contract_digest(plan)}}

    def _selection(self, phase, *, guarded=None):
        writer = self.writer
        with writer.journal.transaction() as db:
            db.execute("BEGIN")
            all_rows = db.execute(f"""
                SELECT command_id,text,attempt_seq FROM coding_turn_steering
                WHERE workspace=? AND turn_id=? AND {_eligible_command_id()} ORDER BY position
            """, (writer.workspace, writer.id)).fetchall() if has_steering_inbox(db) else []
            if guarded is not None:
                return self._restore_selection(all_rows, guarded, phase), None
            if self.retry_at is not None:
                binding = db.execute("""
                    SELECT json_extract(body,'$.darwin_steering_binding') FROM events WHERE stream=? AND kind='darwin.checkpoint'
                      AND json_extract(body,'$.darwin_steering_binding.attempt')=?
                """, (writer.id, self.retry_at)).fetchone()
                if binding is None:
                    return [], None
                saved = json.loads(binding[0])
                return self._restore_selection(all_rows, saved, phase), None
        queued = [{"command_id": item["command_id"], "text": item["text"]} for item in all_rows if item["attempt_seq"] is None]
        selected = [{"command_id": item["command_id"], "text": item["text"]} for item in all_rows]
        return selected, queued

    @staticmethod
    def _restore_selection(rows, saved, phase):
        if (not isinstance(saved, dict) or saved.keys() != {"attempt", "phase", "commands", "sha256"}
                or not isinstance(saved["commands"], list)):
            raise ValueError("The saved Darwin steering binding is invalid.")
        selected = [{"command_id": row["command_id"], "text": row["text"]} for row in rows
                    if row["command_id"] in saved["commands"]]
        if (saved["commands"] != [item["command_id"] for item in selected]
                or saved["sha256"] != contract_digest(selected) or (selected and saved["phase"] != phase)):
            raise ValueError("The original Darwin steering or its request phase changed before retry.")
        return selected

    async def prepare_guarded(self, phase, wire, saved):
        from wairu.sessions.darwin_stream import DarwinStop

        if not self._steering_enabled or not carries_steering(phase):
            return wire, None
        try:
            selected, queued = await asyncio.to_thread(self._selection, phase, guarded=saved)
            return self._guided(wire, selected), GuardedSteering(selected, queued)
        except ValueError as exc:
            raise DarwinStop("steering_changed", str(exc)) from exc

    async def begin(self, checkpoint, provider, model, *, instance, phase, trace, wire, iteration=None, history_retry=None):
        from wairu.sessions.darwin_stream import DarwinStop

        replacement = self.retry_at is not None and phase == self.retry_phase
        while True:
            extra = {}
            before_insert = []
            guided = wire
            if self._steering_enabled and carries_steering(phase):
                try:
                    # Rebuilt prerequisite phases cannot consume new guidance or the reviewed retry.
                    selected, queued = ([], None) if self.retry_at is not None and not replacement else (
                        await asyncio.to_thread(self._selection, phase)
                    )
                    guided = self._guided(wire, selected)
                except ValueError as exc:
                    raise DarwinStop("steering_changed", str(exc)) from exc
                attempt = checkpoint.started + 1
                extra = {STEERING_BINDING: _binding(attempt, phase, selected)}
                if queued is not None:
                    before_insert.append(partial(bind_steering, receipts=self.writer, step=attempt, selected=queued))
            streamed_native = (
                self._pins_headless_streams and phase == "think" and wire.get("stream") is True and bool(wire.get("tools"))
            )
            must_pin = streamed_native or (self._pins_decision_requests and phase in PINNED_DECISION_PHASES)
            if self._source_fields and phase == "think":
                pin_field, block_field = self._source_fields
                sources = await self._request_sources(replacement, block_field)
                extra[pin_field] = {"attempt": checkpoint.started + 1, "sources": sources}
            if history_retry is not None:
                from wairu.sessions.darwin_history_retry import history_retry_binding

                extra.update(history_retry_binding(history_retry, (provider, instance, model), phase, guided))
            if self._pins_requests or must_pin or self.matching_resend_pending:
                if self.matching_resend_pending and replacement and must_pin:
                    # Older recorded requests only have the current projection to detect drift.
                    if not (self._retry_sources is None and self._source_history is not None
                            and self._source_history.resend_source_drift):
                        original = await asyncio.to_thread(load_headless_request, self.writer, self.retry_at,
                                                           iteration, self._retry_bytes)
                        if original is not None:
                            guided = original
                pin = provider_request_digest(provider, instance, model, phase, guided)
                if self.matching_resend_pending and (not replacement or pin != self._retry_pin):
                    raise DarwinStop("provider_resend_changed", "Restore the original request inputs and resume again.")
                if must_pin and pin is None:
                    raise DarwinStop("provider_request_unrecordable", "The Darwin request cannot be verified for retry.")
                if pin is not None:
                    extra[REQUEST_PIN] = pin
                if self.matching_resend_pending:
                    extra[RESEND_OF] = self.retry_at
                if must_pin and iteration is not None and self._allow_request_evidence is not None:
                    payload = encode_headless_request(guided, limit=self._retry_bytes, allowed=self._allow_request_evidence)
                    if payload is not None:
                        before_insert.append(partial(save_headless_request, turn=self.writer.id,
                                                     attempt=checkpoint.started + 1, iteration=iteration, payload=payload))

            def bind_request(db):
                for write in before_insert:
                    write(db)

            try:
                number = await checkpoint.begin(provider, model, instance=instance, phase=phase, trace=trace,
                                                extra=extra, before_insert=bind_request if before_insert else None)
            except SteeringAdvanced:
                # An inbox submission won the write transaction. Rebuild before dispatch.
                continue
            if replacement or self.retry_phase is None:
                self.retry_at = None
            return number, guided

    async def _request_sources(self, replacement, block_field):
        from wairu.sessions.darwin_stream import DarwinStop

        history = self._source_history
        if not replacement or self._retry_sources is None:
            return history.resend_sources() if history is not None else []
        sources = self._retry_sources
        if not sources:
            return sources
        if history is None:
            issue = {"path": sources[0]["path"], "state": "unavailable"}
        else:
            issue = await asyncio.to_thread(history.check_resend_sources, sources)
        if issue:
            recording = self._recording
            await recording.checkpoint(session_id=recording.session_id, extra={
                block_field: {"attempt": self.retry_at, **issue},
            })
            raise DarwinStop("provider_resend_source_changed", resend_source_block_message(issue))
        return sources

    def finish_request(self, number, outcome):
        if (self._pins_headless_streams or self._pins_decision_requests) and outcome in {"completed", "failed"}:
            return partial(discard_headless_request, turn=self.writer.id, attempt=number)
        return None

    @staticmethod
    def _guided(wire, selected):
        if not selected:
            return wire
        guidance = with_steering_guidance({}, selected)["request_guidance"]
        context = list(wire["context"])
        for index in range(len(context) - 1, -1, -1):
            message = context[index]
            if message.role == "user":
                context[index] = message.model_copy(update={"content": f"{message.content}\n\n{guidance}", "tokens": None})
                return {**wire, "context": context}
        raise ValueError("The selected Darwin request has no user message for steering.")


def resend_source_block_message(issue):
    return (f"Source {issue['path']!r} was {issue['state']} during the resend check. "
            "Restore the original source to resend or open a new turn with the current files.")
