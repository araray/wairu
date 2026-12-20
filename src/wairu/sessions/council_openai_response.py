"""Keep an accepted text-only OpenAI operation bound to its original Council slot."""

import asyncio
import json
import sqlite3
from dataclasses import dataclass
from functools import partial

from wairu.sessions.journal import JournalConflict, contract_digest, drain_write
from wairu.sessions.openrouter_recovery import RecoveredCouncilReply


_POLICY = "recover_openai_stored_responses"
_START_SCOPE = "stored_openai_text"
_TABLE = "council_openai_response_checkpoints"


def council_openai_policy(llm, previous, *, eligible):
    if previous is not None:
        return previous.opened.get(_POLICY) is True
    if not eligible:
        return False
    from wairu.sessions.stored_response import stored_response_opening

    config = getattr(llm, "config", {}) or {}
    return bool(stored_response_opening(config.get("wairu", {}).get("protocol", {})))


def stored_council_opening(llm, seat, enabled):
    if not enabled or seat.engine != "lite" or seat.pool or seat.adapter != "openai" or not seat.destination_revision:
        return {}
    from llmcore.routing.models import Target

    target = Target.parse(seat.request_options()["target"])
    preview = getattr(llm, "preview_stored_response_destination", None)
    if not callable(preview) or not callable(getattr(llm, "recover_openai_text_response", None)):
        return {}
    destination = preview(target=target.spec())
    if destination is None or destination.revision != seat.destination_revision:
        return {}
    return {_START_SCOPE: {"target": target.spec(), "destination": seat.destination_revision}}


def council_response_recorder(writer, started, seat, opening):
    if _START_SCOPE in opening and type(started) is int:
        return CouncilOpenAIResponse(writer, started, seat.destination_bindings())
    return None


def _verify(start, checkpoint):
    scope = start[_START_SCOPE]
    if (checkpoint["version"] != 1 or checkpoint["target"] != scope["target"]
            or checkpoint["operation"]["destination"] != scope["destination"]):
        raise ValueError("The accepted OpenAI response differs from the original Council request")


def _write(writer, sequence, checkpoint, evidence):
    with writer.journal.write_receipts() as db:
        owner = db.execute("""
            SELECT a.body FROM streams s JOIN events a ON a.stream=s.id
            JOIN events opening ON opening.stream=s.id AND opening.seq=1
            WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='council'
            AND opening.kind='council.opened' AND json_extract(opening.body,'$.recover_openai_stored_responses')=1
            AND a.seq=? AND a.kind IN ('seat.started','facilitator.started')
            AND NOT EXISTS (SELECT 1 FROM events e WHERE e.stream=s.id AND e.seq>a.seq
                            AND e.kind IN ('round.sealed','council.closed','owner.pause_resolved'))
        """, (writer.id, writer.workspace, writer.parent, sequence)).fetchone()
        if owner is None:
            raise JournalConflict("The OpenAI response no longer belongs to this Council slot")
        start = json.loads(owner["body"])
        _verify(start, checkpoint)
        db.execute("""CREATE TABLE IF NOT EXISTS council_openai_response_checkpoints (
            stream TEXT NOT NULL, start_seq INTEGER NOT NULL, digest TEXT NOT NULL, checkpoint TEXT NOT NULL,
            PRIMARY KEY(stream,start_seq),
            FOREIGN KEY(stream,start_seq) REFERENCES events(stream,seq) ON DELETE CASCADE
        ) WITHOUT ROWID""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS fence_council_openai_retries BEFORE INSERT ON events
            WHEN NEW.kind IN ('owner.retry_authorized','owner.pause_resolved','owner.queue_recovered')
                 AND EXISTS (SELECT 1 FROM council_openai_response_checkpoints AS c
                             JOIN json_each(NEW.body,'$.requests') AS r
                             ON c.start_seq=json_extract(r.value,'$.started_seq') WHERE c.stream=NEW.stream)
            BEGIN SELECT RAISE(ABORT, 'Resume the accepted OpenAI Council response before retrying'); END""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS retire_council_openai_checkpoints AFTER INSERT ON events
            WHEN NEW.kind IN ('round.sealed','council.closed')
            BEGIN DELETE FROM council_openai_response_checkpoints WHERE stream=NEW.stream; END""")
        payload = {"response": checkpoint, "evidence": evidence}
        digest = contract_digest({"start": start, **payload})
        db.execute("INSERT INTO council_openai_response_checkpoints VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                   (writer.id, sequence, digest, json.dumps(payload, ensure_ascii=False)))
        saved = db.execute("SELECT digest FROM council_openai_response_checkpoints WHERE stream=? AND start_seq=?",
                           (writer.id, sequence)).fetchone()
        if saved["digest"] != digest:
            raise JournalConflict("This Council slot already has a different OpenAI operation")


@dataclass
class CouncilOpenAIResponse:
    writer: object
    sequence: int
    destinations: dict
    acceptance_observed: bool = False

    async def record(self, record, checkpoint):
        from llmcore.exceptions import StreamCompletionUnconfirmed

        self.acceptance_observed = True
        evidence = {key: record[key] for key in ("generation", "request_context", "context_refit") if key in record}
        try:
            _, cancelled = await drain_write(self.writer.journal.run_write(
                _write, self.writer, self.sequence, checkpoint, evidence,
            ))
        except (JournalConflict, OSError, TypeError, ValueError, sqlite3.Error):
            raise StreamCompletionUnconfirmed("Could not record the accepted OpenAI Council response") from None
        if cancelled:
            raise cancelled

    def options(self, record):
        return {"stream": True, "expected_destinations": self.destinations,
                "record_openai_text_response": partial(self.record, record)}


def stored_council_requests(review):
    """Project which current starts have private response identities. This is a local read."""
    if not review.writer or not review.opened.get(_POLICY):
        return {}
    with review.writer.journal.transaction() as db:
        if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (_TABLE,)).fetchone() is None:
            return {}
        return {row["start_seq"]: row["scheduled"] == 1 for row in db.execute(
            """SELECT start_seq, json_extract(checkpoint,'$.response.scheduled') AS scheduled
               FROM council_openai_response_checkpoints WHERE stream=?""", (review.council_id,),
        )}


def _read(review, start):
    with review.writer.journal.transaction() as db:
        row = db.execute("SELECT digest,checkpoint FROM council_openai_response_checkpoints WHERE stream=? AND start_seq=?",
                         (review.council_id, start["seq"])).fetchone()
    if row is None:
        raise JournalConflict("The OpenAI Council checkpoint changed during recovery")
    payload = json.loads(row["checkpoint"])
    if row["digest"] != contract_digest({"start": start["body"], **payload}):
        raise ValueError("The OpenAI Council checkpoint differs from the original request")
    _verify(start["body"], payload["response"])
    return payload


async def _recover_reply(llm, review, start, seat, role, schedule_for, policy, complete_reply) -> RecoveredCouncilReply | str:
    from llmcore.exceptions import LLMCoreError

    recover = getattr(llm, "recover_openai_text_response", None)
    if not callable(recover):
        return "The accepted Council response needs llmcore OpenAI text recovery support"
    try:
        payload = await asyncio.to_thread(_read, review, start)
    except (JournalConflict, KeyError, TypeError, ValueError):
        return "The accepted OpenAI Council receipt could not be verified"
    checkpoint = payload["response"]
    schedule = schedule_for(seat.name, role) if checkpoint["scheduled"] else None
    if checkpoint["scheduled"] and schedule is None:
        return "Resume needs the original Council route scheduler"
    try:
        async with asyncio.timeout(review.opened["seat_seconds"]):
            text, usage = await recover(checkpoint["target"], checkpoint, request_schedule=schedule)
    except (LLMCoreError, TimeoutError):
        return "OpenAI accepted the Council request. Resume to check its original reply again."
    reply = await complete_reply(llm, seat, text, usage, payload["evidence"], policy)
    if reply["status"] != "returned":
        return "The original OpenAI reply could not confirm its admitted Council route"
    return RecoveredCouncilReply(start, reply)


async def recover_council_openai(
    llm, review, seats, facilitator, schedule_for, policy, complete_reply, recorded, *, parallel,
) -> dict[int, str]:
    eligible = {event["seq"]: event for event in review.eligible_events()}
    roster = {seat.name: seat for seat in seats}
    limit = asyncio.Semaphore(parallel)

    async def recover_one(request):
        role, name = request["role"], request["seat"]
        seat = facilitator if role == "facilitator" else roster[name]
        async with limit:
            return await _recover_reply(llm, review, eligible[request["started_seq"]], seat, role,
                                        schedule_for, policy, complete_reply)

    pending = [request for request in review.unconfirmed() if request["started_seq"] in recorded]
    tasks = []
    async with asyncio.TaskGroup() as group:
        for request in pending:
            if request["started_seq"] in eligible:
                tasks.append((request, group.create_task(recover_one(request))))
    failures = {}
    for request, task in tasks:
        result = task.result()
        if isinstance(result, RecoveredCouncilReply):
            review.recovered[(request["role"], request["seat"])] = result
        else:
            failures[request["started_seq"]] = result
    return failures
