"""Publish a continuable transcript from a settled native proposal rejection."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_history import _review_session, _worker_instruction, conversation, publish_worker_transcript
from wairu.sessions.tool_outcomes import TOOL_REJECTED

_SCHEMA = "wairu.swarm.rejected-proposal-transcript.v1"
_REJECTION = "llmcore_tool_proposal_rejection"


def rejected_transcript_id(session):
    return str(uuid5(NAMESPACE_URL, f"{_SCHEMA}:{session}"))


def _terminal_rejection(turn, summary):
    turn.load()
    closed = turn.closed or {}
    last = turn.steps.get(max(turn.steps, default=-1), {})
    if (closed.get("tool_stop") != TOOL_REJECTED
            or closed.get("response") != summary or not summary.strip()
            or turn.inflight is not None or turn.effects.keys() - turn.results.keys()
            or last.get("text") != summary or last.get("calls") != []
            or not last.get("tool_rejection") or last["tool_rejection"]["repair"]):
        raise ValueError("The worker has no settled terminal proposal rejection")
    return closed


async def publish_rejected_transcript(client, worker, result):
    """Retain valid feedback and substitute the host's diagnostic for the rejected reply."""
    from llmcore.context.messages import sanitize_tool_message_pairs
    from llmcore.sessions.input_pin import SessionInputPin

    turn = worker.turn(result.iterations - 1)
    closed = await asyncio.to_thread(_terminal_rejection, turn, result.summary)
    session = await _review_session(client, worker.session)
    if session.context_items or asdict(SessionInputPin.from_session(worker.session, session)) != closed["output_pin"]:
        raise ValueError("The rejected worker conversation changed after settlement")
    instruction = _worker_instruction(session)
    if instruction != turn.opened["system_prompt"]:
        raise ValueError("The rejected worker's instruction changed")
    messages = conversation(session)
    if not messages or messages[-1].role != "assistant":
        raise ValueError("The rejected worker has no saved provider reply")
    original = messages[-1]
    service = {key: result.last_service[key] for key in ("provider", "model", "configured_instance")}
    if any(original.metadata.get(key) != service[key] for key in ("provider", "model")) or (
        original.metadata.get("configured_instance", service["configured_instance"]) != service["configured_instance"]
    ):
        raise ValueError("The rejected worker reply differs from its settled route")

    # Earlier invalid replies can occur during correction. Keep the inputs
    # and every paired observation, and omit rejected intents from the fork.
    prefix = sanitize_tool_message_pairs(
        [message for message in messages[:-1] if not message.metadata.get(_REJECTION)],
    )
    if [message.id for message in prefix if message.role == "tool"] != [
        message.id for message in messages[:-1] if message.role == "tool"
    ]:
        raise ValueError("The rejected worker transcript has unpaired native results")
    final = original.model_copy(update={
        "content": result.summary, "tool_calls": None,
        "metadata": {**service, "wairu_tool_proposal_rejected": True},
    })
    system = next(message for message in session.messages if message.role == "system")
    rows = []
    for message in (system, *prefix, final):
        row = message.model_dump(mode="json", exclude={"id", "session_id", "tokens"}, exclude_none=True)
        row["timestamp"] = message.timestamp.isoformat()
        rows.append(row)
    metadata = {
        "schema": _SCHEMA, "source": worker.session, "turn": turn.id, "through_seq": turn.tail,
        "output_pin": closed["output_pin"], "sha256": contract_digest({"rows": rows}),
    }
    session = await publish_worker_transcript(client, rejected_transcript_id(worker.session), worker.session, metadata, rows)
    return session.id


def verify_rejected_member(db, receipt, body):
    """Check the archived result against this member's recorded closed turn."""
    result, ordinal = body["result"], body["ordinal"]
    start = db.execute(
        "SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
        (receipt.id, f"{receipt.generation}:start-{ordinal}"),
    ).fetchone()
    if not start or type(result.get("iterations")) is not int or result["iterations"] < 1:
        raise ValueError("A rejected transcript needs a recorded worker turn")
    origin = json.loads(start["body"])["stream_origin"]
    rows = db.execute(
        """SELECT s.id,e.body FROM streams s
           JOIN events o ON o.stream=s.id AND o.seq=1
           JOIN events e ON e.stream=s.id AND e.kind='turn.closed'
           WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn'
             AND json_extract(o.body, '$.worker.batch')=? AND json_extract(o.body, '$.worker.member')=?
             AND json_extract(o.body, '$.worker.origin')=? AND json_extract(o.body, '$.worker.iteration')=?""",
        (receipt.workspace, receipt.parent, receipt.id, ordinal, origin, result["iterations"] - 1),
    ).fetchall()
    if len(rows) != 1:
        raise ValueError("The rejected worker turn is unavailable")
    closed = json.loads(rows[0]["body"])
    session = closed["output_pin"]["session_id"]
    if "darwin_argument_stop_at" in closed:
        from wairu.sessions.swarm_darwin_archive import darwin_transcript_id

        archive = darwin_transcript_id(session, rows[0]["id"] if result["iterations"] > 1 else None)
    else:
        archive = rejected_transcript_id(session)
    if (closed.get("tool_stop") != TOOL_REJECTED or closed.get("response") != result["summary"]
            or result.get("ok") is not False or result.get("session_id") != archive
            or result["transcript"].get("session_id") != archive):
        raise ValueError("The rejected worker transcript differs from its settled turn")
