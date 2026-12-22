"""Publish continuable Lite transcripts with a journal-verified host report."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_history import _review_session, _worker_instruction, conversation, publish_worker_transcript
from wairu.sessions.tool_outcomes import TOOL_REJECTED

_SCHEMA = "wairu.swarm.rejected-proposal-transcript.v1"
_CUTOFF_SCHEMA = "wairu.swarm.verified-lite-cutoff-transcript.v1"
_REJECTION = "llmcore_tool_proposal_rejection"


def rejected_transcript_id(session):
    return str(uuid5(NAMESPACE_URL, f"{_SCHEMA}:{session}"))


def _cutoff_transcript_id(session, turn_id):
    return str(uuid5(NAMESPACE_URL, f"{_CUTOFF_SCHEMA}:{session}:{turn_id}"))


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
    turn = worker.turn(result.iterations - 1)
    closed = await asyncio.to_thread(_terminal_rejection, turn, result.summary)
    return await _publish_terminal_projection(
        client, worker, result, turn, closed, rejected_transcript_id(worker.session),
        _SCHEMA, "wairu_tool_proposal_rejected",
    )


def _terminal_lite_cutoff(turn, summary):
    turn.load()
    closed = turn.closed or {}
    if (closed.get("lite_verified_draft_cutoff") is not True or closed.get("response") != summary
            or not closed.get("verified_draft_completion")):
        raise ValueError("The worker has no settled host report for its verified draft cutoff")
    return closed


async def publish_lite_cutoff_transcript(client, worker, result):
    """Keep the settled native pairs and replace only the clipped final reply."""
    turn = worker.turn(result.iterations - 1)
    closed = await asyncio.to_thread(_terminal_lite_cutoff, turn, result.summary)
    return await _publish_terminal_projection(
        client, worker, result, turn, closed, _cutoff_transcript_id(worker.session, turn.id),
        _CUTOFF_SCHEMA, "wairu_lite_verified_draft_cutoff",
    )


async def _publish_terminal_projection(client, worker, result, turn, closed, ident, schema, marker):
    from llmcore.context.messages import sanitize_tool_message_pairs
    from llmcore.sessions.input_pin import SessionInputPin

    session = await _review_session(client, worker.session)
    if session.context_items or asdict(SessionInputPin.from_session(worker.session, session)) != closed["output_pin"]:
        raise ValueError("The worker conversation changed after its host report")
    instruction = _worker_instruction(session)
    if instruction != turn.opened["system_prompt"]:
        raise ValueError("The worker's instruction changed")
    messages = conversation(session)
    if not messages or messages[-1].role != "assistant":
        raise ValueError("The worker has no saved provider reply")
    original = messages[-1]
    service = {key: result.last_service[key] for key in ("provider", "model", "configured_instance")}
    if any(original.metadata.get(key) != service[key] for key in ("provider", "model")) or (
        original.metadata.get("configured_instance", service["configured_instance"]) != service["configured_instance"]
    ):
        raise ValueError("The worker reply differs from its settled route")

    # Earlier invalid replies can occur during correction. Keep the inputs
    # and every paired observation, and omit rejected intents from the fork.
    prefix = sanitize_tool_message_pairs(
        [message for message in messages[:-1] if not message.metadata.get(_REJECTION)],
    )
    if [message.id for message in prefix if message.role == "tool"] != [
        message.id for message in messages[:-1] if message.role == "tool"
    ]:
        raise ValueError("The worker transcript has unpaired native results")
    final = original.model_copy(update={
        "content": result.summary, "tool_calls": None,
        "metadata": {**service, marker: True},
    })
    system = next(message for message in session.messages if message.role == "system")
    rows = []
    for message in (system, *prefix, final):
        row = message.model_dump(mode="json", exclude={"id", "session_id", "tokens"}, exclude_none=True)
        row["timestamp"] = message.timestamp.isoformat()
        rows.append(row)
    metadata = {
        "schema": schema, "source": worker.session, "turn": turn.id, "through_seq": turn.tail,
        "output_pin": closed["output_pin"], "sha256": contract_digest({"rows": rows}),
    }
    session = await publish_worker_transcript(client, ident, worker.session, metadata, rows)
    return session.id


def _settled_member_turn(db, receipt, body):
    result, ordinal = body["result"], body["ordinal"]
    start = db.execute(
        "SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
        (receipt.id, f"{receipt.generation}:start-{ordinal}"),
    ).fetchone()
    if not start or type(result.get("iterations")) is not int or result["iterations"] < 1:
        raise ValueError("A host transcript needs a recorded worker turn")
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
        raise ValueError("The archived worker turn is unavailable")
    return rows[0]["id"], json.loads(rows[0]["body"])


def verify_rejected_member(db, receipt, body):
    """Check the archived result against this member's recorded closed turn."""
    result = body["result"]
    turn_id, closed = _settled_member_turn(db, receipt, body)
    session = closed["output_pin"]["session_id"]
    if "darwin_argument_stop_at" in closed:
        from wairu.sessions.swarm_darwin_archive import darwin_transcript_id

        archive = darwin_transcript_id(session, turn_id if result["iterations"] > 1 else None)
    else:
        archive = rejected_transcript_id(session)
    if (closed.get("tool_stop") != TOOL_REJECTED or closed.get("response") != result["summary"]
            or result.get("ok") is not False or result.get("session_id") != archive
            or result["transcript"].get("session_id") != archive):
        raise ValueError("The rejected worker transcript differs from its settled turn")


def verify_checked_host_member(db, receipt, body):
    result = body["result"]
    markers = {"lite_verified_draft_cutoff", "darwin_verified_draft_stop"} & result.keys()
    if len(markers) != 1:
        raise ValueError("A host report requires its exact completion marker")
    [marker] = markers
    turn_id, closed = _settled_member_turn(db, receipt, body)
    session = closed["output_pin"]["session_id"]
    if marker == "darwin_verified_draft_stop":
        from wairu.sessions.swarm_darwin_archive import darwin_transcript_id

        archive = darwin_transcript_id(session, turn_id if result["iterations"] > 1 else None)
    else:
        archive = _cutoff_transcript_id(session, turn_id)
    proof = closed.get("verified_draft_completion") or {}
    if (result[marker] is not True or closed.get(marker) is not True
            or not proof or result.get("output_truncated") or closed.get("response") != result["summary"]
            or result.get("session_id") != archive or (result.get("transcript") or {}).get("session_id") != archive
            or (result["ok"] and (result.get("verified_draft") or {}).get("run") != proof["run"])):
        raise ValueError("The host worker transcript differs from its verified draft result")
