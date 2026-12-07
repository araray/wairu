"""Publish the settled public conversation of a recorded Darwin writer."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_draft_checks import draft_check_at, draft_feedback
from wairu.sessions.swarm_history import publish_worker_transcript

_SCHEMA = "wairu.swarm.darwin-transcript.v1"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_FOLLOW_HISTORY_SPELL = "wairu/subagents/follow_history"


def darwin_transcript_id(source_session: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{_SCHEMA}:{source_session}"))


async def darwin_follow_history(client, source, max_bytes, runtime=None):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

    from wairu.integrations.grimoire_runtime import bundled_runtime
    from wairu.sessions.coding_handoff import (
        HandoffSizeExceeded,
        _archive_extract,
        _bounded_literal_extract,
    )
    from wairu.sessions.swarm_history import read_review_prefix

    if type(max_bytes) is not int or not 0 < max_bytes <= MAX_HANDOFF_BYTES:
        raise ValueError(f"Set wairu.swarm_darwin.follow_history_bytes from 1 through {MAX_HANDOFF_BYTES}")
    _, messages = await read_review_prefix(client, source)
    options = {"native_calls": True, "worker_evidence": True, "line_evidence": True, "alias_repeated_user_text": True}
    try:
        try:
            text, excerpts = await asyncio.to_thread(_bounded_literal_extract, messages, max_bytes, **options)
        except HandoffSizeExceeded:
            text, excerpts = await asyncio.to_thread(
                _archive_extract, messages, max_bytes, archive_notice="Some older exchanges remain in the source archive.",
                **options,
            )
    except HandoffSizeExceeded as exc:
        raise ValueError("The recorded instructions exceed wairu.swarm_darwin.follow_history_bytes") from exc
    guidance = (runtime or bundled_runtime()).capture_spell(_FOLLOW_HISTORY_SPELL, system=True)
    return {
        "source_digest": source["digest"], "text": text, "quoted_messages": len(excerpts),
        "max_bytes": max_bytes, "guidance": guidance,
    }


def _public_rows(worker, iterations, prefix=()):
    from wairu.sessions.tool_dispatch import format_tool_result_content

    rows, turns = [], []

    def row(role, content, **fields):
        timestamp = (_EPOCH + timedelta(microseconds=len(rows))).isoformat()
        rows.append({"role": role, "content": content, "timestamp": timestamp, **fields})

    with worker.journal.transaction() as db:
        db.execute("BEGIN")
        host_repair = None
        for iteration in range(iterations):
            turn = worker.turn(iteration)
            turn.load_in(db)
            if not turn.closed:
                raise ValueError("Darwin transcript requires every worker turn to be settled")
            turns.append({"id": turn.id, "through_seq": turn.tail})
            system = turn.opened["system_prompt"]
            if not rows:
                row("system", system)
                for message in prefix:
                    fields = {"metadata": message.metadata} if message.metadata else {}
                    if message.tool_calls:
                        fields["tool_calls"] = message.tool_calls
                    if message.tool_call_id:
                        fields["tool_call_id"] = message.tool_call_id
                    row(message.role, message.content, **fields)
            elif rows[0]["content"] != system:
                raise ValueError("Darwin worker instruction changed between turns")
            row("user", turn.opened["prompt"], **({"metadata": {"draft_repair": host_repair}} if host_repair else {}))
            host_repair = None
            for step, reply in turn.steps.items():
                if steering := turn._step_inputs.get(step):
                    actual, instructions = turn._read_input(db, step, steering)
                    if actual != steering:
                        raise ValueError("Darwin transcript steering differs from its settled phase")
                    for message in instructions:
                        row("user", "Recorded operator instruction:\n" + json.dumps(message, ensure_ascii=False),
                            metadata={"steering_sequence": message["sequence"]})
                for call in reply["calls"]:
                    call_id = call["id"]
                    key = turn.call_key(step, call_id)
                    saved = turn.results[key]["result"]
                    if worker.draft_check and (check := draft_check_at(
                        db, worker.workspace, turn.id, step, call_id, worker.draft_check, output=True,
                    )):
                        saved = {**saved, "result": {**saved["result"], "draft_check": draft_feedback(check)}}
                    wire_call = {"id": call_id, "type": "function", "function": {
                        "name": call["name"], "arguments": json.dumps(call["arguments"], sort_keys=True),
                    }}
                    row("assistant", "", tool_calls=[wire_call], metadata={"phase": turn.step_sequences[step]})
                    canonical = json.loads(json.dumps(saved, sort_keys=True, allow_nan=False))
                    row("tool", format_tool_result_content(canonical, include_error_code=True),
                        tool_call_id=call_id, metadata={"result_sequence": turn.result_sequences[key]})
            if turn.closed.get("darwin_host_handoff"):
                host_repair = turn.closed["draft_repair"]
                continue
            final = turn.steps[len(turn.steps) - 1]["worker_usage"]
            row("assistant", turn.closed["response"], metadata={
                **{key: final[key] for key in ("provider", "configured_instance", "model")},
                "turn": turn.id, "through_seq": turn.tail,
            })
    return rows, turns


async def publish_darwin_transcript(client, worker, result, *, source=None):
    """Import once at a reserved ID and verify the original projection on reopen."""
    from wairu.sessions.swarm_history import read_review_prefix

    prefix = ()
    if source is not None:
        _, prefix = await read_review_prefix(client, source)
    rows, turns = await asyncio.to_thread(_public_rows, worker, result.iterations, prefix)
    if not rows:
        raise ValueError("Darwin transcript has no settled turns")
    ident = darwin_transcript_id(worker.session)
    metadata = {"schema": _SCHEMA, "source": worker.session, "turns": turns, "sha256": contract_digest({"rows": rows})}
    if source is not None:
        metadata["continued_from"] = source
    return await publish_worker_transcript(client, ident, worker.session, metadata, rows)
