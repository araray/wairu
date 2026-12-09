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


def darwin_transcript_id(source_session: str, terminal_turn: str | None = None) -> str:
    key = f"{_SCHEMA}:{source_session}"
    if terminal_turn is not None:
        key += f":{terminal_turn}"
    return str(uuid5(NAMESPACE_URL, key))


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


def darwin_turn_history(worker, iteration, question, max_bytes, *, max_turns):
    """Recover the original assignment and project a bounded window of settled turns."""
    from llmcore.models import Message

    from wairu.sessions.coding_handoff import (
        HandoffSizeExceeded,
        _archive_extract,
        _bounded_literal_extract,
    )
    from wairu.sessions.worktree_read_context import opening_worktree_read_evidence

    first = worker.turn(0)
    if not first.load_if_started() or not first.closed:
        raise ValueError("Darwin continuation requires a settled original assignment")
    original = first.opened["prompt"]
    if question != original and not question.startswith(original + "\n\n"):
        question = f"Original admitted assignment:\n{original}\n\nCurrent continuation:\n{question}"

    start = max(0, iteration - max_turns)
    openings = []
    rows, sources = _public_rows(worker, iteration, start=start, turn_openings=openings)
    # Each opening task already has a current slot. Use turn-local row numbers
    # so a retained observation keeps its ID as the window advances.
    messages = [
        Message.model_validate({**rows[index], "id": f"{source['id']}:{index - opening + 1}"})
        for source, opening, end in zip(sources, openings, [*openings[1:], len(rows)], strict=True)
        for index in range(opening + 1, end)
    ]
    if not messages:
        return question, "", False
    pages, excerpts, ranges = opening_worktree_read_evidence(
        worker.checkout, messages, messages, question, max_bytes // 2, batches=True,
    )
    options = {
        "native_calls": True, "worker_evidence": True, "line_evidence": True, "alias_repeated_user_text": True,
        "worktree_read_pages": pages, "worktree_read_excerpts": excerpts, "worktree_read_ranges": ranges,
    }
    try:
        history, retained = _bounded_literal_extract(messages, max_bytes, **options)
    except HandoffSizeExceeded:
        try:
            history, retained = _archive_extract(
                messages, max_bytes, prioritize_worktree_reads=True,
                priority_sources=ranges if max_turns > 1 else (),
                archive_notice="Earlier observations may be omitted from this continuation.", **options,
            )
        except HandoffSizeExceeded:
            if iteration - start > 1:
                return darwin_turn_history(worker, iteration, question, max_bytes, max_turns=1)
            return question, "", False
    numbered_read = any("numbered_read" in quote or any("numbered_read" in item for item in quote.get("numbered_ranges", ()))
                        for quote in retained)
    return question, history, numbered_read


def _public_rows(worker, iterations, prefix=(), *, start=0, turn_openings=None):
    from wairu.sessions.tool_dispatch import format_tool_result_content

    rows, turns = [], []

    def row(role, content, **fields):
        timestamp = (_EPOCH + timedelta(microseconds=len(rows))).isoformat()
        rows.append({"role": role, "content": content, "timestamp": timestamp, **fields})

    with worker.journal.transaction() as db:
        db.execute("BEGIN")
        host_repair = None
        for iteration in range(start, iterations):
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
            if turn_openings is not None:
                turn_openings.append(len(rows))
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
    # Single-turn transcripts keep their existing ID. A resumed worker with a
    # longer settled prefix gets its own immutable destination.
    ident = darwin_transcript_id(worker.session, turns[-1]["id"] if len(turns) > 1 else None)
    metadata = {"schema": _SCHEMA, "source": worker.session, "turns": turns, "sha256": contract_digest({"rows": rows})}
    if source is not None:
        metadata["continued_from"] = source
    return await publish_worker_transcript(client, ident, worker.session, metadata, rows)
