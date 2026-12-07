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


def darwin_transcript_id(source_session: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{_SCHEMA}:{source_session}"))


def _public_rows(worker, iterations):
    from wairu.sessions.tool_dispatch import format_tool_result_content

    rows, turns = [], []

    def row(role, content, **fields):
        timestamp = (_EPOCH + timedelta(microseconds=len(rows))).isoformat()
        rows.append({"role": role, "content": content, "timestamp": timestamp, **fields})

    with worker.journal.transaction() as db:
        db.execute("BEGIN")
        for iteration in range(iterations):
            turn = worker.turn(iteration)
            turn.load_in(db)
            if not turn.closed:
                raise ValueError("Darwin transcript requires every worker turn to be settled")
            turns.append({"id": turn.id, "through_seq": turn.tail})
            system = turn.opened["system_prompt"]
            if not rows:
                row("system", system)
            elif rows[0]["content"] != system:
                raise ValueError("Darwin worker instruction changed between turns")
            row("user", turn.opened["prompt"])
            for step, reply in turn.steps.items():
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
            final = turn.steps[len(turn.steps) - 1]["worker_usage"]
            row("assistant", turn.closed["response"], metadata={
                **{key: final[key] for key in ("provider", "configured_instance", "model")},
                "turn": turn.id, "through_seq": turn.tail,
            })
    return rows, turns


async def publish_darwin_transcript(client, worker, result):
    """Import once at a reserved ID and verify the original projection on reopen."""
    rows, turns = await asyncio.to_thread(_public_rows, worker, result.iterations)
    if not rows:
        raise ValueError("Darwin transcript has no settled turns")
    ident = darwin_transcript_id(worker.session)
    metadata = {"schema": _SCHEMA, "source": worker.session, "turns": turns, "sha256": contract_digest({"rows": rows})}
    return await publish_worker_transcript(client, ident, worker.session, metadata, rows)
