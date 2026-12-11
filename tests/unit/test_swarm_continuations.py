import asyncio
import sqlite3
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.swarm_continuations import current_member, successors
from wairu.sessions.swarm_receipts import SwarmReceipts


async def test_fixed_stall_notice_requires_the_exact_recorded_session_head():
    from llmcore.models import ChatSession, Role
    from llmcore.sessions.input_pin import SessionInputPin

    from wairu.sessions.swarm_history import review_transcript
    from wairu.sessions.tool_outcomes import TOOL_STALLED, TOOL_STALL_MESSAGE

    service = {"provider": "deepseek", "model": "deepseek-flash", "configured_instance": "review"}
    session = ChatSession(id="worker", name="Review")
    session.add_message("Review the project.", Role.SYSTEM)
    session.add_message("Find the defect.", Role.USER)
    final = session.add_message("The same command failed twice.", Role.ASSISTANT, metadata=service)
    client = SimpleNamespace(get_session=AsyncMock(return_value=session))
    output_pin = asdict(SessionInputPin.from_session(session.id, session))
    result = {"session_id": session.id, "ok": False, "error": TOOL_STALLED,
              "summary": TOOL_STALL_MESSAGE, "last_service": service}

    with pytest.raises(ValueError, match="no verified saved conversation"):
        await review_transcript(client, result)
    transcript = await review_transcript(client, result, output_pin=output_pin)
    assert await review_transcript(client, {**result, "transcript": transcript}) == transcript
    final.content = "An unrelated answer with the same host diagnostic."
    with pytest.raises(ValueError, match="changed after its tool stop"):
        await review_transcript(client, result, output_pin=output_pin)
    with pytest.raises(ValueError, match="changed after its terminal receipt"):
        await review_transcript(client, {**result, "transcript": transcript})


async def test_atomic_competing_joins_and_source_retry_fence(tmp_path):
    db = SessionJournal(tmp_path)
    origin = SwarmReceipts(db, "tree", "parent")
    await origin.record("open", "batch.opened", {"version": 1, "items": ["a", "b"]})
    first, second = (f"{origin.id}/{i}" for i in (1, 2))

    def contract(refs):
        return {
            "version": 3,
            "items": list(refs),
            "member_prompts": ["follow up"] * len(refs),
            "member_routes": [
                {"grant": "fixture/review", "provider": "fixture", "instance": "fixture"}
                for _ in refs
            ],
            "continuations": [
                {
                    "agent_id": ref,
                    "source_id": ref,
                    "generation": 1,
                    "through_seq": 1,
                    "authority": "session",
                    "history": {"session_id": ref, "messages": 2, "digest": "0" * 64},
                }
                for ref in refs
            ],
        }

    hosts = [SwarmReceipts(SessionJournal(tmp_path), "tree", "parent") for _ in range(2)]
    outcomes = await asyncio.gather(
        *(h.record("open", "batch.opened", contract([second])) for h in hosts),
        return_exceptions=True,
    )
    (winner,) = [h for h, r in zip(hosts, outcomes, strict=True) if r is None]
    assert sum(isinstance(r, JournalConflict) for r in outcomes) == 1
    assert await asyncio.to_thread(current_member, db, "tree", "parent", second) == f"{winner.id}/1"
    assert current_member(db, "tree", "foreign", second) == second
    extra = SwarmReceipts(db, "tree", "parent")
    with pytest.raises(JournalConflict):
        await extra.record("open", "batch.opened", contract([first, second]))
    assert successors(db, origin.id, "tree") == {2: f"{winner.id}/1"}
    assert {row["id"] for row in db.streams("tree", "swarm")} == {origin.id, winner.id}
    # Even a writer that inspected the source before the join cannot retry the relinquished member.
    with pytest.raises(sqlite3.IntegrityError, match="already continued"):
        await origin.record("retry-old", "batch.resumed", {"ordinals": [2]})
    await origin.record("retry-other", "batch.resumed", {"ordinals": [1]})
    with pytest.raises(JournalConflict, match="changed"):
        await extra.record("open", "batch.opened", contract([first]))


def test_combined_limit_and_input_order_before_worker_admission():
    from wairu.plugins.swarm import _review_inputs

    one, two = "a" * 32 + "/1", "b" * 32 + "/2"
    instructions = {f" {two} ": "B", one: "A"}
    items = [str(i) for i in range(126)]
    labels, prompts, pending = _review_inputs("review", "Scan {{item}}", items, instructions)
    assert labels == items and prompts == ["Scan " + item for item in items]
    assert list(pending.items()) == [(two, "B"), (one, "A")]
    with pytest.raises(ValueError, match="128"):
        _review_inputs("review", "Scan {{item}}", [*items, "one more"], instructions)
    with pytest.raises(ValueError, match="Repeated"):
        _review_inputs("review", None, [], {one: "A", one + " ": "B"})
    with pytest.raises(ValueError, match="2 to"):
        _review_inputs("review", "Scan {{item}}", ["only one"], {})
