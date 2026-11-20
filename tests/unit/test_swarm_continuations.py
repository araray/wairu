import asyncio
import sqlite3

import pytest

from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.swarm_continuations import current_member, successors
from wairu.sessions.swarm_receipts import SwarmReceipts


async def test_atomic_competing_joins_and_source_retry_fence(tmp_path):
    db = SessionJournal(tmp_path)
    origin = SwarmReceipts(db, "tree", "parent")
    await origin.record("open", "batch.opened", {"version": 1, "items": ["a", "b"]})
    first, second = (f"{origin.id}/{i}" for i in (1, 2))

    def contract(refs):
        return {
            "version": 3, "items": list(refs), "member_prompts": ["follow up"] * len(refs),
            "continuations": [{
                "agent_id": ref, "source_id": ref, "generation": 1, "through_seq": 1,
                "authority": "session", "history": {"session_id": ref, "messages": 2, "digest": "0" * 64},
            } for ref in refs],
        }

    hosts = [SwarmReceipts(SessionJournal(tmp_path), "tree", "parent") for _ in range(2)]
    outcomes = await asyncio.gather(
        *(h.record("open", "batch.opened", contract([second])) for h in hosts), return_exceptions=True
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
