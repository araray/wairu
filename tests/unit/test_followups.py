from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu.repl.session import REPLSession
from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn
from wairu.sessions.followups import ConversationFollowups, bind_followup
from wairu.sessions.journal import JournalConflict, SessionJournal


async def test_followups_claim_the_exact_fifo_head_at_native_admission(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    queue = ConversationFollowups(journal, workspace, "owner")
    origin = CodingReceipts(journal, workspace, parent="owner")
    await origin.open_interactive(llmcore_session_id="owner", display_prompt="First turn")
    first_id, second_id = uuid4().hex, uuid4().hex
    [first] = queue.add(first_id, "Exact follow-up\nwith whitespace  ")
    assert queue.add(first_id, first.text) == [first]
    with pytest.raises(JournalConflict, match="already bound"):
        queue.add(first_id, "A different prompt")
    assert ConversationFollowups(journal, workspace, "other").entries() == []
    assert ConversationFollowups(journal, workspace + "/other", "owner").entries() == []
    _, second = queue.add(second_id, "Later follow-up")

    async def admit(entry):
        turn = CodingReceipts(journal, workspace, entry.turn_id, parent="owner")
        await turn.open_interactive(submission=entry, llmcore_session_id="owner", display_prompt=entry.text)
        return turn

    with pytest.raises(UnsettledTurn, match="Resume the pending recorded turn"):
        await admit(first)
    assert queue.entries() == [first, second]
    await origin.add("turn.closed", "", response="Complete")
    with pytest.raises(JournalConflict, match="no longer first"):
        await admit(second)
    assert [entry.state for entry in queue.update("pause")] == ["paused", "paused"]
    with pytest.raises(JournalConflict, match="was paused"):
        await admit(first)
    assert queue.update("resume") == [first, second]
    with pytest.raises(RuntimeError, match="kill before opening"):
        with journal.transaction(write=True) as db:
            bind_followup(db, workspace, "owner", first.turn_id, first.text, first)
            raise RuntimeError("kill before opening")
    assert queue.entries() == [first, second]
    turn = await admit(first)
    assert turn.id == first_id and turn.opened["display_prompt"] == first.text
    assert queue.add(first_id, first.text) == [second]
    assert queue.update("remove", second_id[:8]) == []
    assert queue.add(second_id, second.text) == []
    with journal.transaction() as db:
        rows = db.execute("SELECT state,text FROM coding_followups ORDER BY position").fetchall()
        assert list(map(tuple, rows)) == [("admitted", None), ("removed", None)]


@pytest.mark.parametrize("recorded", [False, True], ids=["live", "recorded"])
async def test_waiting_followups_fence_an_in_place_history_switch(tmp_path, monkeypatch, recorded):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / ".local/share"))
    session = REPLSession(session_id="first", record_turns=recorded)
    if recorded:
        session.recorded_followup_queue().add(uuid4().hex, "Prompt for the original conversation")
    else:
        session.attach_ui(SimpleNamespace(has_waiting_followups=True))

    with pytest.raises(ValueError, match="belong to this conversation"):
        await session.resume_llmcore_session("another-history")
    assert session.llmcore_session_id == "first"
