"""Exercise task publication at the recorded tool-result transaction."""

import sqlite3

import pytest

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.session_tasks import TASK_TURN_VERSION, TASK_WRITE, read_tasks, record_task_call


async def test_task_publication_and_tool_result_commit_together(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, session = str(tmp_path), "task-owner"
    turn = CodingReceipts(journal, workspace, parent=session)
    await turn.open_interactive(llmcore_session_id=session, task_policy={"version": 1, "max_items": 10})
    assert turn.opened["version"] == TASK_TURN_VERSION and turn.interactive
    call = {"id": "write", "name": "todo_write", "arguments": {
        "expected_at": 0, "todos": [{"id": "implement", "content": "Update the answer."}],
    }}

    with journal.transaction(write=True) as db:
        db.execute("""CREATE TRIGGER interrupt_task_feedback BEFORE INSERT ON events
            WHEN NEW.kind='tool.result'
            BEGIN SELECT RAISE(ABORT,'Interrupted before tool feedback'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="Interrupted before tool feedback"):
        await record_task_call(turn, 0, call, TASK_WRITE)
    assert read_tasks(journal, workspace, session) == {"at": 0, "count": 0, "todos": []}
    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER interrupt_task_feedback")

    result = await record_task_call(turn, 0, call, TASK_WRITE)
    snapshot = read_tasks(journal, workspace, session)
    assert snapshot["at"] == result["result"]["at"] == 1
    assert snapshot["source"] == {"turn": turn.id, "step": 0, "call_id": "write"}
    assert snapshot["todos"] == [{"id": "implement", "content": "Update the answer.", "status": "pending"}]
    restored = CodingReceipts(journal, workspace, turn.id, parent=session)
    restored.load()
    assert restored.results[restored.call_key(0, "write")]["result"] == result
    with pytest.raises(JournalConflict, match="Read the current revision"):
        await record_task_call(restored, 1, {**call, "id": "stale-write"}, TASK_WRITE)
    assert read_tasks(journal, workspace, session) == snapshot
    assert read_tasks(journal, workspace, "another-session")["todos"] == []
