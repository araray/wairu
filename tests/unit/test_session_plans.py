"""Check plan admission fences in the shared journal transaction."""

import sqlite3
from uuid import uuid4

import pytest

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.session_plans import change_plan, plan_pin, read_plan, record_plan_proposal


async def test_plan_admission_fences_old_openings_effects_and_concurrent_review(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, session = str(tmp_path), "owner"
    state = change_plan(journal, workspace, session, "on")
    assert state["state"] == "drafting"

    # A previous release writes through the shared schema without a plan pin.
    with pytest.raises(sqlite3.IntegrityError, match="recorded read-only turn"):
        journal.append(
            stream=uuid4().hex, workspace=workspace, parent=session, category="coding",
            expected_tail=0, command="turn.opened/", kind="turn.opened", body={"version": 4},
        )
    assert not journal.streams(workspace, "coding")

    other = CodingReceipts(journal, workspace, parent="different-session")
    await other.open_interactive(llmcore_session_id="different-session")

    turn = CodingReceipts(journal, workspace, parent=session)
    with pytest.raises(JournalConflict, match="Plan mode changed"):
        await turn.open_interactive(llmcore_session_id=session)
    await turn.open_interactive(llmcore_session_id=session, plan_policy=plan_pin(state))
    assert turn.planning
    with pytest.raises(sqlite3.IntegrityError, match="cannot start workspace effects"):
        await turn.add("effect.started", "0/write", step=0, call_id="write", proof=None)

    call = {"id": "plan", "name": "submit_plan", "arguments": {"markdown": "# Exact plan\nInspect the result."}}
    with journal.transaction(write=True) as db:
        db.execute("""
            CREATE TRIGGER fail_test_plan_feedback BEFORE INSERT ON events
            WHEN NEW.kind='tool.result'
            BEGIN SELECT RAISE(ABORT,'Test cut before plan feedback'); END
        """)
    with pytest.raises(sqlite3.IntegrityError, match="Test cut before plan feedback"):
        await record_plan_proposal(turn, 0, call)
    assert read_plan(journal, workspace, session) == state
    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER fail_test_plan_feedback")

    result = await record_plan_proposal(turn, 0, call)
    address = result["result"]
    assert read_plan(journal, workspace, session)["state"] == "review"
    with pytest.raises(JournalConflict, match="Resume recorded turn"):
        change_plan(journal, workspace, session, "accept", **address)
    await turn.add("turn.closed", "", response="Ready", turn_id=turn.id, session_id=session)
    accepted = change_plan(journal, workspace, session, "accept", **address)
    assert accepted["state"] == "accepted"
    assert accepted["markdown"] == call["arguments"]["markdown"]
    assert change_plan(journal, workspace, session, "accept", **address) == accepted
    action = CodingReceipts(journal, workspace, parent=session)
    execution = read_plan(journal, workspace, session, execution=True)["execution"]
    with pytest.raises(JournalConflict, match="Plan mode changed"):
        await action.open_interactive(llmcore_session_id=session)
    await action.open_interactive(llmcore_session_id=session, accepted_plan=execution)
    assert not action.planning
    inspected = CodingReceipts(journal, workspace, action.id)
    inspected.load()
    assert inspected.status()["accepted_plan"] == execution
    assert read_plan(journal, workspace, session, execution=True)["execution"] is None
