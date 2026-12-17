"""Exercise the durable pause fence and draining of admitted reads."""

import asyncio
import sqlite3
from uuid import uuid4

import pytest

from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn
from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.tool_dispatch import ToolDispatcher
from wairu.sessions.turn_cancellation import cancel_headless_turn
from wairu.sessions.turn_pausing import HeadlessPauseQueued, pause_headless_turn, resume_paused_turn


async def test_pause_preserves_an_unconfirmed_attempt_and_cancellation_wins(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace)
    await turn.add("turn.opened", "", version=2, prompt="Work", binding="profile",
                   headless_cancellation=True, headless_pause=True)
    await turn.add("attempt.started", "0", step=0)
    command = uuid4().hex
    with pytest.raises(JournalConflict, match="Refresh before pausing"):
        await pause_headless_turn(journal, workspace, turn.id, command, 1)
    with turn.claim():
        queued = await pause_headless_turn(journal, workspace, turn.id, command, 2)
        assert queued["state"] == "queued"
        with pytest.raises(HeadlessPauseQueued):
            await turn.add("effect.started", "blocked", step=0)
        with pytest.raises(HeadlessPauseQueued):
            await turn.add("turn.closed", "", response="Premature")

    paused = await pause_headless_turn(journal, workspace, turn.id, command, 2)
    assert paused["state"] == "paused" and paused["pause_seq"] == 3
    turn.load()
    with pytest.raises(UnsettledTurn, match="started without a response receipt"):
        turn.check_pending()
    with turn.claim():
        stop = await cancel_headless_turn(journal, workspace, turn.id, uuid4().hex, 3)
        assert stop["state"] == "queued"
        with pytest.raises(JournalConflict, match="Cancellation is queued"):
            await resume_paused_turn(turn)
    assert (await cancel_headless_turn(journal, workspace, turn.id, stop["command_id"], 3))["state"] == "stopped"
    assert (await pause_headless_turn(journal, workspace, turn.id, command, 2))["state"] == "superseded"


async def test_parallel_pause_drains_already_admitted_reads():
    admitted, parked, finish, drained = (asyncio.Event() for _ in range(4))

    async def invoke(group, executed, pending):
        if group == ["first"]:
            admitted.set()
            await finish.wait()
            drained.set()
            return ["read result"]
        await admitted.wait()
        parked.set()
        raise HeadlessPauseQueued("pause")

    work = asyncio.create_task(ToolDispatcher._run_parallel_reads(["first", "second"], invoke))
    await asyncio.wait_for(parked.wait(), timeout=1)
    assert not work.done()
    finish.set()
    with pytest.raises(HeadlessPauseQueued):
        await asyncio.wait_for(work, timeout=1)
    assert drained.is_set()


@pytest.mark.parametrize("interactive", [True, False], ids=["interactive", "headless"])
async def test_darwin_pause_fences_old_admissions_and_reconciles_an_offline_owner(tmp_path, interactive):
    from wairu.sessions.darwin_pause import move_darwin_pause
    from wairu.sessions.darwin_recording import (
        DARWIN_RECORDING,
        INTERACTIVE_DARWIN_RECORDING,
        DarwinRecording,
    )
    from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.turn_pausing import pause_darwin_turn

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    route = FlyDarwinRoute("deepseek", "deepseek-chat", "0" * 64)
    if not interactive:
        existing = DarwinRecording(JournalWriter(journal, workspace, "other", INTERACTIVE_DARWIN_RECORDING))
        await existing.open({"prompt": "Existing companion turn", "darwin_shared_pause": True}, route, None)
        pause_darwin_turn(journal, workspace, existing.writer.id, uuid4().hex, 1)
    parent = "owner" if interactive else ""
    writer = JournalWriter(journal, workspace, parent, INTERACTIVE_DARWIN_RECORDING if interactive else DARWIN_RECORDING)
    turn = DarwinRecording(writer)
    await turn.open({"prompt": "Start", "darwin_shared_pause": True}, route, None)
    owner = DarwinVerifierReceipts(writer.parent, journal=journal, workspace=workspace).writer if interactive else writer
    command = uuid4().hex
    with owner.claim():
        queued = pause_darwin_turn(journal, workspace, writer.id, command, 1)
        assert queued["state"] == "queued"
        for body in (
            {"darwin_model_attempts": {"recent": [{"outcome": "started"}]}},
            {"darwin_effect": {"state": "started"}},
            {"pending_tool_hook": {"phase": "pre_tool"}},
            {"pending_verifier": True},
        ):
            with pytest.raises(sqlite3.IntegrityError, match="Darwin pause is queued"):
                await turn.checkpoint(session_id=turn.session_id, extra=body)
        with pytest.raises(sqlite3.IntegrityError, match="Darwin pause is queued"):
            await turn.complete({"response": "Premature completion"})
        await turn.checkpoint(session_id=turn.session_id, extra={"pending_tool_hook": None})

    paused = pause_darwin_turn(journal, workspace, writer.id, command, 1)
    assert paused["state"] == "paused" and paused["pause_seq"] == 3
    turn.load()
    assert turn.paused == {"at": 1, "command_id": command, "sequence": 3}
    with owner.claim():
        resumed = await move_darwin_pause(turn, resume=True)
        assert resumed["state"] == "resumed" and resumed["resume_seq"] == 4
        await turn.complete({"response": "Saved turn completed"})
    assert pause_darwin_turn(journal, workspace, writer.id, command, 1) == resumed

    private = DarwinRecording(JournalWriter(journal, workspace, parent, writer.category))
    await private.open({"prompt": "Private"}, route, None)
    with pytest.raises(ValueError, match="pause support enabled"):
        pause_darwin_turn(journal, workspace, private.writer.id, uuid4().hex, 1)
