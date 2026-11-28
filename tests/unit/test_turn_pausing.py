"""Exercise the durable pause fence and draining of admitted reads."""

import asyncio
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
