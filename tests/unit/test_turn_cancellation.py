"""Cancellation is scoped to one reviewed turn and fences later admission."""

import asyncio
import sqlite3
from uuid import uuid4

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.coding_receipts import (
    CodingReceipts,
    UnsettledTurn,
    decide_interactive_approval,
)
from wairu.sessions.followups import ConversationFollowups
from wairu.sessions.journal import JournalConflict, JournalWriter, SessionJournal
from wairu.sessions.swarm_scheduling import RouteScheduler, bind_turn_schedule, observe_schedule_wait
from wairu.sessions import turn_cancellation
from wairu.sessions.turn_cancellation import (
    CancellationQueued,
    cancel_headless_turn,
    cancel_status,
    queue_cancel,
    record_cancellation,
    run_cancellable,
)


async def test_cancel_fences_approvals_and_drains_the_exact_worker(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner", display_prompt="Check the patch")
    review = "b" * 64
    await turn.add(
        "approval.requested", "test", request_id=review, arguments_sha256="a" * 64,
        tool="patch_file", step=0, call_id="call", file=None,
    )
    host = HostService(journal, workspace)
    read_only = HostService(journal, workspace, read_only=True)
    selected = {"turn_id": turn.id}
    target = {"command_id": uuid4().hex, **selected}
    request = {**target, "at": turn.tail}

    assert read_only.call("turn.cancel.target", {"anchor_turn_id": turn.id}) == {
        **selected, "at": turn.tail, "state": "ready",
    }
    with pytest.raises(HostError) as denied:
        read_only.call("turn.cancel", request)
    assert denied.value.error["code"] == "forbidden"
    with pytest.raises(HostError) as stale:
        host.call("turn.cancel", {**request, "at": 1})
    assert stale.value.error["code"] == "conflict"
    with pytest.raises(HostError) as outside:
        HostService(journal, workspace + "/other").call("turn.cancel", request)
    assert outside.value.error["code"] == "not_found"

    started, stopped = asyncio.Event(), asyncio.Event()

    async def work():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    task = asyncio.create_task(run_cancellable(turn, work))
    try:
        await asyncio.wait_for(started.wait(), 5)
        queued = host.call("turn.cancel", request)
        assert queued == {**request, "state": "queued", "stop_seq": None}
        assert read_only.call("turn.cancel.status", target) == queued
        with pytest.raises(JournalConflict, match="Cancellation is queued"):
            decide_interactive_approval(journal, workspace, turn.id, "owner", review, turn.tail, True)
        for kind in ("attempt.started", "effect.started", "session_hook.started", "turn.closed"):
            with pytest.raises(JournalConflict, match="Cancellation is queued"):
                await turn.add(kind, "next")
        assert await asyncio.wait_for(task, 5) == ({"command_id": target["command_id"], "at": turn.tail}, "")
        assert stopped.is_set()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def unexpected_dispatch():
        pytest.fail("A replacement owner must check the queued cancellation before dispatch")

    assert await run_cancellable(turn, unexpected_dispatch) == ({"command_id": target["command_id"], "at": turn.tail}, "")
    await turn.add("turn.cancelled", "", command_id=target["command_id"], at=request["at"])
    assert host.call("turn.cancel", request) == {**queued, "state": "stopped", "stop_seq": turn.tail}
    assert host.call("session.load", selected)["pending_approvals"] == []
    page = host.call("session.transcript", selected)
    assert page["turn_state"] == "archiving"
    assert (page["records"][-1]["kind"], page["records"][-1]["state"]) == ("recovery.blocked", "turn_cancelled")
    with pytest.raises(UnsettledTurn, match="Complete cancellation"):
        turn.check_pending()
    await turn.add("archive.requested", "", reviewed_at=turn.tail)
    await turn.add("turn.archived", "")
    assert host.call("turn.cancel.status", target)["state"] == "archived"
    assert host.call("turn.cancel.target", selected)["state"] == "idle"


async def test_contention_poll_keeps_the_worker_alive():
    """A real SQLite contention failure in the optional poll must not cancel the worker."""
    calls = []
    request = {"command_id": "later", "at": 2}
    contention = sqlite3.OperationalError("database is locked")
    contention.sqlite_errorcode = sqlite3.SQLITE_BUSY_RECOVERY

    def poll(_):
        calls.append(True)
        if len(calls) == 2:
            raise contention
        return request if len(calls) >= 3 else None

    cancelled = False

    async def work():
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            nonlocal cancelled
            cancelled = True
            raise

    with patch.object(turn_cancellation, "pending_cancellation", poll):
        assert await turn_cancellation.run_cancellable(SimpleNamespace(opened={}), work) == (request, "")
    assert len(calls) >= 3  # The loop retried on a later iteration.
    assert cancelled  # Only the durable request authorized the cancellation.


async def test_unrelated_poll_errors_still_reach_the_worker():
    error = sqlite3.OperationalError("disk I/O error")
    error.sqlite_errorcode = sqlite3.SQLITE_IOERR
    calls = []

    def poll(_):
        calls.append(True)
        if len(calls) == 1:
            return None
        raise error

    cancelled = False

    async def work():
        nonlocal cancelled
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled = True
            raise

    with patch.object(turn_cancellation, "pending_cancellation", poll), pytest.raises(
        sqlite3.OperationalError
    ) as caught:
        await turn_cancellation.run_cancellable(SimpleNamespace(opened={}), work)
    assert caught.value is error
    assert cancelled  # The active worker was drained before the error surfaced.


async def test_cancellation_is_never_retargeted_and_records_a_competing_archive(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    owner = CodingReceipts(journal, workspace, parent="owner")
    await owner.open_interactive(llmcore_session_id="owner", display_prompt="Original")
    host = HostService(journal, workspace)
    original = {"turn_id": owner.id, "command_id": uuid4().hex, "at": 1}
    queued = host.call("turn.cancel", original)
    with pytest.raises(HostError) as changed:
        host.call("turn.cancel", {**original, "command_id": uuid4().hex})
    assert changed.value.error["code"] == "conflict"
    await owner.add("archive.requested", "", reviewed_at=1)
    await owner.add("turn.archived", "", source_session="owner", destination_session="new")
    successor = CodingReceipts(journal, workspace, parent="owner")
    await successor.open_interactive(llmcore_session_id="new", display_prompt="Next")
    assert host.call("turn.cancel", original) == {**queued, "state": "superseded"}
    assert host.call("turn.cancel.target", {"anchor_turn_id": owner.id})["turn_id"] == successor.id
    assert host.call("session.transcript", {"turn_id": successor.id})["turn_state"] == "open"


async def test_owner_stop_and_its_followup_pause_commit_together(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    owner = CodingReceipts(journal, workspace, parent="owner")
    await owner.open_interactive(llmcore_session_id="owner", display_prompt="Original")
    queues = [ConversationFollowups(journal, scope, parent) for scope, parent in (
        (workspace, "owner"), (workspace, "other"), (workspace + "/other", "owner"),
    )]
    for queue in queues:
        queue.add(uuid4().hex, "Follow-up")
    command = uuid4().hex

    with journal.transaction(write=True) as db:
        db.execute("""CREATE TRIGGER reject_pause BEFORE UPDATE ON coding_followups
                    BEGIN SELECT RAISE(ABORT,'test pause failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="test pause failure"):
        queue_cancel(journal, workspace, owner.id, command, None, pause_queue=True)
    with journal.transaction() as db:
        assert cancel_status(db, workspace, owner.id, command) is None
    assert all(queue.entries()[0].state == "queued" for queue in queues)

    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER reject_pause")
    receipt = queue_cancel(journal, workspace, owner.id, command, None, pause_queue=True)
    assert receipt["state"] == "queued"
    assert queue_cancel(journal, workspace, owner.id, command, None, pause_queue=True) == receipt
    assert [queue.entries()[0].state for queue in queues] == ["paused", "queued", "queued"]


async def test_headless_cancellation_is_scoped_and_fences_future_work(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    legacy = CodingReceipts(journal, workspace)
    turn = CodingReceipts(journal, workspace)
    opened = {"version": 2, "prompt": "Run the check", "binding": "profile"}
    await legacy.add("turn.opened", "", **opened)
    await turn.add("turn.opened", "", **opened, headless_cancellation=True)
    await turn.add("attempt.started", "0", step=0)
    command = uuid4().hex
    for scope, identifier in ((workspace, legacy.id), ("/other", turn.id)):
        with pytest.raises(ValueError, match="cancellable recorded headless turn"):
            await cancel_headless_turn(journal, scope, identifier, command, 2)
    with pytest.raises(JournalConflict, match="Refresh before cancelling"):
        await cancel_headless_turn(journal, workspace, turn.id, command, 1)

    with turn.claim():
        queued = await cancel_headless_turn(journal, workspace, turn.id, command, 2)
        assert queued["state"] == "queued" and queued["stop_seq"] is None
        for kind, fields in (("attempt.started", {"step": 1}), ("effect.started", {}), ("turn.closed", {"response": "Premature"})):
            with pytest.raises(CancellationQueued):
                await turn.add(kind, "blocked", **fields)
        assert turn.tail == 2
    stopped = await cancel_headless_turn(journal, workspace, turn.id, command, 2)
    assert stopped == {**queued, "state": "stopped", "stop_seq": 3}
    assert await cancel_headless_turn(journal, workspace, turn.id, command, 2) == stopped
    turn.load()
    assert turn.status()["cancelled"]["sequence"] == 3 and not turn.closed


async def test_headless_cancellation_and_route_retirement_share_a_commit(tmp_path, monkeypatch):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace)
    await turn.add(
        "turn.opened", "", version=2, prompt="Queued.", binding="profile", headless_cancellation=True,
    )
    await turn.add("attempt.started", "0", step=0)
    scheduler = RouteScheduler(journal, workspace)
    waiting_route, used_route = ("fixture", "busy"), ("fixture", "used")
    scheduler.set_route_limit(*waiting_route, 1)
    scheduler.set_route_limit(*used_route, 1)
    peer_id = uuid4().hex
    scheduler.start_generation(peer_id, 1)
    peer = scheduler.bind(peer_id, 1, 1, scheduler.clock() + 60)
    assert scheduler.poll("other-turn", peer, *waiting_route) == 0
    waiting = asyncio.Event()
    release_calls = []

    def observe(provider, model, state):
        if state == "queued":
            waiting.set()

    def separate_release(*args, **kwargs):
        release_calls.append(args)
        pytest.fail("A confirmed cancellation must retire the route in its own receipt")

    def states():
        with journal.transaction() as db:
            return {row[0]: (row[1], row[2] is not None) for row in
                    db.execute("SELECT model,state,started_at FROM swarm_slots WHERE batch=?", (turn.id,))}

    with JournalWriter(journal, workspace, "", "coding", peer_id).claim(), turn.claim():
        schedule = await bind_turn_schedule(scheduler, turn, scheduled=True)
        assert scheduler.poll("started", schedule, *used_route) == 0

        async def work():
            with observe_schedule_wait(observe):
                async with schedule.slot(*waiting_route):
                    pytest.fail("The queued provider request ran after cancellation")

        runner = asyncio.create_task(run_cancellable(turn, work))
        try:
            await asyncio.wait_for(waiting.wait(), 5)
            monkeypatch.setattr(scheduler, "finish", separate_release)
            request_id = uuid4().hex
            queued = await cancel_headless_turn(journal, workspace, turn.id, request_id, turn.tail)
            assert queued["state"] == "queued"
            request, _ = await asyncio.wait_for(runner, 5)
        finally:
            if not runner.done():
                runner.cancel()
                await asyncio.gather(runner, return_exceptions=True)

        assert not release_calls
        assert states() == {"used": ("active", True), "busy": ("queued", False)}
        with journal.transaction(write=True) as db:
            db.execute("""CREATE TRIGGER fail_cancel BEFORE INSERT ON events
                WHEN NEW.kind='turn.cancelled' BEGIN SELECT RAISE(ABORT,'test receipt failure'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="test receipt failure"):
            await record_cancellation(turn, request)
        assert states() == {"used": ("active", True), "busy": ("queued", False)}

        with journal.transaction(write=True) as db:
            db.execute("DROP TRIGGER fail_cancel")
        await record_cancellation(turn, request)
        assert states() == {"used": ("cancelled", True), "busy": ("cancelled", False)}
        assert scheduler.snapshot(peer_id, 1)[0]["active"] == 1
        assert turn.cancelled["command_id"] == request_id
