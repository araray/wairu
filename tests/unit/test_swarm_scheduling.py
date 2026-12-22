"""Shared route admission with deterministic time and real cross-process leases."""

import asyncio
import multiprocessing as mp
import signal
import sqlite3
import threading
import uuid
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import replace

import pytest

from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.swarm_control import (
    StopBeforeDispatch,
    read_dispatch_hold,
    request_member_stop,
    set_dispatch_hold,
)
from wairu.sessions.swarm_inbox import WorkerInbox, enable_inbox
from wairu.sessions.swarm_overload import RouteOverload
from wairu.sessions.swarm_scheduling import (
    POLL_SECONDS,
    RECOVERY_SECONDS,
    RouteScheduler,
    ScheduleDeadline,
    SchedulePaused,
    observe_schedule_wait,
    queued_before_dispatch,
    queued_requests_before_dispatch_in,
    refused_worker_dispatches_in,
    swarm_tree_route_scheduler,
    worker_request_waited_without_dispatch,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["pause", "stop"])
async def test_operator_controls_still_fence_a_granted_slot_during_a_dispatch_check(tmp_path, control):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo")
    batch = JournalWriter(journal, "repo", "owner", "swarm")
    journal.append(workspace="repo", parent="owner", category="swarm", stream=batch.id, expected_tail=0,
                   command="open", kind="batch.opened", body={"generation": 1, "member_control": 1, "items": ["writer"]})
    turn = uuid.uuid4().hex

    def check():
        if control == "pause":
            set_dispatch_hold(journal, "repo", batch.id, 1, pause=True)
        else:
            request_member_stop(journal, "repo", batch.id, 1, 1)

    with batch.claim():
        scheduler.start_generation(batch.id, 1, dispatch_control=True)
        owner = scheduler.bind(batch.id, 1, 1, scheduler.clock() + 60)
        attempt = owner.for_request(turn, 5, check_dispatch=check)
        with pytest.raises(SchedulePaused if control == "pause" else asyncio.CancelledError):
            async with attempt.slot("primary", "chat"):
                pytest.fail("Transport entered after the owner revoked dispatch")
        with journal.transaction() as db:
            assert worker_request_waited_without_dispatch(db, "repo", batch.id, 1, 1, turn, 5)
            assert not refused_worker_dispatches_in(db, "repo", batch.id, 1, turn)
            [slot] = db.execute("SELECT state FROM swarm_slots").fetchall()
            assert slot["state"] == "cancelled_before_dispatch"


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_size", [1, 4])
async def test_refused_slot_commits_source_evidence_bound_to_its_request(tmp_path, batch_size):
    from wairu.sessions.live_native_sources import WORKTREE_RETRY_SOURCES, WorktreeSourceChanged
    from wairu.sessions.swarm_retry import WORKER_RETRY_SOURCE_CHANGED

    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", release_batch_size=batch_size)
    batch = JournalWriter(journal, "repo", "owner", "swarm")
    turn = JournalWriter(journal, "repo", "owner", "swarm-turn")
    journal.append(workspace="repo", parent="owner", category="swarm-turn", stream=turn.id, expected_tail=0,
                   command="attempt", kind="attempt.started", body={"worker_generation": 1, WORKTREE_RETRY_SOURCES: {
                       "limits.txt": {"tool": "read_file_lines", "revision": "missing", "result_sequence": 3},
                   }})

    def check():
        raise WorktreeSourceChanged("limits.txt", "changed")

    with batch.claim():
        scheduler.start_generation(batch.id, 1)
        attempt = scheduler.bind(batch.id, 1, 1, scheduler.clock() + 60).for_request(turn.id, 1, check_dispatch=check)
        with pytest.raises(WorktreeSourceChanged):
            async with attempt.slot("primary", "chat"):
                pytest.fail("Transport entered after a changed worktree read")

    generic = {"reason": WORKER_RETRY_SOURCE_CHANGED}
    detail = {**generic, "source_refusal": {"path": "limits.txt", "state": "changed", "expected_revision": "missing"}}
    with journal.transaction() as db:
        assert refused_worker_dispatches_in(db, "repo", batch.id, 1, turn.id) == {(1, 1): detail}
        assert not refused_worker_dispatches_in(db, "repo", batch.id, 2, turn.id)
    with journal.write_receipts() as db:
        db.execute("UPDATE swarm_slots SET source_refusal=? WHERE batch=?",
                   ('{"path":"unrelated.txt","state":"changed"}', batch.id))
        assert refused_worker_dispatches_in(db, "repo", batch.id, 1, turn.id) == {(1, 1): generic}


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_size", [1, 4])
async def test_route_and_inbox_receipts_share_the_retained_writer(tmp_path, monkeypatch, batch_size):
    journal = SessionJournal(tmp_path)
    writer = JournalWriter(journal, "repo", "parent", "swarm")
    scheduler = RouteScheduler(
        journal, "repo", clock=lambda: 1000, admission_batch_size=batch_size, release_batch_size=batch_size,
    )
    owner = scheduler.bind(writer.id, 1, 1, 2000)
    inbox = WorkerInbox(journal, "repo", "parent", writer.id, 1, 1, None)
    acquired = []
    acquire = journal._acquire_write_transaction

    def track_writer(*args, **kwargs):
        db = acquire(*args, **kwargs)
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 2
        acquired.append(db)
        return db

    monkeypatch.setattr(journal, "_acquire_write_transaction", track_writer)
    with writer.claim():
        async with journal.retain_wal():
            await writer.record("open", "batch.opened", {"steering": 1}, before_insert=enable_inbox)
            await journal.run_write(scheduler.start_generation, writer.id, 1)
            assert await scheduler.admit("first", owner, "provider", "model") == 0
            assert not await scheduler.settle("first", "completed", None, share_cooldown=True)
            assert await journal.run_write(inbox.close_if_empty)
            assert len(acquired) == 5 and all(db is acquired[0] for db in acquired)

            assert await scheduler.admit("second", owner, "provider", "model") == 0
            assert not await journal.run_write(scheduler.finish, "second", "completed", timeout=0)
            assert acquired[-1] is not acquired[0]
            await writer.record("close", "batch.closed", {})
            assert acquired[-1] is acquired[0]

    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        acquired[0].execute("SELECT 1")
    with journal.transaction() as reader:
        assert dict(reader.execute("SELECT id,state FROM swarm_slots")) == {"first": "completed", "second": "completed"}
        assert tuple(reader.execute("SELECT batch,member,generation FROM swarm_inbox_closed").fetchone()) == (
            writer.id, 1, 1,
        )


@pytest.mark.asyncio
async def test_grouped_route_admission_commits_in_order_with_per_request_authority(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000, admission_batch_size=4)
    batch = uuid.uuid4().hex
    route = ("main", "text")
    scheduler.set_route_limit(*route, 2)
    scheduler.start_generation(batch, 1)
    with journal.transaction(write=True) as db:
        db.execute("CREATE TABLE authorization_check(member INTEGER)")

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    acting_member = ContextVar("acting_member")
    sizes = []
    poll_group = scheduler._poll_group

    def grouped(requests):
        sizes.append(len(requests))
        return poll_group(requests)

    def delay_writer():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)

    monkeypatch.setattr(scheduler, "_poll_group", grouped)

    async def admit(member):
        acting_member.set(member)

        def check(db):
            assert acting_member.get() == member
            db.execute("INSERT INTO authorization_check VALUES (?)", (member,))
            if member == 2:
                raise StopBeforeDispatch

        return await scheduler.admit(str(member), scheduler.bind(batch, 1, member, 2000, check_admission=check), *route)

    blocker = asyncio.create_task(journal.run_write(delay_writer))
    await asyncio.wait_for(entered.wait(), 5)
    pending = [asyncio.create_task(admit(i)) for i in range(1, 5)]
    try:
        await asyncio.sleep(0)  # Each task submits before the writer is released.
        assert not any(task.done() for task in pending)
        assert scheduler.snapshot(batch, 1) == []
    finally:
        release.set()
    await blocker
    result = await asyncio.gather(*pending, return_exceptions=True)
    assert isinstance(result[1], StopBeforeDispatch)
    assert result[0] == result[2] == 0 and result[3] == POLL_SECONDS
    assert sizes == [4]
    with journal.transaction() as db:
        assert [row[0] for row in db.execute("SELECT member FROM authorization_check ORDER BY rowid")] == [1, 3, 4]
        assert [tuple(row) for row in db.execute("SELECT member,state FROM swarm_slots ORDER BY seq")] == [
            (1, "active"), (3, "active"), (4, "queued"),
        ]


@pytest.mark.asyncio
async def test_nested_route_batches_share_commits_and_preserve_authority(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    root, left, right = (uuid.uuid4().hex for _ in range(3))
    settings = dict(admission_batch_size=4, wait_batch_size=4, release_batch_size=4)
    route = "main", "text"
    ready = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    submitting_batch = ContextVar("submitting_batch")
    committed = []

    def hold_writer():
        loop.call_soon_threadsafe(ready.set)
        assert release.wait(10)

    with swarm_tree_route_scheduler(journal, "repo", root, **settings) as scheduler:
        scheduler.clock = lambda: 1000
        scheduler.start_generation(left, 1)
        scheduler.start_generation(right, 1)
        poll_group = scheduler._poll_group

        def group(requests):
            committed.append([request.owner.batch for request in requests])
            return poll_group(requests)

        monkeypatch.setattr(scheduler, "_poll_group", group)

        async def admit(branch):
            submitting_batch.set(branch)

            def authorize(_db):
                assert submitting_batch.get() == branch
                if branch == right:
                    raise StopBeforeDispatch

            with swarm_tree_route_scheduler(journal, "repo", root, **settings) as child:
                bound = child.bind(branch, 1, 1, 2000, check_admission=authorize)
                return await child.admit(branch, bound, *route)

        blocker = asyncio.create_task(journal.run_write(hold_writer))
        await asyncio.wait_for(ready.wait(), 5)
        pending = [asyncio.create_task(admit(branch)) for branch in (left, right)]
        try:
            await asyncio.sleep(0)
            assert scheduler.snapshot(left, 1) == scheduler.snapshot(right, 1) == []
            assert not any(task.done() for task in pending)
        finally:
            release.set()
        await blocker
        allowed, refused = await asyncio.gather(*pending, return_exceptions=True)
        assert allowed == 0 and isinstance(refused, StopBeforeDispatch)
        assert committed == [[left, right]]
        with swarm_tree_route_scheduler(journal, "repo", root, **{**settings, "release_batch_size": 1}) as isolated:
            assert isolated is not scheduler
        with swarm_tree_route_scheduler(journal, "repo", right, **settings) as unrelated:
            assert unrelated is not scheduler
    with journal.transaction() as db:
        assert [tuple(row) for row in db.execute("SELECT batch,member,state FROM swarm_slots")] == [(left, 1, "active")]


@pytest.mark.asyncio
async def test_cancelling_grouped_admission_retires_its_ticket_before_return(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000, admission_batch_size=4)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    queued = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def delay_writer():
        loop.call_soon_threadsafe(queued.set)
        assert release.wait(10)

    async def work():
        async with scheduler.bind(batch, 1, 1, 2000).slot("main", "text"):
            pytest.fail("A cancelled request must never enter the provider")

    blocker = asyncio.create_task(journal.run_write(delay_writer))
    await asyncio.wait_for(queued.wait(), 5)
    pending = asyncio.create_task(work())
    try:
        await asyncio.sleep(0)
        pending.cancel()
    finally:
        release.set()
    await blocker
    with pytest.raises(asyncio.CancelledError):
        await pending
    with journal.transaction() as db:
        assert [tuple(row) for row in db.execute("SELECT member,state FROM swarm_slots")] == [(1, "cancelled")]


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [False, True], ids=["grant", "expiry"])
async def test_grouped_admission_does_not_dispatch_on_a_rolled_back_write(tmp_path, expired):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000, admission_batch_size=4)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def delay_writer():
        loop.call_soon_threadsafe(started.set)
        assert release.wait(10)

    def invalid_write(db):
        db.execute("INSERT INTO nonexistent_table VALUES (1)")

    async def work(member, check=None):
        deadline = 1000 if expired and member == 1 else 2000
        async with scheduler.bind(batch, 1, member, deadline, check_admission=check).slot("main", "text"):
            pytest.fail("An uncommitted admission must never enter the provider")

    blocker = asyncio.create_task(journal.run_write(delay_writer))
    await asyncio.wait_for(started.wait(), 5)
    pending = [asyncio.create_task(work(1)), asyncio.create_task(work(2, invalid_write))]
    try:
        await asyncio.sleep(0)
    finally:
        release.set()
    await blocker
    outcomes = await asyncio.gather(*pending, return_exceptions=True)
    assert all(isinstance(outcome, sqlite3.OperationalError) for outcome in outcomes)
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM swarm_slots").fetchone()[0] == 0


def test_council_queue_proof_is_scoped_and_rejects_a_bypassed_route_grant(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    batch = uuid.uuid4().hex
    holder = uuid.uuid4().hex
    constrained = ("main", "text")
    scheduler.set_route_limit(*constrained, 1)
    scheduler.start_generation(batch, 1)
    scheduler.start_generation(holder, 1)
    assert scheduler.poll("active", scheduler.bind(holder, 1, 1, 2000), *constrained) == 0
    base = scheduler.bind(batch, 1, 1, 2000, shared_only=True)
    first = replace(base, request_start_seq=4, track_dispatch=True)
    second = replace(base, request_start_seq=8, track_dispatch=True)
    assert scheduler.poll("waiting", first, *constrained) > 0
    assert scheduler.poll("waiting-two", second, *constrained) > 0
    assert scheduler.poll("legacy", base, *constrained) > 0
    with journal.transaction() as db:
        assert queued_requests_before_dispatch_in(db, "repo", batch, {4: 1, 8: 1, 9: 1}) == {4, 8}
        assert not queued_requests_before_dispatch_in(db, "other", batch, {4: 1})
        assert not queued_requests_before_dispatch_in(db, "repo", batch, {4: 2})
    assert scheduler.poll("fallback", first, "ungrouped", "text") == 0
    with journal.transaction() as db:
        assert queued_requests_before_dispatch_in(db, "repo", batch, {4: 1, 8: 1}) == {8}


def test_worker_queue_proof_does_not_cross_turns_or_generations(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    batch, holder = uuid.uuid4().hex, uuid.uuid4().hex
    turn, prior_turn = uuid.uuid4().hex, uuid.uuid4().hex
    route = ("main", "text")
    scheduler.set_route_limit(*route, 1)
    scheduler.start_generation(holder, 1)
    scheduler.start_generation(batch, 2)
    assert scheduler.poll("active", scheduler.bind(holder, 1, 1, 2000), *route) == 0
    base = scheduler.bind(batch, 2, 1, 2000, shared_only=True)
    assert scheduler.poll("prior", base.for_request(prior_turn, 4), "ungrouped", "text") == 0
    assert scheduler.poll("waiting", base.for_request(turn, 4), *route) > 0
    with journal.transaction() as db:
        assert worker_request_waited_without_dispatch(db, "repo", batch, 2, 1, turn, 4)
        assert not worker_request_waited_without_dispatch(db, "repo", batch, 1, 1, turn, 4)
        assert not worker_request_waited_without_dispatch(db, "repo", batch, 2, 2, turn, 4)
        assert not worker_request_waited_without_dispatch(db, "repo", batch, 2, 1, prior_turn, 4)
    assert scheduler.poll("fallback", base.for_request(turn, 4), "ungrouped", "text") == 0
    with journal.transaction() as db:
        assert not worker_request_waited_without_dispatch(db, "repo", batch, 2, 1, turn, 4)


def test_configured_capacity_lookup_respects_exact_route_and_workspace(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo")
    other = RouteScheduler(journal, "another-repo")
    assert not scheduler.has_configured_limits() and not journal.path.exists()
    scheduler.set_route_limit("primary", "chat", 1)
    assert scheduler.has_configured_limits() and scheduler.has_configured_limits(("primary", "chat"))
    assert not scheduler.has_configured_limits(("primary", "reasoning")) and not other.has_configured_limits()
    scheduler.set_capacity("shared", 2, ["primary"], account=True)
    assert other.has_configured_limits(("primary", "reasoning"))
    assert not other.has_configured_limits(("secondary", "reasoning"))
    scheduler.set_route_limit("primary", "chat", None)
    assert scheduler.remove_capacity("shared", account=True)
    assert not scheduler.has_configured_limits() and not other.has_configured_limits()


def test_fifo_capacity_and_independent_routes(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    with ExitStack() as stack:
        owners = []
        for _ in range(2):
            writer = JournalWriter(journal, "repo", "parent", "swarm")
            stack.enter_context(writer.claim())
            scheduler.start_generation(writer.id, 1)
            owners.append(scheduler.bind(writer.id, 1, 1, 2000))
        a, b = owners
        for i in range(3):
            assert scheduler.poll(str(i), a, "account", "slow") == 0
        assert scheduler.poll("earlier", b, "account", "slow") > 0
        assert scheduler.poll("later", a, "account", "slow") > 0
        assert scheduler.poll("healthy", a, "account", "fast") == 0
        scheduler.finish("0", "completed")
        assert scheduler.poll("later", a, "account", "slow") > 0
        assert scheduler.poll("earlier", b, "account", "slow") == 0
        scheduler.finish("earlier", "completed")
        assert scheduler.poll("later", a, "account", "slow") == 0
        slow = next(r for r in scheduler.snapshot(a.batch, 1) if r["model"] == "slow")
        assert slow["active"] == 3 and slow["capacity"] == 3


def test_route_limit_fills_new_capacity_and_drains_existing_calls(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    owner = scheduler.bind(batch, 1, 1, 2000)
    route = ("primary", "org/model")
    for token in ("one", "two", "three"):
        assert scheduler.poll(token, owner, *route) == 0
    assert scheduler.poll("four", owner, *route) > 0
    assert scheduler.set_route_limit(*route, 4)["limit"] == 4
    assert scheduler.poll("four", owner, *route) == 0
    assert scheduler.poll("five", owner, *route) > 0

    reopened = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: 1000)
    assert reopened.route_limits() == [{"instance": "primary", "model": "org/model", "limit": 4, "capacity": 4}]
    assert RouteScheduler(journal, "other").route_limits() == []
    assert reopened.set_route_limit(*route, 2)["limit"] == 2
    assert scheduler.snapshot(batch, 1)[0]["active"] == 4
    for token in ("one", "two"):
        scheduler.finish(token, "completed")
    assert scheduler.poll("five", owner, *route) > 0
    scheduler.finish("three", "completed")
    assert scheduler.poll("five", owner, *route) == 0

    scheduler.set_capacity("shared", 2, ["primary"])
    assert reopened.set_route_limit(*route, None) == {
        "instance": "primary", "model": "org/model", "limit": 3, "explicit": False,
    }
    assert reopened.route_limits() == []
    assert scheduler.poll("six", owner, *route) > 0
    scheduler.finish("four", "completed")
    assert scheduler.poll("six", owner, *route) == 0


def test_route_limit_does_not_clear_throttle_and_controls_probes(tmp_path):
    now = 1000.0
    scheduler = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: now)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    owner = scheduler.bind(batch, 1, 1, 5000)
    route = ("primary", "chat")
    scheduler.set_route_limit(*route, 4)
    assert scheduler.poll("first", owner, *route) == 0
    scheduler.finish("first", "throttled", 20)
    scheduler.set_route_limit(*route, 5)
    assert scheduler.route_limits()[0]["capacity"] == 2
    assert scheduler.poll("cooling", owner, *route) == POLL_SECONDS
    now += 20
    assert scheduler.poll("cooling", owner, *route) == 0
    scheduler.finish("cooling", "completed")
    for expected in (3, 4, 5):
        now += RECOVERY_SECONDS
        token = f"probe-{expected}"
        assert scheduler.poll(token, owner, *route) == 0
        scheduler.finish(token, "completed")
        assert scheduler.route_limits()[0]["capacity"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_batch_size", [1, 4])
async def test_read_snapshot_preserves_fifo_and_keeps_foreign_lease_recovery(tmp_path, wait_batch_size):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000, wait_batch_size=wait_batch_size)
    route = ("primary", "model")
    scheduler.set_route_limit(*route, 1)
    with ExitStack() as stack:
        first = JournalWriter(journal, "repo", "parent", "swarm")
        other = JournalWriter(journal, "repo", "parent", "swarm")
        for batch in (first, other):
            stack.enter_context(batch.claim())
            scheduler.start_generation(batch.id, 1)
        owner = scheduler.bind(first.id, 1, 1, 1200)
        foreign = scheduler.bind(other.id, 1, 1, 1200)
        assert scheduler.poll("active", owner, *route) == 0
        assert scheduler.poll("older", owner, *route) > 0
        assert scheduler.poll("younger", owner, *route) > 0
        assert scheduler.poll("foreign", foreign, *route) > 0
        assert await asyncio.gather(
            scheduler.check_capacity_wait("older", owner, *route),
            scheduler.check_capacity_wait("younger", owner, *route),
            scheduler.check_capacity_wait("foreign", foreign, *route),
        ) == [True, True, True]
        scheduler.finish("active", "completed")
        assert await asyncio.gather(
            scheduler.check_capacity_wait("older", owner, *route),
            scheduler.check_capacity_wait("younger", owner, *route),
        ) == [False, True]
        assert scheduler.poll("older", owner, *route) == 0
    assert not await scheduler.check_capacity_wait("foreign", foreign, *route)


@pytest.mark.asyncio
async def test_wait_group_reads_the_same_route_prefix_once(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000, admission_batch_size=12, wait_batch_size=12)
    batch = JournalWriter(journal, "repo", "parent", "swarm")
    route = ("primary", "text")
    scheduler.set_route_limit(*route, 3)
    rows = []
    read_transaction = journal.transaction

    @contextmanager
    def count_route_rows(**kwargs):
        with read_transaction(**kwargs) as db:
            def count(cursor, values):
                if tuple(column[0] for column in cursor.description) == ("batch", "state", "seq"):
                    rows.append(values[1])
                return sqlite3.Row(cursor, values)

            db.row_factory = count
            yield db

    with batch.claim():
        scheduler.start_generation(batch.id, 1)
        requests = [(str(n), scheduler.bind(batch.id, 1, n, 1200), *route) for n in range(1, 16)]
        for request in requests[:3]:
            assert scheduler.poll(*request) == 0
        for request in requests[3:]:
            assert scheduler.poll(*request) > 0
        scheduler.finish("1", "completed")
        scheduler.finish("2", "completed")
        monkeypatch.setattr(journal, "transaction", count_route_rows)

        waiting = await asyncio.gather(*(
            scheduler.check_capacity_wait(*request) for request in reversed(requests[3:])
        ))

    assert waiting == [True] * 10 + [False] * 2
    assert rows == ["active", "queued", "queued"]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["route", "account"])
async def test_grouped_wait_hints_fill_the_available_fifo_prefix(tmp_path, scope):
    journal = SessionJournal(tmp_path)
    holder = RouteScheduler(journal, "repo", clock=lambda: 1000)
    workspace = "other" if scope == "account" else "repo"
    scheduler = RouteScheduler(journal, workspace, clock=lambda: 1000, admission_batch_size=8, wait_batch_size=8)
    first = JournalWriter(journal, "repo", "parent", "swarm")
    second = JournalWriter(journal, workspace, "parent", "swarm")
    primary = ("primary", "model")
    route = ("alternate", "other-model") if scope == "account" else primary
    holder.set_route_limit(*primary, 6)
    scheduler.set_route_limit(*route, 6)
    if scope == "account":
        holder.set_capacity("shared", 6, [primary[0], route[0]], account=True)

    with first.claim(), second.claim():
        holder.start_generation(first.id, 1)
        scheduler.start_generation(second.id, 1)
        for member in range(1, 7):
            assert holder.poll(f"held-{member}", holder.bind(first.id, 1, member, 1200), *primary) == 0
        owners = [scheduler.bind(second.id, 1, member, 1200) for member in range(1, 9)]
        requests = []
        for owner in owners:
            member_route = route if scope == "route" else (route[0], f"model-{owner.member}")
            request = (str(owner.member), owner, *member_route)
            requests.append(request)
            assert scheduler.poll(*request) > 0
        for member in range(1, 4):
            holder.finish(f"held-{member}", "completed")

        # A preceding ticket outside the current read group keeps its place.
        assert all(await asyncio.gather(*(
            scheduler.check_capacity_wait(*request) for request in requests[1:]
        )))
        assert await asyncio.gather(*(
            scheduler.check_capacity_wait(*request) for request in reversed(requests)
        )) == [True] * 5 + [False] * 3

        def refuse_admission(db):
            raise StopBeforeDispatch

        token, owner, *first_route = requests[0]
        delayed, rejected = await asyncio.gather(
            scheduler.admit(*requests[1]),
            scheduler.admit(token, replace(owner, check_admission=refuse_admission), *first_route),
            return_exceptions=True,
        )
        assert delayed == POLL_SECONDS and isinstance(rejected, StopBeforeDispatch)
        assert await asyncio.gather(*(
            scheduler.admit(*request) for request in reversed(requests[:3])
        )) == [0, 0, 0]

        with journal.transaction() as db:
            active = db.execute("SELECT member FROM swarm_slots WHERE batch=? AND state='active' ORDER BY seq",
                                (second.id,)).fetchall()
            assert [row["member"] for row in active] == [1, 2, 3]
            assert db.execute("SELECT COUNT(*) FROM swarm_slots WHERE state='active'").fetchone()[0] == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_batch_size", [1, 4])
@pytest.mark.parametrize("source", ["snapshot", "lease"])
async def test_waiters_defer_on_read_contention(tmp_path, monkeypatch, wait_batch_size, source):
    now = 1000
    journal = SessionJournal(tmp_path)
    holder = RouteScheduler(journal, "first", clock=lambda: now)
    scheduler = RouteScheduler(journal, "second", clock=lambda: now, wait_batch_size=wait_batch_size)
    holder.set_capacity("shared", 1, ["primary", "alternate"], account=True)
    foreign = JournalWriter(journal, "first", "parent", "swarm")
    local = JournalWriter(journal, "second", "parent", "swarm")
    with foreign.claim(), local.claim():
        holder.start_generation(foreign.id, 1)
        scheduler.start_generation(local.id, 1)
        route = ("alternate", "text")
        owner = scheduler.bind(local.id, 1, 1, 1200)
        assert holder.poll("held", holder.bind(foreign.id, 1, 1, 1300), "primary", "text") == 0
        assert scheduler.poll("waiter", owner, *route) > 0

        def busy(*args, **kwargs):
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error

        with monkeypatch.context() as patch:
            if source == "snapshot":
                patch.setattr(journal, "_acquire_read_transaction", busy)
            else:
                patch.setattr(JournalWriter, "claimed", busy)
            assert await scheduler.check_capacity_wait("waiter", owner, *route)
            now = owner.deadline
            assert not await scheduler.check_capacity_wait("waiter", owner, *route)
            with pytest.raises(ScheduleDeadline):
                scheduler.poll("waiter", owner, *route)

        with journal.transaction() as db:
            assert db.execute("SELECT state FROM swarm_slots WHERE id='waiter'").fetchone()[0] == "expired"
        next_owner = replace(owner, deadline=1300)
        assert scheduler.poll("next", next_owner, *route) > 0
        assert await scheduler.check_capacity_wait("next", next_owner, *route)
        holder.finish("held", "completed")
        assert not await scheduler.check_capacity_wait("next", next_owner, *route)
        assert scheduler.poll("next", next_owner, *route) == 0


@pytest.mark.asyncio
async def test_grouped_wait_checks_probe_each_foreign_lease_once(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000, wait_batch_size=60)
    route = ("primary", "text")
    scheduler.set_route_limit(*route, 1)
    holder = JournalWriter(journal, "repo", "parent", "swarm")
    local = JournalWriter(journal, "repo", "parent", "swarm")
    observed = []
    claimed = JournalWriter.claimed

    def observe_claim(writer):
        observed.append(writer.id)
        return claimed(writer)

    monkeypatch.setattr(JournalWriter, "claimed", observe_claim)
    with holder.claim(), local.claim():
        scheduler.start_generation(holder.id, 1)
        scheduler.start_generation(local.id, 1)
        assert scheduler.poll("holder", scheduler.bind(holder.id, 1, 1, 1200), *route) == 0
        owners = [scheduler.bind(local.id, 1, member, 1200) for member in range(1, 61)]
        for owner in owners:
            assert scheduler.poll(str(owner.member), owner, *route) > 0

        assert all(await asyncio.gather(*(
            scheduler.check_capacity_wait(str(owner.member), owner, *route) for owner in owners
        )))
        assert observed == [holder.id]

        scheduler.finish("holder", "completed")
        assert await asyncio.gather(*(
            scheduler.check_capacity_wait(str(owner.member), owner, *route) for owner in owners
        )) == [False, *([True] * 59)]


@pytest.mark.asyncio
async def test_grouped_wait_checks_share_one_snapshot_with_individual_authority(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000, wait_batch_size=8)
    writer = JournalWriter(journal, "repo", "parent", "swarm")
    await writer.record("open", "batch.opened", {"generation": 1, "member_control": 1, "items": ["check"] * 5})
    batch = writer.id
    saturated = ("main", "text")
    available = ("other", "text")
    scheduler.start_generation(batch, 1)
    for route in (saturated, available):
        scheduler.set_route_limit(*route, 1)
        assert scheduler.poll(route[0], scheduler.bind(batch, 1, 1, 2000), *route) == 0

    acting_member = ContextVar("acting_member")

    def refuse_unsubmitted_authority(db):
        assert acting_member.get() == 4
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("UPDATE swarm_slots SET state='completed' WHERE id='blocked'")
        raise StopBeforeDispatch

    checks = (
        ("blocked", scheduler.bind(batch, 1, 1, 2000), saturated),
        ("stopped", scheduler.bind(batch, 1, 2, 2000), saturated),
        ("expired", scheduler.bind(batch, 1, 3, 2000), saturated),
        ("revoked", scheduler.bind(batch, 1, 4, 2000, check_waiting=refuse_unsubmitted_authority), saturated),
        ("ready", scheduler.bind(batch, 1, 5, 2000), available),
    )
    for token, owner, route in checks:
        assert scheduler.poll(token, owner, *route) == POLL_SECONDS
    scheduler.finish("other", "completed")
    request_member_stop(journal, "repo", batch, 2, 1)

    snapshots = []
    acquire = journal._acquire_read_transaction

    def count_snapshot(*args, **kwargs):
        snapshots.append(1)
        return acquire(*args, **kwargs)

    monkeypatch.setattr(journal, "_acquire_read_transaction", count_snapshot)

    async def wait(token, owner, route):
        acting_member.set(owner.member)
        if token == "expired":
            owner = replace(owner, deadline=1000)
        return await scheduler.check_capacity_wait(token, owner, *route)

    results = await asyncio.gather(*(wait(*args) for args in checks), return_exceptions=True)
    assert results[0] is True and isinstance(results[1], StopBeforeDispatch) and results[2] is False
    assert isinstance(results[3], StopBeforeDispatch)
    assert results[4] is False and snapshots == [1]
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM swarm_slots WHERE state='queued'").fetchone()[0] == len(checks) - 1
        assert db.execute("SELECT state FROM swarm_slots WHERE id='stopped'").fetchone()[0] == "cancelled"


@pytest.mark.asyncio
async def test_cancelling_one_grouped_read_keeps_other_waiters_live(tmp_path, monkeypatch):
    scheduler = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: 1000, wait_batch_size=4)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    route = ("main", "text")
    scheduler.set_route_limit(*route, 1)
    holder = scheduler.bind(batch, 1, 1, 2000)
    assert scheduler.poll("holder", holder, *route) == 0
    owners = [scheduler.bind(batch, 1, member, 2000) for member in (2, 3)]
    for owner in owners:
        assert scheduler.poll(str(owner.member), owner, *route) == POLL_SECONDS

    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    read = scheduler._check_wait_group

    def read_group(checks):
        assert len(checks) == 2
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)
        return read(checks)

    monkeypatch.setattr(scheduler, "_check_wait_group", read_group)
    stopped, waiting = [
        asyncio.create_task(scheduler.check_capacity_wait(str(owner.member), owner, *route))
        for owner in owners
    ]
    try:
        await asyncio.wait_for(entered.wait(), 5)
        stopped.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopped
        assert not waiting.done()
    finally:
        release.set()
    assert await asyncio.wait_for(waiting, 5)


@pytest.mark.asyncio
async def test_same_generation_waiter_practices_read_only_wait_before_repoll(tmp_path, monkeypatch):
    scheduler = RouteScheduler(SessionJournal(tmp_path), "repo")
    route = ("primary", "model")
    scheduler.set_route_limit(*route, 1)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    first = scheduler.bind(batch, 1, 1, scheduler.clock() + 20)
    second = scheduler.bind(batch, 1, 2, scheduler.clock() + 20)
    reads = threading.Event()
    writes = []
    poll = scheduler.poll
    check = scheduler.waits_on_capacity

    def track_write(token, owner, provider, model):
        if owner is second:
            writes.append(token)
        return poll(token, owner, provider, model)

    def track_wait(token, owner, provider, model):
        blocked = check(token, owner, provider, model)
        if owner is second and blocked:
            reads.set()
        return blocked

    monkeypatch.setattr(scheduler, "poll", track_write)
    monkeypatch.setattr(scheduler, "waits_on_capacity", track_wait)

    async def run_second():
        async with second.slot(*route):
            return True

    async with first.slot(*route):
        waiting = asyncio.create_task(run_second())
        assert await asyncio.to_thread(reads.wait, 5)
        assert len(writes) == 1 and not waiting.done()
    assert await asyncio.wait_for(waiting, timeout=5)
    assert len(writes) == 2 and writes[0] == writes[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["route", "workspace", "account"])
async def test_local_slot_release_wakes_waiters_before_next_poll(tmp_path, monkeypatch, scope):
    # Make the timer incapable of helping. This measures notification rather than host speed.
    monkeypatch.setattr("wairu.sessions.swarm_scheduling.POLL_SECONDS", 60)
    journal = SessionJournal(tmp_path)
    holder = RouteScheduler(journal, "first")
    scheduler = RouteScheduler(SessionJournal(tmp_path), "second" if scope == "account" else "first")
    route = ("primary", "text")
    alternate = route if scope == "route" else ("alternate", "other-model")
    if scope == "route":
        holder.set_route_limit(*route, 1)
    else:
        holder.set_capacity("shared", 1, [route[0], alternate[0]], account=scope == "account")
    first = JournalWriter(journal, holder.workspace, "parent", "swarm")
    second = JournalWriter(scheduler.journal, scheduler.workspace, "parent", "swarm")
    queued = asyncio.Event()
    admitted = asyncio.Event()

    def observe(provider, model, state):
        if state == "queued":
            queued.set()

    async def wait_for_slot(owner):
        with observe_schedule_wait(observe):
            async with owner.slot(*alternate):
                admitted.set()

    with first.claim(), second.claim():
        holder.start_generation(first.id, 1)
        scheduler.start_generation(second.id, 1)
        deadline = holder.clock() + 90
        assert holder.poll("held", holder.bind(first.id, 1, 1, deadline), *route) == 0
        task = asyncio.create_task(wait_for_slot(scheduler.bind(second.id, 1, 1, deadline)))
        try:
            await asyncio.wait_for(queued.wait(), 10)
            assert not task.done()
            await asyncio.to_thread(holder.finish, "held", "completed")
            await asyncio.wait_for(admitted.wait(), 15)
            await asyncio.wait_for(task, 20)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_grouped_slot_releases_retry_the_same_tickets_and_publish_after_commit(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000, release_batch_size=3)
    batch = uuid.uuid4().hex
    route = ("primary", "chat")
    loop = asyncio.get_running_loop()
    pre_commit = asyncio.Event()
    allow_commit = threading.Event()
    attempts = []

    async with journal.retain_wal():
        scheduler.start_generation(batch, 1)
        scheduler.set_capacity("shared", 2, ["primary", "peer"], account=True)
        owner = scheduler.bind(batch, 1, 1, 1200)
        assert scheduler.poll("one", owner, *route) == 0
        assert scheduler.poll("two", owner, *route) == 0
        assert scheduler.poll("queued", owner, *route) > 0
        transaction = journal.transaction

        @contextmanager
        def control_commit(**options):
            with transaction(**options) as db:
                yield db
                if options.get("write"):
                    attempts.append(dict(db.execute("SELECT id,state FROM swarm_slots")))
                    if len(attempts) == 1:
                        busy = sqlite3.OperationalError("fixture journal busy at commit")
                        busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
                        raise busy
                    loop.call_soon_threadsafe(pre_commit.set)
                    assert allow_commit.wait(15)

        monkeypatch.setattr(journal, "transaction", control_commit)
        with scheduler._capacity_wakes.listen("other", "peer", "chat") as wake:
            tasks = [
                asyncio.create_task(scheduler.settle(token, state, hint, share_cooldown=True))
                for token, state, hint in [
                    ("one", "completed", None), ("two", "throttled", 40), ("queued", "cancelled", None),
                ]
            ]
            try:
                await asyncio.wait_for(pre_commit.wait(), 15)
                assert not wake.is_set()
                assert scheduler.snapshot(batch, 1)[0]["active"] == 2
                tasks[0].cancel()
                await asyncio.sleep(0)
                assert not any(task.done() for task in tasks)
            finally:
                allow_commit.set()
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.wait_for(wake.wait(), 15)

    assert isinstance(outcomes[0], asyncio.CancelledError)
    assert outcomes[1:] == [False, True]
    expected = {"one": "completed", "two": "throttled", "queued": "cancelled"}
    assert attempts == [expected, expected]
    with journal.transaction() as db:
        assert dict(db.execute("SELECT id,state FROM swarm_slots")) == expected
    assert scheduler.capacities(account_only=True)[0]["blocked_until"] == 1040


@pytest.mark.asyncio
async def test_local_capacity_wakes_notify_a_loop_once_in_subscription_order(tmp_path, monkeypatch):
    scheduler = RouteScheduler(SessionJournal(tmp_path), "repo")
    wakes = scheduler._capacity_wakes
    loop = asyncio.get_running_loop()
    publish = loop.call_soon_threadsafe
    calls = []
    awakened = []

    def record(callback, *args, **kwargs):
        calls.append(callback)
        return publish(callback, *args, **kwargs)

    async def wait(position, event):
        await event.wait()
        awakened.append(position)

    with ExitStack() as stack:
        events = [
            stack.enter_context(wakes.listen("repo", provider, "text"))
            for provider in ("peer", "main", "peer", "main")
        ]
        unrelated = stack.enter_context(wakes.listen("repo", "unrelated", "text"))
        tasks = [asyncio.create_task(wait(position, event)) for position, event in enumerate(events)]
        try:
            await asyncio.sleep(0)
            with monkeypatch.context() as patch:
                patch.setattr(loop, "call_soon_threadsafe", record)
                with wakes.publish_after_commit() as keys:
                    keys.update({("repo", "main", "text"), ("repo", "main", None), ("repo", "peer", None)})
                    assert not calls and not any(event.is_set() for event in events)
            assert len(calls) == 1
            await asyncio.wait_for(asyncio.gather(*tasks), 5)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    assert awakened == [0, 1, 2, 3]
    assert not unrelated.is_set()


@pytest.mark.asyncio
async def test_local_release_signals_matching_waiters_only_after_commit(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    holder = RouteScheduler(journal, "first")
    scheduler = RouteScheduler(SessionJournal(tmp_path), "second")
    holder.set_capacity("account", 1, ["primary", "alternate"], account=True)
    batch = uuid.uuid4().hex
    holder.start_generation(batch, 1)
    owner = holder.bind(batch, 1, 1, holder.clock() + 60)
    assert holder.poll("held", owner, "primary", "text") == 0
    transaction = journal.transaction

    @contextmanager
    def fail_commit(**kwargs):
        with transaction(**kwargs) as db:
            yield db
            raise RuntimeError("release transaction rolled back")

    wakes = scheduler._capacity_wakes
    with wakes.listen("second", "alternate", "other-model") as matching, wakes.listen(
        "second", "unrelated", "other-model",
    ) as unrelated:
        with monkeypatch.context() as patch:
            patch.setattr(journal, "transaction", fail_commit)
            with pytest.raises(RuntimeError, match="release transaction rolled back"):
                await asyncio.to_thread(holder.finish, "held", "completed")
        assert not matching.is_set()
        assert holder.snapshot(batch, 1)[0]["active"] == 1
        await asyncio.to_thread(holder.finish, "held", "completed")
        await asyncio.wait_for(matching.wait(), 5)
        assert not unrelated.is_set()
        assert holder.snapshot(batch, 1)[0]["active"] == 0


@pytest.mark.asyncio
async def test_shared_account_waiters_avoid_writes_before_the_live_foreign_slot_releases(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    first, second = (RouteScheduler(journal, name) for name in ("repo-a", "repo-b"))
    first.set_capacity("shared", 1, ["primary", "alternate"], account=True)
    left, right = (JournalWriter(journal, driver.workspace, "", "swarm") for driver in (first, second))
    count = 12
    enrolled = threading.Event()
    all_waiting = threading.Event()
    metrics_lock = threading.Lock()
    writes, reads, admitted = [], {}, []
    poll = second.poll
    read = second.waits_on_capacity

    def track_poll(token, owner, *route):
        result = poll(token, owner, *route)
        with metrics_lock:
            writes.append((token, owner.member))
            if len({ticket for ticket, _ in writes}) == count:
                enrolled.set()
        return result

    def track_read(token, owner, *route):
        blocked = read(token, owner, *route)
        if blocked and enrolled.is_set():
            with metrics_lock:
                reads[token] = reads.get(token, 0) + 1
                if len(reads) == count and min(reads.values()) >= 3:
                    all_waiting.set()
        return blocked

    monkeypatch.setattr(second, "poll", track_poll)
    monkeypatch.setattr(second, "waits_on_capacity", track_read)

    async def run(owner):
        async with owner.slot("alternate", "review"):
            admitted.append(owner.member)

    with left.claim(), right.claim():
        first.start_generation(left.id, 1)
        second.start_generation(right.id, 1)
        deadline = first.clock() + 45
        holder = first.bind(left.id, 1, 1, deadline)
        work = []
        try:
            async with holder.slot("primary", "review"):
                work = [asyncio.create_task(run(second.bind(right.id, 1, member, deadline, shared_only=True)))
                        for member in range(1, count + 1)]
                assert await asyncio.to_thread(enrolled.wait, 15)
                with metrics_lock:
                    enrolled_writes = len(writes)
                assert await asyncio.to_thread(all_waiting.wait, 15)
                assert len(writes) == enrolled_writes and not admitted
                with journal.transaction() as db:
                    roster = [row["member"] for row in db.execute(
                        "SELECT member FROM swarm_slots WHERE batch=? AND state='queued' ORDER BY seq", (right.id,),
                    )]
                assert len(roster) == count
            await asyncio.wait_for(asyncio.gather(*work), 20)
            assert admitted == roster
        finally:
            for task in work:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*work, return_exceptions=True)


@pytest.mark.asyncio
async def test_slot_retries_busy_journal_admission_and_release_without_repeating_request(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    schedule = scheduler.bind(batch, 1, 1, 1200)
    attempts = {}

    def busy_once(operation):
        def run(token, *args, **kwargs):
            calls = attempts.setdefault(operation.__name__, [])
            calls.append(token)
            if len(calls) == 1:
                with journal.transaction(write=True), journal.transaction(write=True, timeout=0):
                    pytest.fail("The conflicting writer acquired the journal lock")
            return operation(token, *args, **kwargs)

        return run

    monkeypatch.setattr(scheduler, "poll", busy_once(scheduler.poll))
    monkeypatch.setattr(scheduler, "finish", busy_once(scheduler.finish))
    requests = []
    async with schedule.slot("primary", "chat"):
        requests.append("sent")
        assert scheduler.snapshot(batch, 1)[0]["active"] == 1

    assert requests == ["sent"]
    token = attempts["poll"][0]
    assert attempts == {"poll": [token, token], "finish": [token, token]}
    with journal.transaction() as db:
        rows = db.execute("SELECT id,state FROM swarm_slots").fetchall()
    assert [tuple(row) for row in rows] == [(token, "completed")]


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED])
async def test_committed_reply_survives_deferred_route_release(tmp_path, monkeypatch, code):
    from llmcore.routing.scheduling import call_provider

    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo")
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    scheduler.set_route_limit("primary", "chat", 1)
    first = scheduler.bind(batch, 1, 1, scheduler.clock() + 20)
    second = scheduler.bind(batch, 1, 2, scheduler.clock() + 20)
    finish = scheduler.finish
    release_attempts = []
    requests = []

    def delay_release(token, *args, **kwargs):
        release_attempts.append(token)
        if len(release_attempts) <= 2:
            error = sqlite3.OperationalError("fixture journal is locked")
            error.sqlite_errorcode = code
            raise error
        return finish(token, *args, **kwargs)

    class Provider:
        async def chat_completion(self, *, model):
            requests.append(model)
            return {"reply": len(requests)}

    monkeypatch.setattr(scheduler, "finish", delay_release)
    provider = Provider()
    assert await call_provider(provider, schedule=first, model="chat", instance="primary") == {"reply": 1}
    assert scheduler.snapshot(batch, 1)[0]["active"] == 1
    assert await call_provider(provider, schedule=second, model="chat", instance="primary") == {"reply": 2}
    assert requests == ["chat", "chat"]
    assert len(set(release_attempts[:3])) == 1
    with journal.transaction() as db:
        states = [row[0] for row in db.execute("SELECT state FROM swarm_slots ORDER BY seq")]
    assert states == ["completed", "completed"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "delay", "busy_seconds", "release_batch"), [
    pytest.param(None, None, 0, 8, id="reply"),
    pytest.param(429, 10, 0, 8, id="account-cooldown"),
    pytest.param(429, 10, 7, 8, id="account-cooldown-partly-elapsed"),
    pytest.param(429, 10, 12, 1, id="account-cooldown-elapsed"),
    pytest.param(503, 10, 7, 8, id="route-advisory-partly-elapsed"),
])
async def test_deferred_release_unblocks_a_different_coordinator(
    tmp_path, monkeypatch, status, delay, busy_seconds, release_batch,
):
    from llmcore.exceptions import ProviderError
    from llmcore.routing.scheduling import call_provider

    journal = SessionJournal(tmp_path)
    now = 1000.0
    scheduler = RouteScheduler(journal, "owner", clock=lambda: now, release_batch_size=release_batch)
    other_journal = SessionJournal(tmp_path)
    peer = RouteScheduler(other_journal, "peer", clock=lambda: now)
    owner = JournalWriter(journal, "owner", "", "swarm")
    other = JournalWriter(other_journal, "peer", "", "swarm")
    scheduler.set_capacity("account", 1, ["primary", "secondary"], account=True)
    transaction = journal.transaction

    def short_transaction(*, write=False, timeout=None, **options):
        return transaction(write=write, timeout=0.03 if write and timeout is None else timeout, **options)

    monkeypatch.setattr(journal, "transaction", short_transaction)
    origin_entered = asyncio.Event()
    peer_queued = asyncio.Event()
    requests = []
    advisory = ProviderError("primary", "server is busy", status_code=status, retry_after_seconds=delay) if status else None

    class Provider:
        async def chat_completion(self, *, model):
            requests.append(model)
            if model == "first":
                origin_entered.set()
                await peer_queued.wait()
                blocker.execute("BEGIN IMMEDIATE")
                if advisory is not None:
                    raise advisory
            return model

    async def call_peer():
        def observe(_provider, _model, state):
            if state == "queued":
                peer_queued.set()

        with observe_schedule_wait(observe):
            return await call_provider(provider, schedule=peer.bind(other.id, 1, 1, 1100),
                                       model="second", instance="secondary")

    provider = Provider()
    fixture_wait = 15
    blocker = sqlite3.connect(journal.path, timeout=0, isolation_level=None)
    with owner.claim(), other.claim():
        scheduler.start_generation(owner.id, 1)
        peer.start_generation(other.id, 1)
        first = asyncio.create_task(call_provider(
            provider, schedule=scheduler.bind(owner.id, 1, 1, 1100), model="first", instance="primary",
        ))
        tasks = [first]
        try:
            await asyncio.wait_for(origin_entered.wait(), fixture_wait)
            second = asyncio.create_task(call_peer())
            tasks.append(second)
            if advisory is not None:
                with pytest.raises(ProviderError) as caught:
                    await asyncio.wait_for(first, fixture_wait)
                assert caught.value is advisory
            else:
                assert await asyncio.wait_for(first, fixture_wait) == "first"
            await asyncio.sleep(2 * POLL_SECONDS)
            assert scheduler.snapshot(owner.id, 1)[0]["active"] == 1
            assert requests == ["first"]
            now += busy_seconds
            with peer._capacity_wakes.listen("peer", "secondary", "second") as settled:
                blocker.rollback()
                if advisory is not None:
                    await asyncio.wait_for(settled.wait(), fixture_wait)
            if advisory is not None:
                until = 1000 + delay
                assert scheduler.snapshot(owner.id, 1)[0]["blocked_until"] == until
                assert peer.capacities()[0].get("blocked_until", 0) == (until if status == 429 else 0)
                if status == 429 and now < until:
                    assert requests == ["first"]
                    now = until
            assert await asyncio.wait_for(second, fixture_wait) == "second"
            assert requests == ["first", "second"]
            with journal.transaction() as db:
                states = [row[0] for row in db.execute("SELECT state FROM swarm_slots ORDER BY seq")]
            assert states == [{429: "throttled", 503: "unavailable"}.get(status, "completed"), "completed"]
        finally:
            blocker.close()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def test_dispatch_pause_honors_inflight_requests_and_releases_fifo_and_account_capacity(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    scheduler.set_capacity("account", 1, ["primary", "backup"], account=True)
    batch = JournalWriter(journal, "repo", "parent", "swarm")
    sibling = JournalWriter(journal, "repo", "another-parent", "swarm")

    def publish(generation, *, first):
        body = {"generation": generation, "member_control": 1, "items": ["parser", "cache"], "ordinals": [1, 2]}
        journal.append(
            workspace="repo", parent="parent", category="swarm", stream=batch.id, expected_tail=generation - 1,
            command=f"{generation}:open", kind="batch.opened" if first else "batch.resumed", body=body,
        )

    def change(generation, pause):
        return set_dispatch_hold(journal, "repo", batch.id, generation, pause=pause)

    with batch.claim(), sibling.claim():
        publish(1, first=True)
        scheduler.start_generation(batch.id, 1, dispatch_control=True)
        lead = scheduler.bind(batch.id, 1, 1, 1200)
        queued = scheduler.bind(batch.id, 1, 2, 1200)
        other = scheduler.bind(sibling.id, 1, 1, 1200)
        assert scheduler.poll("first", lead, "primary", "chat") == 0
        assert scheduler.poll("queued", queued, "primary", "chat") > 0
        pause = change(1, True)
        assert change(1, True) == pause
        assert scheduler.snapshot(batch.id, 1)[0]["held_members"] == [2]
        assert scheduler.poll("sibling", other, "backup", "chat") > 0
        scheduler.finish("first", "completed")
        assert scheduler.poll("queued", queued, "primary", "chat") > 0
        assert scheduler.poll("sibling", other, "backup", "chat") == 0
        scheduler.finish("sibling", "completed")
        assert read_dispatch_hold(SessionJournal(tmp_path), batch.id) == pause["paused_at"]
        request_member_stop(journal, "repo", batch.id, 2, 1)
        with pytest.raises(StopBeforeDispatch):
            scheduler.poll("queued", queued, "primary", "chat")
        scheduler.finish("queued", "cancelled")

        publish(2, first=False)
        scheduler.start_generation(batch.id, 2, dispatch_control=True)
        with pytest.raises(ValueError, match="Stale generation"):
            change(1, False)
        recovered = scheduler.bind(batch.id, 2, 1, 1200)
        assert scheduler.poll("recovered", recovered, "primary", "chat") > 0
        with journal.transaction() as db:
            assert queued_before_dispatch(db, "repo", batch.id, 2)
        assert change(2, False)["paused_at"] is None
        assert scheduler.poll("recovered", recovered, "primary", "chat") == 0
        scheduler.finish("recovered", "completed")


@pytest.mark.parametrize("case", ["queued", "held", "legacy-held"])
def test_member_stop_retires_undispatched_tickets_without_the_waiter(tmp_path, case):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo")
    batch = JournalWriter(journal, "repo", "owner", "swarm")
    route = ("primary", "chat")
    journal.append(workspace="repo", parent="owner", category="swarm", stream=batch.id, expected_tail=0,
                   command="open", kind="batch.opened",
                   body={"generation": 1, "member_control": 1, "items": ["active", "stop", "next"]})

    with batch.claim(), journal.retain_wal_sync():
        scheduler.start_generation(batch.id, 1, dispatch_control=True)
        scheduler.set_route_limit(*route, 1)
        active, stopped, following = [scheduler.bind(batch.id, 1, member, scheduler.clock() + 60)
                                      for member in (1, 2, 3)]
        turn = uuid.uuid4().hex
        assert scheduler.poll("active", active, *route) == 0
        assert scheduler.poll("active-same-member", stopped, "alternate", "chat") == 0
        assert scheduler.poll("stopped", stopped.for_request(turn, 5), *route) > 0
        assert scheduler.poll("following", following, *route) > 0
        if case != "queued":
            set_dispatch_hold(journal, "repo", batch.id, 1, pause=True)

        if case == "legacy-held":
            with journal.transaction(write=True) as db:
                db.execute("INSERT INTO swarm_member_stops VALUES(?,?,?,?)", (batch.id, 1, 2, scheduler.clock()))
            set_dispatch_hold(journal, "repo", batch.id, 1, pause=False)
        else:
            request_member_stop(journal, "repo", batch.id, 2, 1)
        with journal.transaction() as db:
            rows = db.execute("SELECT id,state,started_at FROM swarm_slots ORDER BY seq").fetchall()
            assert [tuple(row)[:2] for row in rows] == [
                ("active", "active"), ("active-same-member", "active"), ("stopped", "cancelled"),
                ("following", "held" if case == "held" else "queued"),
            ]
            assert rows[2]["started_at"] is None
            assert worker_request_waited_without_dispatch(db, "repo", batch.id, 1, 2, turn, 5)
            assert not worker_request_waited_without_dispatch(db, "repo", batch.id, 1, 2, turn, 6)
        assert scheduler.finish("stopped", "cancelled") is True
        if case == "held":
            set_dispatch_hold(journal, "repo", batch.id, 1, pause=False)
        assert scheduler.poll("following", following, *route) > 0
        scheduler.finish("active", "completed")
        assert scheduler.poll("following", following, *route) == 0


async def test_stop_wakes_the_selected_held_member_without_polling(tmp_path, monkeypatch):
    from wairu.sessions.swarm_control import MEMBER_STOP

    async def wait_for_notice(change, delay):
        await change.wait()

    monkeypatch.setattr("wairu.sessions.swarm_scheduling._wait_for_capacity", wait_for_notice)
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo")
    batch = JournalWriter(journal, "repo", "owner", "swarm")
    route = ("primary", "chat")
    await batch.record("open", "batch.opened", {"generation": 1, "member_control": 1, "items": ["stop", "next"]})
    queued = {ordinal: asyncio.Event() for ordinal in (1, 2)}
    sends, settlements = [], []
    settle = scheduler.settle

    async def track_settlement(token, state, hint, **options):
        settlements.append(state)
        return await settle(token, state, hint, **options)

    monkeypatch.setattr(scheduler, "settle", track_settlement)

    async def wait(owner):
        def observe(_provider, _model, state):
            if state == "queued":
                queued[owner.member].set()

        with observe_schedule_wait(observe):
            async with owner.slot(*route):
                sends.append(owner.member)

    with batch.claim():
        async with journal.retain_wal():
            scheduler.start_generation(batch.id, 1, dispatch_control=True)
            set_dispatch_hold(journal, "repo", batch.id, 1, pause=True)
            stopped, following = [scheduler.bind(batch.id, 1, member, scheduler.clock() + 60) for member in (1, 2)]
            tasks = [asyncio.create_task(wait(owner)) for owner in (stopped, following)]
            try:
                await asyncio.wait_for(asyncio.gather(*(event.wait() for event in queued.values())), 15)
                controller = SessionJournal(tmp_path)
                await asyncio.to_thread(request_member_stop, controller, "repo", batch.id, 1, 1)
                with pytest.raises(asyncio.CancelledError) as cancelled:
                    async with asyncio.timeout(15):
                        await tasks[0]
                assert cancelled.value.args == (MEMBER_STOP,)
                assert stopped.ended_before_admission and not tasks[1].done() and sends == []
                assert not settlements
                await asyncio.to_thread(set_dispatch_hold, controller, "repo", batch.id, 1, pause=False)
                await asyncio.wait_for(tasks[1], 15)
                assert sends == [2] and settlements == ["completed"]
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("wait_batch_size", [1, 8])
async def test_held_tickets_wait_read_only_and_keep_their_order(tmp_path, monkeypatch, wait_batch_size):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000, wait_batch_size=wait_batch_size)
    batch = JournalWriter(journal, "repo", "owner", "swarm")
    route = ("primary", "chat")
    journal.append(workspace="repo", parent="owner", category="swarm", stream=batch.id, expected_tail=0,
                   command="open", kind="batch.opened",
                   body={"generation": 1, "member_control": 1, "items": ["stop", "first", "second"]})
    observed = asyncio.Event()
    loop = asyncio.get_running_loop()
    admissions, sends = [], []
    polls, reads = scheduler._poll_in, scheduler._check_wait_group
    blocked_reads = 0

    def count_poll(db, token, owner, *args):
        admissions.append(owner.member)
        return polls(db, token, owner, *args)

    def count_reads(checks):
        nonlocal blocked_reads
        outcomes = reads(checks)
        blocked_reads += sum(outcome is True for _, outcome in outcomes)
        if blocked_reads >= 6:
            loop.call_soon_threadsafe(observed.set)
        return outcomes

    monkeypatch.setattr(scheduler, "_poll_in", count_poll)
    monkeypatch.setattr(scheduler, "_check_wait_group", count_reads)

    async def wait(member):
        async with member.slot(*route):
            sends.append(member.member)

    with batch.claim():
        scheduler.start_generation(batch.id, 1, dispatch_control=True)
        scheduler.set_route_limit(*route, 1)
        set_dispatch_hold(journal, "repo", batch.id, 1, pause=True)
        tasks = []
        try:
            # This case checks ordering and write counts under an unchanged deadline.
            # Use one watchdog for the fixture's journal operations.
            async with asyncio.timeout(45):
                roster = []
                for ordinal in (1, 2, 3):
                    member = scheduler.bind(batch.id, 1, ordinal, 2000)
                    roster.append(member)
                    queued = asyncio.Event()
                    with observe_schedule_wait(lambda _p, _m, state: queued.set() if state == "queued" else None):
                        tasks.append(asyncio.create_task(wait(member)))
                    await queued.wait()
                await observed.wait()
                assert admissions == [1, 2, 3] and sends == []
                assert scheduler.snapshot(batch.id, 1)[0]["held_members"] == [1, 2, 3]
                await asyncio.to_thread(request_member_stop, journal, "repo", batch.id, 1, 1)
                with pytest.raises(asyncio.CancelledError):
                    await tasks[0]
                assert roster[0].ended_before_admission
                assert admissions == [1, 2, 3] and sends == []
                await asyncio.to_thread(set_dispatch_hold, journal, "repo", batch.id, 1, pause=False)
                await asyncio.gather(*tasks[1:])
                assert sends == [2, 3]
            with journal.transaction() as db:
                slots = db.execute("SELECT member,state,started_at FROM swarm_slots ORDER BY seq").fetchall()
            assert [tuple(row)[:2] for row in slots] == [(1, "cancelled"), (2, "completed"), (3, "completed")]
            assert slots[0]["started_at"] is None
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def test_continuing_a_held_batch_wakes_its_local_waiter(tmp_path, monkeypatch):
    from wairu.sessions import swarm_scheduling

    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo")
    batch = JournalWriter(journal, "repo", "owner", "swarm")
    journal.append(workspace="repo", parent="owner", category="swarm", stream=batch.id, expected_tail=0,
                   command="open", kind="batch.opened",
                   body={"generation": 1, "member_control": 1, "items": ["waiting"]})
    parked = asyncio.Event()

    async def await_notification(change, delay):
        parked.set()
        await change.wait()

    monkeypatch.setattr(swarm_scheduling, "_wait_for_capacity", await_notification)

    async def run():
        async with scheduler.bind(batch.id, 1, 1, scheduler.clock() + 20).slot("primary", "chat"):
            return True

    with batch.claim():
        scheduler.start_generation(batch.id, 1, dispatch_control=True)
        set_dispatch_hold(journal, "repo", batch.id, 1, pause=True)
        task = asyncio.create_task(run())
        try:
            await asyncio.wait_for(parked.wait(), 5)
            assert scheduler.snapshot(batch.id, 1)[0]["held"] == 1
            await asyncio.to_thread(set_dispatch_hold, SessionJournal(tmp_path), "repo", batch.id, 1, pause=False)
            assert await asyncio.wait_for(task, 5)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


def test_persisted_cooldown_and_gradual_successful_probes(tmp_path):
    journal = SessionJournal(tmp_path)
    now = 1000.0
    batch = uuid.uuid4().hex
    scheduler = RouteScheduler(journal, "repo", clock=lambda: now)
    scheduler.start_generation(batch, 1)
    owner = scheduler.bind(batch, 1, 1, 5000)
    for key in ("throttle", "sibling"):
        assert scheduler.poll(key, owner, "p", "m") == 0
    scheduler.finish("throttle", "throttled", 90)
    scheduler.finish("sibling", "throttled", 2)
    (snapshot,) = scheduler.snapshot(batch, 1)
    assert snapshot["capacity"] == 1 and snapshot["blocked_until"] == 1090

    restarted = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: now)
    restarted.start_generation(batch, 2)
    member = restarted.bind(batch, 2, 2, 5000)
    assert restarted.poll("later", member, "p", "m") == POLL_SECONDS
    now = 1090
    assert restarted.poll("later", member, "p", "m") == 0
    restarted.finish("later", "completed")
    for expected in (2, 3):
        now += RECOVERY_SECONDS
        key = f"probe-{expected}"
        assert restarted.poll(key, member, "p", "m") == 0
        restarted.finish(key, "completed")
        assert restarted.snapshot(batch, 2)[0]["capacity"] == expected


def test_first_throttle_uses_the_explicit_delay_without_compounding_backoff(tmp_path, monkeypatch):
    monkeypatch.setattr("wairu.sessions.swarm_scheduling.random.uniform", lambda start, end: end)
    now = 1000.0
    scheduler = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: now)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    member = scheduler.bind(batch, 1, 1, 1100)
    assert scheduler.poll("first", member, "office", "model") == 0
    scheduler.finish("first", "throttled", 2)
    assert scheduler.poll("retry", member, "office", "model") == POLL_SECONDS
    assert scheduler.snapshot(batch, 1)[0]["blocked_until"] == 1002
    assert scheduler.snapshot(batch, 1)[0]["capacity"] == 1

    now += 2
    assert scheduler.poll("retry", member, "office", "model") == 0
    scheduler.finish("retry", "throttled", 2)
    assert scheduler.poll("sustained", member, "office", "model") == POLL_SECONDS
    assert scheduler.snapshot(batch, 1)[0]["blocked_until"] == 1008


def test_staggered_throttles_reduce_capacity_once_per_admitted_burst(tmp_path, monkeypatch):
    monkeypatch.setattr("wairu.sessions.swarm_scheduling.random.uniform", lambda start, end: end)
    now = 1000.0
    scheduler = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: now)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    owner = scheduler.bind(batch, 1, 1, 2000)
    route = ("primary", "chat")
    scheduler.set_route_limit(*route, 60)
    scheduler.set_capacity("account", 60, ["primary", "alias"], account=True)
    for index in range(60):
        assert scheduler.poll(f"first-{index}", owner, *route) == 0

    # A second connection can settle the original tickets after the first reduction.
    scheduler.finish("first-0", "throttled", 10)
    reopened = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: now)
    capacities = []
    for wave in range(6):
        now += 3
        for index in range(max(1, wave * 10), (wave + 1) * 10):
            reopened.finish(f"first-{index}", "throttled", 30 if index == 59 else None)
        capacities.append(reopened.route_limits()[0]["capacity"])
    assert capacities == [30] * 6
    [snapshot] = reopened.snapshot(batch, 1)
    assert snapshot["throttled"] == 60
    assert snapshot["blocked_until"] == now + 30
    [account] = reopened.capacities(account_only=True)
    assert account["blocked_until"] == now + 30 and account["active"] == 0

    assert reopened.poll("older", owner, *route) == POLL_SECONDS
    assert reopened.poll("younger", owner, *route) == POLL_SECONDS
    assert reopened.poll("alias", owner, "alias", "chat") == POLL_SECONDS
    assert reopened.poll("independent", owner, "independent", "chat") == 0
    reopened.finish("independent", "completed")
    now = snapshot["blocked_until"]
    assert reopened.poll("younger", owner, *route) == POLL_SECONDS
    assert reopened.poll("older", owner, *route) == 0
    assert reopened.poll("younger", owner, *route) == 0
    assert reopened.poll("alias", owner, "alias", "chat") == 0
    reopened.finish("alias", "completed")
    for index in range(28):
        assert reopened.poll(f"second-{index}", owner, *route) == 0
    assert reopened.poll("waiting", owner, *route) == POLL_SECONDS

    reopened.finish("older", "throttled", 2)
    assert reopened.route_limits()[0]["capacity"] == 15
    assert reopened.poll("waiting", owner, *route) == POLL_SECONDS


@pytest.mark.asyncio
async def test_transport_burst_cools_route_across_restart_and_admits_one_probe(tmp_path):
    from httpx import RemoteProtocolError

    now = 1000.0
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: now)
    route = ("primary", "chat")
    scheduler.set_route_limit(*route, 12, overload=RouteOverload(2, window_seconds=7, cooldown_seconds=5))
    scheduler.set_capacity("shared", 2, ["primary"], account=True)
    first = JournalWriter(journal, "repo", "owner", "swarm")
    second = JournalWriter(journal, "repo", "owner", "swarm")
    with first.claim(), second.claim():
        scheduler.start_generation(first.id, 1)
        owner = scheduler.bind(first.id, 1, 1, 1200)
        assert scheduler.poll("sibling", owner, *route) == 0
        for _ in range(2):
            with pytest.raises(RemoteProtocolError):
                async with owner.slot(*route):
                    raise RemoteProtocolError("scripted connection closed before response")
        reopened = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: now)
        reopened.start_generation(second.id, 1)
        member = reopened.bind(second.id, 1, 1, 1200)
        [limit] = reopened.route_limits()
        assert limit["limit"] == 12 and limit["capacity"] == 1
        assert limit["overload"]["state"] == "cooling" and limit["overload"]["probe_after"] == 1005
        assert reopened.poll("probe", member, *route) == POLL_SECONDS
        assert reopened.waits_on_capacity("probe", member, *route)
        assert reopened.poll("other-model", member, "primary", "other") == 0
        reopened.finish("other-model", "completed")

        now = 1005
        assert reopened.poll("probe", member, *route) == POLL_SECONDS
        scheduler.finish("sibling", "completed")
        assert reopened.poll("probe", member, *route) == 0
        assert reopened.poll("next", member, *route) == POLL_SECONDS
        with pytest.raises(sqlite3.IntegrityError, match="waiting for an overload probe"):
            with journal.transaction(write=True) as db:
                db.execute("UPDATE swarm_slots SET state='active',started_at=? WHERE id='next'", (now,))
        reopened.finish("probe", "transport_failure")
        assert reopened.route_limits()[0]["overload"]["probe_after"] == 1010
        assert reopened.waits_on_capacity("next", member, *route)
        now = 1010
        assert reopened.poll("next", member, *route) == 0
        reopened.finish("next", "completed")
        [limit] = reopened.route_limits()
        assert limit["capacity"] == 12 and limit["overload"]["state"] == "ready"
        assert reopened.poll("recovered", member, *route) == 0


def test_overload_window_and_route_policy_reset(tmp_path):
    now = 1000.0
    scheduler = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: now)
    route = ("primary", "chat")
    scheduler.set_route_limit(*route, 8, overload=RouteOverload(2, window_seconds=3, cooldown_seconds=5))
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    owner = scheduler.bind(batch, 1, 1, 1200)
    assert scheduler.poll("first", owner, *route) == 0
    scheduler.finish("first", "transport_failure")
    now += 4
    assert scheduler.poll("second", owner, *route) == 0
    scheduler.finish("second", "transport_failure")
    [limit] = scheduler.route_limits()
    assert limit["overload"]["recent_failures"] == 1 and limit["overload"]["state"] == "ready"
    assert scheduler.poll("third", owner, *route) == 0
    scheduler.finish("third", "transport_failure")
    scheduler.set_route_limit(*route, 10)
    assert scheduler.route_limits()[0]["overload"]["state"] == "cooling"
    scheduler.set_route_limit(*route, 10, overload=RouteOverload(0))
    assert scheduler.route_limits() == [{"instance": "primary", "model": "chat", "limit": 10, "capacity": 10}]
    assert scheduler.poll("now-ready", owner, *route) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", [30, None, 0, float("inf")], ids=["advisory", "missing", "zero", "invalid"])
async def test_service_advisory_cools_only_the_attempted_route(tmp_path, delay):
    from llmcore.exceptions import ProviderError

    now = 1000.0
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: now)
    route = ("primary", "chat")
    scheduler.set_capacity("group", 1, ["primary", "alternate"], account=True)
    scheduler.set_route_limit(*route, 4)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    owner = scheduler.bind(batch, 1, 1, 1200)
    error = ProviderError("primary", "temporarily unavailable, rate limit unknown", status_code=503,
                          retry_after_seconds=delay)
    with pytest.raises(ProviderError) as caught:
        async with owner.slot(*route):
            raise error
    assert caught.value is error
    cooling = delay == 30
    assert owner.handles_retry_delay(error) == cooling
    restarted = RouteScheduler(journal, "repo", clock=lambda: now)
    [snapshot] = restarted.snapshot(batch, 1)
    assert snapshot["blocked_until"] == (1030 if cooling else 0)
    assert snapshot["capacity"] == 4 and snapshot["throttled"] == 0
    assert "blocked_until" not in restarted.capacities()[0]
    waiting = restarted.bind(batch, 1, 2, 1200)
    assert restarted.poll("waiting", waiting, *route) == (POLL_SECONDS if cooling else 0)
    if not cooling:
        return
    assert restarted.waits_on_capacity("waiting", waiting, *route)
    assert restarted.poll("peer", waiting, "alternate", "chat") == 0
    restarted.finish("peer", "completed")
    now = 1030
    assert not restarted.waits_on_capacity("waiting", waiting, *route)
    assert restarted.poll("waiting", waiting, *route) == 0


@pytest.mark.asyncio
async def test_cooling_waiters_observe_member_stop_without_waiting_out_the_cooldown(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000.0)
    route = ("primary", "chat")
    batch = uuid.uuid4().hex
    journal.append(workspace="repo", parent="owner", category="swarm", stream=batch, expected_tail=0,
                   command="open", kind="batch.opened",
                   body={"generation": 1, "member_control": 1, "items": ["first", "second"]})
    scheduler.start_generation(batch, 1, dispatch_control=True)
    first = scheduler.bind(batch, 1, 1, 2000)
    waiter = scheduler.bind(batch, 1, 2, 2000)
    assert scheduler.poll("busy", first, *route) == 0
    scheduler.finish("busy", "unavailable", 300)
    poll, read = scheduler.poll, scheduler.waits_on_capacity
    writes = []
    observed = threading.Event()
    reads = 0

    def track_poll(token, *args):
        writes.append(token)
        return poll(token, *args)

    def track_read(token, *args):
        nonlocal reads
        blocked = read(token, *args)
        if blocked:
            reads += 1
            if reads >= 3:
                observed.set()
        return blocked

    monkeypatch.setattr(scheduler, "poll", track_poll)
    monkeypatch.setattr(scheduler, "waits_on_capacity", track_read)

    async def wait_for_route():
        async with waiter.slot(*route):
            pytest.fail("stopped ticket dispatched")

    task = asyncio.create_task(wait_for_route())
    try:
        assert await asyncio.to_thread(observed.wait, 5)
        assert len(writes) == 1
        await asyncio.to_thread(request_member_stop, journal, "repo", batch, 2, 1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert waiter.ended_before_admission and len(writes) == 1
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def test_shared_capacity_queues_models_and_instances_in_arrival_order(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    expected = {"name": "account", "limit": 1, "instances": ["main", "second"], "active": 0, "queued": 0}
    assert scheduler.set_capacity("account", 1, ["second", "main"]) == expected
    assert scheduler.capacities() == [expected]
    with pytest.raises(ValueError, match="already belongs"):
        scheduler.set_capacity("another", 1, ["second"])
    assert scheduler.capacities() == [expected]
    batch = JournalWriter(journal, "repo", "parent", "swarm")
    other = JournalWriter(journal, "repo", "parent", "council")
    with batch.claim(), other.claim():
        scheduler.start_generation(batch.id, 1)
        scheduler.start_generation(other.id, 1)
        owner = scheduler.bind(batch.id, 1, 1, 2000)
        contender = scheduler.bind(other.id, 1, 1, 2000)
        assert scheduler.poll("first", owner, "main", "flash") == 0
        assert scheduler.poll("second", contender, "second", "new-model") > 0
        assert scheduler.poll("third", owner, "main", "pro") > 0
        assert scheduler.poll("independent", owner, "unmapped", "pro") == 0
        capacity = {**expected, "active": 1, "queued": 2}
        assert scheduler.capacities() == [capacity]
        flash = next(row for row in scheduler.snapshot(batch.id, 1) if row["model"] == "flash")
        assert flash["capacity"] == 3 and flash["shared_capacity"]["active"] == 1
        assert flash["shared_capacity"]["queued"] == 2
        assert RouteScheduler(journal, "somewhere-else").capacities() == []

        # An older scheduler would go straight from local route admission to this update.
        with pytest.raises(sqlite3.IntegrityError, match="Shared provider capacity is full"):
            with journal.transaction(write=True) as db:
                db.execute("UPDATE swarm_slots SET state='active' WHERE id='second'")

        scheduler.finish("first", "completed")
        assert scheduler.poll("third", owner, "main", "pro") > 0
        assert scheduler.poll("second", contender, "second", "new-model") == 0
        scheduler.finish("second", "completed")
        assert scheduler.poll("third", owner, "main", "pro") == 0
        assert scheduler.remove_capacity("account")
        assert scheduler.capacities() == []


def test_shared_capacity_changes_drain_live_calls_and_skips_a_cooling_model(tmp_path):
    journal = SessionJournal(tmp_path)
    now = 1000.0
    scheduler = RouteScheduler(journal, "repo", clock=lambda: now)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    owner = scheduler.bind(batch, 1, 1, 2000)
    assert scheduler.poll("first", owner, "main", "flash") == 0
    assert scheduler.poll("second", owner, "main", "pro") == 0
    assert scheduler.set_capacity("account", 1, ["main"])["active"] == 2
    assert scheduler.poll("third", owner, "main", "pro") > 0
    scheduler.finish("first", "throttled", 90)
    assert scheduler.poll("flash", owner, "main", "flash") == POLL_SECONDS
    with journal.transaction() as db:
        current = scheduler.live_turn_capacity(db, batch)
        assert current["state"] == "queued" and current["cooldown"] == 90
    assert scheduler.poll("third", owner, "main", "pro") > 0
    scheduler.finish("second", "completed")
    # Even a later healthy request can pass the older cooling model.
    scheduler.finish("third", "cancelled")
    assert scheduler.poll("fourth", owner, "main", "pro") == 0
    scheduler.finish("fourth", "completed")
    now = 1090
    restarted = RouteScheduler(SessionJournal(tmp_path), "repo", clock=lambda: now)
    assert restarted.capacities() == [
        {"name": "account", "limit": 1, "instances": ["main"], "active": 0, "queued": 1}
    ]
    assert restarted.poll("flash", owner, "main", "flash") == 0


def test_account_capacity_is_fifo_across_workspaces_and_fences_older_writers(tmp_path):
    journal = SessionJournal(tmp_path)
    first, second = (RouteScheduler(journal, name, clock=lambda: 1000) for name in ("repo-a", "repo-b"))
    first.set_capacity("team", 2, ["main"])
    group = second.set_capacity("team", 1, ["main", "alternate"], account=True)
    assert group == {"name": "team", "limit": 1, "instances": ["alternate", "main"],
                     "active": 0, "queued": 0, "scope": "account"}
    assert second.capacities() == [group] and first.capacities(account_only=True) == [group]
    a, b = (JournalWriter(journal, s.workspace, "parent", "swarm") for s in (first, second))
    with a.claim(), b.claim():
        first.start_generation(a.id, 1)
        second.start_generation(b.id, 1)
        left = first.bind(a.id, 1, 1, 2000)
        right = second.bind(b.id, 1, 1, 2000, shared_only=True)
        assert first.poll("holder", left, "main", "fast") == 0
        assert second.poll("older", right, "alternate", "pro") > 0
        assert first.poll("later", left, "main", "another") > 0
        assert first.poll("unrelated", left, "other", "model") == 0
        with pytest.raises(sqlite3.IntegrityError, match="Account provider capacity is full"):
            with journal.transaction(write=True) as db:
                db.execute("UPDATE swarm_slots SET state='active' WHERE id='older'")
        [route] = second.snapshot(b.id, 1)
        assert route["active"] == 0 and route["queued"] == 1
        assert route["account_capacity"] == {"name": "team", "limit": 1, "active": 1, "queued": 2}
        assert "shared_capacity" not in route
        with journal.transaction() as db:
            assert second.live_turn_capacity(db, b.id) == {
                "provider": "alternate", "model": "pro", "state": "queued", "seconds": 0,
                "cooldown": 0, "limit": 3, "active": 0, "queued": 1,
                "groups": [{"name": "team", "limit": 1, "active": 1, "queued": 2, "scope": "account"}],
            }
            assert first.live_turn_capacity(db, b.id) is None
        first.finish("holder", "completed")
        assert first.poll("later", left, "main", "another") > 0
        assert second.poll("older", right, "alternate", "pro") == 0
        second.finish("older", "completed")
        assert first.poll("later", left, "main", "another") == 0
        assert second.remove_capacity("team", account=True)
        assert first.capacities() == [{"name": "team", "limit": 2, "instances": ["main"], "active": 1, "queued": 0}]


def test_account_cooldown_survives_reopen_and_preserves_unrelated_workspace_capacity(tmp_path):
    journal = SessionJournal(tmp_path)
    now = 1000.0
    first, second = (RouteScheduler(journal, name, clock=lambda: now) for name in ("repo-a", "repo-b"))
    first.set_capacity("team", 2, ["primary", "alternate"], account=True)
    second.set_capacity("parallel", 1, ["alternate", "independent"])
    a, b = (JournalWriter(journal, s.workspace, "parent", "swarm") for s in (first, second))
    with a.claim(), b.claim():
        first.start_generation(a.id, 1)
        second.start_generation(b.id, 1)
        left, right = first.bind(a.id, 1, 1, 2000), second.bind(b.id, 1, 1, 2000)
        assert first.poll("throttled", left, "primary", "flash") == 0
        assert first.poll("in-flight", left, "primary", "pro") == 0
        assert second.poll("queued", right, "alternate", "another-model") > 0
        first.finish("throttled", "throttled", 50)

        reopened = RouteScheduler(SessionJournal(tmp_path), "repo-b", clock=lambda: now)
        [account] = reopened.capacities(account_only=True)
        assert account["blocked_until"] == 1050 and account["active"] == 1
        assert reopened.poll("queued", right, "alternate", "another-model") > 0
        with journal.transaction() as db:
            wait = reopened.live_turn_capacity(db, b.id)
            assert (wait["cooldown"], wait["cooldown_scope"]) == (50, "account")
        with pytest.raises(sqlite3.IntegrityError, match="Account provider is cooling down"):
            with journal.transaction(write=True) as db:
                db.execute("UPDATE swarm_slots SET state='active',started_at=? WHERE id='queued'", (now,))
        assert reopened.poll("independent", right, "independent", "fast") == 0
        reopened.finish("independent", "completed")
        first.finish("in-flight", "completed")
        too_short = reopened.bind(b.id, 1, 2, 1030)
        assert reopened.poll("too-short", too_short, "alternate", "another-model") is None
        with journal.transaction() as db:
            ticket = db.execute("SELECT state,started_at FROM swarm_slots WHERE id='too-short'").fetchone()
            assert tuple(ticket) == ("expired", None)

        now = 1050
        assert reopened.poll("queued", right, "alternate", "another-model") == 0
        reopened.finish("queued", "completed")
        assert reopened.remove_capacity("team", account=True)
        assert reopened.capacities(account_only=True) == []


def test_throttle_uses_the_account_bound_when_the_slot_was_admitted(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    scheduler.set_capacity("original", 2, ["main", "original-peer"], account=True)
    writer = JournalWriter(journal, "repo", "parent", "swarm")
    with writer.claim():
        scheduler.start_generation(writer.id, 1)
        member = scheduler.bind(writer.id, 1, 1, 2000)
        assert scheduler.poll("granted", member, "main", "model") == 0
        scheduler.set_capacity("original", 2, ["original-peer"], account=True)
        scheduler.set_capacity("different", 2, ["main", "different-peer"], account=True)
        scheduler.finish("granted", "throttled", 50)
        groups = {group["name"]: group for group in scheduler.capacities(account_only=True)}
        assert groups["original"]["blocked_until"] == 1050 and "blocked_until" not in groups["different"]
        assert scheduler.poll("unrelated", member, "different-peer", "model") == 0
        assert scheduler.poll("original-sibling", member, "original-peer", "other-model") > 0


@pytest.mark.parametrize("occupied", ("workspace", "account"))
def test_a_waiter_blocked_by_one_quota_can_be_passed_in_the_other(tmp_path, occupied):
    journal = SessionJournal(tmp_path)
    first, second = (RouteScheduler(journal, name, clock=lambda: 1000) for name in ("repo-a", "repo-b"))
    first.set_capacity("workspace", 1, ["overlap", "local-only"])
    first.set_capacity("account", 1, ["overlap", "account-only"], account=True)
    a, b = (JournalWriter(journal, s.workspace, "parent", "swarm") for s in (first, second))
    with a.claim(), b.claim():
        first.start_generation(a.id, 1)
        second.start_generation(b.id, 1)
        left, right = first.bind(a.id, 1, 1, 2000), second.bind(b.id, 1, 1, 2000)
        hold, owner, provider = (first, left, "local-only") if occupied == "workspace" else (second, right, "account-only")
        assert hold.poll("holder", owner, provider, "model") == 0
        assert first.poll("older", left, "overlap", "model") > 0
        other, other_owner, alias = (second, right, "account-only") if occupied == "workspace" else (first, left, "local-only")
        assert other.poll("later", other_owner, alias, "model") == 0
        hold.finish("holder", "completed")
        assert first.poll("older", left, "overlap", "model") > 0
        other.finish("later", "completed")
        assert first.poll("older", left, "overlap", "model") == 0


def test_group_only_schedule_releases_waiter_when_instance_leaves_group(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    batch = uuid.uuid4().hex
    scheduler.set_capacity("team", 1, ["a", "b"])
    scheduler.start_generation(batch, 1)
    turn = scheduler.bind(batch, 1, 1, 2000, shared_only=True)
    assert scheduler.poll("ungrouped", turn, "other", "model") == 0
    scheduler.finish("ungrouped", "completed")
    assert scheduler.snapshot(batch, 1) == []
    assert scheduler.poll("holder", turn, "a", "model") == 0
    assert scheduler.poll("waiting", turn, "b", "model") > 0
    scheduler.set_capacity("team", 1, ["a"])
    assert scheduler.poll("waiting", turn, "b", "model") == 0
    scheduler.finish("waiting", "completed")
    assert scheduler.capacities()[0]["queued"] == 0
    with journal.transaction() as db:
        assert db.execute("SELECT state FROM swarm_slots WHERE id='waiting'").fetchone()[0] == "released"


@pytest.mark.parametrize("track_dispatch", [False, True])
def test_shared_only_route_without_capacity_respects_swarm_controls(tmp_path, track_dispatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    batch = JournalWriter(journal, "repo", "parent", "swarm")
    journal.append(
        workspace="repo", parent="parent", category="swarm", stream=batch.id, expected_tail=0,
        command="1:open", kind="batch.opened",
        body={"generation": 1, "member_control": 1, "items": ["first", "second"]},
    )
    scheduler.start_generation(batch.id, 1, dispatch_control=True)
    set_dispatch_hold(journal, "repo", batch.id, 1, pause=True)
    waiting = scheduler.bind(batch.id, 1, 1, 2000, shared_only=True)
    waiting = replace(waiting, track_dispatch=track_dispatch)
    assert scheduler.poll("held", waiting, "ungrouped", "chat") > 0
    with journal.transaction() as db:
        assert queued_before_dispatch(db, "repo", batch.id, 1)

    set_dispatch_hold(journal, "repo", batch.id, 1, pause=False)
    stopped = replace(waiting, member=2)
    request_member_stop(journal, "repo", batch.id, 2, 1)
    with pytest.raises(StopBeforeDispatch):
        scheduler.poll("stopped", stopped, "ungrouped", "chat")

    assert scheduler.poll("held", waiting, "ungrouped", "chat") == 0
    with journal.transaction() as db:
        ticket = db.execute("SELECT state,started_at FROM swarm_slots WHERE id='held'").fetchone()
        assert tuple(ticket) == ("released", 1000 if track_dispatch else None)


@pytest.mark.parametrize("first_route", [None, "primary", "unmapped"])
@pytest.mark.parametrize("release", ["takeover", "cancelled"])
def test_recorded_wait_proof_accounts_for_earlier_dispatch_on_any_route(tmp_path, first_route, release):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    scheduler.set_capacity("team", 1, ["primary", "secondary"], account=True)
    turn, peer = (JournalWriter(journal, "repo", "parent", "coding") for _ in range(2))
    with turn.claim(), peer.claim():
        scheduler.start_generation(turn.id, 2)
        scheduler.start_generation(peer.id, 1)
        attempt = replace(scheduler.bind(turn.id, 2, 1, 2000, shared_only=True), track_dispatch=True)
        if first_route:
            assert scheduler.poll("first", attempt, first_route, "model") == 0
            scheduler.finish("first", "failed")
        occupant = scheduler.bind(peer.id, 1, 1, 2000, shared_only=True)
        assert scheduler.poll("peer", occupant, "primary", "model") == 0
        assert scheduler.poll("waiting", attempt, "secondary", "other-model") > 0
        if release == "cancelled":
            scheduler.finish("waiting", "cancelled")
        else:
            scheduler.start_generation(turn.id, 2, recover_existing=True)
        with journal.transaction() as db:
            assert not queued_before_dispatch(db, "repo", turn.id, 1)
            assert queued_before_dispatch(db, "repo", turn.id, 2) == (first_route is None)


def test_takeover_retires_only_abandoned_tickets_in_the_recovered_batch(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    abandoned = JournalWriter(journal, "repo", "parent", "swarm")
    live = JournalWriter(journal, "repo", "parent", "swarm")
    with abandoned.claim(), live.claim():
        scheduler.start_generation(abandoned.id, 3)
        scheduler.start_generation(live.id, 2)
        previous = scheduler.bind(abandoned.id, 3, 1, 5000)
        live_member = scheduler.bind(live.id, 2, 1, 5000)
        assert scheduler.poll("abandoned-active", previous, "p", "m") == 0
        assert scheduler.poll("live", live_member, "p", "m") == 0
        assert scheduler.poll("complete", previous, "p", "m") == 0
        scheduler.finish("complete", "completed")
        assert scheduler.poll("also-active", previous, "p", "m") == 0
        assert scheduler.poll("abandoned-queued", previous, "p", "m") > 0

    with abandoned.claim(), live.claim():
        scheduler.start_generation(abandoned.id, 3, recover_existing=True)
        assert scheduler.poll("replacement", previous, "p", "m") == 0
        assert scheduler.snapshot(live.id, 2)[0]["active"] == 1
        report = scheduler.snapshot(abandoned.id, 3)[0]
        assert (report["active"], report["queued"]) == (1, 0)
        with journal.transaction() as db:
            states = dict(db.execute("SELECT id,state FROM swarm_slots WHERE batch=?", (abandoned.id,)))
        assert states == {
            "replacement": "active", "complete": "completed", "abandoned-active": "abandoned",
            "also-active": "abandoned", "abandoned-queued": "abandoned",
        }


def hold_slots(path, batch, ready):
    journal = SessionJournal(path)
    with JournalWriter(journal, "repo", "parent", "swarm", batch).claim():
        scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
        scheduler.start_generation(batch, 1)
        owner = scheduler.bind(batch, 1, 1, 3000)
        for i in range(3):
            assert scheduler.poll(str(i), owner, "p", "m") == 0
        assert scheduler.poll("waiting", owner, "p", "m") > 0
        ready.set()
        signal.pause()


@pytest.mark.parametrize("share_account", [False, True], ids=["same-route", "cross-workspace-account"])
async def test_dead_host_slots_reclaimed_by_competing_batch(tmp_path, share_account):
    ctx = mp.get_context("spawn")
    dead = uuid.uuid4().hex
    ready = ctx.Event()
    journal = SessionJournal(tmp_path)
    holder = RouteScheduler(journal, "repo", clock=lambda: 1000, wait_batch_size=4)
    scheduler = RouteScheduler(journal, "another-repo", clock=lambda: 1000, wait_batch_size=4) if share_account else holder
    provider, model = ("alias", "other-model") if share_account else ("p", "m")
    if share_account:
        scheduler.set_capacity("account", 3, ["p", "alias"], account=True)
    process = ctx.Process(target=hold_slots, args=(tmp_path, dead, ready))
    process.start()
    try:
        # Spawning a fresh test interpreter can take more than 15 seconds under load.
        assert await asyncio.to_thread(ready.wait, 45), f"No slot-holder readiness signal (child exit code {process.exitcode})"
        live = JournalWriter(journal, scheduler.workspace, "other", "swarm")
        with live.claim():
            scheduler.start_generation(live.id, 1)
            owner = scheduler.bind(live.id, 1, 1, 3000, shared_only=share_account)
            assert scheduler.poll("fresh", owner, provider, model) > 0
            peer = scheduler.bind(live.id, 1, 2, 3000, shared_only=share_account)
            assert scheduler.poll("peer", peer, provider, model) > 0

            async def waiting():
                return await asyncio.gather(
                    scheduler.check_capacity_wait("fresh", owner, provider, model),
                    scheduler.check_capacity_wait("peer", peer, provider, model),
                )

            assert await waiting() == [True, True]
            assert holder.snapshot(dead, 1)[0]["active"] == 3
            process.kill()
            process.join(8)
            assert not process.is_alive()
            # A queued predecessor still blocks the peer on the alias route.
            assert await waiting() == [False, share_account]
            scheduler.poll("fresh", owner, provider, model)  # clears the four dead tickets
            assert scheduler.poll("fresh", owner, provider, model) == 0
            assert holder.snapshot(dead, 1)[0]["abandoned"] == 4
    finally:
        if process.is_alive():
            process.kill()
        process.join(8)


async def test_cancellation_and_deadline_retire_waiters(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    batch = uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    member = scheduler.bind(batch, 1, 1, 2000)
    assert scheduler.poll("blocked", member, "p", "m") == 0
    scheduler.finish("blocked", "throttled", 500)
    short = scheduler.bind(batch, 1, 2, 1002)

    def unexpected_expiry_write(*args, **kwargs):
        pytest.fail("A cooldown expiry should already be committed by the admission writer")

    monkeypatch.setattr(scheduler, "expire_before_dispatch", unexpected_expiry_write)
    with pytest.raises(ScheduleDeadline):
        async with short.slot("p", "m"):
            pytest.fail("Provider runs past the generation deadline")
    assert short.ended_before_admission

    async def wait():
        async with member.slot("p", "m"):
            pytest.fail("Cancelled contender made it to the provider")

    task = asyncio.create_task(wait())
    async with asyncio.timeout(2):
        while scheduler.snapshot(batch, 1)[0]["queued"] != 1:
            await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with journal.transaction() as db:
        assert [r[0] for r in db.execute("SELECT state FROM swarm_slots ORDER BY seq")] == [
            "throttled",
            "expired",
            "cancelled",
        ]


async def test_cancellation_at_expiry_delivery_keeps_the_exact_unsent_proof(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    batch, turn = uuid.uuid4().hex, uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    assert scheduler.poll("throttled", scheduler.bind(batch, 1, 1, 2000), "p", "m") == 0
    scheduler.finish("throttled", "throttled", 50)
    owner = scheduler.bind(batch, 1, 2, 1005).for_request(turn, 5)
    admit = scheduler.admit

    async def cancel_after_expiry(*args):
        assert await admit(*args) is None
        raise asyncio.CancelledError

    monkeypatch.setattr(scheduler, "admit", cancel_after_expiry)
    with pytest.raises(asyncio.CancelledError):
        async with owner.slot("p", "m"):
            pytest.fail("An expired request entered the provider")
    assert owner.ended_before_admission
    with journal.transaction() as db:
        assert worker_request_waited_without_dispatch(db, "repo", batch, 1, 2, turn, 5)
        ticket = db.execute("SELECT state,started_at FROM swarm_slots WHERE member=2").fetchone()
        assert tuple(ticket) == ("expired", None)


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("already_dispatched", [False, True])
async def test_deadline_after_route_grant_proves_only_the_expired_dispatch_is_unsent(
    tmp_path, monkeypatch, batch_size, already_dispatched,
):
    now = 1000
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: now, admission_batch_size=batch_size)
    batch, turn = uuid.uuid4().hex, uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    member = scheduler.bind(batch, 1, 1, 1001).for_request(turn, 5)
    if already_dispatched:
        assert scheduler.poll("prior-send", member, "fallback", "model") == 0
        scheduler.finish("prior-send", "failed")

    admit = scheduler.admit

    async def commit_at_deadline(*args):
        nonlocal now
        result = await admit(*args)
        assert result == 0
        now = member.deadline
        return result

    monkeypatch.setattr(scheduler, "admit", commit_at_deadline)
    with pytest.raises(ScheduleDeadline):
        async with member.slot("p", "m"):
            pytest.fail("A committed slot reached the provider after the deadline")

    assert member.ended_before_admission
    successor = RouteScheduler(journal, "repo")
    successor.start_generation(batch, 2)
    with journal.transaction() as db:
        expired = db.execute("SELECT state,started_at,ended_at FROM swarm_slots WHERE provider='p'").fetchone()
        assert tuple(expired) == ("expired_before_dispatch", 1000, 1001)
        assert queued_before_dispatch(db, "repo", batch, 1) is not already_dispatched
        assert queued_requests_before_dispatch_in(db, "repo", batch, {5: 1}) == ({5} if not already_dispatched else set())
        assert worker_request_waited_without_dispatch(db, "repo", batch, 1, 1, turn, 5) is not already_dispatched


async def test_deadline_before_route_enqueue_records_exact_unsent_request(tmp_path):
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: 1000)
    batch, turn = uuid.uuid4().hex, uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    member = scheduler.bind(batch, 1, 1, 1000, shared_only=True).for_request(turn, 5)
    with pytest.raises(ScheduleDeadline):
        async with member.slot("p", "m"):
            pytest.fail("An already expired provider request was sent")
    assert member.ended_before_admission
    with journal.transaction() as db:
        expired = db.execute("SELECT state,started_at,ended_at FROM swarm_slots").fetchone()
        assert tuple(expired) == ("expired", None, 1000)
        assert worker_request_waited_without_dispatch(db, "repo", batch, 1, 1, turn, 5)
        assert not worker_request_waited_without_dispatch(db, "repo", batch, 1, 1, turn, 6)


@pytest.mark.parametrize("batch_size", [1, 4], ids=["single", "grouped"])
async def test_deadline_during_admission_does_not_reserve_the_next_members_slot(tmp_path, batch_size):
    now = 1000
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: now, admission_batch_size=batch_size)
    batch, turn = uuid.uuid4().hex, uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    scheduler.set_route_limit("p", "m", 1)
    with journal.transaction(write=True) as db:
        db.execute("CREATE TABLE fixture_grants(member INTEGER)")

    def check_deadline(db):
        nonlocal now
        db.execute("INSERT INTO fixture_grants VALUES (1)")
        now = 1001

    first = scheduler.bind(batch, 1, 1, 1001, check_admission=check_deadline).for_request(turn, 5)
    second = scheduler.bind(batch, 1, 2, 1010)
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def delay_writer():
        loop.call_soon_threadsafe(started.set)
        assert release.wait(15)

    blocker = asyncio.create_task(journal.run_write(delay_writer))
    await asyncio.wait_for(started.wait(), 15)
    pending = [asyncio.create_task(scheduler.admit(token, owner, "p", "m"))
               for token, owner in (("expired", first), ("next", second))]
    try:
        await asyncio.sleep(0)
    finally:
        release.set()
    await blocker
    expired, admitted = await asyncio.gather(*pending, return_exceptions=True)
    assert isinstance(expired, ScheduleDeadline) and admitted == 0
    with journal.transaction() as db:
        assert [tuple(row) for row in db.execute("SELECT id,state,started_at FROM swarm_slots ORDER BY seq")] == [
            ("expired", "expired", None), ("next", "active", 1001),
        ]
        assert worker_request_waited_without_dispatch(db, "repo", batch, 1, 1, turn, 5)
        assert db.execute("SELECT count(*) FROM fixture_grants").fetchone()[0] == 0


async def test_deferred_deadline_release_keeps_the_pre_dispatch_proof(tmp_path, monkeypatch):
    now = 1000
    journal = SessionJournal(tmp_path)
    scheduler = RouteScheduler(journal, "repo", clock=lambda: now)
    batch, turn = uuid.uuid4().hex, uuid.uuid4().hex
    scheduler.start_generation(batch, 1)
    member = scheduler.bind(batch, 1, 1, 1001).for_request(turn, 5)
    admit = scheduler.admit
    expire = scheduler.expire_before_dispatch
    busy = True

    async def commit_at_deadline(*args):
        nonlocal now
        result = await admit(*args)
        assert result == 0
        now = member.deadline
        return result

    def release(*args, **kwargs):
        if busy:
            error = sqlite3.OperationalError("fixture journal is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return expire(*args, **kwargs)

    monkeypatch.setattr(scheduler, "admit", commit_at_deadline)
    monkeypatch.setattr(scheduler, "expire_before_dispatch", release)
    with pytest.raises(ScheduleDeadline):
        async with member.slot("p", "m"):
            pytest.fail("Provider entered after its deadline")
    with journal.transaction() as db:
        assert not worker_request_waited_without_dispatch(db, "repo", batch, 1, 1, turn, 5)

    busy = False
    async with asyncio.timeout(3):
        while True:
            with journal.transaction() as db:
                if worker_request_waited_without_dispatch(db, "repo", batch, 1, 1, turn, 5):
                    break
            await asyncio.sleep(0.02)


async def test_durable_stop_beats_an_eligible_route_slot_before_monitor_observes_it(tmp_path):
    from wairu.sessions.swarm_control import MEMBER_STOP, request_member_stop
    from wairu.sessions.swarm_receipts import SwarmReceipts

    journal = SessionJournal(tmp_path)
    batch = SwarmReceipts(journal, "repo", "parent")
    route = RouteScheduler(journal, "repo", clock=lambda: 1000)
    with batch.claim():
        await batch.record(
            "open",
            "batch.opened",
            {
                "version": 1,
                "items": ["alpha", "beta"],
                "member_control": 1,
                "session_id": "parent",
                "description": "review",
            },
        )
        route.start_generation(batch.id, 1)
        active = route.bind(batch.id, 1, 1, 2000)
        waiting = route.bind(batch.id, 1, 2, 2000)
        for n in range(3):
            assert route.poll(str(n), active, "p", "m") == 0

        async def send():
            async with waiting.slot("p", "m"):
                pytest.fail("Dispatched a worker after its accepted stop")

        task = asyncio.create_task(send())
        async with asyncio.timeout(3):
            while not route.snapshot(batch.id, 1)[0]["queued"]:
                await asyncio.sleep(0.01)
        request_member_stop(journal, "repo", batch.id, 2)
        route.finish("0", "completed")
        with pytest.raises(asyncio.CancelledError) as stopped:
            await task
        assert stopped.value.args == (MEMBER_STOP,)
        with journal.transaction() as db:
            ticket = db.execute(
                "SELECT state,started_at FROM swarm_slots WHERE member=2"
            ).fetchone()
        assert tuple(ticket) == ("cancelled", None)
