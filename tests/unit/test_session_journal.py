"""Cross-process tail fencing, duplicate admission and read-only inspection."""

import asyncio
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import pytest

from wairu.sessions import journal as journal_module
from wairu.sessions.journal import JournalConflict, JournalWriter, SessionJournal, default_journal


def append(journal, **updates):
    fields = {
        "stream": "batch",
        "workspace": "repo",
        "parent": "parent",
        "category": "swarm",
        "expected_tail": 0,
        "command": "submit",
        "kind": "opened",
        "body": {"items": ["a", "b"]},
    }
    return journal.append(**(fields | updates))


@pytest.mark.asyncio
async def test_grouped_swarm_starts_publish_ordered_durable_receipts(tmp_path, monkeypatch):
    from wairu.sessions.swarm_receipts import SwarmReceipts

    journal = SessionJournal(tmp_path)
    observed = []

    def on_receipt(batch, kind, event, sequence):
        with journal.transaction() as db:
            assert db.execute("SELECT 1 FROM events WHERE stream=? AND seq=?", (batch, sequence)).fetchone()
        observed.append((kind, sequence, event.copy()))

    receipt = SwarmReceipts(journal, "repo", "parent", on_receipt=on_receipt)
    groups = []
    commit = receipt._commit_member_starts

    def measured(events, tail):
        groups.append(len(events))
        return commit(events, tail)

    monkeypatch.setattr(receipt, "_commit_member_starts", measured)
    async with receipt._lock:
        tasks = [asyncio.create_task(receipt.member_event(i, None, stream_origin=1, deadline=100 + i,
                                                          start_batch_size=3)) for i in range(1, 8)]
        await asyncio.sleep(0)
        tasks[3].cancel()
        await asyncio.sleep(0)
        assert not observed and not journal.path.exists()
    results = await asyncio.gather(*tasks, return_exceptions=True)

    assert isinstance(results[3], asyncio.CancelledError)
    assert results[:3] + results[4:] == [None] * 6
    assert groups == [3, 3]
    durable = journal.events("repo", "swarm", receipt.id)
    assert [(row["kind"], row["seq"], row["body"]) for row in durable] == observed
    assert [row["body"]["ordinal"] for row in durable] == [1, 2, 3, 5, 6, 7]
    assert all(row["body"]["deadline"] == 100 + row["body"]["ordinal"] for row in durable)
    assert receipt.tail == 6

    # Replaying an older start returns its own sequence and leaves the tail current.
    await receipt.member_event(1, None, stream_origin=1, deadline=101, start_batch_size=3)
    assert observed[-1][1] == 1 and receipt.tail == 6


@pytest.mark.asyncio
async def test_grouped_swarm_start_conflict_rolls_back_the_batch(tmp_path):
    from wairu.sessions.swarm_receipts import SwarmReceipts

    journal = SessionJournal(tmp_path)
    receipt = SwarmReceipts(journal, "repo", "parent")
    await receipt.member_event(2, None, stream_origin=1, deadline=102)
    async with receipt._lock:
        tasks = [asyncio.create_task(receipt.member_event(i, None, deadline=110 + i, start_batch_size=3))
                 for i in range(1, 4)]
        await asyncio.sleep(0)
    results = await asyncio.gather(*tasks, return_exceptions=True)

    assert all(isinstance(result, JournalConflict) for result in results)
    [original] = journal.events("repo", "swarm", receipt.id)
    assert original["body"]["ordinal"] == 2 and receipt.tail == original["seq"] == 1
    await receipt.member_event(3, None, deadline=113, start_batch_size=3)
    assert receipt.tail == 2


@pytest.mark.asyncio
async def test_cancelled_swarm_start_drains_an_inflight_group(tmp_path, monkeypatch):
    from wairu.sessions.swarm_receipts import SwarmReceipts

    journal = SessionJournal(tmp_path)
    receipt = SwarmReceipts(journal, "repo", "parent")
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    commit = receipt._commit_member_starts

    def hold(events, tail):
        assert len(events) == 2
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(15)
        return commit(events, tail)

    monkeypatch.setattr(receipt, "_commit_member_starts", hold)
    async with receipt._lock:
        leader = asyncio.create_task(receipt.member_event(1, None, start_batch_size=2))
        follower = asyncio.create_task(receipt.member_event(2, None, start_batch_size=2))
        await asyncio.sleep(0)
    try:
        await asyncio.wait_for(entered.wait(), 10)
        leader.cancel()
        await asyncio.sleep(0)
        assert not leader.done() and not follower.done() and receipt.tail == 0
    finally:
        release.set()
        outcomes = await asyncio.gather(leader, follower, return_exceptions=True)
    assert isinstance(outcomes[0], asyncio.CancelledError) and outcomes[1] is None
    assert receipt.tail == 2
    assert [row["body"]["ordinal"] for row in journal.events("repo", "swarm", receipt.id)] == [1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("database_error", [False, True])
async def test_grouped_appends_preserve_fences_and_durable_tails(tmp_path, monkeypatch, database_error):
    journal = SessionJournal(tmp_path)
    await journal.run_write(append, journal)
    with journal.transaction(write=True) as db:
        db.execute("CREATE TABLE fence_checks (member INTEGER)")
    writers = [JournalWriter(journal, "repo", "parent", "coding") for _ in range(3)]
    entered, submitted = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    acting_member = ContextVar("append_member")
    batches = []
    submitted_count = 0
    real_submit = journal_module._AppendBatch.submit
    real_commit = journal_module._AppendBatch._commit

    async def track_submit(batch, write):
        nonlocal submitted_count
        submitted_count += 1
        if submitted_count == len(writers) + 1:
            submitted.set()
        return await real_submit(batch, write)

    def track_commit(batch, events):
        batches.append(len(events))
        return real_commit(batch, events)

    def hold_writer():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)

    async def record(member):
        acting_member.set(member)

        def fence(db):
            assert acting_member.get() == member
            db.execute("INSERT INTO fence_checks VALUES (?)", (member,))
            if member == 1:
                if database_error:
                    db.execute("INSERT INTO nonexistent_table VALUES (1)")
                raise JournalConflict("Fixture rejects this append")

        return await writers[member].record("checkpoint", "attempt.started", {"member": member}, before_insert=fence)

    def save_completion(db):
        db.execute("INSERT INTO fence_checks VALUES (?)", (len(writers),))

    monkeypatch.setattr(journal_module._AppendBatch, "submit", track_submit)
    monkeypatch.setattr(journal_module._AppendBatch, "_commit", track_commit)
    blocker = asyncio.create_task(journal.run_write(hold_writer))
    await asyncio.wait_for(entered.wait(), 5)
    with journal.batch_appends(4):
        tasks = [asyncio.create_task(record(i)) for i in range(len(writers))]
        tasks.append(asyncio.create_task(journal.commit_receipt(save_completion)))
        try:
            await asyncio.wait_for(submitted.wait(), 5)
            assert not journal.streams("repo", "coding")
            if not database_error:
                tasks[2].cancel()
        finally:
            release.set()
        result = await asyncio.gather(*tasks, return_exceptions=True)
    await blocker
    assert batches == [4]
    with journal.transaction() as db:
        checked = [row[0] for row in db.execute("SELECT member FROM fence_checks ORDER BY rowid")]
    if database_error:
        assert all(isinstance(outcome, sqlite3.OperationalError) for outcome in result)
        assert checked == [] and not journal.streams("repo", "coding")
        assert [writer.tail for writer in writers] == [0, 0, 0]
    else:
        assert result[0] == 1 and isinstance(result[1], JournalConflict)
        assert isinstance(result[2], asyncio.CancelledError)
        assert result[3] is None
        assert sorted(checked) == [0, 2, 3]
        assert [writer.tail for writer in writers] == [1, 0, 1]
        assert await writers[2].record("checkpoint", "attempt.started", {"member": 2}) == 1


@pytest.mark.asyncio
async def test_grouped_appends_include_receipts_queued_during_writer_acquisition(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    writers = [JournalWriter(journal, "repo", "parent", "coding") for _ in range(3)]
    with journal.transaction(write=True) as db:
        db.execute("CREATE TABLE completed_workers (ordinal INTEGER)")

    loop = asyncio.get_running_loop()
    acquiring, all_submitted = asyncio.Event(), asyncio.Event()
    commits = []
    submitted = 0
    active_writes = journal.write_receipts
    submit = journal_module._AppendBatch.submit

    @contextmanager
    def observe_commit(**kwargs):
        loop.call_soon_threadsafe(acquiring.set)
        with active_writes(**kwargs) as db:
            yield db
        with journal.transaction() as reader:
            events = reader.execute("SELECT stream FROM events ORDER BY rowid").fetchall()
            completions = reader.execute("SELECT ordinal FROM completed_workers").fetchall()
        commits.append(([row["stream"] for row in events], [row["ordinal"] for row in completions]))

    async def track_submit(batch, write):
        nonlocal submitted
        submitted += 1
        if submitted == len(writers) + 1:
            all_submitted.set()
        return await submit(batch, write)

    def save_completion(db):
        db.execute("INSERT INTO completed_workers VALUES (1)")

    monkeypatch.setattr(journal, "write_receipts", observe_commit)
    monkeypatch.setattr(journal_module._AppendBatch, "submit", track_submit)
    with closing(sqlite3.connect(journal.path, timeout=0, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        with journal.batch_appends(2):
            first = asyncio.create_task(writers[0].record("start", "attempt.started", {}))
            followers = []
            try:
                await asyncio.wait_for(acquiring.wait(), 5)
                followers = [
                    asyncio.create_task(journal.commit_receipt(save_completion)),
                    *(asyncio.create_task(writer.record("start", "attempt.started", {})) for writer in writers[1:]),
                ]
                await asyncio.wait_for(all_submitted.wait(), 5)
                assert not commits and all(not task.done() for task in [first, *followers])
            finally:
                other.rollback()
                await asyncio.gather(first, *followers)

    assert commits == [([writers[0].id], [1]), ([writer.id for writer in writers], [1])]
    assert [writer.tail for writer in writers] == [1, 1, 1]


@pytest.mark.asyncio
async def test_retained_wal_keeps_an_idle_connection_without_pinning_a_snapshot(tmp_path):
    journal = SessionJournal(tmp_path)
    wal = journal.path.with_name(journal.path.name + "-wal")
    async with journal.retain_wal():
        assert not journal.path.exists()
        await journal.run_write(append, journal)
        assert wal.is_file() and wal.stat().st_size > 0
        with journal.transaction() as reader:
            assert reader.execute("SELECT tail FROM streams WHERE id='batch'").fetchone()[0] == 1

    assert not wal.exists()
    async with journal.retain_wal(enabled=False):
        await journal.run_write(append, journal, expected_tail=1, command="closed-scope")
        assert not wal.exists()

    async with journal.retain_wal():
        await journal.run_write(append, journal, expected_tail=2, command="open-scope")
        assert wal.stat().st_size > 0
        with closing(sqlite3.connect(journal.path, timeout=0, isolation_level=None)) as other:
            assert other.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (0, 0, 0)
            assert other.execute("SELECT tail FROM streams WHERE id='batch'").fetchone() == (3,)
        assert wal.exists()
        await journal.run_write(append, journal, expected_tail=3, command="after-checkpoint")

    assert not wal.exists()
    assert len(journal.events("repo", "swarm", "batch")) == 4


@pytest.mark.asyncio
async def test_retained_append_connection_is_reused_and_closed_after_a_rejected_write(tmp_path):
    journal = SessionJournal(tmp_path)
    same_file = SessionJournal(tmp_path)
    connections = []

    def inspect(db):
        assert db.in_transaction
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 2
        connections.append(db)

    def reject(db):
        inspect(db)
        raise JournalConflict("fixture rejected this append")

    async with journal.retain_wal():
        assert await journal.run_write(append, journal, before_insert=inspect) == 1
        assert await same_file.run_write(append, same_file, command="next", expected_tail=1, before_insert=inspect) == 2
        assert connections[0] is connections[1]
        with pytest.raises(JournalConflict, match="fixture rejected"):
            await journal.run_write(append, journal, stream="rejected", before_insert=reject)
        assert connections[2] is connections[0]
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connections[0].execute("SELECT 1")
        assert await journal.run_write(append, journal, command="after", expected_tail=2, before_insert=inspect) == 3
        assert connections[3] is not connections[0]
        assert [stream["id"] for stream in journal.streams("repo", "swarm")] == ["batch"]
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connections[3].execute("SELECT 1")


@pytest.mark.asyncio
async def test_wal_opt_out_uses_an_independent_writer_inside_a_retained_scope(tmp_path):
    journal = SessionJournal(tmp_path)
    same_file = SessionJournal(tmp_path)
    async with journal.retain_wal():
        with journal.write_receipts() as original:
            pass
        async with same_file.retain_wal(enabled=False):
            with same_file.write_receipts() as opted_out:
                assert opted_out is not original
        with same_file.write_receipts() as restored:
            assert restored is original


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_retains", [False, True])
async def test_nested_turn_inherits_the_parent_journal_writer_policy(tmp_path, parent_retains):
    from wairu.sessions.coding_receipts import CodingReceipts

    journal = SessionJournal(tmp_path)
    receipts = CodingReceipts(journal, "repo", parent="owner")
    async with journal.retain_wal(enabled=parent_retains):
        with journal.write_receipts() as parent_writer:
            pass
        async with receipts.coordinate_interactive(keep_wal=None):
            with journal.write_receipts(timeout=5, reuse_with_timeout=True) as nested_writer:
                assert (nested_writer is parent_writer) is parent_retains
                assert nested_writer.execute("PRAGMA synchronous").fetchone()[0] == 2


def test_sync_retention_spans_async_phases_and_reuses_the_idle_connection(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    wal = journal.path.with_name(journal.path.name + "-wal")
    opened = []
    connect = journal._idle_wal_connection

    def count_connections():
        connection = connect()
        if connection is not None:
            opened.append(connection)
        return connection

    async def run_turn():
        async with journal.retain_wal():
            await journal.run_write(append, journal, expected_tail=1, command="run-turn")
        assert wal.is_file()

    monkeypatch.setattr(journal, "_idle_wal_connection", count_connections)
    with journal.retain_wal_sync():
        assert not journal.path.exists()
        asyncio.run(journal.run_write(append, journal))
        assert wal.stat().st_size > 0
        asyncio.run(run_turn())
        assert len(opened) == 1
        assert [event["seq"] for event in journal.events("repo", "swarm", "batch")] == [1, 2]

    assert not wal.exists()


@pytest.mark.asyncio
async def test_cancelled_wal_open_closes_its_idle_connection(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    await journal.run_write(append, journal)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    original = journal._idle_wal_connection
    opened = []

    def pause_open():
        opened.append(original())
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            raise AssertionError("fixture never released WAL open")
        return opened[0]

    async def retain():
        async with journal.retain_wal():
            pytest.fail("cancelled caller entered the scope")

    monkeypatch.setattr(journal, "_idle_wal_connection", pause_open)
    task = asyncio.create_task(retain())
    try:
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        opened[0].execute("SELECT 1")


def test_retired_wal_releases_its_lock_and_closes_idle_handle_after_a_writer_error():
    closing_writer = threading.Event()
    release = threading.Event()
    closed_idle = []
    idle = SimpleNamespace(close=lambda: closed_idle.append(True))
    retention = journal_module._RetainedWal(lambda: idle)
    retention.ensure_open()

    def close_writer():
        closing_writer.set()
        assert release.wait(10)
        raise sqlite3.OperationalError("fixture close failure")

    assert retention.keep_writer((1, 2), SimpleNamespace(close=close_writer))
    with ThreadPoolExecutor(max_workers=2) as pool:
        closing = pool.submit(retention.close)
        try:
            assert closing_writer.wait(5)
            assert pool.submit(retention.take_writer, (1, 2)).result(timeout=5) is None
            assert pool.submit(retention.keep_writer, (1, 2), object()).result(timeout=5) is False
        finally:
            release.set()
        with pytest.raises(sqlite3.OperationalError, match="fixture close failure"):
            closing.result(timeout=5)
    retention.close()
    assert closed_idle == [True]


@pytest.mark.parametrize("batch_size", [1, 4])
def test_committed_event_recovers_after_process_exit_with_retained_wal(tmp_path, batch_size):
    batch = "a" * 32
    peer = "b" * 32
    script = """
import asyncio, os, sys
from pathlib import Path
from wairu.sessions.journal import JournalWriter, SessionJournal

async def main():
    journal = SessionJournal(Path(sys.argv[1]))
    stream = JournalWriter(journal, "repo", "parent", "swarm", sys.argv[2])
    peer = JournalWriter(journal, "repo", "parent", "coding", sys.argv[3])
    async with journal.retain_wal():
        await stream.record("open", "batch.opened", {})
        assert journal.path.with_name(journal.path.name + "-wal").stat().st_size > 0

        def save_completion(db):
            db.execute("CREATE TABLE completed_workers (batch TEXT, ordinal INTEGER)")
            db.execute("INSERT INTO completed_workers VALUES (?, 1)", (stream.id,))

        with journal.batch_appends(int(sys.argv[4])):
            await asyncio.gather(
                stream.record("sent", "request.started", {"dispatch": 1}),
                peer.record("open", "turn.opened", {"dispatch": 1}),
                journal.commit_receipt(save_completion),
            )
            os._exit(71)

asyncio.run(main())
"""
    run = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path), batch, peer, str(batch_size)],
        timeout=20, capture_output=True,
    )
    assert run.returncode == 71, run.stderr

    journal = SessionJournal(tmp_path)
    events = journal.events("repo", "swarm", batch)
    assert [(row["seq"], row["kind"]) for row in events] == [(1, "batch.opened"), (2, "request.started")]
    [peer_event] = journal.events("repo", "coding", peer)
    assert (peer_event["seq"], peer_event["kind"]) == (1, "turn.opened")
    with journal.transaction() as db:
        assert [tuple(row) for row in db.execute("SELECT * FROM completed_workers")] == [(batch, 1)]
    settled = append(journal, stream=batch, expected_tail=2, command="settled", kind="request.settled", body={"dispatch": 1})
    assert settled == 3
    with journal.transaction() as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def lock_holder(directory, seconds, ready, done):
    """A separate process holding an established WRITE lock, then releasing it."""
    db = sqlite3.connect(str(SessionJournal(directory).path), isolation_level=None, timeout=0)
    try:
        db.execute("BEGIN IMMEDIATE")
    finally:
        ready.set()
    time.sleep(seconds)
    db.close()
    done.set()


def bootstrap(directory, ordinal, ready, start, results):
    journal = SessionJournal(directory)
    ready.put(ordinal)
    start.wait(10)
    try:
        append(journal, stream=f"stream-{ordinal}", command=str(ordinal), body={"ordinal": ordinal})
    except sqlite3.OperationalError:
        results.put("busy")
    else:
        results.put("committed")


def contender(directory, ordinal, ready, start, results):
    journal = SessionJournal(directory)
    ready.put(ordinal)
    start.wait(10)
    try:
        append(
            journal, expected_tail=1, command=str(ordinal), kind="claim", body={"ordinal": ordinal}
        )
    except JournalConflict:
        results.put("conflict")
    else:
        results.put("committed")


def test_default_journal_isolates_data_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "trial data"))
    isolated = default_journal()
    assert isolated.path == tmp_path / "trial data" / "wairu" / "journal" / "sessions.sqlite3"
    assert append(isolated) == 1
    assert not home.exists()
    monkeypatch.setenv("XDG_DATA_HOME", "relative/data")
    assert default_journal().path == home / ".local" / "share" / "wairu" / "journal" / "sessions.sqlite3"
    monkeypatch.delenv("XDG_DATA_HOME")
    assert default_journal().path == home / ".local" / "share" / "wairu" / "journal" / "sessions.sqlite3"


def test_first_reader_is_inert_and_duplicate_commands_return_original_receipt(tmp_path):
    journal = SessionJournal(tmp_path / "private")
    with pytest.raises(FileNotFoundError):
        journal.streams("repo", "swarm")
    assert not journal.path.parent.exists()
    assert append(journal) == 1
    assert append(journal, expected_tail=99) == 1
    with pytest.raises(JournalConflict):
        append(journal, body={"items": []})
    with pytest.raises(JournalConflict):
        append(journal, workspace="elsewhere")
    assert journal.streams("elsewhere", "swarm") == []
    with pytest.raises(ValueError, match="Unknown stream"):
        journal.events("elsewhere", "swarm", "batch")
    assert journal.events("repo", "swarm", "batch", after=1) == []
    if os.name == "posix":
        assert journal.path.stat().st_mode & 0o077 == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [False, True], ids=["direct-write", "writer-receipt"])
async def test_writer_burst_keeps_executor_reads_available_until_cancelled_write_commits(tmp_path, recorded):
    journal = SessionJournal(tmp_path)
    writer = JournalWriter(journal, "repo", "parent", "swarm")
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    cancellations = []

    def hold(_db):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(10)

    async def write_first():
        try:
            if recorded:
                return await writer.record("first", "written", {}, before_insert=hold)
            return await journal.run_write(
                append, journal, stream=writer.id, expected_tail=1, command="first", kind="written", before_insert=hold,
            )
        except asyncio.CancelledError as exc:
            cancellations.append(exc.args)
            raise

    with ThreadPoolExecutor(max_workers=2) as executor:
        loop.set_default_executor(executor)
        await writer.record("open", "opened", {})
        first = asyncio.create_task(write_first())
        waiting = []
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            for i in range(2, 14):
                reopened = SessionJournal(tmp_path)
                waiting.append(asyncio.create_task(reopened.run_write(
                    append, reopened, stream=writer.id, expected_tail=i, command=f"write-{i}", kind="written",
                )))
            await asyncio.sleep(0)
            first.cancel("initial cancellation")
            await asyncio.sleep(0)
            first.cancel("latest cancellation")
            snapshot = await asyncio.wait_for(asyncio.to_thread(journal.events, "repo", "swarm", writer.id), timeout=5)
            assert [row["kind"] for row in snapshot] == ["opened"]
            assert not first.done()
            assert all(not queued.done() for queued in waiting)
        finally:
            release.set()
            results = await asyncio.gather(first, *waiting, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError)
    assert cancellations == [("latest cancellation",)]
    assert results[1:] == list(range(3, 15))
    if recorded:
        assert writer.tail == 2
    assert len(journal.events("repo", "swarm", writer.id)) == 14


def test_two_processes_cannot_advance_the_same_revision(tmp_path):
    journal = SessionJournal(tmp_path)
    append(journal)
    context = multiprocessing.get_context("spawn")
    ready, start, results = context.Queue(), context.Event(), context.Queue()
    children = [
        context.Process(target=contender, args=(tmp_path, i, ready, start, results)) for i in (1, 2)
    ]
    for child in children:
        child.start()
    try:
        assert {ready.get(timeout=15) for _ in children} == {1, 2}
        start.set()
        assert {results.get(timeout=15) for _ in children} == {"committed", "conflict"}
    finally:
        for child in children:
            child.join(5)
            if child.is_alive():
                child.kill()
                child.join()
    rows = SessionJournal(tmp_path).events("repo", "swarm", "batch")
    assert [row["seq"] for row in rows] == [1, 2]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX inode locks")
def test_existing_journal_writer_preserves_locks_on_its_open_database(tmp_path):
    import fcntl

    journal = SessionJournal(tmp_path)
    append(journal)
    probe = """
import fcntl, sys
with open(sys.argv[1], 'r+b') as handle:
    try:
        fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB, 1)
    except BlockingIOError:
        sys.exit(0)
    sys.exit('The established inode lock disappeared')
"""
    with journal.transaction() as reader, journal.path.open("r+b") as handle:
        reader.execute("BEGIN")
        assert reader.execute("SELECT tail FROM streams").fetchone()[0] == 1
        fcntl.lockf(handle, fcntl.LOCK_EX, 1)
        assert append(journal, expected_tail=1, command="second") == 2
        subprocess.run([sys.executable, "-c", probe, str(journal.path)], check=True, timeout=5)


def test_cold_bootstrap_admits_concurrent_independent_streams(tmp_path):
    """Ten processes racing on a fresh journal all commit their own stream."""
    context = multiprocessing.get_context("spawn")
    ready, start, results = context.Queue(), context.Event(), context.Queue()
    children = [
        context.Process(target=bootstrap, args=(tmp_path, i, ready, start, results)) for i in range(10)
    ]
    for child in children:
        child.start()
    try:
        assert {ready.get(timeout=15) for _ in children} == set(range(10))
        start.set()
        assert {results.get(timeout=15) for _ in children} == {"committed"}
    finally:
        for child in children:
            child.join(5)
            if child.is_alive():
                child.kill()
                child.join()
    assert len(SessionJournal(tmp_path).streams("repo", "swarm", limit=50)) == 10


def test_durable_append_waits_out_a_bounded_write_lock_holder(tmp_path):
    journal = SessionJournal(tmp_path)
    append(journal)
    context = multiprocessing.get_context("spawn")
    ready, done = context.Event(), context.Event()
    holder = context.Process(target=lock_holder, args=(tmp_path, 5.1, ready, done))
    holder.start()
    try:
        assert ready.wait(10)
        assert append(journal, expected_tail=1, command="second") == 2
    finally:
        holder.join(5)
        if holder.is_alive():
            holder.kill()
            holder.join()
    assert done.wait(5)
    assert [row["seq"] for row in journal.events("repo", "swarm", "batch")] == [1, 2]


@pytest.mark.parametrize(("commits", "schema_at", "release_at", "waited_until", "successful"), [
    (True, 0, 2.1, 2.1, True),
    (False, 0, 2.1, 1.0, False),
    (True, 0, 3.5, 3.0, False),
    (True, 2.1, 2.2, 2.2, True),
    (False, 4.0, 3.5, 3.0, False),
    (False, 1.5, 3.5, 3.0, False),
], ids=["committing-queue", "stalled-writer", "total-limit", "slow-bootstrap", "stalled-bootstrap", "bootstrapped-then-stalled"])
def test_default_acquisition_renews_only_on_committed_progress(
    monkeypatch, commits, schema_at, release_at, waited_until, successful,
):
    now = 0.0
    busy = sqlite3.OperationalError("database is locked")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY

    def advance(seconds):
        nonlocal now
        now += seconds

    class WaitingConnection:
        in_transaction = False
        timeout = 0

        def execute(self, statement):
            if statement.startswith("PRAGMA busy_timeout="):
                self.timeout = int(statement.split("=")[1]) / 1000
            elif statement == "PRAGMA data_version":
                version = int(now / 0.3) if commits else int(now >= schema_at)
                return SimpleNamespace(fetchone=lambda: (version,))
            elif statement == "PRAGMA user_version":
                return SimpleNamespace(fetchone=lambda: (int(now >= schema_at),))
            elif statement == "BEGIN IMMEDIATE":
                if now + self.timeout < release_at:
                    advance(self.timeout)
                    raise busy
                advance(max(0, release_at - now))
                self.in_transaction = True

    monkeypatch.setattr(journal_module, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    monkeypatch.setattr(journal_module, "random", SimpleNamespace(random=lambda: 0.5))
    connection = WaitingConnection()
    if successful:
        journal_module._begin_write_with_progress(connection, quiet_window=1.0, deadline=1.0, limit=3.0)
        assert connection.in_transaction
    else:
        with pytest.raises(sqlite3.OperationalError) as failure:
            journal_module._begin_write_with_progress(connection, quiet_window=1.0, deadline=1.0, limit=3.0)
        assert failure.value is busy and not connection.in_transaction
    assert now == pytest.approx(waited_until)


def test_default_wait_cap_is_validated_before_creating_the_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("WAIRU_JOURNAL_MAX_WRITE_WAIT_SECONDS", "inf")
    directory = tmp_path / "journal"
    journal = SessionJournal(directory)
    with pytest.raises(ValueError, match="finite nonnegative"):
        append(journal)
    assert not directory.exists()
    with journal.transaction(write=True, timeout=0.5) as db:
        assert db.in_transaction


@pytest.mark.parametrize("timeout", [None, 0.5], ids=["default-cap", "explicit-timeout"])
def test_wal_transition_respects_the_acquisition_cap(tmp_path, monkeypatch, timeout):
    now = 0.0
    busy = sqlite3.OperationalError("database is locked")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
    commits = []

    class PendingWal:
        timeout = 0

        def execute(self, statement):
            nonlocal now
            if statement.startswith("PRAGMA busy_timeout="):
                self.timeout = int(statement.split("=")[1]) / 1000
            elif statement == "PRAGMA journal_mode=WAL":
                if now + self.timeout < 8:
                    now += self.timeout
                    raise busy
                now = 8
            elif statement == "PRAGMA user_version":
                return SimpleNamespace(fetchone=lambda: (1,))

        def commit(self):
            commits.append(now)

        def close(self):
            pass

    monkeypatch.setenv("WAIRU_JOURNAL_MAX_WRITE_WAIT_SECONDS", "10")
    monkeypatch.setattr(journal_module, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(journal_module.sqlite3, "connect", lambda *args, **kwargs: PendingWal())
    monkeypatch.setattr(journal_module, "install_conversation_index", lambda db: None)
    journal = SessionJournal(tmp_path)
    if timeout is None:
        with journal.transaction(write=True):
            assert now == 8
        assert commits == [8]
    else:
        with pytest.raises(sqlite3.OperationalError) as failure, journal.transaction(write=True, timeout=timeout):
            pytest.fail("The writer acquired an unavailable WAL")
        assert failure.value is busy and now == timeout and not commits


def test_twelve_local_writers_queue_before_starting_the_sqlite_timeout(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    append(SessionJournal(tmp_path))
    monkeypatch.setattr(journal_module, "_DEFAULT_WRITE_TIMEOUT", 0.08)
    start = Barrier(12, timeout=5)

    def commit(index):
        start.wait()
        with SessionJournal(tmp_path).transaction(write=True) as db:
            time.sleep(0.04)
            db.execute("UPDATE streams SET tail=tail+1 WHERE id='batch'")

    with ThreadPoolExecutor(max_workers=12) as workers:
        list(workers.map(commit, range(12)))
    with SessionJournal(tmp_path).transaction() as db:
        assert db.execute("SELECT tail FROM streams WHERE id='batch'").fetchone()[0] == 13


def test_reader_admission_retries_until_a_short_lock_holder_releases(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    append(journal)
    opens = []

    class TrackedReader(sqlite3.Connection):
        """A reader connection whose first user_version read fails busy."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            opens.append(self)
            self.exhausted = False
            self.closed = False

        def execute(self, sql, *args, **kwargs):
            if sql.startswith("PRAGMA user_version") and len(opens) == 1:
                self.exhausted = True
                error = sqlite3.OperationalError("database is locked")
                error.sqlite_errorcode = sqlite3.SQLITE_BUSY
                error.sqlite_errorname = "SQLITE_BUSY"
                raise error
            return super().execute(sql, *args, **kwargs)

        def close(self):
            self.closed = True
            super().close()

    real_connect = sqlite3.connect
    uris = []

    def connect(target, *args, **kwargs):
        uris.append(target)
        return real_connect(target, *args, **kwargs, factory=TrackedReader)

    monkeypatch.setattr(journal_module.sqlite3, "connect", connect)
    with journal.transaction(timeout=0.9) as db:
        assert [(row["seq"], row["kind"]) for row in journal.replay_in(db, "repo", "swarm", "batch")] == [(1, "opened")]
    assert len(opens) == 2
    assert all("mode=ro" in uri for uri in uris)
    assert opens[0].exhausted and opens[0].closed
    assert not opens[1].exhausted and opens[1].closed


def test_explicit_short_timeout_fails_promptly_during_a_lock(tmp_path):
    journal = SessionJournal(tmp_path)
    append(journal)
    context = multiprocessing.get_context("spawn")
    ready, done = context.Event(), context.Event()
    holder = context.Process(target=lock_holder, args=(tmp_path, 1.0, ready, done))
    holder.start()
    try:
        assert ready.wait(10)
        started = time.monotonic()
        with pytest.raises(sqlite3.OperationalError):
            with journal.transaction(write=True, timeout=0.12):
                pass
        assert time.monotonic() - started < 1
        assert not done.is_set()
    finally:
        holder.join(5)
        if holder.is_alive():
            holder.kill()
            holder.join()
    assert append(journal, expected_tail=1, command="second") == 2


def test_failed_effect_rolls_back_and_a_fresh_transaction_runs_its_callback_once(tmp_path):
    journal = SessionJournal(tmp_path)
    append(journal)
    calls = []

    def failing_effect(db):
        calls.append("failed")
        raise ValueError("effect failed")

    with pytest.raises(ValueError, match="effect failed"):
        append(journal, expected_tail=1, command="second", before_insert=failing_effect)
    assert calls == ["failed"]
    assert [row["seq"] for row in journal.events("repo", "swarm", "batch")] == [1]

    def effect(db):
        calls.append("committed")

    assert append(journal, expected_tail=1, command="second", before_insert=effect) == 2
    assert calls == ["failed", "committed"]


async def test_repeating_an_old_command_preserves_the_writer_cursor(tmp_path):
    stream = JournalWriter(SessionJournal(tmp_path), "root", "", "test")
    await stream.record("first", "first", {})
    await stream.record("second", "second", {})
    await stream.record("first", "first", {})
    await stream.record("third", "third", {})
    assert stream.tail == 3
