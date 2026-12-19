"""Discover only the verified capture files opened for the current conversation."""

import os
import shutil
import sqlite3
import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_control import ensure_stop_table
from wairu.sessions.swarm_receipts import BUFFERED_WORKER_CHECKPOINT
from wairu.sessions.swarm_streams import RecordedWorker
from wairu.sessions.trace_capture import WorkerCapture, capture_recorded_turn
from wairu.sessions.trace_catalog import conversation_trace, recorded_worker_captures


async def capture(journal, directory, workspace, parent, turn):
    journal.append(
        stream=turn, workspace=str(workspace), parent=parent, category="coding",
        expected_tail=0, command="admit", kind="turn.opened", body={"parent_session": parent},
    )
    receipts = SimpleNamespace(journal=journal, workspace=str(workspace), parent=parent, id=turn, interactive=True)
    async with capture_recorded_turn(receipts, directory) as recorder:
        run, _, _ = recorder.capture_identity()
    assert len(journal.events(str(workspace), "coding", turn)) == 1
    return run


@pytest.mark.parametrize("reject_opening", [False, True])
async def test_native_worker_publishes_capture_and_opening_in_one_transaction(tmp_path, monkeypatch, reject_opening):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    batch = "b" * 32
    capture = WorkerCapture(tmp_path / "traces")
    async with journal.retain_wal(enabled=True):
        with journal.transaction(write=True) as db:
            scope = {"stream": batch, "workspace": workspace, "parent": "parent", "category": "swarm"}
            journal.append_in_transaction(db, **scope, expected_tail=0, command="1:open", kind="batch.opened", body={
                "version": 1, "description": "Review", "session_id": "parent", "items": ["alpha"], "generation": 1,
                "generation_deadline": time.time() + 900,
                "worker_checkpoint": {"version": BUFFERED_WORKER_CHECKPOINT, "store": "a" * 64,
                                      "system": "Review independently", "readers": []},
            })
            journal.append_in_transaction(db, **scope, expected_tail=1, command="1:start-1", kind="member.started",
                                          body={"ordinal": 1, "stream_origin": 1, "generation": 1})
            ensure_stop_table(db)
            if reject_opening:
                db.execute("""CREATE TRIGGER reject_opening BEFORE INSERT ON events
                              WHEN NEW.kind='turn.opened'
                              BEGIN SELECT RAISE(ABORT, 'opening rejected'); END""")
        worker = RecordedWorker(journal, workspace, "parent", batch, 1, 1, 1, None, None)
        turn = worker.turn(0)

        commits = 0
        write_receipts = journal.write_receipts

        @contextmanager
        def count_commits(*args, **kwargs):
            nonlocal commits
            with write_receipts(*args, **kwargs) as db:
                yield db
            commits += 1

        monkeypatch.setattr(journal, "write_receipts", count_commits)
        async with turn.coordinate_interactive(keep_wal=None), capture.opening(turn) as (recorder, register):
            run, _, _ = recorder.capture_identity()
            assert not recorded_worker_captures(journal, workspace, batch)
            outcome = pytest.raises(sqlite3.IntegrityError, match="opening rejected") if reject_opening else nullcontext()
            with outcome:
                await turn.open("Review alpha", "Review independently", 3, send_system=True,
                                input_pin={"session": {"session_id": worker.session, "digest": None}, "store": "a" * 64},
                                register_capture=register)
            records = journal.streams(workspace, "swarm-turn")
            found = recorded_worker_captures(journal, workspace, batch)
            if reject_opening:
                assert not records and not found and commits == 0
            else:
                assert len(records) == len(found) == commits == 1
                [saved] = found
                assert saved.binding.run_id == run and saved.binding.turn_id == turn.id
                assert saved.binding.worker == turn.trace_scope()


async def test_lookup_scopes_recent_and_exact_captures_and_keeps_receipt_cursors(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    workspace = tmp_path / "repo"
    workspace.mkdir()
    captures = tmp_path / "private captures"
    monkeypatch.chdir(workspace)
    monkeypatch.setattr("wairu.sessions.trace_catalog.default_journal", lambda: journal)
    assert "No saved trace captures" in conversation_trace("recent", "owner")
    older = await capture(journal, captures, workspace, "owner", "a" * 32)
    assert captures.stat().st_mode & 0o777 == 0o700
    latest = await capture(journal, captures, workspace, "owner", "b" * 32)
    another = await capture(journal, captures, workspace, "another", "c" * 32)
    foreign = await capture(journal, captures, tmp_path, "owner", "d" * 32)

    recent = conversation_trace("recent", "owner")
    assert recent.index(latest) < recent.index(older)
    assert another not in recent and foreign not in recent and str(captures) not in recent
    assert "Recorded turn " + "b" * 32 in conversation_trace("latest", "owner").show()
    assert "Trace timing" in conversation_trace("timing latest", "owner")
    assert "Context progression" in conversation_trace("context latest", "owner")
    saved = conversation_trace(f"open {older}", "owner")
    _, first = saved.follow()
    assert first.state == "closed" and first.report["run"] == older
    for other in (another, foreign):
        with pytest.raises(ValueError, match="Unknown trace capture"):
            conversation_trace(f"open {other}", "owner")


async def test_headless_capture_is_bound_to_its_admitted_turn_and_original_file(tmp_path):
    from wairu.cli.turn_watch import watch_turn
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.trace import TraceRecorder
    from wairu.sessions.trace_catalog import recorded_turn_captures, remember_capture

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace)
    path = tmp_path / "trace.jsonl"
    recorder = TraceRecorder(path, turn_id=turn.id, provider_attempts=True)
    try:
        with pytest.raises(ValueError, match="no recorded headless turn"):
            remember_capture(turn, path, recorder)
        await turn.add("turn.opened", "", version=2, prompt="Work", binding="profile")
        remember_capture(turn, path, recorder)
    finally:
        recorder.close(0)

    [capture] = recorded_turn_captures(journal, workspace, turn.id, limit=2)
    assert capture.path == path and turn.tail == 1
    with pytest.raises(ValueError, match="in this conversation"):
        recorded_turn_captures(journal, workspace, turn.id, parent="other-conversation", limit=2)
    original = path.rename(tmp_path / "original.jsonl")
    shutil.copy2(original, path)
    records = []
    watch_turn(journal, workspace, turn.id, records.append, once=True, captures=[path], recorded_captures=True)
    [source] = [row for row in records if row["type"] == "watch.trace_state"]
    assert source["state"] == "unavailable" and source["capture"] == 1


@pytest.mark.parametrize("change", ["missing", "symlink", "copy", "header", "mode"])
async def test_lookup_checks_saved_file_before_showing_or_following(tmp_path, monkeypatch, change):
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.trace_catalog.default_journal", lambda: journal)
    if change in ("symlink", "mode") and not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("requires POSIX path protections")
    run = await capture(journal, tmp_path, tmp_path, "owner", "a" * 32)
    saved = conversation_trace("latest", "owner")
    path = saved.path
    if change == "missing":
        path.unlink()
    elif change in ("symlink", "copy"):
        original = path.rename(tmp_path / "original.jsonl")
        if change == "symlink":
            path.symlink_to(original)
        else:
            shutil.copy2(original, path)
    elif change == "header":
        path.write_bytes(path.read_bytes().replace(run.encode(), b"c" * 32))
    else:
        path.chmod(0o644)

    assert run in conversation_trace("recent", "owner")
    for read in (saved.show, saved.follow, saved.timing, saved.context, lambda: saved.http(None)):
        with pytest.raises(ValueError, match=r"unavailable|replaced|header does not match|no longer private"):
            read()
