"""Cross-process tail fencing, duplicate admission and read-only inspection."""

import multiprocessing
import os
import subprocess
import sys
from pathlib import Path

import pytest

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


async def test_repeating_an_old_command_preserves_the_writer_cursor(tmp_path):
    stream = JournalWriter(SessionJournal(tmp_path), "root", "", "test")
    await stream.record("first", "first", {})
    await stream.record("second", "second", {})
    await stream.record("first", "first", {})
    await stream.record("third", "third", {})
    assert stream.tail == 3
