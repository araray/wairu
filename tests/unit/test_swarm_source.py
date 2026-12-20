"""Review exact Git objects without consulting the live file contents."""

import asyncio
import json
import sqlite3
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from types import SimpleNamespace

import pytest
from llmcore.models import Message

from benchmarks.replacement import git
from wairu.sessions.coding_handoff import HandoffSizeExceeded
from wairu.sessions.coding_receipts import CODING_RECEIPT_VERSION, UnsettledTurn
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.swarm_evidence import assigned_read_page, check_required_reads, parse_workspace_read_ranges
from wairu.sessions.swarm_reads import _read_page_receipt, required_read_excerpts
from wairu.sessions.swarm_retry import WORKER_FEEDBACK_PENDING
from wairu.sessions.swarm_source import ReviewFileReader
from wairu.sessions.swarm_streams import RecordedWorker


async def test_review_file_pages_keep_the_committed_side_path_and_revision(tmp_path):
    git(tmp_path, "init", "-q")
    allowed = tmp_path / "src"
    allowed.mkdir()
    source = allowed / "engine.txt"
    source.write_text("base\n")
    (allowed / "alias").symlink_to("../../external.txt")
    (tmp_path / "private.txt").write_text("outside reader grants\n")
    author = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid")
    git(tmp_path, "add", ".")
    git(tmp_path, *author, "commit", "-qm", "base")
    base = git(tmp_path, "rev-parse", "HEAD").strip()
    long_row = "α" * 9000
    source.write_text(long_row + "\nlast row\n")
    git(tmp_path, "add", "src/engine.txt")
    git(tmp_path, *author, "commit", "-qm", "head")
    head = git(tmp_path, "rev-parse", "HEAD").strip()
    source.unlink()
    source.symlink_to("../private.txt")
    reader = ReviewFileReader(tmp_path, (allowed,), {"base": base, "head": head})

    older = await reader.read("src/engine.txt", side="base")
    assert older["commit"] == base and older["lines"] == ["1|base"]
    current = await reader.read("src/engine.txt")
    assert current["commit"] == head and current["blob"] == git(tmp_path, "rev-parse", f"{head}:src/engine.txt").strip()
    continuation = await reader.read(**current["next_read"])
    assert continuation["commit"] == head and continuation["revision"] == current["revision"]
    assert current["lines"][0][2:] + continuation["lines"][0][2:] == long_row
    assert continuation["lines"][1:] == ["2|last row"]
    assert "error" in await reader.read("src/engine.txt", expected_revision=older["revision"])
    assert "error" in await reader.read("private.txt")
    assert "error" in await reader.read("src/alias")
    assert "error" in await reader.read("src/../private.txt")
    assert "error" in await reader.read("src/engine.txt", side="HEAD")


def test_identical_bytes_from_head_or_the_checkout_cannot_cover_the_base():
    base = {"side": "base", "commit": "a" * 40, "blob": "b" * 40}
    head = {**base, "side": "head", "commit": "c" * 40}
    revision = "sha256:" + "d" * 64
    required = [{"path": "engine.txt", "start": 2, "end": 2, "revision": revision, "committed_source": base}]
    live = {"source": "engine.txt", "first": 2, "first_column": 0, "end_position": [3, 0],
            "revision": revision, "sequence": 1, "id": "1" * 64}
    other_side = {**live, "sequence": 2, "id": "2" * 64, "committed_source": head}
    correct = {**live, "sequence": 3, "id": "3" * 64, "committed_source": base}
    assert check_required_reads(required, [live, other_side])["ranges"] == [{"receipts": [], "missing": [2, 0]}]
    result = check_required_reads(required, [live, other_side, correct])
    assert result["verified"] and result["ranges"] == [{"receipts": [correct["id"]]}]


def test_required_excerpt_keeps_only_confirmed_side_and_column_window(monkeypatch):
    base = {"side": "base", "commit": "a" * 40, "blob": "b" * 40}
    head = {**base, "side": "head", "commit": "c" * 40}
    revision = "sha256:" + "d" * 64
    wanted = {"path": "engine.txt", "start": 8, "end": 8, "revision": revision, "committed_source": base}
    db = SimpleNamespace(execute=lambda _query: None)
    worker = SimpleNamespace(required_reads=(wanted,), journal=SimpleNamespace(transaction=lambda: nullcontext(db)))
    messages, proofs = [], []
    for number, side in enumerate((head, base, base), 1):
        payload = {**side, "path": "engine.txt", "revision": revision, "offset": 7,
                   "lines": ["7|outside", "8|wanted"], "next_read": {"offset": 8, "column_offset": 6}}
        content = json.dumps(payload)
        message = Message(role="tool", tool_call_id=str(number), content=content)
        feedback = {"feedback": message.id, "feedback_sha256": sha256(content.encode()).hexdigest()}
        proofs.append({**_read_page_receipt(worker, payload, feedback, committed=True), "sequence": number})
        messages.append(message)
    monkeypatch.setattr("wairu.sessions.swarm_reads.required_read_proofs_in", lambda *_args, **_kwargs: proofs)

    assert required_read_excerpts(worker, messages, 2048) == {messages[1].id: [{
        "path": "engine.txt", "revision": revision, "read_receipt": proofs[1]["id"],
        "start": [8, 0], "end": [8, 6], "lines": ["8|wanted"], "committed_source": base,
    }]}
    with pytest.raises(HandoffSizeExceeded):
        required_read_excerpts(worker, messages, 32)


def test_workspace_range_parsing_accepts_canonical_relative_paths_only():
    assert parse_workspace_read_ranges(["src/with spaces.py:8-11"]) == [{"path": "src/with spaces.py", "start": 8, "end": 11}]
    for invalid in ("../outside.py:8-11", "/work/x.py:8-11", "src/x.py:11-8", "src/x.py:0-1"):
        with pytest.raises(ValueError):
            parse_workspace_read_ranges([invalid])


def test_assigned_page_defaults_preserve_explicit_reads_and_pagination(tmp_path):
    revision = "sha256:" + "1" * 64
    ranges = [
        {"path": "sample.py", "start": 18, "end": 23, "revision": revision},
        {"path": "sample.py", "start": 6, "end": 8, "revision": revision},
    ]
    implicit = {"path": "sample.py"}
    assert assigned_read_page(str(tmp_path), ranges, implicit) == {
        "path": "sample.py", "offset": 6, "limit": 3, "expected_revision": revision,
    }
    assert implicit == {"path": "sample.py"}
    cursor = {"path": str(tmp_path / "sample.py"), "offset": 21, "column_offset": 17, "max_chars": 256}
    assert assigned_read_page(str(tmp_path), ranges, cursor) == {
        **cursor, "limit": 3, "expected_revision": revision,
    }
    for explicit in (
        {"path": "sample.py", "limit": 500},
        {"path": "sample.py", "offset": 10},
        {"path": "sample.py", "tail_lines": 5},
        {"path": "sample.py", "symbol": "helper"},
        {"path": "sample.py", "anchor": "marker"},
        {"path": "another.py", "offset": 6},
    ):
        assert assigned_read_page(str(tmp_path), ranges, explicit) == explicit


async def test_scoped_worker_page_read_rolls_back_both_receipts_and_retries(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    worker = RecordedWorker(journal, str(tmp_path), "parent", "a" * 32, 1, 1, 1, None, None)
    turn = worker.turn(0)
    turn.opened = {"version": CODING_RECEIPT_VERSION}
    turn.steps[0] = {"calls": [{"name": "read_file_lines", "id": "page", "arguments": {"path": "fixture.txt"}}]}
    turn.cutoff = SimpleNamespace(admit=asyncio.get_running_loop)
    checked = []
    monkeypatch.setattr(RecordedWorker, "require_current", lambda self, db: checked.append(db.in_transaction))
    body = {"result": {"tool_name": "read_file_lines", "call_id": "page", "success": True,
                       "result": {"lines": ["1|saved"]}}, "executed": True, "pending": None}

    async with journal.retain_wal(enabled=True):
        with journal.transaction(write=True) as db:
            db.execute("""CREATE TRIGGER reject_tool_result BEFORE INSERT ON events WHEN NEW.kind='tool.result'
                          BEGIN SELECT RAISE(ABORT, 'result rejected'); END""")
        commits = 0
        write_receipts = journal.write_receipts

        @contextmanager
        def count_commits(*args, **kwargs):
            nonlocal commits
            with write_receipts(*args, **kwargs) as db:
                yield db
            commits += 1

        monkeypatch.setattr(journal, "write_receipts", count_commits)
        await turn.check_local_page_read()
        with pytest.raises(sqlite3.IntegrityError, match="result rejected"):
            await turn.add_call("tool.result", 0, "page", paired_page_read=True, **body)
        assert turn.tail == commits == 0 and not journal.streams(turn.workspace, "swarm-turn")

        with journal.transaction(write=True) as db:
            db.execute("DROP TRIGGER reject_tool_result")
        await turn.add_call("tool.result", 0, "page", paired_page_read=True, **body)
        assert checked == [True, True, True] and commits == 1
        assert turn.effect_sequences == {"0/page": 1} and turn.result_sequences == {"0/page": 2}
        rows = journal.events(turn.workspace, "swarm-turn", turn.id)
        assert [row["kind"] for row in rows] == ["effect.started", "tool.result"]
        assert rows[0]["body"]["proof"] == {"local_read": True}
        assert rows[1]["body"]["result"] == body["result"]


@pytest.mark.parametrize("failures", [1, 2])
def test_worker_feedback_retries_the_same_read_receipt_after_sqlite_contention(tmp_path, monkeypatch, failures):
    worker = RecordedWorker(SessionJournal(tmp_path), str(tmp_path), "parent", "a" * 32, 1, 1, 1, None, None)
    turn = worker.turn(0)
    request = Message(role="assistant", content="", tool_calls=[{
        "id": "read", "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"},
    }])
    reply = Message(role="tool", content='{"lines":["1|evidence"]}', tool_call_id="read")
    results = [{"tool_name": "read_file_lines", "call_id": "read", "result": {"lines": ["1|evidence"]}}]
    calls = []

    def prepare(owner, session, request_id, saved, messages, *, guarded, reader_tools, checkout):
        assert owner is worker and session == worker.session and request_id == request.id
        assert saved == results and guarded and reader_tools == {"read_file_lines"} and checkout is None
        calls.append((messages[0].id, messages[0].content))
        if len(calls) <= failures:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY_RECOVERY
            raise error
        return {messages[0].id: ["confirmed evidence"]}

    monkeypatch.setattr("wairu.sessions.swarm_streams.prepare_reads", prepare)
    if failures == 2:
        with pytest.raises(UnsettledTurn) as error:
            turn.feedback(0, request.id, results, [request, reply], observe={"read_file_lines"})
        assert error.value.state == WORKER_FEEDBACK_PENDING
    else:
        messages, pending = turn.feedback(0, request.id, results, [request, reply], observe={"read_file_lines"})
        assert messages[0] is request and pending == {messages[1].id: ["confirmed evidence"]}
    assert len(calls) == 2 and calls[0] == calls[1]


@pytest.mark.parametrize(
    ("kind", "retry"),
    [("attempt.settled", True), ("attempt.reconciled", True), ("tool.result", True),
     ("attempt.started", False), ("effect.started", False)],
)
async def test_worker_retries_only_the_saved_receipt_append(tmp_path, monkeypatch, kind, retry):
    worker = RecordedWorker(SessionJournal(tmp_path), str(tmp_path), "parent", "a" * 32, 1, 1, 1, None, None)
    turn = worker.turn(0)
    body = {"step": 1, "text": "saved reply"}
    calls = []

    def fence(db):
        raise AssertionError("The append stub must leave the fence alone")

    async def append(self, command, event, data, *, before_insert=None):
        assert self is turn
        calls.append((command, event, data, before_insert))
        if len(calls) == 1:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return 5

    monkeypatch.setattr(JournalWriter, "record", append)
    command = f"{kind}/1"
    if not retry:
        with pytest.raises(sqlite3.OperationalError):
            await turn.record(command, kind, body, before_insert=fence)
        assert calls == [(command, kind, body, fence)]
    else:
        assert await turn.record(command, kind, body, before_insert=fence) == 5
        assert calls == [(command, kind, body, fence)] * 2
