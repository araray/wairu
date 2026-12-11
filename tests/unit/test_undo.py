# tests/unit/test_undo.py
"""
Unit tests for F3 undo snapshots (.wairu/undo) and the /undo flow.

Covers:
- UndoManager record/undo round trip (pre-image restored byte-for-byte)
- created-file undo (snapshot records "absent" → undo deletes the file)
- bounded store (only the most recent snapshots are retained)
- ToolDispatcher wiring: approved mutating tool executions are snapshotted,
  failed executions drop their snapshot, non-file tools never snapshot
- the /undo REPL command's output paths
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable
from unittest.mock import AsyncMock

from wairu.sessions.tool_dispatch import ToolDispatcher
from wairu.sessions.undo import UndoManager, UndoResult

# =========================================================================
# UndoManager
# =========================================================================


class TestUndoManager:
    """Snapshot store behaviour in an isolated tmp working directory."""

    def test_record_and_undo_round_trip(self, tmp_path):
        target = tmp_path / "file.txt"
        target.write_text("original content\n")
        undo = UndoManager(tmp_path)

        snapshot = undo.record("patch_file", str(target))
        assert snapshot is not None
        assert snapshot.parent == tmp_path / ".wairu" / "undo"
        assert (snapshot / "pre_image").read_text() == "original content\n"
        meta = json.loads((snapshot / "meta.json").read_text())
        assert meta == {"tool": "patch_file", "path": str(target), "existed": True}

        target.write_text("mutated\n")  # the tool writes
        result = undo.undo_last()
        assert result.ok is True
        assert result.action == "restored"
        assert result.path == str(target)
        assert "patch_file" in result.message
        assert target.read_text() == "original content\n"
        # Snapshot is consumed.
        assert undo.list_snapshots() == []

    def test_created_file_undo_deletes(self, tmp_path):
        target = tmp_path / "brand_new.txt"
        undo = UndoManager(tmp_path)

        snapshot = undo.record("write_file", str(target))
        assert snapshot is not None
        assert not (snapshot / "pre_image").exists()
        meta = json.loads((snapshot / "meta.json").read_text())
        assert meta["existed"] is False

        target.write_text("created by tool\n")  # the tool creates it
        result = undo.undo_last()
        assert result.ok is True
        assert result.action == "deleted"
        assert "deleted created file" in result.message
        assert not target.exists()

    def test_undo_with_no_snapshots(self, tmp_path):
        undo = UndoManager(tmp_path)
        result = undo.undo_last()
        assert result.ok is False
        assert "Nothing to undo" in result.message

    def test_store_is_bounded(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("v0\n")
        undo = UndoManager(tmp_path, keep=3)
        for i in range(1, 6):
            undo.record("patch_file", str(target))
            target.write_text(f"v{i}\n")
        snapshots = undo.list_snapshots()
        assert len(snapshots) == 3
        # Oldest pruned: remaining counters are 3, 4, 5.
        assert [s.name.split("-")[0] for s in snapshots] == ["3", "4", "5"]
        # Most recent undo restores v4 (the pre-image of the 5th mutation).
        assert undo.undo_last().ok is True
        assert target.read_text() == "v4\n"

    def test_undo_order_is_lifo(self, tmp_path):
        a = tmp_path / "a.txt"
        b = tmp_path / "b.txt"
        a.write_text("a1\n")
        b.write_text("b1\n")
        undo = UndoManager(tmp_path)
        undo.record("patch_file", str(a))
        a.write_text("a2\n")
        undo.record("patch_file", str(b))
        b.write_text("b2\n")

        first = undo.undo_last()
        assert first.path == str(b)
        assert b.read_text() == "b1\n"
        second = undo.undo_last()
        assert second.path == str(a)
        assert a.read_text() == "a1\n"

    def test_discard_removes_snapshot(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("x\n")
        undo = UndoManager(tmp_path)
        snapshot = undo.record("patch_file", str(target))
        undo.discard(snapshot)
        assert undo.list_snapshots() == []
        undo.discard(None)  # no-op, never raises

    def test_record_failure_returns_none(self, tmp_path):
        undo = UndoManager(tmp_path)
        # A directory target is not a regular file — skipped, not raised.
        assert undo.record("write_file", str(tmp_path)) is None

    def test_discard_if_unchanged_drops_untouched_target(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("x\n")
        undo = UndoManager(tmp_path)
        snapshot = undo.record("patch_file", str(target))
        assert undo.discard_if_unchanged(snapshot) is True
        assert undo.list_snapshots() == []
        assert undo.discard_if_unchanged(None) is False  # no-op, never raises

    def test_discard_if_unchanged_keeps_partially_written_target(self, tmp_path):
        """A failure AFTER truncating/partial writing must keep the pre-image."""
        target = tmp_path / "f.txt"
        target.write_text("precious content\n")
        undo = UndoManager(tmp_path)
        snapshot = undo.record("write_file", str(target))
        target.write_text("")  # e.g. write_text truncated, then raised (ENOSPC)
        assert undo.discard_if_unchanged(snapshot) is False
        assert undo.list_snapshots() == [snapshot]
        # /undo can still restore the only pre-image.
        assert undo.undo_last().ok is True
        assert target.read_text() == "precious content\n"

    def test_discard_if_unchanged_keeps_deleted_target(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("x\n")
        undo = UndoManager(tmp_path)
        snapshot = undo.record("write_file", str(target))
        target.unlink()  # failed handler removed the file
        assert undo.discard_if_unchanged(snapshot) is False
        assert undo.undo_last().ok is True
        assert target.read_text() == "x\n"

    def test_discard_if_unchanged_creation_still_absent(self, tmp_path):
        target = tmp_path / "new.txt"
        undo = UndoManager(tmp_path)
        snapshot = undo.record("write_file", str(target))
        assert undo.discard_if_unchanged(snapshot) is True
        assert undo.list_snapshots() == []

    def test_discard_if_unchanged_partial_creation_kept(self, tmp_path):
        target = tmp_path / "new.txt"
        undo = UndoManager(tmp_path)
        snapshot = undo.record("write_file", str(target))
        target.write_text("half-")  # created, then the handler raised
        assert undo.discard_if_unchanged(snapshot) is False
        result = undo.undo_last()
        assert result.ok is True and result.action == "deleted"
        assert not target.exists()


# =========================================================================
# Dispatcher wiring
# =========================================================================


@dataclass
class _ToolDef:
    name: str
    handler: Callable[..., Any]
    description: str = "d"
    parameters: dict[str, Any] = field(default_factory=dict)
    requires_approval: bool = True
    risk_level: str = "medium"
    idempotent: bool = False


def _tool_call_raw(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"message": {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}}


class _FakeLLMCore:
    def __init__(self, chat_texts: list[str], raw_seq: list[Any]):
        self._chat_texts = list(chat_texts)
        self._raw_seq = list(raw_seq)

    async def chat(self, message, session_id, system_message=None, provider_name=None,
                   model_name=None, enable_rag=False, save_session=True, tools=None):
        return self._chat_texts.pop(0) if self._chat_texts else "done"

    def get_last_raw_response(self, session_id):
        return self._raw_seq.pop(0) if self._raw_seq else None


async def _approve(tool_def, arguments):
    return True


class TestDispatcherUndoWiring:
    """Approved mutating executions are snapshotted before the write."""

    async def test_executed_mutation_records_snapshot(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("before\n")

        async def write_file(path: str, content: str) -> dict[str, Any]:
            from pathlib import Path

            Path(path).write_text(content)  # noqa: ASYNC240 — test double, tmp file
            return {"written": True, "path": path}

        tool = _ToolDef(name="write_file", handler=write_file)
        undo = UndoManager(tmp_path)
        llm = _FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("write_file", {"path": str(target), "content": "after\n"}),
                     None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=_approve,
                           undo_manager=undo)
        await d.run_turn("write", "SYS")
        assert target.read_text() == "after\n"
        snapshots = undo.list_snapshots()
        assert len(snapshots) == 1
        assert (snapshots[0] / "pre_image").read_text() == "before\n"
        # Round trip: /undo restores the pre-image.
        assert undo.undo_last().ok is True
        assert target.read_text() == "before\n"

    async def test_failed_mutation_discards_snapshot(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("before\n")

        async def patch_file(path: str, old_string: str, new_string: str) -> dict[str, Any]:
            return {"error": "old_string not found in file", "replaced": 0}

        tool = _ToolDef(name="patch_file", handler=patch_file)
        undo = UndoManager(tmp_path)
        llm = _FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw(
                "patch_file",
                {"path": str(target), "old_string": "zzz", "new_string": "y"},
            ), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=_approve,
                           undo_manager=undo)
        await d.run_turn("patch", "SYS")
        assert undo.list_snapshots() == []

    async def test_failed_mutation_after_partial_write_keeps_snapshot(self, tmp_path):
        """A handler that truncates the file and THEN fails must not lose the
        pre-image: /undo is exactly what recovers the file."""
        target = tmp_path / "f.txt"
        target.write_text("precious content\n")

        async def write_file(path: str, content: str) -> dict[str, Any]:
            from pathlib import Path

            Path(path).write_text("")  # noqa: ASYNC240 — truncate, then "fail" (ENOSPC)
            return {"error": "No space left on device"}

        tool = _ToolDef(name="write_file", handler=write_file)
        undo = UndoManager(tmp_path)
        llm = _FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("write_file", {"path": str(target), "content": "x"}),
                     None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=_approve,
                           undo_manager=undo)
        await d.run_turn("write", "SYS")
        assert target.read_text() == ""  # the failed write corrupted the file
        assert len(undo.list_snapshots()) == 1  # ... but the pre-image survives
        assert undo.undo_last().ok is True
        assert target.read_text() == "precious content\n"

    async def test_non_file_tool_not_snapshotted(self, tmp_path):
        tool = _ToolDef(name="run_command", handler=AsyncMock(return_value="out"),
                        risk_level="high")
        undo = UndoManager(tmp_path)
        llm = _FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("run_command", {"command": "ls"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=_approve,
                           undo_manager=undo)
        await d.run_turn("run", "SYS")
        assert undo.list_snapshots() == []

    async def test_no_undo_manager_no_snapshots(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("before\n")
        tool = _ToolDef(name="write_file", handler=AsyncMock(return_value={"written": True}))
        llm = _FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("write_file", {"path": str(target), "content": "x"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=_approve)
        await d.run_turn("write", "SYS")
        assert not (tmp_path / ".wairu").exists()


# =========================================================================
# /undo REPL command
# =========================================================================


class _StubSession:
    def __init__(self, undo_manager: Any) -> None:
        self._undo_manager = undo_manager


class TestUndoCommand:
    """The /undo command reports what was reverted."""

    def _handler(self, undo_manager: Any):
        from wairu.repl.commands import REPLCommandHandler

        return REPLCommandHandler(_StubSession(undo_manager))

    async def test_undo_command_reverts_and_reports(self, tmp_path, capsys):
        target = tmp_path / "f.txt"
        target.write_text("before\n")
        undo = UndoManager(tmp_path)
        undo.record("write_file", str(target))
        target.write_text("after\n")

        handler = self._handler(undo)
        assert await handler.handle("/undo") is True
        assert target.read_text() == "before\n"
        out = " ".join(capsys.readouterr().out.split())
        assert "Reverted write_file" in out
        assert "restored pre-image" in out

    async def test_undo_command_nothing_to_undo(self, tmp_path, capsys):
        handler = self._handler(UndoManager(tmp_path))
        assert await handler.handle("/undo") is True
        assert "Nothing to undo" in capsys.readouterr().out

    async def test_undo_command_without_manager(self, capsys):
        handler = self._handler(None)
        assert await handler.handle("/undo") is True
        assert "Undo not available" in capsys.readouterr().out

    def test_undo_result_shape(self):
        result = UndoResult(ok=False, message="m")
        assert result.tool == "" and result.path == "" and result.action == ""
