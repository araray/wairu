# tests/unit/test_f6_memory_command.py
"""Unit tests for the /memory REPL command (F6) against a fake LongTermMemory."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from wairu.repl.commands import REPLCommandHandler

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeLongTermMemory:
    def __init__(self) -> None:
        self.recall_calls: list[tuple[str, int]] = []
        self.recent_calls: list[int] = []
        self.forgotten: list[str] = []
        self.recall_results: list[dict] = []
        self.recent_results: list[dict] = []
        self.forget_result = True

    async def recall(self, query, top_k=5):
        self.recall_calls.append((query, top_k))
        return self.recall_results

    async def recent(self, limit=10):
        self.recent_calls.append(limit)
        return self.recent_results

    async def forget_with_receipt(self, entity_id):
        self.forgotten.append(entity_id)
        if not self.forget_result:
            return {"status": "not_found"}
        return {
            "status": "forgotten", "run_id": "forget-run", "lineage": "checked",
            "records": [{"entity_id": entity_id, "relation": "requested", "metastore": "excluded",
                         "vector": "removed"}],
        }


class FakeMemoryPlugin:
    def __init__(self, memory):
        self._memory = memory

    async def get_long_term_memory(self):
        return self._memory


class FakeRegistry:
    def __init__(self, memory):
        self._plugin = FakeMemoryPlugin(memory)

    def get(self, name):
        return self._plugin if name == "memory" else None


def _handler(memory) -> tuple[REPLCommandHandler, FakeLongTermMemory]:
    session = MagicMock()
    session._plugin_registry = FakeRegistry(memory)
    return REPLCommandHandler(session), memory


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMemoryCommandDisabled:
    @pytest.mark.asyncio
    async def test_disabled_prints_enable_hint(self, capsys):
        handler, _ = _handler(None)  # plugin returns None → disabled
        assert await handler.handle("/memory search x") is True
        out = capsys.readouterr().out
        assert "disabled" in out
        assert "long_term" in out
        assert "wairu.memory" in out

    @pytest.mark.asyncio
    async def test_broken_registry_degrades(self, capsys):
        session = MagicMock()
        session._plugin_registry = None
        handler = REPLCommandHandler(session)
        assert await handler.handle("/memory recent") is True
        assert "disabled" in capsys.readouterr().out


class TestMemoryCommandUsage:
    @pytest.mark.asyncio
    async def test_no_args_shows_usage(self, capsys):
        handler, memory = _handler(FakeLongTermMemory())
        assert await handler.handle("/memory") is True
        out = capsys.readouterr().out
        assert "Usage:" in out
        assert memory.recall_calls == []

    @pytest.mark.asyncio
    async def test_unknown_subcommand_shows_usage(self, capsys):
        handler, _ = _handler(FakeLongTermMemory())
        await handler.handle("/memory consolidate")
        assert "Usage:" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_search_without_query_shows_usage(self, capsys):
        handler, memory = _handler(FakeLongTermMemory())
        await handler.handle("/memory search")
        assert "Usage: /memory search" in capsys.readouterr().out
        assert memory.recall_calls == []

    @pytest.mark.asyncio
    async def test_forget_without_id_shows_usage(self, capsys):
        handler, memory = _handler(FakeLongTermMemory())
        await handler.handle("/memory forget")
        assert "Usage: /memory forget" in capsys.readouterr().out
        assert memory.forgotten == []


class TestMemorySearch:
    @pytest.mark.asyncio
    async def test_search_renders_results(self, capsys):
        memory = FakeLongTermMemory()
        memory.recall_results = [
            {"id": "e1", "text": "uses sqlite", "score": 0.91, "tags": ["db"]},
        ]
        handler, _ = _handler(memory)

        await handler.handle("/memory search database choice")

        assert memory.recall_calls == [("database choice", 10)]
        out = capsys.readouterr().out
        assert "e1" in out
        assert "uses sqlite" in out
        assert "0.91" in out
        assert "db" in out

    @pytest.mark.asyncio
    async def test_search_no_matches(self, capsys):
        handler, _ = _handler(FakeLongTermMemory())
        await handler.handle("/memory search nothing")
        assert "No memories matched" in capsys.readouterr().out


class TestMemoryRecent:
    @pytest.mark.asyncio
    async def test_recent_renders_results(self, capsys):
        memory = FakeLongTermMemory()
        memory.recent_results = [
            {"id": "e2", "text": "old episode", "tags": [], "created_at": "2026-07-01T10:00:00"},
        ]
        handler, _ = _handler(memory)

        await handler.handle("/memory recent")

        assert memory.recent_calls == [10]
        out = capsys.readouterr().out
        assert "e2" in out
        assert "old episode" in out
        assert "2026-07-01" in out

    @pytest.mark.asyncio
    async def test_recent_empty(self, capsys):
        handler, _ = _handler(FakeLongTermMemory())
        await handler.handle("/memory recent")
        assert "No memories stored yet" in capsys.readouterr().out


class TestMemoryForget:
    @pytest.mark.asyncio
    async def test_forget_success(self, capsys):
        memory = FakeLongTermMemory()
        handler, _ = _handler(memory)
        await handler.handle("/memory forget e42")
        assert memory.forgotten == ["e42"]
        out = capsys.readouterr().out
        assert "Memory excluded from future recall" in out
        assert "e42" in out and "Removal verified" in out
        assert "session history are retained" in out and "forget-run" in out

    @pytest.mark.asyncio
    async def test_forget_missing_id(self, capsys):
        memory = FakeLongTermMemory()
        memory.forget_result = False
        handler, _ = _handler(memory)
        await handler.handle("/memory forget ghost")
        assert "No memory found" in capsys.readouterr().out


class TestMemoryErrors:
    @pytest.mark.asyncio
    async def test_operation_errors_are_friendly(self, capsys):
        memory = FakeLongTermMemory()

        async def boom(query, top_k=5):
            raise RuntimeError("metastore offline")

        memory.recall = boom
        handler, _ = _handler(memory)
        assert await handler.handle("/memory search x") is True
        out = capsys.readouterr().out
        assert "Memory operation failed" in out
        assert "metastore offline" in out
