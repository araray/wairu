# tests/unit/test_memory_plugin.py
"""Tests for the Memory built-in plugin (note_save, note_load, note_delete)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from wairu.plugins.builtin.memory import MemoryPlugin


@pytest.fixture
def plugin() -> MemoryPlugin:
    return MemoryPlugin(config={"max_bytes": 100})


@pytest.fixture
async def initialized_plugin(plugin: MemoryPlugin) -> MemoryPlugin:
    await plugin.initialize()
    return plugin


class TestPluginMetadata:
    def test_name(self):
        assert MemoryPlugin().name == "memory"

    def test_tags(self):
        assert "memory" in MemoryPlugin().tags
        assert "builtin" in MemoryPlugin().tags


class TestNoteSaveLoad:
    async def test_save_and_load(self, initialized_plugin):
        result = await initialized_plugin.note_save(key="Finding1", content="RLHF is declining")
        assert result["saved"] is True
        assert result["key"] == "finding1"  # normalized

        loaded = await initialized_plugin.note_load(key="Finding1")
        assert loaded["key"] == "finding1"
        assert loaded["content"] == "RLHF is declining"

    async def test_save_overwrites(self, initialized_plugin):
        await initialized_plugin.note_save(key="k", content="v1")
        await initialized_plugin.note_save(key="k", content="v2")
        loaded = await initialized_plugin.note_load(key="k")
        assert loaded["content"] == "v2"

    async def test_save_rejects_empty_key(self, initialized_plugin):
        result = await initialized_plugin.note_save(key="   ", content="x")
        assert "error" in result

    async def test_load_missing_note(self, initialized_plugin):
        result = await initialized_plugin.note_load(key="nope")
        assert "error" in result

    async def test_load_lists_keys_when_empty(self, initialized_plugin):
        await initialized_plugin.note_save(key="a", content="1")
        await initialized_plugin.note_save(key="b", content="22")
        result = await initialized_plugin.note_load(key="")
        assert result["count"] == 2
        keys = {k["key"] for k in result["keys"]}
        assert keys == {"a", "b"}

    async def test_save_enforces_size_cap(self, initialized_plugin):
        # max_bytes = 100 in fixture
        result = await initialized_plugin.note_save(key="big", content="x" * 101)
        assert "error" in result
        assert result["saved"] is False

    async def test_save_non_string_content_coerced(self, initialized_plugin):
        result = await initialized_plugin.note_save(key="num", content=12345)  # type: ignore[arg-type]
        assert result["saved"] is True
        loaded = await initialized_plugin.note_load(key="num")
        assert loaded["content"] == "12345"


class TestNoteDelete:
    async def test_delete_existing(self, initialized_plugin):
        await initialized_plugin.note_save(key="todie", content="x")
        result = await initialized_plugin.note_delete(key="todie")
        assert result["deleted"] is True
        assert result["remaining"] == 0
        # Subsequent load fails
        loaded = await initialized_plugin.note_load(key="todie")
        assert "error" in loaded

    async def test_delete_missing(self, initialized_plugin):
        result = await initialized_plugin.note_delete(key="ghost")
        assert result["deleted"] is False
