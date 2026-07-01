# tests/unit/test_todos_plugin.py
"""Tests for the Todos built-in plugin (todo_write, todo_read)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from wairu.plugins.builtin.todos import TodosPlugin


@pytest.fixture
def plugin() -> TodosPlugin:
    return TodosPlugin(config={"max_items": 5})


@pytest.fixture
async def initialized_plugin(plugin: TodosPlugin) -> TodosPlugin:
    await plugin.initialize()
    return plugin


class TestPluginMetadata:
    def test_name(self):
        assert TodosPlugin().name == "todos"

    def test_tags(self):
        assert "planning" in TodosPlugin().tags
        assert "builtin" in TodosPlugin().tags


class TestTodoWrite:
    async def test_write_assigns_ids_and_defaults(self, initialized_plugin):
        result = await initialized_plugin.todo_write(
            todos=[
                {"content": "first step"},
                {"content": "second step", "status": "in_progress"},
            ]
        )
        assert result["count"] == 2
        ids = [t["id"] for t in result["todos"]]
        assert ids == ["1", "2"]
        assert result["todos"][0]["status"] == "pending"
        assert result["todos"][1]["status"] == "in_progress"

    async def test_write_preserves_explicit_ids(self, initialized_plugin):
        result = await initialized_plugin.todo_write(
            todos=[{"id": "alpha", "content": "x"}]
        )
        assert result["todos"][0]["id"] == "alpha"

    async def test_write_enforces_single_in_progress(self, initialized_plugin):
        result = await initialized_plugin.todo_write(
            todos=[
                {"content": "a", "status": "in_progress"},
                {"content": "b", "status": "in_progress"},
                {"content": "c", "status": "in_progress"},
            ]
        )
        in_progress = [t for t in result["todos"] if t["status"] == "in_progress"]
        assert len(in_progress) == 1
        assert in_progress[0]["content"] == "a"

    async def test_write_rejects_empty_content(self, initialized_plugin):
        result = await initialized_plugin.todo_write(todos=[{"content": "   "}])
        assert "error" in result

    async def test_write_rejects_invalid_status(self, initialized_plugin):
        result = await initialized_plugin.todo_write(
            todos=[{"content": "x", "status": "banana"}]
        )
        assert "error" in result

    async def test_write_rejects_non_list(self, initialized_plugin):
        result = await initialized_plugin.todo_write(todos="not a list")  # type: ignore[arg-type]
        assert "error" in result

    async def test_write_caps_max_items(self, initialized_plugin):
        result = await initialized_plugin.todo_write(
            todos=[{"content": f"step {i}"} for i in range(10)]
        )
        assert result["count"] == 5  # max_items fixture = 5


class TestTodoRead:
    async def test_read_empty(self, initialized_plugin):
        result = await initialized_plugin.todo_read()
        assert result["count"] == 0
        assert result["todos"] == []

    async def test_read_after_write(self, initialized_plugin):
        await initialized_plugin.todo_write(
            todos=[{"content": "a"}, {"content": "b"}]
        )
        result = await initialized_plugin.todo_read()
        assert result["count"] == 2
        assert result["todos"][0]["content"] == "a"

    async def test_write_replaces_atomically(self, initialized_plugin):
        await initialized_plugin.todo_write(todos=[{"content": "old"}])
        await initialized_plugin.todo_write(todos=[{"content": "new1"}, {"content": "new2"}])
        result = await initialized_plugin.todo_read()
        contents = [t["content"] for t in result["todos"]]
        assert contents == ["new1", "new2"]
        assert "old" not in contents
