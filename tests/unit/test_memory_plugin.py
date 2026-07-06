# tests/unit/test_memory_plugin.py
"""Tests for the Memory built-in plugin.

Covers the in-session notes (note_save/note_load/note_delete) and the F6
long-term tools (memory_store/memory_recall): opt-in gating, mapping onto a
FAKE LongTermMemory, and graceful degradation. No real metastore is touched.
"""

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


# ---------------------------------------------------------------------------
# F6 long-term memory tools
# ---------------------------------------------------------------------------


class FakeLongTermMemory:
    """Fake of wairu.long_term_memory.LongTermMemory (no metastore writes)."""

    def __init__(self) -> None:
        self.stored: list[dict] = []
        self.recalled: list[tuple[str, int]] = []
        self.closed = False

    async def store(self, text, *, tags=None, importance=None, tier="semantic", session_id=None):
        self.stored.append(
            {"text": text, "tags": tags, "importance": importance, "tier": tier}
        )
        return {"id": f"ent-{len(self.stored)}", "stored": True}

    async def recall(self, query, top_k=5):
        self.recalled.append((query, top_k))
        return [{"id": "ent-1", "text": "remembered", "score": 0.9, "tags": []}]

    async def close(self):
        self.closed = True


async def _plugin_with_fake(config: dict | None = None) -> tuple[MemoryPlugin, FakeLongTermMemory]:
    plugin = MemoryPlugin(config={"long_term": True, **(config or {})})
    await plugin.initialize()
    fake = FakeLongTermMemory()
    plugin._long_term = fake
    return plugin, fake


class TestLongTermGating:
    async def test_disabled_by_default_hides_long_term_tools(self):
        plugin = MemoryPlugin(config={"long_term": False})
        await plugin.initialize()
        names = {t.name for t in plugin.get_tools()}
        assert names == {"note_save", "note_load", "note_delete"}

    async def test_enabled_advertises_long_term_tools(self, monkeypatch):
        # Force availability so the test is independent of the installed env
        # (wairu's CI runs without semantiscan).
        monkeypatch.setattr(
            "wairu.plugins.builtin.memory._semantiscan_available", lambda: True
        )
        plugin = MemoryPlugin(config={"long_term": True})
        await plugin.initialize()
        names = {t.name for t in plugin.get_tools()}
        assert names == {
            "note_save",
            "note_load",
            "note_delete",
            "memory_store",
            "memory_recall",
        }

    async def test_enabled_without_semantiscan_hides_tools(self, monkeypatch):
        monkeypatch.setattr(
            "wairu.plugins.builtin.memory._semantiscan_available", lambda: False
        )
        plugin = MemoryPlugin(config={"long_term": True})
        await plugin.initialize()
        names = {t.name for t in plugin.get_tools()}
        assert names == {"note_save", "note_load", "note_delete"}

    async def test_disabled_tools_return_friendly_error(self):
        plugin = MemoryPlugin(config={"long_term": False})
        await plugin.initialize()
        store = await plugin.memory_store("x")
        recall = await plugin.memory_recall("x")
        assert store["stored"] is False and "error" in store
        assert recall["memories"] == [] and "error" in recall

    async def test_get_long_term_memory_needs_llmcore(self, monkeypatch):
        monkeypatch.setattr(
            "wairu.plugins.builtin.memory._semantiscan_available", lambda: True
        )
        plugin = MemoryPlugin(config={"long_term": True})
        await plugin.initialize()
        assert await plugin.get_long_term_memory() is None  # no llmcore injected

    async def test_failed_build_cached(self, monkeypatch):
        monkeypatch.setattr(
            "wairu.plugins.builtin.memory._semantiscan_available", lambda: True
        )
        plugin = MemoryPlugin(config={"long_term": True})
        await plugin.initialize()
        plugin.set_llmcore(object())

        calls = {"n": 0}

        async def failing_build(llmcore, config):
            calls["n"] += 1
            return None

        monkeypatch.setattr(
            "wairu.long_term_memory.LongTermMemory.from_llmcore", failing_build
        )
        assert await plugin.get_long_term_memory() is None
        assert await plugin.get_long_term_memory() is None
        assert calls["n"] == 1  # build attempted at most once


class TestLongTermTools:
    async def test_memory_store_maps_tags_and_importance(self):
        plugin, fake = await _plugin_with_fake()
        result = await plugin.memory_store("prefer ruff", tags="style, lint", importance=0.8)
        assert result == {"id": "ent-1", "stored": True}
        assert fake.stored[0]["text"] == "prefer ruff"
        assert fake.stored[0]["tags"] == ["style", "lint"]
        assert fake.stored[0]["importance"] == 0.8

    async def test_memory_recall_maps_query(self):
        plugin, fake = await _plugin_with_fake()
        result = await plugin.memory_recall("lint prefs", top_k=3)
        assert fake.recalled == [("lint prefs", 3)]
        assert result["count"] == 1
        assert result["memories"][0]["text"] == "remembered"

    async def test_tool_errors_degrade(self):
        plugin, fake = await _plugin_with_fake()

        async def boom(*a, **k):
            raise RuntimeError("store down")

        fake.store = boom
        fake.recall = boom
        store = await plugin.memory_store("x")
        recall = await plugin.memory_recall("x")
        assert store["stored"] is False and "store down" in store["error"]
        assert recall["memories"] == [] and "store down" in recall["error"]

    async def test_shutdown_closes_service(self):
        plugin, fake = await _plugin_with_fake()
        await plugin.shutdown()
        assert fake.closed is True
        assert plugin._long_term is None

    async def test_notes_unaffected_by_long_term(self):
        plugin, _ = await _plugin_with_fake()
        saved = await plugin.note_save(key="k", content="v")
        assert saved["saved"] is True
        loaded = await plugin.note_load(key="k")
        assert loaded["content"] == "v"


# ---------------------------------------------------------------------------
# F6 session-config gate wiring (REPL / fly / headless seams)
# ---------------------------------------------------------------------------


def _user_config_opt_in(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """Simulate what the plugin's own user-config fallback would resolve."""
    from wairu.long_term_memory import LongTermMemoryConfig

    monkeypatch.setattr(
        "wairu.long_term_memory.load_long_term_memory_config",
        lambda config_path=None: LongTermMemoryConfig(enabled=enabled),
    )


class TestSessionConfigGateWiring:
    """The session seams inject the session-effective [wairu.memory] section,
    so the long-term gate honors --config instead of only the user config."""

    @pytest.fixture(autouse=True)
    def _semantiscan_present(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "wairu.plugins.builtin.memory._semantiscan_available", lambda: True
        )

    async def test_fly_session_config_disables_over_user_opt_in(self, monkeypatch):
        """--config leaving long_term=false wins over an opted-in user config."""
        from wairu.sessions.manager import AutonomousSession

        _user_config_opt_in(monkeypatch, enabled=True)
        session = AutonomousSession.__new__(AutonomousSession)
        session.session_id = "fly-gate-off"
        session._runtime_config = {"wairu": {"memory": {"long_term": False}}}
        session._plugin_registry = None

        await session._init_plugin_registry()

        plugin = session._plugin_registry.get("memory")
        assert plugin._lt_config.enabled is False
        assert "memory_store" not in {t.name for t in plugin.get_tools()}

    async def test_fly_session_config_enables_over_user_opt_out(self, monkeypatch):
        """--config with long_term=true works even when the user config is off."""
        from wairu.sessions.manager import AutonomousSession

        _user_config_opt_in(monkeypatch, enabled=False)
        session = AutonomousSession.__new__(AutonomousSession)
        session.session_id = "fly-gate-on"
        session._runtime_config = {"wairu": {"memory": {"long_term": True}}}
        session._plugin_registry = None

        await session._init_plugin_registry()

        plugin = session._plugin_registry.get("memory")
        assert plugin._lt_config.enabled is True
        assert "memory_store" in {t.name for t in plugin.get_tools()}

    async def test_repl_session_config_disables_over_user_opt_in(self, monkeypatch):
        from wairu.repl.session import REPLSession

        _user_config_opt_in(monkeypatch, enabled=True)
        session = REPLSession(session_id="repl-gate", enable_tui=False)
        session._config = {"wairu": {"memory": {"long_term": False}}}
        session._llmcore = object()

        await session._init_plugins_and_dispatcher()

        assert session._plugin_registry is not None
        plugin = session._plugin_registry.get("memory")
        assert plugin._lt_config.enabled is False
        assert "memory_store" not in {t.name for t in plugin.get_tools()}

    async def test_headless_load_tools_honors_run_config(self, monkeypatch):
        from wairu.cli.commands.print_cmd import _load_tools

        _user_config_opt_in(monkeypatch, enabled=True)
        registry, tools = await _load_tools(
            None, "sid", plugin_config={"memory": {"long_term": False}}
        )
        assert registry is not None
        plugin = registry.get("memory")
        assert plugin._lt_config.enabled is False
        assert "memory_store" not in {t.name for t in tools}
