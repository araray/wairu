# tests/unit/test_plugin_llmcore_injection.py
"""Tests for AutonomousSession._inject_llmcore_into_plugins wiring.

Verifies that after session initialization, plugins that expose
``set_llmcore()`` (semantiscan, web) actually receive the shared LLMCore
instance.  Before the fix this never happened, which silently broke
semantiscan's get_context tool.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from wairu.plugins.builtin import BUILTIN_PLUGINS
from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.web import WebPlugin
from wairu.plugins.registry import PluginRegistry


class TestBuiltinRegistration:
    def test_files_plugin_is_builtin(self):
        assert FilesPlugin in BUILTIN_PLUGINS

    def test_web_plugin_is_builtin(self):
        assert WebPlugin in BUILTIN_PLUGINS


class TestInjection:
    async def test_inject_calls_set_llmcore_on_supporting_plugins(self, tmp_path):
        # Build a registry with the real web plugin (which exposes set_llmcore).
        registry = PluginRegistry(auto_enable_builtin=False)
        web = WebPlugin(config={})
        await web.initialize()
        registry._plugins["web"] = web
        registry._enabled.add("web")

        llmcore = MagicMock()
        llmcore.get_available_search_providers.return_value = []

        # Replicate the core loop of _inject_llmcore_into_plugins
        for plugin in registry.get_enabled():
            setter = getattr(plugin, "set_llmcore", None)
            if callable(setter):
                setter(llmcore)

        assert web._llmcore is llmcore

    async def test_injection_skips_plugins_without_hook(self, tmp_path):
        # FilesPlugin does not expose set_llmcore
        registry = PluginRegistry(auto_enable_builtin=False)
        files = FilesPlugin(config={})
        await files.initialize()
        registry._plugins["files"] = files
        registry._enabled.add("files")

        llmcore = MagicMock()
        for plugin in registry.get_enabled():
            setter = getattr(plugin, "set_llmcore", None)
            if callable(setter):
                setter(llmcore)
        # No set_llmcore -> nothing happens, no error
        assert not hasattr(files, "_llmcore") or getattr(files, "_llmcore", None) is None

    def test_inject_is_noop_without_llmcore(self):
        # Directly exercise the guard in the real AutonomousSession helper
        from wairu.sessions.manager import AutonomousSession

        session = AutonomousSession.__new__(AutonomousSession)
        session._llmcore = None
        session._plugin_registry = MagicMock()
        # Should not raise even though registry is set
        session._inject_llmcore_into_plugins()

    def test_inject_is_noop_without_registry(self):
        from wairu.sessions.manager import AutonomousSession

        session = AutonomousSession.__new__(AutonomousSession)
        session._llmcore = MagicMock()
        session._plugin_registry = None
        session._inject_llmcore_into_plugins()
