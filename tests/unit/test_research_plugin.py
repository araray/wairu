# tests/unit/test_research_plugin.py
"""Tests for the F9 Research plugin (get_sources, format_citations)."""

from __future__ import annotations

import pytest

from wairu.plugins.builtin.research import ResearchPlugin
from wairu.sessions.research_state import make_source


@pytest.fixture
async def enabled_plugin() -> ResearchPlugin:
    plugin = ResearchPlugin(config={"enabled": True})
    await plugin.initialize()
    return plugin


@pytest.fixture
async def disabled_plugin() -> ResearchPlugin:
    plugin = ResearchPlugin(config={})
    await plugin.initialize()
    return plugin


class TestGating:
    async def test_disabled_advertises_no_tools(self, disabled_plugin):
        assert disabled_plugin.get_tools() == []

    async def test_enabled_advertises_tools(self, enabled_plugin):
        names = {t.name for t in enabled_plugin.get_tools()}
        assert {"get_sources", "format_citations"} <= names


class TestGetSources:
    async def test_returns_injected_sources(self, enabled_plugin):
        sources = [make_source("http://a.com/1", title="A")]
        enabled_plugin.set_research_state(lambda: sources)
        out = await enabled_plugin.get_sources()
        assert out["status"] == "success"
        assert out["count"] == 1
        assert out["sources"][0]["url"] == "http://a.com/1"

    async def test_no_accessor_yields_empty(self, enabled_plugin):
        out = await enabled_plugin.get_sources()
        assert out["count"] == 0
        assert out["sources"] == []

    async def test_accessor_error_is_swallowed(self, enabled_plugin):
        def _boom() -> list:
            raise RuntimeError("nope")

        enabled_plugin.set_research_state(_boom)
        out = await enabled_plugin.get_sources()
        assert out["count"] == 0


class TestFormatCitations:
    async def test_numbered_citations_from_deduped_sources(self, enabled_plugin):
        sources = [
            make_source("http://a.com/1", title="First"),
            make_source("http://b.com/2", title="Second"),
        ]
        enabled_plugin.set_research_state(lambda: sources)
        out = await enabled_plugin.format_citations()
        assert out["count"] == 2
        assert out["citations"][0]["n"] == 1
        assert out["citations"][1]["n"] == 2
        # off-by-one-safe: [2] maps to the 2nd source.
        assert out["citations"][1]["url"] == "http://b.com/2"
        assert out["text"].splitlines()[0].startswith("[1] First — http://a.com/1")

    async def test_accessed_stamp_forwarded(self, enabled_plugin):
        enabled_plugin.set_research_state(lambda: [make_source("http://a.com", title="T")])
        out = await enabled_plugin.format_citations(accessed="2026-07-04")
        assert "(accessed 2026-07-04)" in out["text"]

    async def test_empty_sources(self, enabled_plugin):
        out = await enabled_plugin.format_citations()
        assert out["count"] == 0
        assert out["text"] == ""


class TestBuiltinRegistration:
    def test_research_plugin_in_builtin_list(self):
        from wairu.plugins.builtin import BUILTIN_PLUGINS

        assert ResearchPlugin in BUILTIN_PLUGINS
