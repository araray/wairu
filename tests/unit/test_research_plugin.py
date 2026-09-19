# tests/unit/test_research_plugin.py
"""Tests for the F9 Research plugin (get_sources, format_citations)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from wairu.plugins.builtin.research import ResearchPlugin
from wairu.sessions.research_corpus import research_collection_name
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


class _VerifyCorpus:
    """Fake per-run corpus that returns a fixed hit for verification retrieval."""

    def __init__(self, collection: str, hits) -> None:
        self.collection = collection
        self._hits = hits
        self.created = False
        self.queried: list[str] = []

    async def create(self) -> None:
        self.created = True

    async def retrieve(self, *, query: str, top_k: int, strategy: str):
        self.queried.append(query)
        return list(self._hits)

    async def delete(self) -> None:
        pass


class TestResearchVerifyGating:
    async def test_verify_advertised_when_enabled(self, enabled_plugin):
        names = {t.name for t in enabled_plugin.get_tools()}
        assert "research_verify" in names

    async def test_verify_hidden_when_disabled(self, disabled_plugin):
        assert disabled_plugin.get_tools() == []


class TestResearchVerifyDecisions:
    def _sources(self):
        return [
            make_source(
                "http://a.com/rlhf",
                title="RLHF overview",
                snippet="RLHF aligns language models with human preference reward",
            ),
        ]

    async def test_supported_from_matching_source(self, enabled_plugin):
        sources = self._sources()
        enabled_plugin.set_research_state(lambda: sources)
        out = await enabled_plugin.research_verify(
            claims=["RLHF aligns language models with human preference reward signals"]
        )
        assert out["status"] == "success"
        assert out["count"] == 1
        v = out["verifications"][0]
        assert v["status"] == "supported"
        assert v["source_ids"] == [sources[0]["id"]]

    async def test_uncertain_without_corpus_and_no_match(self, enabled_plugin):
        enabled_plugin.set_research_state(lambda: self._sources())
        out = await enabled_plugin.research_verify(claims=["Photosynthesis powers jet engines"])
        assert out["verifications"][0]["status"] == "uncertain"

    async def test_auto_extracts_claims_from_memory(self, enabled_plugin):
        sources = self._sources()
        enabled_plugin.set_research_state(lambda: sources)
        enabled_plugin.set_research_memory(
            lambda: {
                "synthesis_draft": (
                    "- RLHF aligns language models with human preference reward signals.\n"
                    "- Photosynthesis powers jet engines somehow anyway."
                ),
                "findings": [],
            }
        )
        out = await enabled_plugin.research_verify()
        assert out["count"] == 2
        statuses = {v["claim"].split()[0]: v["status"] for v in out["verifications"]}
        assert statuses["RLHF"] == "supported"
        assert statuses["Photosynthesis"] == "uncertain"

    async def test_no_claims_yields_empty(self, enabled_plugin):
        enabled_plugin.set_research_state(lambda: [])
        out = await enabled_plugin.research_verify(claims=[])
        assert out["status"] == "success"
        assert out["count"] == 0
        assert out["verifications"] == []


class TestResearchVerifyWithCorpus:
    async def _plugin(self, hits):
        plugin = ResearchPlugin(config={"enabled": True, "ingest": True, "run_id": "run-xyz"})
        await plugin.initialize()
        corpus = _VerifyCorpus(research_collection_name("run-xyz"), hits)
        plugin._corpus_override = corpus
        return plugin, corpus

    async def test_supported_via_grounded_corpus_hit(self):
        hits = [
            SimpleNamespace(
                content="detailed passage",
                source_file="doc.pdf",
                score=0.9,
                start_line=1,
                end_line=2,
                chunk_id="c1",
            )
        ]
        plugin, corpus = await self._plugin(hits)
        # Link the ingested doc so the hit carries a source id.
        plugin._register_ingested("http://c.com/doc.pdf", "doc.pdf", 1)
        plugin.set_research_state(lambda: [])
        out = await plugin.research_verify(claims=["some claim about the subject"])
        v = out["verifications"][0]
        assert v["status"] == "supported"
        assert v["source_ids"]  # a corpus-derived source id was attached
        assert corpus.queried == ["some claim about the subject"]

    async def test_unsupported_when_corpus_returns_nothing(self):
        plugin, corpus = await self._plugin(hits=[])
        plugin.set_research_state(lambda: [])
        out = await plugin.research_verify(claims=["an ungrounded assertion here"])
        assert out["verifications"][0]["status"] == "unsupported"
        assert corpus.queried == ["an ungrounded assertion here"]


class TestBuiltinRegistration:
    def test_research_plugin_in_builtin_list(self):
        from wairu.plugins.builtin import BUILTIN_PLUGINS

        assert ResearchPlugin in BUILTIN_PLUGINS
