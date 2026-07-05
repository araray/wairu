# tests/unit/test_semantiscan_plugin.py
"""
Tests for the Semantiscan Built-in Plugin.

Covers:
- Plugin metadata and construction
- Tool discovery (index_code, search_code, get_context)
- Lazy pipeline initialization
- set_llmcore injection
- Error handling (missing semantiscan, missing llmcore, indexing failures)
- search_code result formatting
- get_context with mock pipeline
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from wairu.plugins.builtin.semantiscan import SemantiscanPlugin

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def plugin():
    """Create and initialize a SemantiscanPlugin."""
    p = SemantiscanPlugin(
        config={
            "collection": "test-collection",
            "target_path": "/tmp/test-repo",
            "top_k": 5,
        }
    )
    return p


@pytest.fixture
async def initialized_plugin(plugin):
    """Plugin after initialize() has been called."""
    await plugin.initialize()
    return plugin


# =============================================================================
# Metadata & Construction
# =============================================================================


class TestPluginMetadata:
    """Tests for plugin identification."""

    def test_name(self):
        p = SemantiscanPlugin()
        assert p.name == "semantiscan"

    def test_version(self):
        p = SemantiscanPlugin()
        assert p.version == "1.0.0"

    def test_tags(self):
        p = SemantiscanPlugin()
        assert "rag" in p.tags
        assert "builtin" in p.tags

    def test_metadata(self):
        p = SemantiscanPlugin()
        meta = p.get_metadata()
        assert meta.name == "semantiscan"
        assert meta.version == "1.0.0"


# =============================================================================
# Initialization
# =============================================================================


class TestInitialization:
    """Tests for plugin initialization."""

    @pytest.mark.asyncio
    async def test_initialize_defaults(self):
        """Default config values are applied."""
        p = SemantiscanPlugin()
        await p.initialize()
        assert p.collection == "default"
        assert p.top_k == 10
        assert p._initialized is True

    @pytest.mark.asyncio
    async def test_initialize_custom_config(self, plugin):
        """Custom config is read correctly."""
        await plugin.initialize()
        assert plugin.collection == "test-collection"
        assert plugin.top_k == 5
        assert plugin.target_path == "/tmp/test-repo"

    @pytest.mark.asyncio
    async def test_shutdown(self, initialized_plugin):
        """Shutdown clears pipeline references."""
        p = initialized_plugin
        p._ingest_pipeline = MagicMock()
        p._query_pipeline = MagicMock()
        await p.shutdown()
        assert p._ingest_pipeline is None
        assert p._query_pipeline is None


# =============================================================================
# Config dict / strategy vocabulary translation
# =============================================================================


class TestConfigStrategyTranslation:
    """_get_config_dict must only write config-model-valid strategy literals.

    The plugin's `strategy` key uses the retrieve()-kwarg vocabulary
    ("vector", "multi_query", ...); semantiscan's validated RetrievalConfig
    only accepts {dense, sparse, hybrid, hyde, multiquery}.  Writing an
    untranslated value raises pydantic ValidationError at pipeline
    construction and breaks every tool.
    """

    @staticmethod
    async def _config_for(strategy: str) -> dict:
        p = SemantiscanPlugin(config={"strategy": strategy})
        await p.initialize()
        return p._get_config_dict()

    @pytest.mark.asyncio
    async def test_vector_translates_to_dense(self):
        cfg = await self._config_for("vector")
        assert cfg["retrieval"]["strategy"] == "dense"

    @pytest.mark.asyncio
    async def test_multi_query_translates_to_multiquery(self):
        cfg = await self._config_for("multi_query")
        assert cfg["retrieval"]["strategy"] == "multiquery"

    @pytest.mark.asyncio
    async def test_config_literals_pass_through(self):
        for strategy in ("dense", "sparse", "hybrid", "hyde", "multiquery"):
            cfg = await self._config_for(strategy)
            assert cfg["retrieval"]["strategy"] == strategy

    @pytest.mark.asyncio
    async def test_untranslatable_strategy_not_written_into_config(self):
        cfg = await self._config_for("graph_enhanced")
        assert "strategy" not in cfg.get("retrieval", {})

    @pytest.mark.asyncio
    async def test_untranslatable_strategy_keeps_passthrough_config(self):
        p = SemantiscanPlugin(
            config={
                "strategy": "sota",
                "semantiscan_config": {"retrieval": {"strategy": "hybrid", "top_k": 3}},
            }
        )
        await p.initialize()
        cfg = p._get_config_dict()
        # The raw passthrough section is preserved untouched.
        assert cfg["retrieval"] == {"strategy": "hybrid", "top_k": 3}


# =============================================================================
# Tool Discovery
# =============================================================================


class TestToolDiscovery:
    """Tests for tool registration."""

    @pytest.mark.asyncio
    async def test_discovers_three_tools(self, initialized_plugin):
        """Plugin provides index_code, search_code, get_context."""
        tools = initialized_plugin.get_tools()
        tool_names = {t.name for t in tools}
        assert "index_code" in tool_names
        assert "search_code" in tool_names
        assert "get_context" in tool_names

    @pytest.mark.asyncio
    async def test_index_code_requires_approval(self, initialized_plugin):
        """index_code requires HITL approval."""
        tools = initialized_plugin.get_tools()
        index_tool = next(t for t in tools if t.name == "index_code")
        assert index_tool.requires_approval is True
        assert index_tool.risk_level == "medium"

    @pytest.mark.asyncio
    async def test_search_code_low_risk(self, initialized_plugin):
        """search_code is low risk, no approval needed."""
        tools = initialized_plugin.get_tools()
        search_tool = next(t for t in tools if t.name == "search_code")
        assert search_tool.requires_approval is False
        assert search_tool.risk_level == "low"


# =============================================================================
# LLMCore Injection
# =============================================================================


class TestLLMCoreInjection:
    """Tests for set_llmcore()."""

    @pytest.mark.asyncio
    async def test_set_llmcore(self, initialized_plugin):
        """set_llmcore() stores and invalidates cached pipelines."""
        mock_llmcore = MagicMock()
        initialized_plugin._query_pipeline = MagicMock()

        initialized_plugin.set_llmcore(mock_llmcore)
        assert initialized_plugin._llmcore is mock_llmcore
        assert initialized_plugin._query_pipeline is None  # Invalidated


# =============================================================================
# search_code Tool
# =============================================================================


class TestSearchCode:
    """Tests for the search_code tool."""

    @pytest.mark.asyncio
    async def test_semantiscan_not_installed(self, initialized_plugin):
        """Returns error when semantiscan is not importable."""
        initialized_plugin._semantiscan_available = False
        result = await initialized_plugin.search_code(query="hello")
        assert result["status"] == "error"
        assert "not installed" in result["error"]

    @pytest.mark.asyncio
    async def test_search_returns_results(self, initialized_plugin):
        """search_code returns formatted results from pipeline."""
        mock_chunk = MagicMock()
        mock_chunk.content = "def hello(): pass"
        mock_chunk.file_path = "src/main.py"
        mock_chunk.score = 0.95
        mock_chunk.start_line = 10
        mock_chunk.end_line = 12
        mock_chunk.chunk_type = "function"
        mock_chunk.language = "python"

        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = [mock_chunk]

        initialized_plugin._query_pipeline = mock_pipeline
        initialized_plugin._semantiscan_available = True

        result = await initialized_plugin.search_code(query="hello function")
        assert result["status"] == "success"
        assert result["count"] == 1
        assert result["results"][0]["file_path"] == "src/main.py"
        assert result["results"][0]["score"] == 0.95
        assert result["results"][0]["language"] == "python"

    @pytest.mark.asyncio
    async def test_search_preserves_citations(self, initialized_plugin):
        """search_code surfaces semantiscan typed citation payloads."""
        citation = {
            "source": "src/auth.py",
            "source_file": "src/auth.py",
            "start_line": 7,
            "end_line": 11,
            "chunk_pid": "pid:chunk-auth",
            "chunk_entity_id": "entity-auth",
        }

        class Chunk:
            content = "def authenticate(): pass"
            file_path = "src/auth.py"
            score = 0.91
            start_line = 7
            end_line = 11

            def __init__(self):
                self.citation = citation

        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = [Chunk()]

        initialized_plugin._query_pipeline = mock_pipeline
        initialized_plugin._semantiscan_available = True

        result = await initialized_plugin.search_code(query="auth")

        assert result["status"] == "success"
        assert result["results"][0]["citation"] == citation

    @pytest.mark.asyncio
    async def test_search_exception_handled(self, initialized_plugin):
        """Pipeline exceptions produce error dict, not crash."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.side_effect = RuntimeError("DB offline")

        initialized_plugin._query_pipeline = mock_pipeline
        initialized_plugin._semantiscan_available = True

        result = await initialized_plugin.search_code(query="test")
        assert result["status"] == "error"
        assert "DB offline" in result["error"]


# =============================================================================
# get_context Tool
# =============================================================================


class TestGetContext:
    """Tests for the get_context tool."""

    @pytest.mark.asyncio
    async def test_no_llmcore(self, initialized_plugin):
        """Returns error when llmcore is not configured."""
        initialized_plugin._llmcore = None
        initialized_plugin._semantiscan_available = True
        initialized_plugin._query_pipeline = MagicMock()

        result = await initialized_plugin.get_context(query="how does auth work?")
        assert result["status"] == "error"
        assert "LLMCore" in result["error"]

    @pytest.mark.asyncio
    async def test_get_context_success(self, initialized_plugin):
        """get_context returns LLM-generated answer."""
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {
            "answer": "Auth uses JWT tokens.",
            "sources": ["auth.py"],
        }

        initialized_plugin._query_pipeline = mock_pipeline
        initialized_plugin._semantiscan_available = True
        initialized_plugin._llmcore = MagicMock()

        result = await initialized_plugin.get_context(query="how does auth work?")
        assert result["status"] == "success"
        assert result["answer"] == "Auth uses JWT tokens."

    @pytest.mark.asyncio
    async def test_get_context_serializes_object_result(self, initialized_plugin):
        """get_context accepts object-style semantiscan QueryResult responses."""

        class QueryResult:
            def to_dict(self):
                return {
                    "answer": "Auth uses JWT tokens.",
                    "sources": [
                        {
                            "source_file": "src/auth.py",
                            "citation": {
                                "source": "src/auth.py",
                                "start_line": 7,
                                "end_line": 11,
                            },
                        }
                    ],
                }

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = QueryResult()

        initialized_plugin._query_pipeline = mock_pipeline
        initialized_plugin._semantiscan_available = True
        initialized_plugin._llmcore = MagicMock()

        result = await initialized_plugin.get_context(query="how does auth work?")

        assert result["status"] == "success"
        assert result["sources"][0]["citation"] == {
            "source": "src/auth.py",
            "start_line": 7,
            "end_line": 11,
        }

    @pytest.mark.asyncio
    async def test_get_context_omits_top_k_for_legacy_query_pipeline(self, initialized_plugin):
        """Current semantiscan QueryPipeline.run() does not accept top_k."""

        class LegacyPipeline:
            def __init__(self):
                self.calls = []

            def run(self, query):
                self.calls.append({"query": query})
                return {"answer": "legacy answer"}

        pipeline = LegacyPipeline()
        initialized_plugin._query_pipeline = pipeline
        initialized_plugin._semantiscan_available = True
        initialized_plugin._llmcore = MagicMock()

        result = await initialized_plugin.get_context(query="how does auth work?", top_k=3)

        assert result["status"] == "success"
        assert result["answer"] == "legacy answer"
        assert pipeline.calls == [{"query": "how does auth work?"}]


# =============================================================================
# index_code Tool
# =============================================================================


class TestIndexCode:
    """Tests for the index_code tool."""

    @pytest.mark.asyncio
    async def test_directory_not_found(self, initialized_plugin):
        """Returns error for non-existent directory."""
        initialized_plugin._semantiscan_available = True
        initialized_plugin._ingest_pipeline = MagicMock()

        result = await initialized_plugin.index_code(target_path="/nonexistent/path/12345")
        assert result["status"] == "error"
        assert "not found" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_index_success(self, initialized_plugin, tmp_path):
        """Successful indexing returns stats."""
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {
            "files_processed": 42,
            "chunks_stored": 128,
        }

        initialized_plugin._ingest_pipeline = mock_pipeline
        initialized_plugin._semantiscan_available = True

        result = await initialized_plugin.index_code(target_path=str(tmp_path))
        assert result["status"] == "success"
        assert result["files_processed"] == 42
