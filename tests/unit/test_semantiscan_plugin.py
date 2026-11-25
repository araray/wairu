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
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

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
        api = AsyncMock()
        p._api = api
        await p.shutdown()
        await p.shutdown()
        api.close.assert_awaited_once()
        assert p._api is None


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
        initialized_plugin._api = MagicMock()
        initialized_plugin.set_llmcore(mock_llmcore)
        assert initialized_plugin._llmcore is mock_llmcore
        assert initialized_plugin._api is None


async def test_missing_semantiscan(initialized_plugin, monkeypatch):
    initialized_plugin.set_llmcore(object())
    monkeypatch.setitem(sys.modules, "semantiscan.api", None)
    result = await initialized_plugin.search_code("hello")
    assert result["status"] == "error"
    assert "Install semantiscan" in result["error"]


async def test_missing_shared_client(initialized_plugin):
    result = await initialized_plugin.get_context("question")
    assert result["status"] == "error"
    assert "LLMCore" in result["error"]


async def test_backend_error(initialized_plugin):
    initialized_plugin._api = AsyncMock()
    initialized_plugin._api.retrieve.side_effect = RuntimeError("DB offline")
    assert (await initialized_plugin.search_code("query"))["error"] == "DB offline"


async def test_directory_not_found(initialized_plugin, tmp_path):
    result = await initialized_plugin.index_code(str(tmp_path / "absent"))
    assert result["status"] == "error"
    assert "not found" in result["error"].lower()


async def test_context_parameters_reach_facade(initialized_plugin):
    QueryResult = pytest.importorskip("semantiscan.models.queries").QueryResult

    api = AsyncMock()
    sources = [{"source_file": "example.py", "citation": {"start_line": 7}}]
    api.ask.return_value = QueryResult(answer="answer", sources=sources)
    initialized_plugin._api = api
    result = await initialized_plugin.get_context("question", top_k=3, collection="review")
    assert (result["answer"], result["sources"], result["chunks_used"]) == ("answer", sources, 1)
    api.ask.assert_awaited_once_with(
        "question",
        collection="review",
        top_k=3,
        strategy="hybrid",
        retrieval_config={"strategy": "hybrid"},
        rewrite_query=True,
        max_context_tokens=8000,
    )


async def test_index_failure_preserves_partial_stats(initialized_plugin, tmp_path):
    IndexStats = pytest.importorskip("semantiscan.models.collections").IndexStats

    initialized_plugin._api = AsyncMock()
    initialized_plugin._api.index_codebase.return_value = IndexStats(
        files_processed=2, chunks_embedded=3, files_errored=1, errors=["encoding error"]
    )
    result = await initialized_plugin.index_code(str(tmp_path))
    assert result["status"] == "error"
    assert result["collection"] == "test-collection"
    assert (result["chunks_stored"], result["files_processed"]) == (3, 2)
    assert result["errors"] == ["encoding error"]


async def test_index_and_retrieve_with_bound_facade(tmp_path, monkeypatch):
    SemantiscanAPI = pytest.importorskip("semantiscan.api").SemantiscanAPI
    from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder

    api = SemantiscanAPI(storage=InMemoryVectorStore(), embedder=SimpleEmbedder(dim=16))
    factory = MagicMock(return_value=api)
    monkeypatch.setattr(SemantiscanAPI, "from_llmcore", factory)
    plugin = SemantiscanPlugin(config={"strategy": "vector", "collection": "default"})
    await plugin.initialize()
    client = SimpleNamespace()
    plugin.set_llmcore(client)
    factory.assert_not_called()
    (tmp_path / "sample.py").write_text("def double(value):\n    return 2 * value\n")
    indexed = await plugin.index_code(str(tmp_path), collection="review")
    assert indexed["status"] == "success", indexed
    assert indexed["files_processed"] == 1 and indexed["chunks_stored"] > 0, indexed
    result = await plugin.search_code("double", top_k=1, collection="review")
    assert result["status"] == "success" and result["count"] == 1, result
    chunk = result["results"][0]
    assert chunk["file_path"].endswith("sample.py")
    assert "double" in chunk["content"]
    assert chunk["citation"]["source"].endswith("sample.py")
    factory.assert_called_once()
    (client_view,) = factory.call_args.args
    assert client_view.client is client
    assert factory.call_args.kwargs == {"auto_memory": False, "config": plugin._get_config_dict()}
    await plugin.shutdown()


async def test_standalone_code_context_meters_both_chat_calls_on_the_serving_route(tmp_path, monkeypatch):
    pytest.importorskip("semantiscan.api")
    from semantiscan.adapters.llmcore_adapter import LLMCoreLLMAdapter
    from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
    from semantiscan.api import SemantiscanAPI

    from wairu.sessions.tool_routes import (
        ToolRoute,
        capture_provider_tool_usage,
        provider_tool_scope,
    )

    workspace = tmp_path / "source"
    workspace.mkdir()
    (workspace / "example.py").write_text("def normalize_count(value):\n    return max(0, value)\n")

    def facade(client, *, config, auto_memory):
        assert auto_memory is False
        return SemantiscanAPI(storage=InMemoryVectorStore(), embedder=SimpleEmbedder(dim=16),
                              llm=LLMCoreLLMAdapter(client), config=config)

    monkeypatch.setattr(SemantiscanAPI, "from_llmcore", facade)
    usage = SimpleNamespace(provider="gateway", model="team/review-model", configured_instance="selected",
                            prompt_tokens=13, completion_tokens=7, reported_cost_usd=0.001)
    client = SimpleNamespace(chat=AsyncMock(side_effect=AssertionError("Unmetered chat")),
                             chat_with_usage=AsyncMock(side_effect=[("normalize_count", usage), ("Verified answer.", usage)]),
                             get_available_providers=lambda: ["selected"])
    plugin = SemantiscanPlugin(config={"collection": "review", "strategy": "vector"})
    await plugin.initialize()
    plugin.set_llmcore(client)
    assert (await plugin.index_code(str(workspace)))["status"] == "success"
    observed = []
    with (
        provider_tool_scope(ToolRoute("selected", "team/review-model"),
                            observe_usage=lambda tool, sample: observed.append((tool, sample))),
        capture_provider_tool_usage("get_context") as calls,
    ):
        result = await plugin.get_context("What happens to negative counts?")
    assert result["answer"] == "Verified answer." and result["chunks_used"] == 1
    assert observed == [("get_context", usage)] * 2
    assert len(calls) == 2 and all(call["completion_tokens"] == 7 for call in calls)
    requests = [call.kwargs for call in client.chat_with_usage.await_args_list]
    assert "Rewrite" in requests[0]["message"] and "normalize_count" in requests[1]["message"]
    for request in requests:
        assert request["target"] == "selected:team/review-model#selected"
        assert request["provider_name"] == "selected" and request["model_name"] == "team/review-model"
        assert request["save_session"] is False and request["enable_rag"] is False

    client.chat_with_usage.reset_mock(side_effect=True)
    client.chat_with_usage.return_value = ("normalize_count returns a nonnegative value.", usage)
    observed.clear()
    with (
        provider_tool_scope(ToolRoute("selected", "team/review-model"),
                            observe_usage=lambda tool, sample: observed.append((tool, sample))),
        capture_provider_tool_usage("search_code") as retrieval_calls,
    ):
        hits = await plugin.search_code("negative counts", strategy="hyde", top_k=1)
    assert hits["status"] == "success" and hits["count"] == 1
    assert len(retrieval_calls) == 3 and observed == [("search_code", usage)] * 3
    assert all(call.kwargs["target"] == "selected:team/review-model#selected"
               for call in client.chat_with_usage.await_args_list)
    client.chat.assert_not_awaited()
    await plugin.shutdown()
