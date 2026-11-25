# tests/unit/test_web_plugin.py
"""Tests for the Web built-in plugin (web_search, web_fetch)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from wairu.plugins.builtin.web import WebPlugin, decide_search_route
from wairu.sessions.tool_routes import ToolRoute, provider_tool_scope


@pytest.fixture
def plugin() -> WebPlugin:
    return WebPlugin(config={"default_count": 5, "fetch_max_chars": 1000})


@pytest.fixture
async def initialized_plugin(plugin: WebPlugin) -> WebPlugin:
    await plugin.initialize()
    return plugin


class TestPluginMetadata:
    def test_name(self):
        assert WebPlugin().name == "web"

    def test_tags(self):
        assert "web" in WebPlugin().tags
        assert "builtin" in WebPlugin().tags


class TestWebSearch:
    async def test_no_provider_uses_fallback(self, initialized_plugin, monkeypatch):
        # No llmcore injected -> fallback path. Monkeypatch fallback to avoid real HTTP.
        async def fake_ddg(self, query, count):
            return {
                "status": "success",
                "query": query,
                "provider": "duckduckgo-fallback",
                "count": 1,
                "results": [{"title": "T", "url": "http://x", "snippet": "S"}],
            }

        monkeypatch.setattr(WebPlugin, "_fallback_duckduckgo", fake_ddg)
        result = await initialized_plugin.web_search(query="test")
        assert result["status"] == "success"
        assert result["count"] == 1
        assert result["results"][0]["title"] == "T"

    async def test_provider_success(self, initialized_plugin):
        # Inject a mock llmcore with a configured search provider.
        item = MagicMock(title="Result", url="http://r", description="snippet")
        search_result = MagicMock(items=[item], provider="serper", engine="google")
        llmcore = MagicMock()
        llmcore.get_available_search_providers.return_value = ["serper"]
        llmcore.get_search_provider.return_value = MagicMock()
        llmcore.web_search = AsyncMock(return_value=search_result)
        initialized_plugin.set_llmcore(llmcore)

        result = await initialized_plugin.web_search(query="rlhf", count=3)
        assert result["status"] == "success"
        assert result["count"] == 1
        assert result["results"][0]["title"] == "Result"
        assert result["results"][0]["url"] == "http://r"
        llmcore.web_search.assert_awaited_once()

    async def test_provider_not_implemented_falls_back(self, initialized_plugin, monkeypatch):
        llmcore = MagicMock()
        llmcore.get_available_search_providers.return_value = ["serper"]
        llmcore.get_search_provider.return_value = MagicMock()
        llmcore.web_search = AsyncMock(side_effect=NotImplementedError("nope"))
        initialized_plugin.set_llmcore(llmcore)

        called = {"flag": False}

        async def fake_ddg(self, query, count):
            called["flag"] = True
            return {"status": "success", "query": query, "count": 0, "results": []}

        monkeypatch.setattr(WebPlugin, "_fallback_duckduckgo", fake_ddg)
        result = await initialized_plugin.web_search(query="x")
        assert called["flag"] is True
        assert result["status"] == "success"


class TestWebFetch:
    async def test_no_provider_curl_fallback(self, initialized_plugin, monkeypatch):
        async def fake_curl(self, url, max_chars):
            return {
                "status": "success",
                "url": url,
                "content": "hello world",
                "content_type": "text/plain",
                "bytes": 11,
                "truncated": False,
            }

        monkeypatch.setattr(WebPlugin, "_fallback_curl", fake_curl)
        result = await initialized_plugin.web_fetch(url="http://example.com")
        assert result["status"] == "success"
        assert result["content"] == "hello world"

    async def test_provider_scrape_success(self, initialized_plugin):
        scraped = MagicMock(content="<p>Hi</p>", provider="brightdata")
        llmcore = MagicMock()
        llmcore.get_available_search_providers.return_value = ["brightdata"]
        provider_mock = MagicMock()
        provider_mock.supports = MagicMock(return_value=True)
        llmcore.get_search_provider.return_value = provider_mock
        llmcore.scrape_url = AsyncMock(return_value=scraped)
        initialized_plugin.set_llmcore(llmcore)

        result = await initialized_plugin.web_fetch(url="http://x")
        assert result["status"] == "success"
        assert "Hi" in result["content"]

    async def test_fetch_truncates(self, initialized_plugin, monkeypatch):
        async def fake_curl(self, url, max_chars):
            return {
                "status": "success",
                "url": url,
                "content": "A" * 50,
                "content_type": "text/plain",
                "bytes": 50,
                "truncated": False,
            }

        monkeypatch.setattr(WebPlugin, "_fallback_curl", fake_curl)
        result = await initialized_plugin.web_fetch(url="http://x", max_chars=10)
        # The fallback returns content already capped at max_chars by the helper
        assert len(result["content"]) <= 60  # 10 + truncation suffix


class TestHtmlCleaning:
    def test_clean_html_strips_tags(self):
        html = "<html><body><script>alert(1)</script><p>Hello &amp; bye</p></body></html>"
        text = WebPlugin._clean_html(html)
        assert "alert" not in text
        assert "Hello & bye" in text

    def test_strip_tags_simple(self):
        assert WebPlugin._strip_tags("<b>hi</b>") == "hi"


class TestSetLlmcore:
    async def test_set_llmcore_stores_instance(self, initialized_plugin):
        fake = MagicMock()
        initialized_plugin.set_llmcore(fake)
        assert initialized_plugin._llmcore is fake


# --------------------------------------------------------------------------
# F9: native-search routing
# --------------------------------------------------------------------------


class TestDecideSearchRoute:
    def test_off_always_external(self):
        assert decide_search_route("off", model_supports_native=True) == "external"
        assert decide_search_route("off", model_supports_native=False) == "external"

    def test_on_always_native(self):
        assert decide_search_route("on", model_supports_native=False) == "native"
        assert decide_search_route("on", model_supports_native=True) == "native"

    def test_auto_follows_support(self):
        assert decide_search_route("auto", model_supports_native=True) == "native"
        assert decide_search_route("auto", model_supports_native=False) == "external"

    def test_unknown_mode_defaults_to_auto(self):
        assert decide_search_route("bogus", model_supports_native=True) == "native"
        assert decide_search_route("", model_supports_native=False) == "external"
        assert decide_search_route(None, model_supports_native=False) == "external"


def _llmcore_with_support(supported: bool) -> MagicMock:
    provider = MagicMock()
    provider.default_model = "some-model"
    provider.get_name.return_value = "someprov"
    provider.supports_native_search.return_value = supported
    llmcore = MagicMock()
    llmcore.get_provider.return_value = provider
    llmcore.get_model_card.return_value = None
    return llmcore


class TestModelSupportsNativeSearch:
    async def test_no_llmcore_returns_false(self, initialized_plugin):
        assert initialized_plugin._model_supports_native_search() is False

    async def test_provider_reports_support(self, initialized_plugin):
        initialized_plugin.set_llmcore(_llmcore_with_support(True))
        assert initialized_plugin._model_supports_native_search() is True

    async def test_provider_reports_no_support(self, initialized_plugin):
        initialized_plugin.set_llmcore(_llmcore_with_support(False))
        assert initialized_plugin._model_supports_native_search() is False

    async def test_model_card_secondary_signal(self, initialized_plugin):
        # Provider says no, but the model card advertises web_search.
        llmcore = _llmcore_with_support(False)
        card = MagicMock()
        card.capabilities.web_search = True
        llmcore.get_model_card.return_value = card
        initialized_plugin.set_llmcore(llmcore)
        assert initialized_plugin._model_supports_native_search() is True

    async def test_probe_swallows_provider_error(self, initialized_plugin):
        llmcore = MagicMock()
        llmcore.get_provider.side_effect = RuntimeError("boom")
        initialized_plugin.set_llmcore(llmcore)
        assert initialized_plugin._model_supports_native_search() is False


class TestNativeSearchRouting:
    async def test_native_search_pins_the_serving_instance_and_model(self, initialized_plugin):
        llmcore = _llmcore_with_support(True)
        llmcore.get_available_providers.return_value = ["default", "search-relay"]
        llmcore.chat = AsyncMock(return_value="Grounded fixture answer")
        initialized_plugin.set_llmcore(llmcore)

        with provider_tool_scope(ToolRoute("search-relay", "team/search-model")):
            result = await initialized_plugin.web_search("fixture")

        assert result["mode"] == "native"
        llmcore.get_provider.assert_called_once_with("search-relay")
        llmcore.get_provider.return_value.supports_native_search.assert_called_once_with("team/search-model")
        request = llmcore.chat.await_args.kwargs
        assert request["provider_name"] == "search-relay" and request["model_name"] == "team/search-model"
        assert request["target"] == "search-relay:team/search-model#search-relay"

    async def test_native_search_reports_isolated_usage(self, initialized_plugin):
        llmcore = _llmcore_with_support(True)
        llmcore.get_available_providers.return_value = ["search-relay"]
        usage = object()
        llmcore.chat_with_usage = AsyncMock(return_value=("Grounded fixture answer", usage))
        llmcore.chat = AsyncMock()
        initialized_plugin.set_llmcore(llmcore)
        observe = Mock()

        with provider_tool_scope(ToolRoute("search-relay", "team/search-model"), observe_usage=observe):
            result = await initialized_plugin.web_search("fixture")

        assert result["mode"] == "native"
        llmcore.chat.assert_not_awaited()
        llmcore.chat_with_usage.assert_awaited_once()
        request = llmcore.chat_with_usage.await_args.kwargs
        assert request["target"] == "search-relay:team/search-model#search-relay"
        assert request["native_search"] is True and request["save_session"] is False
        assert "session_id" not in request
        observe.assert_called_once_with("web_search", usage)

    async def test_failed_metered_search_does_not_reissue_chat(self, initialized_plugin):
        llmcore = _llmcore_with_support(True)
        llmcore.get_available_providers.return_value = ["search-relay"]
        llmcore.chat_with_usage = AsyncMock(side_effect=TypeError("malformed provider response"))
        llmcore.chat = AsyncMock()
        initialized_plugin.set_llmcore(llmcore)
        observe = Mock()

        with provider_tool_scope(ToolRoute("search-relay", "team/search-model"), observe_usage=observe):
            assert await initialized_plugin._native_web_search("fixture", 1) is None

        llmcore.chat_with_usage.assert_awaited_once()
        llmcore.chat.assert_not_awaited()
        observe.assert_not_called()

    async def test_guarded_turn_keeps_native_search_outside_the_chat_route(self, monkeypatch):
        plugin = WebPlugin(config={"native_search": "on"})
        await plugin.initialize()
        llmcore = _llmcore_with_support(True)
        llmcore.get_available_search_providers.return_value = []
        llmcore.chat = AsyncMock()
        plugin.set_llmcore(llmcore)
        search = AsyncMock(return_value={"status": "success", "provider": "fixture-search", "results": []})
        monkeypatch.setattr(plugin, "_fallback_duckduckgo", search)

        with provider_tool_scope(ToolRoute("search-relay", "team/search-model"), guarded=True):
            result = await plugin.web_search("fixture")

        search.assert_awaited_once()
        llmcore.chat.assert_not_awaited()
        assert result["provider"] == "fixture-search"

    async def test_default_mode_is_auto(self, initialized_plugin):
        assert initialized_plugin.native_search_mode == "auto"

    async def test_auto_supported_routes_native(self, initialized_plugin):
        initialized_plugin.set_llmcore(_llmcore_with_support(True))
        assert initialized_plugin._search_route() == "native"

    async def test_auto_unsupported_routes_external(self, initialized_plugin):
        initialized_plugin.set_llmcore(_llmcore_with_support(False))
        assert initialized_plugin._search_route() == "external"

    async def test_off_never_probes_llmcore(self):
        plugin = WebPlugin(config={"native_search": "off"})
        await plugin.initialize()
        # A provider that would report support must be ignored in off mode.
        plugin.set_llmcore(_llmcore_with_support(True))
        assert plugin._search_route() == "external"

    async def test_on_routes_native_even_if_unsupported(self):
        plugin = WebPlugin(config={"native_search": "on"})
        await plugin.initialize()
        plugin.set_llmcore(_llmcore_with_support(False))
        assert plugin._search_route() == "native"

    async def test_web_search_native_path_calls_chat(self):
        plugin = WebPlugin(config={"native_search": "on"})
        await plugin.initialize()
        llmcore = _llmcore_with_support(True)
        llmcore.chat = AsyncMock(return_value="Grounded answer with https://a.com")
        plugin.set_llmcore(llmcore)

        result = await plugin.web_search(query="latest news")
        assert result["mode"] == "native"
        assert result["provider"] == "native-search"
        assert "Grounded answer" in result["answer"]
        llmcore.chat.assert_awaited_once()
        assert llmcore.chat.await_args.kwargs.get("native_search") is True

    async def test_native_failure_falls_back_to_external(self, monkeypatch):
        plugin = WebPlugin(config={"native_search": "on"})
        await plugin.initialize()
        llmcore = _llmcore_with_support(True)
        llmcore.chat = AsyncMock(side_effect=RuntimeError("no grounding"))
        plugin.set_llmcore(llmcore)

        called = {"flag": False}

        async def fake_ext(self, query, desired):
            called["flag"] = True
            return {"status": "success", "query": query, "count": 0, "results": []}

        monkeypatch.setattr(WebPlugin, "_external_web_search", fake_ext)
        result = await plugin.web_search(query="x")
        assert called["flag"] is True
        assert result["status"] == "success"

    async def test_native_empty_answer_falls_back(self, monkeypatch):
        plugin = WebPlugin(config={"native_search": "on"})
        await plugin.initialize()
        llmcore = _llmcore_with_support(True)
        llmcore.chat = AsyncMock(return_value="   ")  # blank grounded answer
        plugin.set_llmcore(llmcore)

        async def fake_ext(self, query, desired):
            return {"status": "success", "query": query, "count": 0, "results": []}

        monkeypatch.setattr(WebPlugin, "_external_web_search", fake_ext)
        result = await plugin.web_search(query="x")
        assert result["status"] == "success"
        assert result.get("mode") != "native"

    async def test_off_mode_uses_external_exactly_as_today(self, monkeypatch):
        plugin = WebPlugin(config={"native_search": "off"})
        await plugin.initialize()
        llmcore = _llmcore_with_support(True)
        llmcore.chat = AsyncMock(return_value="should not be called")
        plugin.set_llmcore(llmcore)

        async def fake_ext(self, query, desired):
            return {"status": "success", "query": query, "count": 0, "results": []}

        monkeypatch.setattr(WebPlugin, "_external_web_search", fake_ext)
        result = await plugin.web_search(query="x")
        assert result["status"] == "success"
        llmcore.chat.assert_not_awaited()
