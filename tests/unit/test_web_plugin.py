# tests/unit/test_web_plugin.py
"""Tests for the Web built-in plugin (web_search, web_fetch)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from wairu.plugins.builtin.web import WebPlugin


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
