# src/wairu/plugins/builtin/web.py
"""Web Plugin — web search and URL fetching tools.

Exposes two agent-callable tools backed by llmcore's search providers:

* ``web_search`` — run a search-engine query and return ranked organic results
  (title, url, snippet).
* ``web_fetch``  — fetch a URL and extract clean text content (strip HTML).

The plugin prefers the llmcore ``SearchProviderManager`` (BrightData, SerpAPI,
Serper, SemanticScholar, …) when one is configured via ``[search_providers.*]``.
If no provider is available, ``web_search`` falls back to a best-effort
``duckduckgo-html`` scrape and ``web_fetch`` falls back to a plain ``curl``
download — so the agent always has *some* web access.  ``web_fetch`` additionally
tries provider ``scrape()`` first, which routes through the unlocking proxy and
returns cleaner content than a raw download.

Configuration (via ``[wairu.plugins.web]``)::

    provider = ""            # explicit search-provider instance name; "" = default
    default_count = 10       # default number of search results
    fetch_max_chars = 50000  # truncate fetched content to this many characters
    fetch_timeout = 30       # seconds for the fetch fallback
    native_search = "auto"   # F9 routing: auto|on|off (see decide_search_route)
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Callable, ClassVar

from wairu.plugins.base import WairuPlugin, tool
from wairu.sessions.tool_routes import (
    active_tool_provider,
    provider_tool_problem,
    tool_chat_options,
    tool_model_card,
)

logger = logging.getLogger(__name__)

_DEFAULT_COUNT: int = 10
_DEFAULT_FETCH_MAX_CHARS: int = 50_000
_DEFAULT_FETCH_TIMEOUT: int = 30

#: Valid values for the ``native_search`` routing knob.
_NATIVE_SEARCH_MODES: frozenset[str] = frozenset({"auto", "on", "off"})
_DEFAULT_NATIVE_SEARCH_MODE: str = "auto"


def decide_search_route(mode: str, model_supports_native: bool) -> str:
    """Return ``"native"`` or ``"external"`` for a web_search request (F9).

    The routing knob ``[wairu.plugins.web] native_search``:

    * ``"off"``  → always the external search-provider path (today's behaviour);
    * ``"on"``   → always the provider-native grounding path;
    * ``"auto"`` (default) → native when the active model advertises a native
      search surface, external otherwise.

    Args:
        mode: The configured routing knob (case-insensitive; unknown → auto).
        model_supports_native: Whether the active model/provider exposes a
            native web-search surface (only consulted in ``auto`` mode).

    Returns:
        ``"native"`` or ``"external"``.
    """
    normalized = (mode or _DEFAULT_NATIVE_SEARCH_MODE).strip().lower()
    if normalized not in _NATIVE_SEARCH_MODES:
        normalized = _DEFAULT_NATIVE_SEARCH_MODE
    if normalized == "off":
        return "external"
    if normalized == "on":
        return "native"
    return "native" if model_supports_native else "external"

# Minimal HTML tag stripper used by the curl/scrape fallback. Not a full
# parser — we only need to reduce noise so the agent can read the page.
_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_WS_RE = re.compile(r"\n{3,}")
_ENTITY_MAP = {
    "&nbsp;": " ",
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&#39;": "'",
}


class WebPlugin(WairuPlugin):
    """Built-in plugin for web search and URL fetching.

    Lifecycle: ``set_llmcore()`` is called by the session to hand over the
    shared LLMCore instance, which owns the ``SearchProviderManager``.
    """

    name = "web"
    version = "1.0.0"
    description = "Web search and URL content fetching"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["web", "search", "fetch", "builtin"]

    async def initialize(self) -> None:
        self.provider: str = str(self.config.get("provider", "")).strip()
        self.default_count: int = int(self.config.get("default_count", _DEFAULT_COUNT))
        self.fetch_max_chars: int = int(
            self.config.get("fetch_max_chars", _DEFAULT_FETCH_MAX_CHARS)
        )
        self.fetch_timeout: int = int(
            self.config.get("fetch_timeout", _DEFAULT_FETCH_TIMEOUT)
        )
        # F9: native web-search routing knob (auto|on|off, default auto).
        mode = str(self.config.get("native_search", _DEFAULT_NATIVE_SEARCH_MODE)).strip().lower()
        self.native_search_mode: str = mode if mode in _NATIVE_SEARCH_MODES else (
            _DEFAULT_NATIVE_SEARCH_MODE
        )
        self._llmcore: Any = None
        self._research_observer: Callable[[dict], None] | None = None
        self._initialized = True

    async def shutdown(self) -> None:
        self._llmcore = None

    def set_llmcore(self, llmcore: Any) -> None:
        """Inject the shared LLMCore instance (owns the search providers)."""
        self._llmcore = llmcore

    def set_research_observer(self, observe: Callable[[dict], None]) -> None:
        self._research_observer = observe

    def _observe_fetch(self, result: dict) -> dict:
        if self._research_observer is not None:
            self._research_observer(result)
        return result

    # ------------------------------------------------------------------
    # Provider resolution
    # ------------------------------------------------------------------

    def _resolve_provider(self) -> Any:
        """Return a configured search provider, or None."""
        if self._llmcore is None:
            return None
        try:
            available = self._llmcore.get_available_search_providers()
        except Exception:
            return None
        if not available:
            return None
        try:
            return self._llmcore.get_search_provider(self.provider or None)
        except Exception as exc:
            logger.debug("Search provider '%s' unavailable: %s", self.provider or "<default>", exc)
            return None

    # ------------------------------------------------------------------
    # Native-search routing (F9)
    # ------------------------------------------------------------------

    def _search_route(self) -> str:
        """Resolve ``"native"`` vs ``"external"`` for the current request.

        The model-support probe is only consulted in ``auto`` mode, so ``off``
        never touches the LLMCore instance and ``on`` never blocks on it.
        """
        if provider_tool_problem():
            return "external"
        mode = self.native_search_mode
        supported = self._model_supports_native_search() if mode == "auto" else False
        return decide_search_route(mode, supported)

    def _model_supports_native_search(self) -> bool:
        """Whether the active provider/model advertises a native search surface.

        Keyed on ``provider.supports_native_search(model)`` and, as a secondary
        signal, the model card via ``model_supports_native_search``. Best-effort:
        any failure returns ``False`` so ``auto`` degrades to the external path.
        """
        llmcore = self._llmcore
        if llmcore is None:
            return False
        try:
            provider, model = active_tool_provider(llmcore)
        except Exception as exc:
            logger.debug("native-search probe: provider unavailable: %s", exc)
            return False

        try:
            if provider.supports_native_search(model):
                return True
        except Exception as exc:
            logger.debug("native-search probe: supports_native_search failed: %s", exc)

        try:
            from llmcore.model_cards import model_supports_native_search

            card = tool_model_card(llmcore, provider, model)
            if model_supports_native_search(card):
                return True
        except Exception as exc:
            logger.debug("native-search probe: model-card lookup failed: %s", exc)
        return False

    async def _native_web_search(self, query: str, desired: int) -> dict[str, Any] | None:
        """Answer a search via the model's native grounding surface (F9).

        Sends the query through ``LLMCore.chat(native_search=True)`` — llmcore
        forwards the flag only to providers that expose a native search surface
        and drops it (a clean no-op) elsewhere. Returns ``None`` on any failure
        so the caller falls back to the external path.
        """
        llmcore = self._llmcore
        if llmcore is None:
            return None
        prompt = (
            "Use your web-search / grounding capability to answer the following "
            "query with up-to-date information. Include the source URLs you used. "
            f"Query: {query}"
        )
        try:
            answer = await llmcore.chat(
                prompt,
                native_search=True,
                save_session=False,
                stream=False,
                **tool_chat_options(llmcore),
            )
        except Exception as exc:
            logger.warning("native web_search failed: %s", exc)
            return None
        if not isinstance(answer, str) or not answer.strip():
            return None
        return {
            "status": "success",
            "query": query,
            "provider": "native-search",
            "mode": "native",
            "count": 1,
            "results": [
                {"title": f"Native search: {query}", "url": "", "snippet": answer.strip()}
            ],
            "answer": answer.strip(),
        }

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Search the web for a query and return ranked organic results "
            "(title, url, snippet). Use this for up-to-date information, "
            "documentation, or research. Uses a configured search provider "
            "when available and falls back to DuckDuckGo otherwise."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def web_search(
        self,
        query: str,
        count: int = 0,
    ) -> dict[str, Any]:
        """Run a web search.

        Args:
            query: Search query string.
            count: Number of results (0 = use configured default).

        Returns:
            Dict with ``query``, ``count`` and ``results`` (list of
            ``{title, url, snippet}``).
        """
        desired = count if count > 0 else self.default_count

        # F9: route to the model's native grounding surface when configured
        # (and, in auto mode, when the active model supports it). Falls back to
        # the external path on any failure so behaviour degrades safely.
        if self._search_route() == "native":
            native = await self._native_web_search(query, desired)
            if native is not None:
                return native
            logger.info("native web_search unavailable; using external search path")

        return await self._external_web_search(query, desired)

    async def _external_web_search(self, query: str, desired: int) -> dict[str, Any]:
        """Run a search via the configured provider, falling back to DuckDuckGo."""
        provider = self._resolve_provider()
        if provider is not None:
            try:
                result = await self._llmcore.web_search(
                    query,
                    provider=self.provider or None,
                    count=desired,
                )
                items = [self._serialise_item(item) for item in getattr(result, "items", [])]
                return {
                    "status": "success",
                    "query": query,
                    "provider": getattr(result, "provider", None),
                    "engine": getattr(result, "engine", None),
                    "count": len(items),
                    "results": items,
                }
            except NotImplementedError:
                logger.info("Search provider does not implement web_search; using fallback")
            except Exception as exc:
                logger.warning("Provider web_search failed, using fallback: %s", exc)

        # Fallback: DuckDuckGo HTML scrape
        return await self._fallback_duckduckgo(query, desired)

    @tool(
        description=(
            "Fetch the content of a URL and return it as clean text. Handles "
            "HTML pages (strips tags), plain text, and JSON. Use this to read "
            "a web page, API endpoint, or document that web_search surfaced."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def web_fetch(
        self,
        url: str,
        max_chars: int = 0,
    ) -> dict[str, Any]:
        """Fetch a URL and extract clean text.

        Args:
            url: The URL to fetch.
            max_chars: Truncate content to this many characters (0 = plugin default).

        Returns:
            Dict with ``url``, ``content`` (str), ``content_type``,
            ``status`` and ``bytes``.
        """
        cap = max_chars if max_chars > 0 else self.fetch_max_chars

        # Prefer the provider's scrape (unlocks JS/blocked pages)
        provider = self._resolve_provider()
        if provider is not None and self._provider_supports(provider, "scrape"):
            try:
                scraped = await self._llmcore.scrape_url(url, provider=self.provider or None)
                content = getattr(scraped, "content", "") or ""
                if isinstance(content, bytes):
                    content = content.decode("utf-8", errors="replace")
                content = self._clean_html(str(content))
                return self._observe_fetch({
                    "status": "success",
                    "url": url,
                    "content": self._truncate(content, cap),
                    "content_type": "text/html",
                    "bytes": len(content),
                    "provider": getattr(scraped, "provider", None),
                    "truncated": len(content) > cap,
                })
            except NotImplementedError:
                logger.info("Search provider does not implement scrape; using curl fallback")
            except Exception as exc:
                logger.warning("Provider scrape failed, using curl fallback: %s", exc)

        return self._observe_fetch(await self._fallback_curl(url, cap))

    # ------------------------------------------------------------------
    # Fallbacks
    # ------------------------------------------------------------------

    async def _fallback_duckduckgo(self, query: str, count: int) -> dict[str, Any]:
        """Best-effort DuckDuckGo HTML scrape when no provider is configured."""
        url = f"https://html.duckduckgo.com/html/?q={_url_encode(query)}"
        fetched = await self._fallback_curl(url, 200_000)
        if fetched.get("status") != "success":
            return {
                "status": "error",
                "query": query,
                "error": fetched.get("error", "fallback fetch failed"),
                "results": [],
            }

        html = fetched.get("content", "")
        results = self._parse_duckduckgo_html(html, count)
        return {
            "status": "success",
            "query": query,
            "provider": "duckduckgo-fallback",
            "count": len(results),
            "results": results,
        }

    @staticmethod
    def _parse_duckduckgo_html(html: str, count: int) -> list[dict[str, str]]:
        """Extract result titles/urls/snippets from DuckDuckGo HTML."""
        results: list[dict[str, str]] = []
        # DuckDuckGo HTML results use class="result__a" for links and
        # class="result__snippet" for snippets.
        link_re = re.compile(
            r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
            re.DOTALL,
        )
        snippet_re = re.compile(
            r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
            re.DOTALL,
        )
        links = link_re.findall(html)
        snippets = snippet_re.findall(html)
        for i, (href, title_html) in enumerate(links):
            if i >= count:
                break
            # DDG wraps hrefs in a redirect; extract the actual URL
            url = href
            uddg = re.search(r"uddg=([^&]+)", href)
            if uddg:
                try:
                    from urllib.parse import unquote

                    url = unquote(uddg.group(1))
                except Exception:
                    pass
            title = WebPlugin._strip_tags(title_html).strip()
            snippet = WebPlugin._strip_tags(snippets[i]).strip() if i < len(snippets) else ""
            if title:
                results.append({"title": title, "url": url, "snippet": snippet})
        return results

    async def _fallback_curl(self, url: str, max_chars: int) -> dict[str, Any]:
        """Download a URL via curl (used when no search provider is configured)."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "curl",
                "-sSL",
                "--max-time",
                str(self.fetch_timeout),
                "-A",
                "Mozilla/5.0 (compatible; WairuAgent/1.0)",
                url,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=self.fetch_timeout + 5
            )
        except FileNotFoundError:
            return {"status": "error", "url": url, "error": "curl is not installed"}
        except asyncio.TimeoutError:
            return {"status": "error", "url": url, "error": f"fetch timed out after {self.fetch_timeout}s"}

        if proc.returncode != 0:
            err = (stderr or b"").decode("utf-8", errors="replace")
            return {"status": "error", "url": url, "error": f"curl exited {proc.returncode}: {err[:200]}"}

        raw = (stdout or b"").decode("utf-8", errors="replace")
        content_type = "text/plain"
        if re.match(r"^\s*<", raw):
            content_type = "text/html"
            content = self._clean_html(raw)
        elif raw.lstrip().startswith("{") or raw.lstrip().startswith("["):
            content_type = "application/json"
            content = raw
        else:
            content = raw

        return {
            "status": "success",
            "url": url,
            "content": self._truncate(content, max_chars),
            "content_type": content_type,
            "bytes": len(raw),
            "truncated": len(content) > max_chars,
        }

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _provider_supports(provider: Any, capability: str) -> bool:
        supports = getattr(provider, "supports", None)
        if callable(supports):
            try:
                return bool(supports(capability))
            except Exception:
                return True  # assume yes; the call will raise NotImplementedError if not
        return True

    @staticmethod
    def _serialise_item(item: Any) -> dict[str, str]:
        """Normalise a search result item to a plain dict."""
        if isinstance(item, dict):
            return {
                "title": str(item.get("title", "")),
                "url": str(item.get("url", "")),
                "snippet": str(item.get("description") or item.get("snippet") or ""),
            }
        return {
            "title": str(getattr(item, "title", "") or ""),
            "url": str(getattr(item, "url", "") or ""),
            "snippet": str(getattr(item, "description", "") or getattr(item, "snippet", "") or ""),
        }

    @staticmethod
    def _strip_tags(html: str) -> str:
        text = _SCRIPT_STYLE_RE.sub("", html)
        text = _TAG_RE.sub("", text)
        for entity, replacement in _ENTITY_MAP.items():
            text = text.replace(entity, replacement)
        return text.strip()

    @classmethod
    def _clean_html(cls, html: str) -> str:
        """Strip HTML tags and collapse whitespace."""
        text = _SCRIPT_STYLE_RE.sub("", html)
        text = _TAG_RE.sub("", text)
        for entity, replacement in _ENTITY_MAP.items():
            text = text.replace(entity, replacement)
        text = _WS_RE.sub("\n\n", text)
        return text.strip()

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        if max_chars > 0 and len(text) > max_chars:
            return text[:max_chars] + f"\n... (truncated at {max_chars} chars)"
        return text


def _url_encode(value: str) -> str:
    """Percent-encode a query string component without importing urllib at top."""
    from urllib.parse import quote_plus

    return quote_plus(value)


__all__ = ["WebPlugin", "decide_search_route"]
