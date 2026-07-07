# src/wairu/sessions/research_state.py
"""Structured research working-memory: typed keys, URL dedup, and citations.

F9 deep-research v2 (part A). This module holds the *pure* data-model helpers
used by the research preset — no session/LLM/network coupling, so every helper
is trivially unit-testable and safe to import anywhere.

The research working memory is a small typed schema layered on top of the
``EnhancedAgentState.working_memory`` dict (see
:meth:`wairu.sessions.manager.AutonomousSession._accumulate_working_memory`):

* ``sources`` — deduped list of ``{id, url, title, snippet, fetched}`` dicts,
  where ``url`` is the *normalized* form (see :func:`normalize_url`);
* ``findings`` — free-text notes accumulated per iteration (managed by the
  base accumulator);
* ``open_questions`` — questions still to resolve;
* ``sub_queries`` — decomposed search queries;
* ``synthesis_draft`` — the working draft of the final report.

Only ``sources`` is populated mechanically here (from ``web_search`` /
``web_fetch`` tool results); the remaining keys are initialized so the
feedback loop can surface and the model can maintain them.
"""

from __future__ import annotations

import hashlib
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Typed research-state keys and their empty defaults. ``findings`` is owned by
# the base accumulator but listed here so the schema is discoverable in one
# place.
RESEARCH_STATE_DEFAULTS: dict[str, Any] = {
    "sources": [],
    "findings": [],
    "open_questions": [],
    "sub_queries": [],
    "synthesis_draft": "",
}

# Query parameters that carry no semantic meaning — click/campaign trackers.
# Matched case-insensitively. Anything NOT listed here (id, q, page, v, …) is
# preserved so distinct resources never collapse.
_TRACKING_PARAMS_EXACT: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "gclsrc",
        "dclid",
        "msclkid",
        "yclid",
        "mc_eid",
        "mc_cid",
        "igshid",
        "_hsenc",
        "_hsmi",
        "vero_id",
        "oly_enc_id",
        "oly_anon_id",
        "wickedid",
        "twclid",
        "ttclid",
    }
)
_TRACKING_PARAM_PREFIXES: tuple[str, ...] = ("utm_",)

# Default ports that are stripped so ``http://x:80/`` == ``http://x/``.
_DEFAULT_PORTS: dict[str, str] = {"http": "80", "https": "443", "ftp": "21"}


def _is_tracking_param(key: str) -> bool:
    """Return ``True`` if a query-parameter key is a known tracking token."""
    lowered = key.lower()
    if lowered in _TRACKING_PARAMS_EXACT:
        return True
    return any(lowered.startswith(prefix) for prefix in _TRACKING_PARAM_PREFIXES)


def normalize_url(url: str) -> str:
    """Return a canonical form of ``url`` for dedup, preserving distinctness.

    Normalization rules (all conservative — they only fold *equivalent* URLs,
    never *distinct* ones):

    * lowercase the scheme and host (paths/queries keep their case);
    * drop a default port (``:80`` on http, ``:443`` on https, ``:21`` on ftp);
    * strip a trailing slash from the path (but never from the root);
    * drop the fragment (``#section``);
    * drop tracking query params (``utm_*``, ``fbclid``, ``gclid``, …) while
      preserving every semantically-significant param and its order.

    A blank/non-string input yields ``""``.
    """
    if not isinstance(url, str):
        return ""
    raw = url.strip()
    if not raw:
        return ""

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()

    # Lowercase host; strip a default port; preserve userinfo verbatim.
    host = (parts.hostname or "").lower()
    netloc = ""
    if parts.username is not None or parts.password is not None:
        auth = parts.username or ""
        if parts.password is not None:
            auth += f":{parts.password}"
        netloc += f"{auth}@"
    netloc += host
    if parts.port is not None and str(parts.port) != _DEFAULT_PORTS.get(scheme):
        netloc += f":{parts.port}"
    # Fallback: if urlsplit could not parse a host (scheme-less input), keep the
    # original netloc lowercased so behaviour stays deterministic.
    if not host and parts.netloc:
        netloc = parts.netloc.lower()

    path = parts.path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    elif path == "/":
        path = ""

    kept_pairs = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(key)
    ]
    query = urlencode(kept_pairs)

    return urlunsplit((scheme, netloc, path, query, ""))


def _source_id(normalized_url: str) -> str:
    """Return a stable, deterministic id for a normalized URL."""
    digest = hashlib.sha1(normalized_url.encode("utf-8")).hexdigest()
    return f"src-{digest[:10]}"


def make_source(
    url: str,
    title: str = "",
    snippet: str = "",
    fetched: bool = False,
) -> dict[str, Any]:
    """Build a typed source record with a normalized URL and stable id.

    Returns an empty dict when ``url`` normalizes to blank, so callers can
    ``if src:`` to skip unusable entries.
    """
    normalized = normalize_url(url)
    if not normalized:
        return {}
    return {
        "id": _source_id(normalized),
        "url": normalized,
        "title": str(title or "").strip(),
        "snippet": str(snippet or "").strip(),
        "fetched": bool(fetched),
    }


def sources_from_tool_result(tool_name: str, result: Any) -> list[dict[str, Any]]:
    """Extract candidate source records from a tool's result payload.

    Understands the shapes emitted by the ``web`` plugin:

    * ``web_search`` → ``{"results": [{"title", "url", "snippet"}, …]}`` — each
      result becomes a source with ``fetched=False`` (discovered, not read);
    * ``web_fetch`` → ``{"status": "success", "url": …}`` — the fetched URL
      becomes a source with ``fetched=True``.

    Any other tool (or a malformed payload) yields ``[]``.
    """
    if not isinstance(result, dict):
        return []

    out: list[dict[str, Any]] = []
    if tool_name == "web_search":
        for item in result.get("results") or []:
            if not isinstance(item, dict):
                continue
            src = make_source(
                url=item.get("url", ""),
                title=item.get("title", ""),
                snippet=item.get("snippet", ""),
                fetched=False,
            )
            if src:
                out.append(src)
    elif tool_name == "web_fetch":
        if result.get("status") == "success":
            src = make_source(
                url=result.get("url", ""),
                title=result.get("title", ""),
                snippet="",
                fetched=True,
            )
            if src:
                out.append(src)
    return out


def merge_sources(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Dedup ``incoming`` sources into ``existing`` by normalized URL.

    A URL already present is *not* re-added (so it is never re-fetched), but if
    the incoming record was ``fetched`` while the stored one was not, the stored
    record is upgraded to ``fetched=True``.

    Returns ``(merged, added)`` — ``merged`` is the full deduped list (existing
    order preserved, new sources appended), ``added`` is only the newly-added
    records.
    """
    merged: list[dict[str, Any]] = []
    by_url: dict[str, dict[str, Any]] = {}
    for src in existing:
        if isinstance(src, dict) and src.get("url"):
            by_url[src["url"]] = src
            merged.append(src)

    added: list[dict[str, Any]] = []
    for src in incoming:
        if not isinstance(src, dict):
            continue
        url = src.get("url", "")
        if not url:
            continue
        if url in by_url:
            if src.get("fetched") and not by_url[url].get("fetched"):
                by_url[url]["fetched"] = True
            continue
        by_url[url] = src
        merged.append(src)
        added.append(src)
    return merged, added


def render_citations(
    sources: list[dict[str, Any]],
    accessed: str = "",
) -> list[dict[str, Any]]:
    """Render deduped sources as numbered citation entries.

    The numbering is 1-based and off-by-one-safe: entry ``n`` corresponds to
    ``sources[n - 1]``. Each entry is
    ``{"n", "title", "url", "accessed", "text"}`` where ``text`` is the
    human-facing ``[n] Title — URL (accessed …)`` line.

    Args:
        sources: Deduped source records (see :func:`make_source`).
        accessed: Optional access date to stamp on every citation.
    """
    entries: list[dict[str, Any]] = []
    for index, src in enumerate(sources, start=1):
        if not isinstance(src, dict):
            continue
        url = str(src.get("url", "") or "")
        title = str(src.get("title", "") or "").strip() or url or "Untitled"
        text = f"[{index}] {title} — {url}" if url else f"[{index}] {title}"
        if accessed:
            text += f" (accessed {accessed})"
        entries.append(
            {
                "n": index,
                "title": title,
                "url": url,
                "accessed": accessed,
                "text": text,
            }
        )
    return entries


__all__ = [
    "RESEARCH_STATE_DEFAULTS",
    "make_source",
    "merge_sources",
    "normalize_url",
    "render_citations",
    "sources_from_tool_result",
]
