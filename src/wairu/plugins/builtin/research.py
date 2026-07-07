# src/wairu/plugins/builtin/research.py
"""Research Plugin — citation + source-inspection tools for the F9 preset.

Exposes two read-only, agent-callable tools backed by the structured research
working memory accumulated by :class:`~wairu.sessions.manager.AutonomousSession`
(the deduped ``sources`` list — see :mod:`wairu.sessions.research_state`):

* ``get_sources``      — inspect the accumulated, deduped sources.
* ``format_citations`` — render those sources as a numbered citation list
  (``[n] Title — URL (accessed …)``) whose numbering is off-by-one-safe.

**Opt-in.** The plugin advertises **no tools** unless it is enabled — which the
research preset does automatically (``wairu research``) and which a user can
force with ``[wairu.plugins.research] enabled = true``. In plain fly / REPL it
is inert, so the default tool surface is unchanged.

The session hands the plugin a live accessor via :meth:`set_research_state`
(mirroring the ``set_llmcore`` injection), so the tools always read the current
accumulated sources without the model having to re-supply them.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, ClassVar, Optional

from wairu.plugins.base import WairuPlugin, tool

logger = logging.getLogger(__name__)


class ResearchPlugin(WairuPlugin):
    """Built-in plugin for research citations and source inspection (F9)."""

    name = "research"
    version = "1.0.0"
    description = "Research citation and source-inspection tools"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["research", "citations", "builtin"]

    async def initialize(self) -> None:
        self._enabled: bool = bool(self.config.get("enabled", False))
        self._sources_getter: Optional[Callable[[], list[dict[str, Any]]]] = None
        self._initialized = True

    async def shutdown(self) -> None:
        self._sources_getter = None

    def set_research_state(self, sources_getter: Callable[[], list[dict[str, Any]]]) -> None:
        """Inject a live accessor returning the accumulated deduped sources."""
        self._sources_getter = sources_getter

    def get_tools(self) -> list[Any]:
        """Advertise tools only when the research preset enabled this plugin."""
        if not getattr(self, "_enabled", False):
            return []
        return super().get_tools()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _accumulated_sources(self) -> list[dict[str, Any]]:
        """Return the accumulated sources (best-effort; never raises)."""
        getter = getattr(self, "_sources_getter", None)
        if not callable(getter):
            return []
        try:
            sources = getter() or []
        except Exception as exc:  # never break a tool call
            logger.debug("research source accessor failed: %s", exc)
            return []
        return [s for s in sources if isinstance(s, dict)]

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @tool(
        description=(
            "List the sources (URLs, titles, snippets) gathered so far in this "
            "research session, already deduplicated. Use this to review what "
            "has been found before writing the report or citing claims."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def get_sources(self) -> dict[str, Any]:
        """Return the accumulated, deduped research sources.

        Returns:
            Dict with ``status``, ``count`` and ``sources`` (list of
            ``{id, url, title, snippet, fetched}``).
        """
        sources = self._accumulated_sources()
        return {"status": "success", "count": len(sources), "sources": sources}

    @tool(
        description=(
            "Render the gathered research sources as a numbered citation list "
            "([n] Title — URL (accessed ...)). The numbers are stable: cite a "
            "claim with [n] and it maps to the nth source here. Call this when "
            "assembling the final report's reference section."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def format_citations(self, accessed: str = "") -> dict[str, Any]:
        """Format the accumulated sources into a numbered citation list.

        Args:
            accessed: Optional access date stamped on every citation
                (e.g. ``"2026-07-04"``); omitted from the line when blank.

        Returns:
            Dict with ``status``, ``count``, ``citations`` (structured
            entries ``{n, title, url, accessed, text}``) and ``text`` (the
            newline-joined citation block).
        """
        from wairu.sessions.research_state import render_citations

        sources = self._accumulated_sources()
        entries = render_citations(sources, accessed=str(accessed or "").strip())
        text = "\n".join(entry["text"] for entry in entries)
        return {
            "status": "success",
            "count": len(entries),
            "citations": entries,
            "text": text,
        }


__all__ = ["ResearchPlugin"]
