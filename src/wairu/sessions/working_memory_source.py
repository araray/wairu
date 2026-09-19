# src/wairu/sessions/working_memory_source.py
"""
WorkingMemoryContextSource — feed EnhancedAgentState.working_memory back into
the ContextSynthesizer each iteration.

llmcore has no built-in working-memory context source (working_memory is read
directly by the Darwin cognitive phases). In wairu's *lite* engine there is no
cognitive cycle, so we bridge the accumulated working memory (findings, sources,
open questions) into the synthesized system prompt via a small context source
implementing llmcore's ``ContextSource`` protocol.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class WorkingMemoryContextSource:
    """A ContextSource that surfaces accumulated working memory.

    Args:
        get_working_memory: Zero-arg callable returning the current
            ``working_memory`` dict (read live from the session's agent state),
            or ``None``.
        priority: Base priority for the emitted chunk.
    """

    def __init__(
        self,
        get_working_memory: Callable[[], dict[str, Any] | None],
        priority: int = 85,
    ) -> None:
        self._get_working_memory = get_working_memory
        self._priority = priority

    async def get_context(
        self,
        task: Any | None = None,
        max_tokens: int = 10_000,
    ) -> Any:
        """Return a ContextChunk describing the accumulated working memory."""
        from llmcore.context.synthesis import ContextChunk

        memory: dict[str, Any] = {}
        try:
            memory = self._get_working_memory() or {}
        except Exception as e:  # never break synthesis
            logger.debug("WorkingMemoryContextSource read failed: %s", e)

        content = self._format(memory) if memory else ""
        return ContextChunk(
            source="working_memory",
            content=content,
            tokens=len(content) // 4,
            priority=self._priority,
            relevance=0.85,
            recency=1.0,
        )

    @staticmethod
    def _format(memory: dict[str, Any]) -> str:
        """Render the working-memory dict as a compact markdown section."""
        lines = ["# Working Memory (accumulated across iterations)\n"]
        for key, value in memory.items():
            if isinstance(value, (list, tuple)):
                if not value:
                    continue
                lines.append(f"**{key}:**")
                for item in value:
                    lines.append(f"- {WorkingMemoryContextSource._format_item(item)}")
            elif isinstance(value, dict):
                if not value:
                    continue
                lines.append(f"**{key}:**")
                for k, v in value.items():
                    lines.append(f"- {k}: {v}")
            else:
                lines.append(f"**{key}:** {value}")
        return "\n".join(lines)

    @staticmethod
    def _format_item(item: Any) -> str:
        """Render a single list item — compactly for source-style dicts."""
        if isinstance(item, dict) and (item.get("url") or item.get("title")):
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            if title and url:
                return f"{title} ({url})"
            return url or title
        return str(item)


__all__ = ["WorkingMemoryContextSource"]
