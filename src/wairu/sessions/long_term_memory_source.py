# src/wairu/sessions/long_term_memory_source.py
"""
LongTermMemoryContextSource — inject recalled long-term memories into the
ContextSynthesizer before each fly iteration (F6).

Follows the :mod:`wairu.sessions.working_memory_source` pattern: a small
object implementing llmcore's ``ContextSource`` protocol.  Each iteration it
asks the session-shared :class:`~wairu.long_term_memory.LongTermMemory`
(owned by the built-in memory plugin) for the memories most relevant to the
current goal and renders them as a delimited block.  Empty results produce
an empty chunk (nothing is injected); every failure degrades silently.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)


class LongTermMemoryContextSource:
    """A ContextSource that surfaces recalled long-term memories.

    Args:
        get_memory: Zero-arg async callable returning the session's
            ``LongTermMemory`` (or ``None`` when disabled/unavailable).
            Resolved live on every call so the lazily built service is
            picked up whenever it becomes available.
        get_query: Zero-arg callable returning the fallback query (the
            session goal) used when the synthesizer passes no task.
        priority: Base priority for the emitted chunk.
    """

    def __init__(
        self,
        get_memory: Callable[[], Awaitable[Any]],
        get_query: Callable[[], str],
        priority: int = 80,
    ) -> None:
        self._get_memory = get_memory
        self._get_query = get_query
        self._priority = priority

    async def get_context(
        self,
        task: Any | None = None,
        max_tokens: int = 10_000,
    ) -> Any:
        """Return a ContextChunk with recalled memories (empty when none)."""
        from llmcore.context.synthesis import ContextChunk

        content = ""
        observation = None
        try:
            memory = await self._get_memory()
            if memory is not None:
                query = str(task) if task else str(self._get_query() or "")
                if query.strip():
                    from wairu.long_term_memory import prepare_turn_recall

                    content, observation = await prepare_turn_recall(memory, query)
        except Exception as e:  # never break synthesis
            logger.debug("LongTermMemoryContextSource recall failed: %s", e)

        return ContextChunk(
            source="long_term_memory",
            content=content,
            tokens=len(content) // 4,
            priority=self._priority,
            relevance=0.8,
            recency=0.5,
            metadata={"memory_recall": observation} if observation is not None else {},
        )


__all__ = ["LongTermMemoryContextSource"]
