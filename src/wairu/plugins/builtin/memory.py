# src/wairu/plugins/builtin/memory.py
"""Memory Plugin — session notes plus opt-in long-term memory for the agent.

Gives the agent a persistent-in-session notebook to record findings,
decisions, and intermediate results across iterations — the same role that
Claude Code's memory, Codex's notes, and Hermes's memory serve.  This is
deliberately a *simple* key/value store scoped to the plugin instance (one
per session); for cross-session semantic memory, use the semantiscan plugin
(``search_code`` / ``get_context``) or configure grimoire.

Tools (always advertised):

* ``note_save``   — store or update a note by key (overwrite by default).
* ``note_load``   — read a note by key, or list all keys when key is empty.
* ``note_delete`` — remove a note by key.

Long-term tools (F6, advertised ONLY when ``[wairu.memory] long_term = true``
and semantiscan is installed — the opt-in gating pattern of the
``llmcore_sandbox`` plugin):

* ``memory_store``  — persist a memory across sessions (semantiscan
  MemoryService via ``SemantiscanAPI.from_llmcore``, S-1).
* ``memory_recall`` — semantic search over previously stored memories.

Notes are plain strings; the agent decides the structure.  Keys are
lowercased and trimmed.  A ``max_bytes`` cap prevents runaway growth that
would bloat the prompt if notes were ever serialised into context.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, ClassVar

from wairu.plugins.base import ToolDefinition, WairuPlugin, tool

logger = logging.getLogger(__name__)

_DEFAULT_MAX_BYTES: int = 200_000  # total cap across all notes
_DEFAULT_MAX_KEY_LEN: int = 80

#: Tools gated behind [wairu.memory] long_term = true (+ semantiscan present).
_LONG_TERM_TOOLS: frozenset[str] = frozenset({"memory_store", "memory_recall"})


def _semantiscan_available() -> bool:
    """True when the semantiscan package is importable (no import executed)."""
    try:
        import importlib.util

        return importlib.util.find_spec("semantiscan") is not None
    except Exception:
        return False


class MemoryPlugin(WairuPlugin):
    """Built-in plugin for in-session notes / scratchpad memory.

    Configuration (via ``[wairu.plugins.memory]``)::

        max_bytes = 200000   # total size cap across all notes
        max_key_length = 80  # max characters per note key

    Long-term memory (F6) is configured through the wairu-level
    ``[wairu.memory]`` section (``long_term = false`` by default) and needs
    the LLMCore instance injected via :meth:`set_llmcore` (both REPL and fly
    already do this for every plugin).  The semantiscan ``MemoryService`` is
    built lazily on first long-term use and shared with the session seams
    (recall injection, episodic capture) through
    :meth:`get_long_term_memory`.
    """

    name = "memory"
    version = "1.1.0"
    description = "In-session notes and opt-in cross-session long-term memory"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["memory", "notes", "builtin"]

    async def initialize(self) -> None:
        self.max_bytes: int = int(self.config.get("max_bytes", _DEFAULT_MAX_BYTES))
        self.max_key_length: int = int(
            self.config.get("max_key_length", _DEFAULT_MAX_KEY_LEN)
        )
        self._notes: dict[str, str] = {}
        # F6 long-term memory — lazy, opt-in, degrade-to-None.
        self._llmcore: Any = None
        self._long_term: Any = None
        self._long_term_failed = False
        self._lt_config = self._load_long_term_config()
        self._initialized = True

    def _load_long_term_config(self) -> Any:
        """Resolve the ``[wairu.memory]`` gate (never raises).

        A ``long_term`` key in the plugin's own config takes precedence —
        the REPL/fly/headless seams inject the session-effective
        ``[wairu.memory]`` section here (so the gate honors an explicit
        ``--config``), and tests use it for overrides.  Only when nothing
        was injected are the packaged default + user config file consulted.
        """
        from wairu.long_term_memory import LongTermMemoryConfig, load_long_term_memory_config

        try:
            if "long_term" in self.config:
                config = LongTermMemoryConfig.from_section(self.config)
            else:
                config = load_long_term_memory_config()
            return config.bind_project(Path.cwd())
        except Exception as e:
            logger.debug("Long-term memory config unavailable (disabled): %s", e)
            return LongTermMemoryConfig()

    def set_llmcore(self, llmcore: Any) -> None:
        """Inject the shared LLMCore instance (enables long-term memory)."""
        self._llmcore = llmcore

    def get_tools(self) -> list[ToolDefinition]:
        """Advertise note tools always; long-term tools only when opted in."""
        tools = super().get_tools()
        if self._long_term_enabled():
            return tools
        return [t for t in tools if t.name not in _LONG_TERM_TOOLS]

    def _long_term_enabled(self) -> bool:
        """Config gate + semantiscan availability (no service build)."""
        config = getattr(self, "_lt_config", None)
        return bool(config is not None and config.enabled and _semantiscan_available())

    async def get_long_term_memory(self) -> Any:
        """The session-shared :class:`~wairu.long_term_memory.LongTermMemory`.

        Built lazily on first call (semantiscan MemoryService via
        ``SemantiscanAPI.from_llmcore``); a failed build is cached so it is
        attempted at most once per session.  Returns ``None`` when disabled,
        semantiscan is missing, LLMCore was not injected, or the build failed.
        """
        if self._long_term is not None:
            return self._long_term
        if self._long_term_failed or not self._long_term_enabled():
            return None
        if self._llmcore is None:
            logger.debug("Long-term memory inactive: LLMCore not injected yet")
            return None
        try:
            from wairu.long_term_memory import LongTermMemory

            self._long_term = await LongTermMemory.from_llmcore(self._llmcore, self._lt_config)
        except Exception as e:
            logger.warning("Long-term memory build failed (disabled for session): %s", e)
            self._long_term = None
        if self._long_term is None:
            self._long_term_failed = True
        return self._long_term

    async def preview_long_term_memory(self, query: str):
        from wairu.long_term_memory import preview_local_memory

        return await preview_local_memory(self._llmcore, self._lt_config, query)

    async def shutdown(self) -> None:
        """Release the long-term memory backend (if it was built)."""
        if self._long_term is not None:
            try:
                await self._long_term.close()
            except Exception as e:
                logger.debug("Long-term memory close failed: %s", e)
            self._long_term = None

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Save a note identified by a key. Overwrites an existing note with "
            "the same key. Use this to record findings, decisions, or intermediate "
            "results you will need in later iterations. Keys are case-insensitive."
        ),
        risk_level="low",
    )
    async def note_save(
        self,
        key: str,
        content: str,
    ) -> dict[str, Any]:
        """Store or update a note.

        Args:
            key: Note key (case-insensitive, trimmed, length-capped).
            content: Note body as a string.

        Returns:
            Dict with ``key``, ``saved`` (bool), ``bytes``.
        """
        norm_key = self._normalize_key(key)
        if norm_key is None:
            return {"error": "note key must be a non-empty string"}

        body = content if isinstance(content, str) else str(content)

        # Enforce total size cap. If adding this note would exceed the cap,
        # reject so the agent knows to consolidate rather than silently drop.
        current_total = sum(len(v) for v in self._notes.values())
        existing = len(self._notes.get(norm_key, ""))
        projected = current_total - existing + len(body)
        if projected > self.max_bytes:
            return {
                "error": (
                    f"note would exceed total memory cap ({projected} > "
                    f"{self.max_bytes} bytes). Delete or consolidate notes first."
                ),
                "key": norm_key,
                "current_total_bytes": current_total,
                "saved": False,
            }

        self._notes[norm_key] = body
        return {
            "key": norm_key,
            "saved": True,
            "bytes": len(body),
            "total_notes": len(self._notes),
        }

    @tool(
        description=(
            "Read a note by key. If key is empty, return the list of all note "
            "keys (with sizes) instead of a note body."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def note_load(
        self,
        key: str = "",
    ) -> dict[str, Any]:
        """Read a note, or list all keys when key is empty.

        Args:
            key: Note key (case-insensitive). Empty lists all keys.

        Returns:
            Dict with ``key`` and ``content``, or ``keys`` list when key empty.
        """
        if not key or not key.strip():
            keys = [
                {"key": k, "bytes": len(v)}
                for k, v in sorted(self._notes.items())
            ]
            return {"count": len(keys), "keys": keys}

        norm_key = self._normalize_key(key)
        if norm_key is None or norm_key not in self._notes:
            return {"error": f"no note found for key '{key}'"}
        return {"key": norm_key, "content": self._notes[norm_key]}

    @tool(
        description="Delete a note by key. Returns whether a note was removed.",
        risk_level="low",
    )
    async def note_delete(self, key: str) -> dict[str, Any]:
        """Delete a note.

        Args:
            key: Note key (case-insensitive).

        Returns:
            Dict with ``key``, ``deleted`` (bool), ``remaining`` count.
        """
        norm_key = self._normalize_key(key)
        if norm_key is None or norm_key not in self._notes:
            return {"key": key, "deleted": False, "remaining": len(self._notes)}
        del self._notes[norm_key]
        return {"key": norm_key, "deleted": True, "remaining": len(self._notes)}

    # ------------------------------------------------------------------
    # Long-term memory tools (F6, opt-in)
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Store a memory that persists ACROSS sessions (decisions, user "
            "preferences, project facts worth remembering next week). Use "
            "note_save for within-session scratch instead. Optional "
            "comma-separated tags and importance (0.0-1.0, default 0.5)."
        ),
        risk_level="low",
    )
    async def memory_store(
        self,
        text: str,
        tags: str = "",
        importance: float = 0.5,
    ) -> dict[str, Any]:
        """Persist a long-term memory item.

        Args:
            text: The memory content (what to remember).
            tags: Optional comma-separated tags for filtering.
            importance: Importance score in [0.0, 1.0] (default 0.5).

        Returns:
            Dict with ``id`` and ``stored`` (bool), or ``error``.
        """
        memory = await self.get_long_term_memory()
        if memory is None:
            return {"error": "long-term memory is not enabled", "stored": False}
        tag_list = [t.strip() for t in str(tags or "").split(",") if t.strip()]
        try:
            return await memory.store(text, tags=tag_list, importance=importance)
        except Exception as e:
            logger.debug("memory_store failed: %s", e)
            return {"error": f"memory_store failed: {e}", "stored": False}

    @tool(
        description=(
            "Recall memories stored in previous sessions by semantic search. "
            "Returns the top matches with id, text, tags, and score."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def memory_recall(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search long-term memory.

        Args:
            query: What to look for (natural language).
            top_k: Maximum number of memories to return (default 5).

        Returns:
            Dict with ``count`` and ``memories`` list, or ``error``.
        """
        memory = await self.get_long_term_memory()
        if memory is None:
            return {"error": "long-term memory is not enabled", "memories": []}
        try:
            memories = await memory.recall(query, top_k=top_k)
            return {"count": len(memories), "memories": memories}
        except Exception as e:
            logger.debug("memory_recall failed: %s", e)
            return {"error": f"memory_recall failed: {e}", "memories": []}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _normalize_key(self, key: str) -> str | None:
        """Normalize a note key: trim, lowercase, cap length."""
        if not isinstance(key, str):
            return None
        norm = key.strip().lower()
        if not norm:
            return None
        return norm[: self.max_key_length]


__all__ = ["MemoryPlugin"]
