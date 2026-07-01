# src/wairu/plugins/builtin/memory.py
"""Memory Plugin — lightweight session notes / scratchpad for the agent.

Gives the agent a persistent-in-session notebook to record findings,
decisions, and intermediate results across iterations — the same role that
Claude Code's memory, Codex's notes, and Hermes's memory serve.  This is
deliberately a *simple* key/value store scoped to the plugin instance (one
per session); for cross-session semantic memory, use the semantiscan plugin
(``search_code`` / ``get_context``) or configure grimoire.

Tools:

* ``note_save``   — store or update a note by key (overwrite by default).
* ``note_load``   — read a note by key, or list all keys when key is empty.
* ``note_delete`` — remove a note by key.

Notes are plain strings; the agent decides the structure.  Keys are
lowercased and trimmed.  A ``max_bytes`` cap prevents runaway growth that
would bloat the prompt if notes were ever serialised into context.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from wairu.plugins.base import WairuPlugin, tool

logger = logging.getLogger(__name__)

_DEFAULT_MAX_BYTES: int = 200_000  # total cap across all notes
_DEFAULT_MAX_KEY_LEN: int = 80


class MemoryPlugin(WairuPlugin):
    """Built-in plugin for in-session notes / scratchpad memory.

    Configuration (via ``[wairu.plugins.memory]``)::

        max_bytes = 200000   # total size cap across all notes
        max_key_length = 80  # max characters per note key
    """

    name = "memory"
    version = "1.0.0"
    description = "In-session notes and scratchpad memory"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["memory", "notes", "builtin"]

    async def initialize(self) -> None:
        self.max_bytes: int = int(self.config.get("max_bytes", _DEFAULT_MAX_BYTES))
        self.max_key_length: int = int(
            self.config.get("max_key_length", _DEFAULT_MAX_KEY_LEN)
        )
        self._notes: dict[str, str] = {}
        self._initialized = True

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
