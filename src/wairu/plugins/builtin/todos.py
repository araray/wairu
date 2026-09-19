# src/wairu/plugins/builtin/todos.py
"""Todos Plugin — in-session task tracking for the agent.

Gives the agent the same lightweight task list that coding agents like
Claude Code, Codex, and Hermes use to organise multi-step work:

* ``todo_write``  — replace the whole list with a fresh plan (atomic).
* ``todo_read``   — return the current list (id, content, status).

The list lives in plugin state and is reset when the plugin is reloaded.
It is intentionally simple — no persistence across sessions — because the
plan is meant to be regenerated per goal.  The value is that the agent can
externalise its plan, mark steps done as it works, and avoid losing track
of what remains — exactly the failure mode flagged in the Wairu
DIAGNOSTIC_REPORT (P0: plan exhaustion / premature completion).

Status values: ``pending``, ``in_progress``, ``completed``, ``cancelled``.
Only ONE item should be ``in_progress`` at a time.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from wairu.plugins.base import WairuPlugin, tool

logger = logging.getLogger(__name__)

_VALID_STATUSES = {"pending", "in_progress", "completed", "cancelled"}


class TodosPlugin(WairuPlugin):
    """Built-in plugin for in-session task tracking.

    Configuration (via ``[wairu.plugins.todos]``)::

        max_items = 50  # cap on list length to bound prompt size
    """

    name = "todos"
    version = "1.0.0"
    description = "In-session task list for tracking multi-step work"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["todo", "tasks", "planning", "builtin"]

    async def initialize(self) -> None:
        self.max_items: int = int(self.config.get("max_items", 50))
        self._todos: list[dict[str, Any]] = []
        self._next_id: int = 1
        self._initialized = True

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Replace the task list with a fresh plan. Provide an ordered list "
            "of items, each with a 'content' string and optional 'status' "
            "(default 'pending'). Use this at the start of multi-step work and "
            "whenever the plan changes. Only ONE item should be 'in_progress'. "
            "Returns the updated list."
        ),
        risk_level="low",
    )
    async def todo_write(
        self,
        todos: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Replace the task list atomically.

        Args:
            todos: Ordered list of items. Each item is a dict with:
                - content (str, required): the task description
                - status (str, optional): one of pending/in_progress/completed/cancelled
                - id (str, optional): stable id; auto-assigned if omitted

        Returns:
            Dict with ``count`` and ``todos`` (the stored list).
        """
        if not isinstance(todos, list):
            return {"error": "todos must be a list of item objects"}

        # Validate before mutating so a bad input leaves state intact.
        normalised: list[dict[str, Any]] = []
        for index, item in enumerate(todos):
            if not isinstance(item, dict):
                return {"error": f"todo item {index} is not an object"}
            content = str(item.get("content", "")).strip()
            if not content:
                return {"error": f"todo item {index} has empty content"}
            status = str(item.get("status", "pending")).strip().lower()
            if status not in _VALID_STATUSES:
                return {
                    "error": (
                        f"todo item {index} has invalid status '{status}'. "
                        f"Valid: {', '.join(sorted(_VALID_STATUSES))}"
                    )
                }
            normalised.append(
                {
                    "content": content,
                    "status": status,
                    "id": str(item["id"]).strip() if item.get("id") else "",
                }
            )

        # Cap length
        if len(normalised) > self.max_items:
            normalised = normalised[: self.max_items]

        # Enforce at most one in_progress; keep the first, demote the rest.
        seen_in_progress = False
        for item in normalised:
            if item["status"] == "in_progress":
                if seen_in_progress:
                    item["status"] = "pending"
                else:
                    seen_in_progress = True

        # Assign stable ids, preserving caller-provided ids where valid.
        self._next_id = 1
        for item in normalised:
            item_id = item.get("id") or ""
            if not item_id:
                item_id = str(self._next_id)
                self._next_id += 1
            item["id"] = item_id

        self._todos = normalised
        return {"count": len(self._todos), "todos": self._snapshot()}

    @tool(
        description=(
            "Return the current task list with ids, content, and status. "
            "Use this to review progress before deciding the next step."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def todo_read(self) -> dict[str, Any]:
        """Return the current task list.

        Returns:
            Dict with ``count`` and ``todos``.
        """
        return {"count": len(self._todos), "todos": self._snapshot()}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _snapshot(self) -> list[dict[str, Any]]:
        """Return a shallow copy of the current list."""
        return [
            {"id": t["id"], "content": t["content"], "status": t["status"]}
            for t in self._todos
        ]


__all__ = ["TodosPlugin"]
