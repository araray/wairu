"""One-use approvals for tool calls retried by an autonomous session."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any
from uuid import uuid4

from wairu.sessions.journal import contract_digest
from wairu.sessions.mutation_preview import MutationPreview


class DeferredToolApprovals:
    def __init__(self) -> None:
        self._offers: dict[str, tuple[dict[str, Any], Any]] = {}
        # Hold the handler through review and retry so its identity cannot
        # be reused if a plugin reload replaces it.
        self._next: dict[str, Any] = {}
        self._active: dict[str, Any] | None = None

    def begin_attempt(self) -> None:
        if self._active is not None:
            raise RuntimeError("An autonomous tool attempt is already active")
        self._offers.clear()
        self._active, self._next = self._next, {}

    def end_attempt(self) -> None:
        self._active = None

    @contextmanager
    def attempt(self):
        self.begin_attempt()
        try:
            yield
        finally:
            self.end_attempt()

    def review(
        self,
        definition: Any,
        arguments: dict[str, Any],
        preview: MutationPreview | None,
        review_arguments: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Consume a matching grant, or return a snapshot for human review."""
        row = {
            "tool_name": str(definition.name),
            "arguments": arguments,
            "risk_level": str(getattr(definition, "risk_level", "unknown")),
        }
        if review_arguments is not None:
            row["review_arguments"] = review_arguments
        if preview is not None:
            row.update(diff=preview.diff, diff_path=preview.path, diff_is_creation=preview.is_creation)
        key = contract_digest({
            "offer": row,
            "workspace": str(Path.cwd().resolve()),
            "handler": id(definition.handler),
            "parameters": getattr(definition, "parameters", {}),
            "rune": getattr(definition, "rune_id", None),
            "permissions": getattr(definition, "permissions", []),
            "target": getattr(definition, "execution_target", None),
            "before": preview.revision if preview else None,
            "after": preview.proposed_revision if preview else None,
        })
        if self._active is not None and key in self._active:
            del self._active[key]
            return None

        if key not in self._offers:
            self._offers[key] = deepcopy({**row, "request_id": uuid4().hex}), definition.handler
        return deepcopy(self._offers[key][0])

    def approve(self, offer: dict[str, Any]) -> bool:
        """Stage one exact offer for the next attempt."""
        if self._active is not None:
            return False
        for key, (saved, handler) in self._offers.items():
            if saved["request_id"] == offer.get("request_id") and contract_digest(saved) == contract_digest(offer):
                del self._offers[key]
                self._next[key] = handler
                return True
        return False
