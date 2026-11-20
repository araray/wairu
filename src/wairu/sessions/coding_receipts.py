"""Crash receipts for an opt-in headless coding turn."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from wairu.plugins.text_edits import file_revision
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.mutation_preview import mutation_target_path

CODING_RECEIPT_VERSION = 2


class UnsettledTurn(ValueError):
    """An admitted operation has no conclusive receipt."""

    def __init__(self, state: str, detail: str) -> None:
        self.state = state
        super().__init__(detail)


def local_edit(definition: Any) -> bool:
    """Check the concrete handler before trusting its single-file post-image."""
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.shell import ShellPlugin

    builtin = {"patch_file": FilesPlugin, "edit_file": FilesPlugin, "write_file": ShellPlugin}
    owner = builtin.get(getattr(definition, "name", None))
    handler = getattr(definition, "handler", None)
    return (
        owner is not None
        and type(getattr(handler, "__self__", None)) is owner
        and handler.__func__ is getattr(owner, definition.name)
        and getattr(definition, "execution_target", None) != "remote"
    )


def reconcile_edit(
    call: dict[str, Any], definition: Any, proof: dict[str, Any] | None
) -> dict[str, Any]:
    detail = f"Tool {call['name']} ({call['id']}) has no settled result"
    if not proof or not local_edit(definition):
        raise UnsettledTurn("outcome_unknown", detail)
    target = mutation_target_path(call["name"], call["arguments"], definition=definition)
    if target != proof["path"]:
        raise UnsettledTurn("outcome_unknown", detail + " and its authorized target changed")
    try:
        matches = Path(target).is_file() and file_revision(Path(target)) == proof["after"]
    except OSError:
        matches = False
    if not matches:
        raise UnsettledTurn("outcome_unknown", detail + " and its approved post-image is absent")
    observed = {"path": target, "revision": proof["after"], "recovery": "post_image_observed"}
    if call["name"] == "edit_file":
        observed["failed"] = proof["failed_edits"]
    return {
        "call_id": call["id"],
        "tool_name": call["name"],
        "success": True,
        "result": observed,
        "recovery": "post_image_observed",
    }


class CodingReceipts(JournalWriter):
    """Project the last model step and ordered tool receipts while holding a writer lease."""

    def __init__(self, journal: SessionJournal, workspace: str, stream: str | None = None) -> None:
        super().__init__(journal, workspace, "", "coding", stream)
        self.opened: dict[str, Any] = {}
        self.steps: dict[int, dict[str, Any]] = {}
        self.results: dict[str, dict[str, Any]] = {}
        self.approvals: dict[str, dict[str, Any]] = {}
        self.blocked: dict[str, str] | None = None
        self.effects: dict[str, dict[str, Any]] = {}
        self.inflight: int | None = None
        self.session_hook: str | None = None
        self.closed: dict[str, Any] | None = None

    def _apply(self, kind: str, body: dict[str, Any]) -> None:
        if kind != "recovery.blocked":
            self.blocked = None
        if kind == "turn.opened":
            if body.get("version") not in (1, CODING_RECEIPT_VERSION):
                raise ValueError("Unsupported coding turn receipt version")
            self.opened = body
        elif kind == "attempt.started":
            self.inflight = body["step"]
        elif kind == "attempt.settled":
            self.steps[body["step"]] = body
            self.inflight = None
        elif kind == "approval.decided":
            self.approvals[self.call_key(body.get("step"), body["call_id"])] = body
        elif kind == "recovery.blocked":
            self.blocked = body
        elif kind == "effect.started":
            self.effects[self.call_key(body.get("step"), body["call_id"])] = body
        elif kind == "tool.result":
            self.results[self.call_key(body.get("step"), body["result"]["call_id"])] = body
        elif kind == "turn.closed":
            self.closed = body
        elif kind in {"session_hook.started", "session_hook.settled"}:
            self.session_hook = kind
        else:
            raise ValueError("Unknown required coding turn transition")

    def load(self) -> None:
        for event in self.journal.replay(self.workspace, self.category, self.id):
            self._apply(event["kind"], event["body"])
            self.tail = event["seq"]
        if not self.opened:
            raise ValueError("Missing coding turn admission")

    async def add(self, kind: str, key: str, **body: Any) -> None:
        await self.record(f"{kind}/{key}", kind, body)
        self._apply(kind, body)

    @contextmanager
    def coordinate(self) -> Iterator[None]:
        """Keep a durable diagnostic for an unsettled turn before releasing its lease."""
        import asyncio

        with self.claim():
            try:
                yield
            except UnsettledTurn as exc:
                diagnostic = {"state": exc.state, "detail": str(exc)}
                if self.opened and self.blocked != diagnostic:
                    asyncio.run(self.add("recovery.blocked", str(self.tail), **diagnostic))
                raise

    @property
    def step_scoped(self) -> bool:
        return self.opened.get("version") == 2

    def call_key(self, step: int | None, call_id: str) -> str:
        if not self.step_scoped:
            return call_id
        if type(step) is not int or step < 0:
            raise ValueError("Missing model step in a coding call receipt")
        return f"{step}/{call_id}"

    async def add_call(self, kind: str, step: int, wire_id: str, **body: Any) -> None:
        if self.step_scoped:
            body["step"] = step
        await self.add(kind, self.call_key(step, wire_id), **body)

    async def approval(self, call_id: str, approved: bool, preview: Any, *, step: int = 0) -> None:
        decision = {
            **({"step": step} if self.step_scoped else {}),
            "call_id": call_id,
            "approved": approved,
            "file": {
                "path": preview.path,
                "before": preview.revision,
                "after": preview.proposed_revision,
            }
            if preview
            else None,
        }
        key = self.call_key(step, call_id)
        if key in self.approvals:
            if decision != self.approvals[key]:
                raise UnsettledTurn(
                    "approval_changed",
                    "The file preview or approval decision changed before execution",
                )
            return
        await self.add("approval.decided", key, **decision)

    def check_pending(self) -> None:
        if self.inflight is not None:
            raise UnsettledTurn(
                "provider_outcome_unknown",
                f"Model step {self.inflight + 1} started without a response receipt",
            )
        if self.session_hook == "session_hook.started":
            raise UnsettledTurn("outcome_unknown", "Session hook started without a result receipt")

    def status(self) -> dict[str, Any]:
        calls = []
        for step in self.steps.values():
            for call in step["calls"]:
                key = self.call_key(step["step"], call["id"])
                state = "proposed"
                if key in self.results:
                    state = "settled"
                elif key in self.effects:
                    state = "started"
                item = {"id": call["id"], "name": call["name"], "state": state}
                if self.step_scoped:
                    item["step"] = step["step"]
                calls.append(item)
        return {
            "turn_id": self.id,
            "through_seq": self.tail,
            "closed": self.closed is not None,
            "model_steps_settled": len(self.steps),
            "unsettled_model_step": self.inflight,
            "session_hook": self.session_hook,
            "last_recovery_block": self.blocked,
            "calls": calls,
        }
