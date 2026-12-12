"""Display committed native receipts for a Darwin editor prompt."""

import asyncio
import logging
from dataclasses import dataclass, field

from acp.schema import SessionUpdateNotice

from wairu.host.acp import _tool_id
from wairu.host.darwin_feed import DarwinFeed
from wairu.sessions.tool_outcomes import shell_exit_label
from wairu.sessions.trace_darwin_turn import DARWIN_SHELL_EXIT

CAPABILITY = "wairu.dev/darwinActivity"
_LOG = logging.getLogger(__name__)
_MODEL_FIELDS = (
    "phase", "model_call", "attempt_at", "outcome", "elapsed_ns", "prompt_tokens", "completion_tokens",
    "cached_tokens", "reasoning_tokens", "reported_cost_usd", "cost", "steering_count",
)
_MODEL_TITLES = {
    "plan": "Planning", "think": "Choosing the next action", "validate": "Validating the action",
    "reflect": "Reviewing the outcome", "finalize": "Writing the answer", "response_repair": "Repairing the answer",
}
_EFFECT_STATUS = {"started": "in_progress", "succeeded": "completed", "failed": "failed", "unknown": "pending",
                  "skipped": "failed", "detached": "completed"}
_EFFECT_DETAIL = {"unknown": "Tool outcome is unconfirmed.", "skipped": "Recorded invocation skipped.",
                  "detached": "The job continues in the background."}


@dataclass
class ActivityPosition:
    turn_id: str
    after: int = 0
    tools: dict[str, str] = field(default_factory=dict)
    running: dict[str, tuple[str, dict]] = field(default_factory=dict)


class DarwinEditorActivity:
    def __init__(self, bridge, recording, position=None):
        writer = recording.writer
        self.bridge = bridge
        self.feed = DarwinFeed(writer.journal, writer.workspace)
        self.position = position if position is not None and position.turn_id == writer.id else ActivityPosition(writer.id)
        self.bridge.tools = self.position.tools
        self.lock = asyncio.Lock()
        self.changed = asyncio.Event()
        self.stopped = False

    async def follow(self):
        while not self.stopped:
            await self.changed.wait()
            self.changed.clear()
            if self.stopped:
                return
            await self.sync()

    def stop(self):
        self.stopped = True
        self.changed.set()

    async def sync(self, *, through=None, historical=False, parked=False):
        async with self.lock:
            try:
                await self._publish(through=through, historical=historical, parked=parked)
            except Exception as exc:
                # Progress availability must not affect a native decision or its recovery.
                _LOG.debug("Darwin editor progress unavailable (%s)", type(exc).__name__)

    async def _publish(self, *, through, historical, parked):
        position = self.position
        queued = {}
        while True:
            page = await asyncio.to_thread(self.feed.read, position.turn_id, after=position.after, through=through, limit=32)
            through = page["through_seq"]
            for row in page["records"]:
                for frame in row["events"]:
                    update = self._tool_update(frame, row["seq"])
                    if update is not None:
                        identifier, *fields = update
                        if historical:
                            queued[identifier] = fields
                        else:
                            await self._send_tool(identifier, *fields)
                    elif self.bridge.activity_notices and not historical:
                        await self._model_notice(frame, row["seq"])
                position.after = row["seq"]
            position.after = page["next_after"]
            if not page["has_more"]:
                break
        if parked:
            for identifier, (name, metadata) in position.running.items():
                if page["state"] == "open":
                    queued[identifier] = (name, "pending", "Recorded tool is awaiting recovery.", {**metadata, "paused": True})
                else:
                    queued[identifier] = (name, "failed", "The turn closed before a tool result was recorded.",
                                          {**metadata, "turnClosed": True})
            if page["state"] != "open":
                position.running.clear()
        for identifier, fields in queued.items():
            await self._send_tool(identifier, *fields)

    def _tool_update(self, frame, sequence):
        kind = frame["type"]
        if kind not in {"darwin.approval", "darwin.effect", "darwin.idempotent_tool", "darwin.question", DARWIN_SHELL_EXIT}:
            return None
        position = self.position
        if kind == "darwin.question":
            name, state = frame["tool"], frame["state"]
            identifier = _tool_id(position.turn_id, frame["model_call"], name)
            meta = {"turnId": position.turn_id, "sequence": sequence, "type": kind, "state": state}
            if state == "pending":
                position.running[identifier] = name, meta
                return identifier, name, "pending", "Waiting for an answer.", meta
            position.running.pop(identifier, None)
            detail = {"answered": "Answer recorded.", "expired": "Question expired.",
                      "background": "The answer window remains open while Darwin works."}[state]
            return identifier, name, "completed", detail, meta
        review_at = frame.get("review_at")
        reviews = self.feed.projection.recording.tool_lineage.editor_reviews
        review = reviews.get(review_at)
        if review is not None:
            iteration, name = review
            identifier = _tool_id(position.turn_id, iteration, name)
        elif kind == "darwin.approval":
            return None
        elif kind == "darwin.idempotent_tool":
            name = frame["tool"]
            identifier = _tool_id(position.turn_id, "idempotent", frame["call"])
        else:
            name = frame.get("tool", "run_command")
            effect = frame["shell_exit"]["effect"] if kind == DARWIN_SHELL_EXIT else frame["effect"]
            identifier = _tool_id(position.turn_id, "effect", effect)
        meta = {"turnId": position.turn_id, "sequence": sequence, "type": kind}
        if kind == "darwin.approval":
            state = frame["state"]
            detail = {"denied": "Approval declined.", "stale": "Reviewed file changed before dispatch."}.get(state)
            status = "failed" if detail else "pending"
        elif kind == DARWIN_SHELL_EXIT:
            exit_receipt = frame["shell_exit"]
            state = "failed" if exit_receipt["exit_code"] or exit_receipt["timed_out"] else "succeeded"
            status, detail = _EFFECT_STATUS[state], shell_exit_label(exit_receipt)
            meta["effectId"] = exit_receipt["effect"]
        else:
            state = frame["state"]
            status, detail = _EFFECT_STATUS[state], _EFFECT_DETAIL.get(state)
            if kind == "darwin.idempotent_tool":
                meta["callId"] = frame["call"]
            else:
                meta.update(effectId=frame["effect"], recovered=frame["recovered"])
        meta["state"] = state
        if review_at is not None:
            meta["reviewAt"] = review_at
        if status == "in_progress":
            position.running[identifier] = name, meta
        elif kind != "darwin.approval" or status == "failed":
            position.running.pop(identifier, None)
        return identifier, name, status, detail, meta

    async def _send_tool(self, identifier, name, status, detail, metadata):
        await self.bridge._publish_tool(identifier, name, status, detail, meta={CAPABILITY: metadata})

    async def _model_notice(self, frame, sequence):
        kind = frame["type"]
        if kind not in {"darwin.model_started", "darwin.model_settled"}:
            return
        phase = _MODEL_TITLES.get(frame.get("phase"), "Calling the model")
        detail = f"Attempt {frame['model_call']} · {frame['outcome']}"
        if "completion_tokens" in frame:
            detail += f" · {frame['completion_tokens']:,} output tokens"
        if "steering_count" in frame:
            detail += f" · {frame['steering_count']} steering corrections"
        metadata = {"turnId": self.position.turn_id, "sequence": sequence, "type": kind,
                    **{key: frame[key] for key in _MODEL_FIELDS if key in frame}}
        await self.bridge.connection.session_update(self.bridge.session_id, SessionUpdateNotice(
            severity="info", title=f"Darwin · {phase}", description=detail, field_meta={CAPABILITY: metadata},
        ))
