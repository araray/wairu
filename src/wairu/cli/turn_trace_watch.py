"""Attach provider and prepared-context observations to a live coding journal."""

from collections import deque
from pathlib import Path
from time import monotonic

from wairu.sessions.trace_catalog import recorded_turn_captures
from wairu.sessions.trace_context import format_preparation_changes
from wairu.sessions.trace_follow import TraceMetadataFollower


class _CaptureFeed:
    def __init__(self, path, number, turn_id, emit, *, binding=None):
        self.number, self.emit = number, emit
        self.frames = deque()
        self.follower = TraceMetadataFollower(path, self._enqueue, expected_turn=turn_id, binding=binding, nofollow=True)
        self.run_id = None
        self.state = None
        self.finished = False

    def _enqueue(self, frame):
        if frame["type"] == "run.started":
            self.run_id = frame["run_id"]
        elif frame["type"].startswith("provider.") or frame["type"] == "trace.state":
            self.frames.append(frame)

    def _show_state(self, state, through):
        if state != self.state:
            self.state = state
            self.emit({"type": "watch.trace_state", "capture": self.number, "state": state,
                       "through_trace_seq": through,
                       **({"run_id": self.run_id} if self.run_id is not None else {})})

    def _publish(self, cursor, requests, *, final):
        while self.frames:
            frame = self.frames[0]
            sequence = frame.get("attempt_at")
            if sequence is not None and sequence > cursor and not final:
                return
            self.frames.popleft()
            if frame["type"] == "trace.state":
                self._show_state(frame["state"], frame["through_trace_seq"])
                continue
            start = requests.get(sequence)
            linked = start is not None and start[0] == frame.get("step")
            self.emit({"type": "watch.trace", "capture": self.number, "run_id": self.run_id,
                       "link": "verified" if linked else "unavailable",
                       **({"attempt_at": sequence, "step": start[0]} if linked else {}),
                       "trace": {key: value for key, value in frame.items() if key not in ("attempt_at", "turn_id")}})

    def poll(self, cursor, requests, *, snapshot, terminal):
        self._publish(cursor, requests, final=snapshot or terminal)
        if self.finished or self.frames:
            return
        try:
            update = self.follower.poll_metadata()
            if snapshot:
                extent = self.follower.extent
                while self.follower.backlog:
                    self._publish(cursor, requests, final=True)
                    update = self.follower.poll_metadata(through_extent=extent)
        except (OSError, ValueError) as exc:
            self._publish(cursor, requests, final=True)
            if isinstance(exc, FileNotFoundError) and self.follower.identity is None:
                self._show_state("waiting for file", 0)
            else:
                self.finished = True
                self._show_state("unavailable", self.follower.projection.seq if self.run_id is not None else 0)
        else:
            self._publish(cursor, requests, final=snapshot or terminal)
            self.finished = update.terminal


class TurnTraceWatch:
    def __init__(self, turn, emit, paths, *, discover):
        self.turn, self.emit = turn, emit
        self.discover = discover
        self.last_discovery = None
        self.sources = {}
        for path in paths:
            self._attach(path)

    def _attach(self, path, *, binding=None):
        path = Path(path).expanduser().absolute()
        key = path, binding.run_id if binding else None
        if key in self.sources:
            return
        if binding and (explicit := self.sources.get((path, None))) is not None:
            identity = binding.device, binding.inode
            if explicit.follower.identity in (None, identity) and explicit.run_id in (None, binding.run_id):
                explicit.follower.binding = binding
                del self.sources[(path, None)]
                self.sources[key] = explicit
                return
        self.sources[key] = _CaptureFeed(path, len(self.sources) + 1, self.turn.id, self.emit, binding=binding)

    def poll(self, cursor, requests, *, snapshot, terminal):
        now = monotonic()
        if self.discover and (self.last_discovery is None or terminal or now - self.last_discovery >= 1):
            captures = recorded_turn_captures(self.turn.journal, self.turn.workspace, self.turn.id, limit=16)
            for item in reversed(captures):
                self._attach(item.path, binding=item.binding)
            self.last_discovery = now
        for source in sorted(self.sources.values(), key=lambda feed: feed.number):
            source.poll(cursor, requests, snapshot=snapshot, terminal=terminal)
        return any(source.state in {"following", "catching up"} or source.frames for source in self.sources.values())


def format_trace_watch(record):
    prefix = f"Capture {record['capture']}"
    if record["type"] == "watch.trace_state":
        return f"{prefix} · {record['state']} · trace #{record['through_trace_seq']}"
    frame = record["trace"]
    where = f"#{record['attempt_at']}" if record["link"] == "verified" else "unlinked request"
    parts = [where, f"{prefix} · trace #{frame['trace_seq']}"]
    if frame["type"] == "provider.observation":
        route = ":".join(value for value in (frame.get("configured_instance") or frame.get("provider"),
                                              frame.get("model")) if value)
        if route:
            parts.append(route)
    phase = frame.get("phase") or frame.get("http_phase") or "provider observation unavailable"
    parts.append(phase.replace("_", " "))
    if "exchange" in frame:
        parts.append(f"exchange {frame['exchange']}")
    if "status_code" in frame:
        parts.append(f"HTTP {frame['status_code']}")
    if "byte_count" in frame:
        parts.append(f"{frame['byte_count']:,} bytes")
    if context := frame.get("context"):
        if (messages := context["messages"]["total"]) is not None:
            parts.append(f"{messages:,} messages")
        budget = context["estimated_budget"]
        if "final_token_count" in budget:
            parts.append(f"{budget['final_token_count']:,} estimated input tokens")
        if "available_context_tokens" in budget:
            parts.append(f"{budget['available_context_tokens']:,} available")
        if preparation := context.get("preparation"):
            parts.extend(f"{count} {source.replace('_', ' ')}" for source, count in preparation["source_counts"].items())
            parts.extend(format_preparation_changes(preparation))
    return " · ".join(parts)
