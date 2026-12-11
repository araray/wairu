"""Attach provider and prepared-context observations to a live coding journal."""

from collections import deque
from pathlib import Path
from time import monotonic

from wairu.sessions.trace_accounting import ACCOUNTING_LOOKUP, ACCOUNTING_PENDING, format_accounting_lookup
from wairu.sessions.trace_catalog import recorded_turn_captures
from wairu.sessions.trace_context import format_preparation_changes
from wairu.sessions.trace_follow import TraceMetadataFollower, is_watch_activity
from wairu.sessions.trace_tool_calls import TOOL_CALL_LABELS, tool_call_timings


class _CaptureFeed:
    def __init__(self, path, number, turn_id, emit, *, binding=None, darwin=False):
        self.number, self.emit = number, emit
        self.frames = deque()
        self.follower = TraceMetadataFollower(path, self._enqueue, expected_turn=turn_id, binding=binding, nofollow=True)
        self.run_id = None
        self.state = None
        self.finished = False
        self.darwin = darwin

    def _enqueue(self, frame):
        if frame["type"] == "run.started":
            self.run_id = frame["run_id"]
        elif is_watch_activity(frame):
            self.frames.append(frame)

    def _show_state(self, state, through):
        if state != self.state:
            self.state = state
            self.emit({"type": "watch.trace_state", "capture": self.number, "state": state,
                       "through_trace_seq": through,
                       **({"run_id": self.run_id} if self.run_id is not None else {})})

    def _publish(self, cursor, journal_view, *, final):
        while self.frames:
            frame = self.frames[0]
            sequence = frame.get("attempt_at")
            proposal = frame.get("proposal_sequence") if frame["type"] in TOOL_CALL_LABELS else None
            if max(sequence or 0, proposal or 0) > cursor and not final:
                return
            if frame["type"] == "trace.state":
                self.frames.popleft()
                self._show_state(frame["state"], frame["through_trace_seq"])
                continue
            if self.darwin:
                link = {}
                if self.follower.binding is not None:
                    kind = frame["type"]
                    if kind in TOOL_CALL_LABELS:
                        link = journal_view.tool_trace_link(self.run_id, frame)
                    elif kind in {"provider.observation", "provider.transport"}:
                        if route := self.follower.projection.provider_projection.attempts.get(frame.get("provider_attempt")):
                            link = journal_view.trace_link(self.run_id, route)
                    if not link and not final and (kind in TOOL_CALL_LABELS or kind.startswith("provider.")):
                        if journal_view.tail() > cursor:
                            return
            else:
                if proposal is not None:
                    request, proposal_step = journal_view.proposals.get(proposal, (None, None))
                    sequence = request if proposal_step == frame.get("step") else None
                start = journal_view.requests.get(sequence)
                link = {"attempt_at": sequence, "step": start[0]} if start is not None and start[0] == frame.get("step") else {}
            self.frames.popleft()
            self.emit({"type": "watch.trace", "capture": self.number, "run_id": self.run_id,
                       "link": "verified" if link else "unavailable", **link,
                       "trace": {key: value for key, value in frame.items() if key not in ("attempt_at", "turn_id")}})

    def poll(self, cursor, journal_view, *, snapshot, terminal):
        self._publish(cursor, journal_view, final=snapshot or terminal)
        if self.finished or self.frames:
            return
        try:
            update = self.follower.poll_metadata()
            if snapshot:
                extent = self.follower.extent
                while self.follower.backlog:
                    self._publish(cursor, journal_view, final=True)
                    update = self.follower.poll_metadata(through_extent=extent)
        except (OSError, ValueError) as exc:
            self._publish(cursor, journal_view, final=True)
            if isinstance(exc, FileNotFoundError) and self.follower.identity is None:
                self._show_state("waiting for file", 0)
            else:
                self.finished = True
                self._show_state("unavailable", self.follower.projection.seq if self.run_id is not None else 0)
        else:
            self._publish(cursor, journal_view, final=snapshot or terminal)
            self.finished = update.terminal


class TurnTraceWatch:
    def __init__(self, turn, emit, paths, *, discover, darwin=False):
        self.turn, self.emit = turn, emit
        self.discover = discover
        self.darwin = darwin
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
        self.sources[key] = _CaptureFeed(path, len(self.sources) + 1, self.turn.id, self.emit,
                                         binding=binding, darwin=self.darwin)

    def poll(self, cursor, journal_view, *, snapshot, terminal):
        now = monotonic()
        if self.discover and (self.last_discovery is None or terminal or now - self.last_discovery >= 1):
            captures = recorded_turn_captures(self.turn.journal, self.turn.workspace, self.turn.id, limit=16)
            for item in reversed(captures):
                self._attach(item.path, binding=item.binding)
            self.last_discovery = now
        for source in sorted(self.sources.values(), key=lambda feed: feed.number):
            source.poll(cursor, journal_view, snapshot=snapshot, terminal=terminal)
        return any(source.state in {"following", "catching up"} or source.frames for source in self.sources.values())


def format_trace_watch(record):
    prefix = f"Capture {record['capture']}"
    if record["type"] == "watch.trace_state":
        return f"{prefix} · {record['state']} · trace #{record['through_trace_seq']}"
    frame = record["trace"]
    reconciling = {"attempt.reconciled": "Saved model reply adopted", "effect.reconciled": "Tool effect reconciled"}
    if caption := reconciling.get(frame["type"]):
        return f"{prefix} · trace #{frame['trace_seq']} · {caption} · journal #{frame['journal_seq']}"
    where = "unlinked request"
    if record["link"] == "verified":
        if "model_call" in record:
            where = f"Darwin call {record['model_call']} · journal #{record['attempt_at']}"
        elif "review_at" in record:
            where = f"Darwin review #{record['review_at']}"
        else:
            where = f"Request #{record['attempt_at']}"
    parts = [where, f"{prefix} · trace #{frame['trace_seq']}"]
    kind = frame["type"]
    if kind == ACCOUNTING_LOOKUP:
        return " · ".join([*parts, "OpenRouter accounting", format_accounting_lookup(frame)])
    if kind == ACCOUNTING_PENDING:
        return " · ".join([*parts, "Saved reply handed off for OpenRouter accounting"])
    if kind in TOOL_CALL_LABELS:
        parts.append(f"Call {frame['call']} · {frame.get('tool', 'other')} · {TOOL_CALL_LABELS[kind]}")
        parts.extend(f"{label} #{record[field]}" for field, label in (("review_at", "Review"), ("effect_at", "Effect"))
                     if field in record and (field != "review_at" or "model_call" in record))
        if catalog := frame.get("catalog"):
            parts.append(catalog.replace("_", " "))
        parts.extend(tool_call_timings({"approval_wait_ns": None, "invocation_ns": None, **frame,
                                        "hooks": [frame["hook"]] if "hook" in frame else []}))
        return " · ".join(parts)
    if kind == "attempt.started":
        parts.extend(f"{frame[key]:,} {label}" for key, label in (
            ("schemas", "tool schemas"), ("feedback", "feedback messages"), ("staged", "staged items"),
        ) if key in frame)
        parts.extend(f"{label} #{frame[key]}" for key, label in (
            ("instruction_sequence", "workspace instructions"), ("pressure_sequence", "context pressure"),
            ("retry_sequence", "retry"), ("context_retry_sequence", "context retry"),
        ) if key in frame)
        return " · ".join(parts)
    if kind == "round.rejected":
        return " · ".join([*parts, "Tool-call round rejected"])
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
    if outcome := frame.get("outcome"):
        parts.append(outcome.replace("_", " "))
    for key, label in (("observed_ns", "provider"), ("http_elapsed_ns", "HTTP")):
        if key in frame:
            parts.append(f"{label} +{frame[key] / 1e6:,.1f} ms")
    parts.extend(f"{frame[key]:,} {label}" for key, label in (
        ("prompt_tokens", "input tokens"), ("completion_tokens", "output tokens"),
        ("cached_prompt_tokens", "cached input tokens"),
        ("required_input_tokens", "required input tokens"), ("available_input_tokens", "available input tokens"),
    ) if key in frame)
    if candidate := frame.get("request_text_candidate"):
        parts.append(f"Prompt selector {candidate['attempt']} {candidate['exchange']}")
    if context := frame.get("context"):
        if (messages := context["messages"]["total"]) is not None:
            parts.append(f"{messages:,} messages")
        if (tools := context["tools"]["total"]) is not None:
            parts.append(f"{tools:,} normalized tool declarations")
        budget = context["estimated_budget"]
        if "final_token_count" in budget:
            parts.append(f"{budget['final_token_count']:,} estimated input tokens")
        if "available_context_tokens" in budget:
            parts.append(f"{budget['available_context_tokens']:,} available")
        if preparation := context.get("preparation"):
            parts.extend(f"{count} {source.replace('_', ' ')}" for source, count in preparation["source_counts"].items())
            parts.extend(format_preparation_changes(preparation))
    return " · ".join(parts)
