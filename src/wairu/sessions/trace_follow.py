"""Follow complete records from one append-only native capture."""

from __future__ import annotations

import os
import stat
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from wairu.sessions.trace import _RECORD_LIMIT, TracePrefix, TraceProjection
from wairu.sessions.trace_accounting import ACCOUNTING_LOOKUP, ACCOUNTING_PENDING, lookup_fields
from wairu.sessions.trace_context import PUBLIC_TOOLS
from wairu.sessions.trace_export import _PREFIXES, read_trace_report
from wairu.sessions.trace_links import model_start_link
from wairu.sessions.trace_liveness import writer_lock_held
from wairu.sessions.trace_timing import TraceTiming
from wairu.sessions.trace_tool_calls import TOOL_CALL_LABELS, observed_call

_RECORDS_PER_POLL = 256
_FOLLOW_SCHEMA = "wairu.trace.follow.v1"
_FOLLOW_NUMBERS = (
    "elapsed_ns", "unix_time_ns", "attempt", "step", "journal_seq", "instruction_sequence", "pressure_sequence",
    "retry_sequence", "context_retry_sequence", "headless_prompt_sequence",
    "call", "proposal_sequence", "invocation", "approval_sequence", "effect_sequence", "schemas", "feedback", "staged",
    "first_stream_text_at_ns", "dropped", "exit_code", "round", "seat", "brief_revision", "route_ordinal",
    "observation_sequence", "observed_ns", "dropped_before", "messages", "tools", "prompt_tokens",
    "completion_tokens", "cached_prompt_tokens", "chunks", "status_code", "required_input_tokens",
    "available_input_tokens", "http_sequence", "http_dropped_before", "http_elapsed_ns", "exchange", "byte_count",
    "fragments", "ordinal", "late_at",
)


class TraceSourceChanged(ValueError):
    """The path no longer contains the same append-only capture."""


@dataclass(frozen=True)
class TraceBinding:
    run_id: str
    turn_id: str | None
    device: int
    inode: int
    worker: dict | None = None
    council_id: str | None = None
    workflow_model: dict | None = None

    def verify_file(self, info):
        if (info.st_dev, info.st_ino) != (self.device, self.inode):
            raise TraceSourceChanged("Recorded trace file was replaced")
        if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise TraceSourceChanged("Recorded trace file is no longer private")

    def verify(self, stream, info):
        self.verify_file(info)
        header = TraceProjection()
        header.accept_line(stream.readline(_RECORD_LIMIT + 1))
        if (header.run_id, header.turn_id, header.worker, header.council_id, header.workflow_model) != (
            self.run_id, self.turn_id, self.worker, self.council_id, self.workflow_model,
        ):
            raise TraceSourceChanged("Recorded trace header does not match the saved capture")
        stream.seek(0)


@contextmanager
def open_capture(path, *, binding: TraceBinding | None = None, nofollow=False):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if nofollow and not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("This platform cannot open captures without following symlinks")
    if binding is not None or nofollow:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Choose a regular trace file")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            if binding is not None:
                binding.verify(stream, info)
            yield stream, info
    finally:
        os.close(descriptor)


def read_trace_snapshot(path: Path, *, binding: TraceBinding | None = None) -> tuple[dict, tuple[int, str]]:
    """Read the capture's current extent and a checkpoint for that exact prefix."""
    try:
        path = path.expanduser()
    except RuntimeError as exc:
        raise ValueError("Could not expand the trace path") from exc
    timing = TraceTiming()
    prefix = TracePrefix()
    with open_capture(path, binding=binding) as (stream, info):
        snapshot = read_trace_report(stream, include_context=True, on_record=timing.observe,
                                     extent=info.st_size, prefix=prefix, local_replies=True)
    return timing.augment(snapshot), prefix.checkpoint()


@dataclass(frozen=True)
class TraceFollowUpdate:
    report: dict | None
    state: str
    checkpoint: tuple[int, str] | None = None

    @property
    def terminal(self) -> bool:
        return self.state in ("closed", "interrupted")


class TraceFollower:
    """Keep one projection and byte cursor, with only a short-lived read descriptor."""

    def __init__(self, path: Path, *, binding: TraceBinding | None = None, include_context=True, on_record=None,
                 nofollow=False, local_replies=False):
        try:
            self.path = path.expanduser().absolute()
        except RuntimeError as exc:
            raise ValueError("Could not expand the trace path") from exc
        self.projection = TraceProjection(include_context=include_context)
        self.on_record = on_record
        self.prefix = TracePrefix()
        self.timing = TraceTiming()
        self.binding = binding
        self.nofollow = nofollow
        self.adoptions = None
        if local_replies:
            from wairu.sessions.trace_adoption import TraceAdoptions

            self.adoptions = TraceAdoptions()
        self.identity: tuple[int, int] | None = None
        self.header = b""
        self.tail: tuple[int, bytes] | None = None
        self.offset = 0
        self.extent = 0
        self.backlog = False
        self.published_sequence: int | None = None
        self.published_timing = False

    def poll(self, *, include_timing=False, include_report=True, through_extent=None) -> TraceFollowUpdate:
        with open_capture(self.path, binding=self.binding, nofollow=self.nofollow) as (stream, info):
            identity = (info.st_dev, info.st_ino)
            if self.identity is None:
                self.identity = identity
            elif self.identity != identity or info.st_size < self.extent:
                raise TraceSourceChanged("Trace source was replaced or truncated")
            if self.header and stream.read(len(self.header)) != self.header:
                raise TraceSourceChanged("Trace header changed while following")
            if self.tail:
                offset, last = self.tail
                stream.seek(offset)
                if stream.read(len(last)) != last:
                    raise TraceSourceChanged("Previously read trace boundary changed")
            extent = info.st_size if through_extent is None else min(through_extent, info.st_size)
            if extent != self.extent or self.backlog:
                self.backlog = self._consume(stream, extent)
                self.extent = extent
            state = self._state(stream)
        report = None
        timed = include_timing or state in ("closed", "interrupted")
        if include_report and (self.published_sequence != self.projection.seq or (timed and not self.published_timing)):
            report = self.projection.snapshot()
            if self.adoptions is not None:
                self.adoptions.augment(report, info)
            if timed:
                self.timing.augment(report)
            self.published_sequence = self.projection.seq
            self.published_timing = timed
        return TraceFollowUpdate(report, state, self.prefix.checkpoint() if report is not None else None)

    def _consume(self, stream, extent):
        stream.seek(self.offset)
        for _ in range(_RECORDS_PER_POLL):
            if self.offset == extent:
                return False
            raw = stream.readline(min(_RECORD_LIMIT + 1, extent - self.offset))
            if not raw:
                raise TraceSourceChanged("Trace source was truncated while reading")
            if not self.header and raw.startswith(_PREFIXES):
                raise ValueError("Use /trace browse for a shareable report")
            row = self.projection.accept_line(raw)
            if row is None:
                return False
            self.prefix.add(raw)
            self.timing.observe(row)
            if not self.header:
                self.header = raw
            self.tail = self.offset, raw
            self.offset += len(raw)
            if self.on_record is not None:
                self.on_record(row)
            if self.adoptions is not None:
                self.adoptions.observe(row)
        return self.offset < extent

    def _state(self, stream):
        if self.backlog:
            return "catching up"
        if self.projection.closed:
            return "closed"
        if not self.header:
            return "waiting for header"
        if not self.projection.has_writer_lock:
            return "writer status unknown"
        held = writer_lock_held(stream)
        if held is False and os.fstat(stream.fileno()).st_size == self.extent:
            return "interrupted"
        return "writer status unknown" if held is None else "following"


def start_trace_follow(path: Path, *, binding: TraceBinding | None = None) -> tuple[TraceFollower, TraceFollowUpdate]:
    follower = TraceFollower(path, binding=binding, local_replies=True)
    return follower, follower.poll()


def _follow_record(row, projection):
    kind = row["kind"]
    frame = {"schema": _FOLLOW_SCHEMA, "type": kind, "trace_seq": row["seq"], **{
        key: row[key] for key in _FOLLOW_NUMBERS if type(row.get(key)) is int
    }}
    if isinstance(tool := row.get("tool"), str) and (tool in PUBLIC_TOOLS or tool == "other"):
        frame["tool"] = tool
    if (ordinal := observed_call(row)) is not None:
        call = projection.tool_calls[ordinal]
        frame["tool"] = call.tool
        if "hook" in row:
            frame["hook"] = row["hook"]
        if "argument_issue" in row:
            frame["argument_issue"] = row["argument_issue"]
        if kind == "call.proposed" and "catalog" in row:
            frame["catalog"] = row["catalog"]
        frame.update({key: value for key, value in call.timings().items() if value is not None})
    if kind == "run.started":
        frame.update({key: value for key, value in (
            ("run_id", projection.run_id), ("turn_id", projection.turn_id), ("council_id", projection.council_id),
            ("worker", projection.worker),
            ("workflow_model", projection.workflow_model),
        ) if value is not None})
    elif kind == "attempt.usage":
        if (source := row.get("usage_source")) in ("provider", "estimate", "unclassified", "ledger"):
            frame["usage_source"] = source
    elif kind == ACCOUNTING_LOOKUP:
        frame.update(lookup_fields(row))
    elif kind == "provider.observation":
        frame.update({key: row[key] for key in (
            "provider_request", "provider_attempt", "provider", "configured_instance", "model", "reported_model",
            "requested_pool", "phase", "outcome", "streaming", "http_observation",
        ) if key in row})
        if source := row.get("required_context_source_v2", row.get("required_context_source")):
            frame["required_context_source"] = source
        if "context_manifest" in row:
            frame["context"] = projection.provider_projection.attempts[row["provider_attempt"]]["context"]
    elif kind == "provider.transport":
        frame.update({key: row[key] for key in (
            "provider_request", "provider_attempt", "http_phase", "outcome", "endpoint", "content_encoding",
            "response_mode",
        ) if key in row})
        if (projection.retention and row["http_phase"] == "request" and "byte_count" in frame):
            frame["request_text_candidate"] = {
                "attempt": frame["provider_attempt"], "exchange": frame["exchange"],
                "expires_at": projection.retention["expires_at"],
            }
    if projection.council_id and kind.startswith("provider."):
        frame["participant"] = row["participant"]
        if "phase_sequence" in row:
            frame["phase_sequence"] = row["phase_sequence"]
    elif projection.council_id:
        if "status" in row:
            frame["status"] = row["status"]
        if kind in {"seat.phase_started", "seat.phase_returned"}:
            frame.update(phase=row["phase"], model_call=row["model_call"])
    return frame


def is_watch_activity(frame):
    kind = frame["type"]
    return (
        kind.startswith("provider.")
        or kind in (ACCOUNTING_LOOKUP, ACCOUNTING_PENDING, "attempt.started", "attempt.reconciled", "effect.reconciled",
                    "round.rejected", "trace.state")
        or (kind in TOOL_CALL_LABELS and frame.get("call", 0) > 0)
    )


class TraceMetadataFollower(TraceFollower):
    """Incrementally project the metadata stream shared by the terminal watchers."""

    def __init__(self, path, emit, *, expected_turn=None, binding=None, nofollow=False):
        super().__init__(path, binding=binding, include_context=False, on_record=self._observe, nofollow=nofollow)
        self.emit = emit
        self.expected_turn = expected_turn
        self.model_starts = {}
        self.state = None

    def _observe(self, row):
        projection = self.projection
        expected_worker = self.binding.worker if self.binding is not None else None
        if self.expected_turn is not None and (projection.turn_id != self.expected_turn or projection.worker != expected_worker):
            raise TraceSourceChanged("Trace capture belongs to a different recorded coding stream")
        frame = _follow_record(row, projection)
        if row["kind"] == ACCOUNTING_LOOKUP:
            frame.update(attempt_at=row["journal_seq"], turn_id=projection.turn_id)
        if link := model_start_link(row, turn_bound=projection.turn_id is not None):
            self.model_starts[link["attempt"]] = (link["journal_seq"], link["step"])
        if ((row["kind"].startswith(("attempt.", "provider.")) or row["kind"] == "round.rejected"
             or observed_call(row) is not None)
                and (start := self.model_starts.get(frame.get("attempt"))) is not None
                and frame.get("step", start[1]) == start[1]):
            frame.update(attempt_at=start[0], step=start[1], turn_id=projection.turn_id)
        self.emit(frame)

    def poll_metadata(self, *, through_extent=None):
        update = self.poll(include_report=False, through_extent=through_extent)
        if update.state != self.state:
            self.state = update.state
            self.emit({"schema": _FOLLOW_SCHEMA, "type": "trace.state", "state": update.state,
                       "through_trace_seq": self.projection.seq})
        return update


def follow_trace(path, emit, *, stopped=None, nofollow=False):
    """Emit each validated trace record's metadata as it becomes available."""
    follower = TraceMetadataFollower(path, emit, nofollow=nofollow)
    while True:
        final_poll = stopped is not None and stopped.is_set()
        try:
            update = follower.poll_metadata()
        except FileNotFoundError:
            if stopped is None or follower.identity is not None:
                raise
        else:
            if update.terminal:
                return
            if follower.backlog:
                continue
        if final_poll:
            return
        if stopped is not None:
            stopped.wait(.2)
        else:
            time.sleep(.2)
