"""Follow private council captures and link dispatches to durable participant receipts."""

from wairu.sessions.trace_catalog import recorded_council_captures
from wairu.sessions.trace_council_timeline import council_mark, council_route_scope, verify_council_mark
from wairu.sessions.trace_follow import TraceMetadataFollower

_STARTS = {"seat.started", "seat.phase_started", "facilitator.started"}
_CAPTURE_LIMIT = 16


class _CouncilFeed:
    def __init__(self, capture, number):
        binding = capture.binding
        self.identity = {"capture": number, "run_id": binding.run_id, "council_id": binding.council_id}
        self.frames = []
        self.starts = {}
        self.follower = TraceMetadataFollower(capture.path, self.frames.append, binding=binding, nofollow=True)
        self.extent = None
        self.active = False
        self.finished = False

    def read(self, *, fixed=False):
        if self.finished:
            return
        try:
            update = self.follower.poll_metadata(through_extent=self.extent)
        except (OSError, ValueError):
            self.frames.append({"type": "trace.state", "state": "unavailable",
                                "through_trace_seq": self.follower.projection.seq})
            self.active, self.finished = False, True
        else:
            if fixed:
                self.extent = self.follower.extent
            self.active = update.state in {"following", "catching up"}
            self.finished = update.terminal

    def publish(self, entries, emit):
        for frame in self.frames:
            kind = frame["type"]
            if kind == "trace.state":
                emit({**self.identity, "type": "watch.trace_state", "path": str(self.follower.path),
                      "state": frame["state"], "through_trace_seq": frame["through_trace_seq"]})
            elif kind in _STARTS:
                if entry := entries.get(frame.get("journal_seq")):
                    try:
                        scope = verify_council_mark(entry, council_mark({**frame, "kind": kind}))
                    except ValueError:
                        continue
                    self.starts[scope] = entry["sequence"]
            elif kind.startswith("provider."):
                scope = council_route_scope(frame)
                sequence = self.starts.get(scope)
                coordinates = {}
                if sequence is not None:
                    coordinates = {key: frame[key] for key in (
                        "round", "brief_revision", "participant", "seat", "attempt",
                    ) if key in frame}
                    coordinates["attempt_at"] = sequence
                emit({**self.identity, **coordinates, "type": "watch.trace",
                      "link": "verified" if sequence is not None else "unavailable", "trace": frame})
        self.frames.clear()


class CouncilTraceWatch:
    def __init__(self, journal, workspace, council):
        self.journal, self.workspace, self.council = journal, workspace, council
        self.sources = {}
        self.number = 0
        self.initialized = False

    def read(self, *, fixed=False):
        if not (fixed and self.initialized):
            captures = recorded_council_captures(self.journal, self.workspace, self.council, limit=_CAPTURE_LIMIT)
            for capture in reversed(captures):
                run = capture.binding.run_id
                if run not in self.sources:
                    self.number += 1
                    self.sources[run] = _CouncilFeed(capture, self.number)
            selected = {capture.binding.run_id for capture in captures}
            for run in self.sources.keys() - selected:
                del self.sources[run]
            self.initialized = True
        for source in self.sources.values():
            source.read(fixed=fixed)

    def publish(self, entries, emit):
        for source in self.sources.values():
            source.publish(entries, emit)

    @property
    def active(self):
        return any(source.active for source in self.sources.values())

    @property
    def backlog(self):
        return any(not source.finished and source.follower.backlog for source in self.sources.values())
