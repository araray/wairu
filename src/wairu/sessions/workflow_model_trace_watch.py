"""Follow registered workflow model captures under their verified step starts."""

from wairu.sessions.trace_follow import TraceMetadataFollower, is_watch_activity


class _CaptureFeed:
    def __init__(self, capture, number):
        binding = capture.binding
        self.scope = binding.workflow_model
        self.coordinates = {"capture": number, "run_id": binding.run_id,
                            "attempt_at": self.scope["start_sequence"], "link": "verified"}
        self.frames = []
        self.follower = TraceMetadataFollower(capture.path, self.frames.append, binding=binding, nofollow=True)
        self.finished = False

    def poll(self, emit, *, drain):
        extent = None
        while not self.finished:
            try:
                update = self.follower.poll_metadata(through_extent=extent)
            except (OSError, ValueError):
                update = None
                self.frames.append({"type": "trace.state", "state": "unavailable",
                                    "through_trace_seq": self.follower.projection.seq})
            for frame in self.frames:
                if frame["type"] == "trace.state":
                    emit(self.scope, {**self.coordinates, "type": "watch.trace_state", "path": str(self.follower.path),
                                      "state": frame["state"], "through_trace_seq": frame["through_trace_seq"]})
                elif is_watch_activity(frame):
                    emit(self.scope, {**self.coordinates, "type": "watch.trace", "trace": frame})
            self.frames.clear()
            self.finished = update is None or update.terminal
            if not (drain and self.follower.backlog and not self.finished):
                return not self.finished and update.state in {"following", "catching up"}
            extent = self.follower.extent
        return False


class WorkflowModelTraceWatch:
    def __init__(self, emit):
        self.emit = emit
        self.feeds = {}
        self.number = 0

    def poll(self, captures, *, drain):
        active = False
        retained = set()
        for capture in captures:
            run = capture.binding.run_id
            retained.add(run)
            if run not in self.feeds:
                self.number += 1
                self.feeds[run] = _CaptureFeed(capture, self.number)
            active |= self.feeds[run].poll(self.emit, drain=drain)
        for run in self.feeds.keys() - retained:
            del self.feeds[run]
        return active
