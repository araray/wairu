"""Follow registered native captures with their original worker turn coordinates."""

import json

from wairu.sessions.trace_accounting import ACCOUNTING_LOOKUP, ACCOUNTING_PENDING
from wairu.sessions.trace_catalog import recorded_worker_captures
from wairu.sessions.trace_follow import TraceMetadataFollower, is_watch_activity


class _WorkerFeed:
    def __init__(self, capture, number):
        binding = capture.binding
        self.worker = binding.worker
        self.base = {"type": "watch.trace", "capture": number, "run_id": binding.run_id,
                     "turn_id": binding.turn_id, **{key: self.worker[key] for key in (
                         "member", "origin", "iteration", "generation",
                     )}}
        self.frames = []
        self.follower = TraceMetadataFollower(capture.path, self.frames.append, expected_turn=binding.turn_id,
                                              binding=binding, nofollow=True)
        self.finished = False

    def _verified_requests(self, journal):
        sequences = {frame["attempt_at"] for frame in self.frames if "attempt_at" in frame}
        if not sequences:
            return {}
        with journal.transaction() as db:
            rows = db.execute("""
                SELECT seq, json_extract(body,'$.step') AS step,
                    json_extract(body,'$.worker_generation') AS generation,
                    json_type(body,'$.completion.spend')='true' AS managed
                FROM events
                WHERE stream=? AND kind='attempt.started' AND json_extract(body,'$.worker_generation')<=?
                  AND json_type(body,'$.worker_generation')='integer' AND json_type(body,'$.step')='integer'
                  AND seq IN (SELECT value FROM json_each(?))
            """, (self.base["turn_id"], self.worker["generation"], json.dumps(sorted(sequences))))
            return {row["seq"]: (row["step"], row["generation"], row["managed"]) for row in rows}

    def poll(self, journal, emit, *, drain):
        if self.finished:
            return False
        extent = None
        while True:
            self.frames.clear()
            update = None
            try:
                update = self.follower.poll_metadata(through_extent=extent)
            except (OSError, ValueError):
                self.frames.append({"type": "trace.state", "state": "unavailable",
                                    "through_trace_seq": self.follower.projection.seq})
            observed = self._verified_requests(journal)
            for frame in self.frames:
                if not is_watch_activity(frame):
                    continue
                if frame["type"] == "trace.state":
                    emit({**self.base, "type": "watch.trace_state", "path": str(self.follower.path),
                          "state": frame["state"], "through_trace_seq": frame["through_trace_seq"]})
                    continue
                sequence, step = frame.get("attempt_at"), frame.get("step")
                request_step, generation, managed = observed.get(sequence, (None, None, False))
                if frame["type"] == ACCOUNTING_LOOKUP and frame["source"] == "recovery":
                    linked = bool(managed and request_step == step)
                else:
                    linked = (request_step == step and generation == self.worker["generation"]
                              and sequence > self.worker["after"]
                              and (frame["type"] not in (ACCOUNTING_LOOKUP, ACCOUNTING_PENDING) or managed))
                emit({**self.base, "link": "verified" if linked else "unavailable",
                      **({"attempt_at": sequence, "step": step} if linked else {}),
                      "trace": {key: value for key, value in frame.items() if key not in ("attempt_at", "turn_id")}})
            if update is None:
                self.finished = True
                return False
            self.finished = update.terminal
            if not (drain and self.follower.backlog):
                return update.state in {"following", "catching up"}
            extent = self.follower.extent


class SwarmTraceWatch:
    def __init__(self, journal, workspace, batch, members, emit):
        self.journal, self.workspace, self.batch, self.members = journal, workspace, batch, members
        self.emit = emit
        self.sources = {}
        self.number = 0

    def poll(self, *, drain=False):
        captures = recorded_worker_captures(self.journal, self.workspace, self.batch, members=self.members)
        active = False
        for capture in reversed(captures):
            run = capture.binding.run_id
            feed = self.sources.get(run)
            if feed is None:
                self.number += 1
                feed = self.sources[run] = _WorkerFeed(capture, self.number)
            if feed.poll(self.journal, self.emit, drain=drain):
                active = True
        selected = {capture.binding.run_id for capture in captures}
        for run in self.sources.keys() - selected:
            del self.sources[run]
        return active
