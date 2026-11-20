"""Private, metadata-only observations at the lite dispatcher boundary."""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)
_SCHEMA = "wairu.trace.v1"
_KINDS = frozenset(
    {
        "run.started",
        "run.closed",
        "attempt.started",
        "attempt.returned",
        "attempt.failed",
        "attempt.usage",
        "round.rejected",
        "call.proposed",
        "call.unknown",
        "call.denied",
        "call.blocked",
        "approval.requested",
        "approval.granted",
        "approval.denied",
        "effect.started",
        "effect.succeeded",
        "effect.failed",
    }
)
# Source and model material never enter the capture queue. Arbitrary tool names
# from a remote catalog are also outside the local metadata contract.
_BUILTINS = frozenset(
    {
        "read_file",
        "read_file_lines",
        "write_file",
        "patch_file",
        "edit_file",
        "list_dir",
        "glob",
        "grep",
        "run_command",
        "search_code",
        "index_code",
        "get_context",
        "task",
        "batch_task",
        "agent_swarm",
    }
)


class TraceRecorder:
    """One ordered producer on the host loop and one private file writer."""

    def __init__(self, path: Path, capacity: int = 512):
        self._file = os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
            "w",
            encoding="utf-8",
            buffering=1,
        )
        self._queue = queue.Queue(maxsize=capacity)
        self._seq = 0
        self._attempt = 0
        self._call = 0
        self._dropped = 0
        self._run = uuid.uuid4().hex
        self._start = time.monotonic_ns()
        self._thread = threading.Thread(target=self._write, name="wairu-trace", daemon=True)
        self._thread.start()
        self._event(
            "run.started",
            boundary="lite_dispatcher",
            fidelity="semantic",
            unix_time_ns=time.time_ns(),
        )

    def _record(self, kind, **fields):
        self._seq += 1
        return {
            "schema": _SCHEMA,
            "run": self._run,
            "seq": self._seq,
            "elapsed_ns": time.monotonic_ns() - self._start,
            "kind": kind,
            **fields,
        }

    def _event(self, kind, **fields):
        try:
            self._queue.put_nowait(self._record(kind, **fields))
        except queue.Full:
            self._dropped += 1

    def _write(self):
        failed = False
        with self._file:
            while (row := self._queue.get()) is not None:
                if not failed:
                    try:
                        self._file.write(json.dumps(row, separators=(",", ":")) + "\n")
                    except OSError as exc:
                        logger.warning("Session trace writer failed (%s)", type(exc).__name__)
                        failed = True

    @contextmanager
    def attempt(self, schemas: int, feedback: int, staged: int):
        self._attempt += 1
        attempt = self._attempt
        self._event(
            "attempt.started", attempt=attempt, schemas=schemas, feedback=feedback, staged=staged
        )
        try:
            yield
        except BaseException:
            self._event("attempt.failed", attempt=attempt)
            raise
        else:
            self._event("attempt.returned", attempt=attempt)

    def usage(self, prompt, completion):
        self._event(
            "attempt.usage",
            attempt=self._attempt,
            prompt_tokens=prompt if type(prompt) is int else None,
            completion_tokens=completion if type(completion) is int else None,
        )

    def round_rejected(self) -> None:
        self._event("round.rejected", attempt=self._attempt)

    def propose(self, name: str) -> int:
        self._call += 1
        self._event(
            "call.proposed",
            attempt=self._attempt,
            call=self._call,
            tool=name if name in _BUILTINS else "other",
        )
        return self._call

    def tool_event(self, kind: str, call: int):
        self._event(kind, attempt=self._attempt, call=call)

    def close(self, exit_code: int):
        # Closing happens after processing stops. The reserved final observation
        # reports overflow even if the last producer event was dropped.
        self._queue.put(self._record("run.closed", dropped=self._dropped, exit_code=exit_code))
        self._queue.put(None)
        self._thread.join()


def inspect_trace(path: Path) -> dict:
    """Summarize a partial or closed run without echoing untrusted file contents."""
    kinds: Counter = Counter()
    seq = gaps = 0
    closed = False
    run_id = None
    with path.open("rb") as stream:
        while line := stream.readline(8193):
            if len(line) > 8192:
                raise ValueError("oversize trace record")
            if closed:
                raise ValueError("data after closed trace")
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("schema") != _SCHEMA or closed:
                raise ValueError("invalid trace record")
            if run_id is None:
                run_id = row.get("run")
            kind, number = row.get("kind"), row.get("seq")
            if (
                type(number) is not int
                or number <= seq
                or row.get("run") != run_id
                or not isinstance(kind, str)
                or kind not in _KINDS
                or not isinstance(run_id, str)
                or not re.fullmatch(r"[0-9a-f]{32}", run_id)
            ):
                raise ValueError("invalid trace sequence or run identity")
            gaps += number - seq - 1
            kinds[kind] += 1
            seq = number
            closed = kind == "run.closed"
            if closed and gaps != row.get("dropped"):
                raise ValueError("trace drop count disagrees with sequence gaps")
    return {
        "schema": _SCHEMA,
        "run": run_id,
        "closed": closed,
        "missing_events": gaps,
        "counts": dict(kinds),
    }
