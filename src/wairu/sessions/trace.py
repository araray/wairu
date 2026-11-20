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
_TURN_SCHEMA = "wairu.trace.v2"
_RECEIPT_KINDS = frozenset({"effect.reconciled", "turn.replayed", "turn.suspended"})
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

    def __init__(self, path: Path, capacity: int = 512, *, turn_id: str | None = None):
        turn = uuid.UUID(turn_id).hex if turn_id is not None else None
        self._schema = _TURN_SCHEMA if turn else _SCHEMA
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
            **({"turn": turn} if turn else {}),
        )

    def _record(self, kind, **fields):
        self._seq += 1
        return {
            "schema": self._schema,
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

    def receipt(self, kind: str, journal_seq: int) -> None:
        """Link to the durable event without copying any of its contents."""
        if self._schema == _TURN_SCHEMA and kind in _RECEIPT_KINDS:
            self._event(kind, journal_seq=journal_seq)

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
    run_id = turn_id = None
    schema = _SCHEMA
    with path.open("rb") as stream:
        while line := stream.readline(8193):
            if len(line) > 8192:
                raise ValueError("oversize trace record")
            if closed:
                raise ValueError("data after closed trace")
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("invalid trace record")
            if run_id is None:
                run_id = row.get("run")
                schema = row.get("schema")
                if schema == _TURN_SCHEMA:
                    turn_id = row.get("turn")
                    if not isinstance(turn_id, str) or not re.fullmatch(r"[0-9a-f]{32}", turn_id):
                        raise ValueError("invalid trace turn identity")
            if schema not in (_SCHEMA, _TURN_SCHEMA) or row.get("schema") != schema:
                raise ValueError("invalid trace schema")
            kind, number = row.get("kind"), row.get("seq")
            if (
                type(number) is not int
                or number <= seq
                or row.get("run") != run_id
                or not isinstance(kind, str)
                or (kind not in _KINDS and not (schema == _TURN_SCHEMA and kind in _RECEIPT_KINDS))
                or not isinstance(run_id, str)
                or not re.fullmatch(r"[0-9a-f]{32}", run_id)
            ):
                raise ValueError("invalid trace sequence or run identity")
            if kind in _RECEIPT_KINDS and (
                type(row.get("journal_seq")) is not int or row["journal_seq"] < 1
            ):
                raise ValueError("invalid trace journal cursor")
            gaps += number - seq - 1
            kinds[kind] += 1
            seq = number
            closed = kind == "run.closed"
            if closed and gaps != row.get("dropped"):
                raise ValueError("trace drop count disagrees with sequence gaps")
    return {
        "schema": schema,
        "run": run_id,
        **({"turn_id": turn_id} if turn_id else {}),
        "closed": closed,
        "missing_events": gaps,
        "counts": dict(kinds),
    }
