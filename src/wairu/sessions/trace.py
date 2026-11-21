"""Private, metadata-only observations at Wairu dispatcher and council boundaries."""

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
_COUNCIL_SCHEMA = "wairu.trace.council.v1"
_COUNCIL_KINDS = frozenset(
    {
        "council.opened",
        "owner.decided",
        "owner.paused",
        "owner.pause_resolved",
        "owner.retry_authorized",
        "seat.carried",
        "seat.started",
        "seat.returned",
        "facilitator.started",
        "facilitator.returned",
        "round.sealed",
        "council.closed",
    }
)
_COUNCIL_STATUSES = frozenset(
    {
        "voted",
        "abstained",
        "failed",
        "timed_out",
        "identity_unknown",
        "route_mismatch",
        "budget_denied",
        "budget_unconfirmed",
        "invalid_ballot",
        "invalid_challenges",
        "published",
        "no_source_ballots",
        "advisory",
        "unresolved",
        "ended",
    }
)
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

    def __init__(
        self,
        path: Path,
        capacity: int = 512,
        *,
        turn_id: str | None = None,
        council_id: str | None = None,
    ):
        turn = uuid.UUID(turn_id).hex if turn_id is not None else None
        if turn and council_id is not None:
            raise ValueError("Choose one trace boundary")
        self.council_id = uuid.UUID(council_id).hex if council_id is not None else None
        self._schema = _COUNCIL_SCHEMA if self.council_id else (_TURN_SCHEMA if turn else _SCHEMA)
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
            boundary="model_council" if self.council_id else "lite_dispatcher",
            fidelity="semantic",
            unix_time_ns=time.time_ns(),
            **({"turn": turn} if turn else {}),
            **({"council": self.council_id} if self.council_id else {}),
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

    def council_event(
        self,
        kind: str,
        *,
        number=None,
        revision=None,
        attempt=None,
        ordinal=None,
        status=None,
        prompt_tokens=None,
        completion_tokens=None,
        journal_seq=None,
        late_at=None,
    ) -> None:
        """Queue only fixed vocabulary and numerical measurements from the host."""
        if self._schema != _COUNCIL_SCHEMA or kind not in _COUNCIL_KINDS:
            raise ValueError("Invalid council observation")
        fields = {
            k: v
            for k, v in (
                ("round", number),
                ("brief_revision", revision),
                ("attempt", attempt),
                ("ordinal", ordinal),
                ("journal_seq", journal_seq),
                ("late_at", late_at),
            )
            if type(v) is int and v > 0
        }
        if status in _COUNCIL_STATUSES:
            fields["status"] = status
        if kind in {"seat.returned", "facilitator.returned"}:
            fields["prompt_tokens"] = prompt_tokens if type(prompt_tokens) is int else None
            fields["completion_tokens"] = (
                completion_tokens if type(completion_tokens) is int else None
            )
        self._event(kind, **fields)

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
    run_id = turn_id = council_id = None
    outcomes: Counter = Counter()
    participants: dict[tuple[int, int, int], dict] = {}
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
                elif schema == _COUNCIL_SCHEMA:
                    council_id = row.get("council")
                    if (
                        row.get("kind") != "run.started"
                        or not isinstance(council_id, str)
                        or not re.fullmatch(r"[0-9a-f]{32}", council_id)
                    ):
                        raise ValueError("Invalid council trace identity")
            if (
                schema not in (_SCHEMA, _TURN_SCHEMA, _COUNCIL_SCHEMA)
                or row.get("schema") != schema
            ):
                raise ValueError("invalid trace schema")
            kind, number = row.get("kind"), row.get("seq")
            if schema == _COUNCIL_SCHEMA:
                allowed_kinds = _COUNCIL_KINDS | {"run.started", "run.closed"}
                for field in ("brief_revision", "attempt"):
                    if field in row and (type(row[field]) is not int or row[field] < 1):
                        raise ValueError("Invalid council revision or attempt")
                if "status" in row:
                    if not isinstance(row["status"], str) or row["status"] not in _COUNCIL_STATUSES:
                        raise ValueError("Invalid council trace outcome")
                    outcomes[row["status"]] += 1
            else:
                allowed_kinds = _KINDS | _RECEIPT_KINDS if schema == _TURN_SCHEMA else _KINDS
            if (
                type(number) is not int
                or number <= seq
                or row.get("run") != run_id
                or not isinstance(kind, str)
                or kind not in allowed_kinds
                or not isinstance(run_id, str)
                or not re.fullmatch(r"[0-9a-f]{32}", run_id)
            ):
                raise ValueError("invalid trace sequence or run identity")
            if (
                kind in _RECEIPT_KINDS or (schema == _COUNCIL_SCHEMA and "journal_seq" in row)
            ) and (type(row.get("journal_seq")) is not int or row["journal_seq"] < 1):
                raise ValueError("invalid trace journal cursor")
            if schema == _COUNCIL_SCHEMA and kind in {
                "seat.started",
                "seat.returned",
                "facilitator.started",
                "facilitator.returned",
            }:
                round_number, ordinal = row.get("round"), row.get("ordinal")
                role, event = kind.split(".")
                elapsed = row.get("elapsed_ns")
                if (
                    type(round_number) is not int
                    or not 1 <= round_number <= 3
                    or type(elapsed) is not int
                    or elapsed < 0
                    or (role == "seat" and (type(ordinal) is not int or ordinal < 1))
                    or (role == "facilitator" and ordinal is not None)
                ):
                    raise ValueError("Invalid council participant observation")
                key = (round_number, ordinal or 0, row.get("attempt", 1))
                item = participants.setdefault(
                    key,
                    {
                        "round": round_number,
                        "role": role,
                        **({"ordinal": ordinal} if ordinal else {}),
                        **{k: row[k] for k in ("brief_revision", "attempt") if k in row},
                        "outcome": "unconfirmed",
                        "duration_ns": None,
                    },
                )
                if event == "started":
                    item["started_ns"] = elapsed
                else:
                    item["outcome"] = row.get("status", "unconfirmed")
                    if "started_ns" in item:
                        if elapsed < item["started_ns"]:
                            raise ValueError("Invalid council participant duration")
                        item["duration_ns"] = elapsed - item["started_ns"]
                if "journal_seq" in row:
                    item["journal_seq"] = row["journal_seq"]
                if "late_at" in row:
                    if (
                        event != "returned" or type(row["late_at"]) is not int
                        or not 0 < row["late_at"] < row.get("journal_seq", 0)
                    ):
                        raise ValueError("Invalid council pause cursor")
                    item["late_at"] = row["late_at"]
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
        **(
            {
                "council_id": council_id,
                "outcomes": dict(outcomes),
                "participants": [participants[key] for key in sorted(participants)],
            }
            if council_id
            else {}
        ),
        "closed": closed,
        "missing_events": gaps,
        "counts": dict(kinds),
    }
