"""Locate opt-in captures of recorded turns and conversations."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from wairu.sessions.conversation_index import conversation_parent
from wairu.sessions.darwin_recording import DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING
from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.sessions.trace import _worker_scope, _workflow_model_scope, format_trace, inspect_trace
from wairu.sessions.trace_follow import TraceBinding, open_capture, start_trace_follow

_CATEGORY = "trace-capture"
_WORKER_CATEGORY = "worker-trace-capture"
_COUNCIL_CATEGORY = "council-trace-capture"
_MODEL_CATEGORY = "workflow-model-trace-capture"
_OPENED = "capture.opened"
logger = logging.getLogger(__name__)


def remember_capture(receipts, path, recorder):
    run, device, inode = recorder.capture_identity()
    journal = receipts.journal
    with journal.transaction(write=True) as db:
        parent = receipts.parent
        if parent:
            interactive_darwin = db.execute("""
                SELECT 1 FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
                WHERE s.workspace=? AND s.id=? AND s.parent=? AND s.category=? AND e.kind='darwin.opened'
            """, (receipts.workspace, receipts.id, parent, INTERACTIVE_DARWIN_RECORDING)).fetchone()
            if not interactive_darwin and conversation_parent(db, receipts.workspace, receipts.id) != parent:
                raise ValueError("Trace capture has no recorded conversation")
        elif not db.execute("""
            SELECT 1 FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
            WHERE s.workspace=? AND s.id=? AND s.parent=''
              AND ((s.category='coding' AND e.kind='turn.opened' AND json_type(e.body,'$.parent_session') IS NULL)
                   OR (s.category=? AND e.kind='darwin.opened'))
        """, (receipts.workspace, receipts.id, DARWIN_RECORDING)).fetchone():
            raise ValueError("Trace capture has no recorded headless turn")
        journal.append_in_transaction(
            db, stream=run, workspace=receipts.workspace, parent=parent, category=_CATEGORY,
            expected_tail=0, command="open", kind=_OPENED,
            body={"path": str(Path(path).absolute()), "turn": receipts.id, "device": device, "inode": inode},
        )


def index_capture(receipts, path, recorder):
    try:
        remember_capture(receipts, path, recorder)
    except (OSError, ValueError, sqlite3.Error) as exc:
        logger.warning("Could not index private turn trace (%s)", type(exc).__name__)


def _worker_capture_append(receipts, path, recorder, worker):
    run, device, inode = recorder.capture_identity()
    return partial(
        receipts.journal.append_in_transaction, stream=run, workspace=receipts.workspace,
        parent=worker["batch"], category=_WORKER_CATEGORY, expected_tail=0, command="open", kind=_OPENED,
        body={"path": str(Path(path).absolute()), "turn": receipts.id, "device": device, "inode": inode, "worker": worker},
    )


def register_capture_at_worker_open(receipts, recorder, worker):
    """Bind a trace prepared for the exact opening after its worker fence passes."""
    worker = _worker_scope(worker)
    if receipts.tail != 0 or worker != {**receipts.trace_scope(), "after": 1}:
        raise ValueError("Trace capture differs from the pending worker opening")
    return _worker_capture_append(receipts, recorder.path, recorder, worker)


async def index_worker_capture(receipts, path, recorder, worker):
    """Bind a worker capture to its original workspace, turn and admitted generation."""
    try:
        worker = _worker_scope(worker)
        append = _worker_capture_append(receipts, path, recorder, worker)
        journal = receipts.journal

        def write(db):
            row = db.execute("""
                SELECT t.tail, o.body AS opening, e.body AS start FROM streams t
                JOIN events o ON o.stream=t.id AND o.seq=1 AND o.kind='turn.opened'
                JOIN streams b ON b.id=? AND b.category='swarm' AND b.parent=t.parent AND b.workspace=t.workspace
                JOIN events e ON e.stream=b.id AND e.command=? AND e.kind='member.started'
                WHERE t.id=? AND t.workspace=? AND t.parent=? AND t.category='swarm-turn'
            """, (worker["batch"], f"{worker['generation']}:start-{worker['member']}",
                  receipts.id, receipts.workspace, receipts.parent)).fetchone()
            if row is None or row["tail"] < worker["after"]:
                raise ValueError("Trace capture has no recorded worker turn")
            opening, start = json.loads(row["opening"])["worker"], json.loads(row["start"])
            if (any(opening[key] != worker[key] for key in ("batch", "member", "origin", "iteration"))
                    or (start["ordinal"], start["stream_origin"], start.get("generation", 1)) != (
                        worker["member"], worker["origin"], worker["generation"],
                    )):
                raise ValueError("Trace capture differs from its worker admission")
            append(db)

        await journal.commit_receipt(write)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as exc:
        logger.warning("Could not index private worker trace (%s)", type(exc).__name__)


def _append_council_capture(db, writer, recorder):
    if writer.category != "council" or recorder.council_id != writer.id:
        raise ValueError("Trace capture has a different council scope")
    run, device, inode = recorder.capture_identity()
    writer.journal.append_in_transaction(
        db, stream=run, workspace=writer.workspace, parent=writer.id, category=_COUNCIL_CATEGORY,
        expected_tail=0, command="open", kind=_OPENED,
        body={"path": str(recorder.path), "device": device, "inode": inode},
    )


def index_council_capture(writer, recorder):
    """Register a private file after a native council's opening is durable."""
    try:
        with writer.journal.transaction(write=True) as db:
            opened = db.execute("""
                SELECT 1 FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
                WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='council'
                  AND e.kind='council.opened'
            """, (writer.id, writer.workspace, writer.parent)).fetchone()
            if opened is None:
                raise ValueError("Trace capture has no recorded council opening")
            _append_council_capture(db, writer, recorder)
    except (OSError, ValueError, sqlite3.Error) as exc:
        logger.warning("Could not index private council trace (%s)", type(exc).__name__)


def index_workflow_council_capture(writer, effect, recorder):
    """Register a private file under the approved workflow's native council."""
    from wairu.sessions.workflow_council_binding import require_parent

    try:
        with writer.journal.transaction(write=True) as db:
            require_parent(db, writer, effect)
            _append_council_capture(db, writer, recorder)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as exc:
        logger.warning("Could not index private workflow council trace (%s)", type(exc).__name__)


def index_workflow_model_capture(writer, effect, recorder):
    """Bind the opened file to the original live workflow approval and start."""
    from wairu.sessions.workflow_model_recovery import model_start_receipts

    try:
        with writer.journal.transaction(write=True, timeout=0.25) as db:
            start, approval = model_start_receipts(
                db, writer.workspace, effect, recorder.workflow_model["start_sequence"], live=True,
            )
            scope = {key: effect[key] for key in ("workflow", "step", "call_id")}
            scope.update(start_sequence=start, approval_sequence=approval)
            if writer.category != "workflow" or scope["workflow"] != writer.id or recorder.workflow_model != scope:
                raise ValueError("Trace does not belong to the approved workflow model call")
            run, device, inode = recorder.capture_identity()
            writer.journal.append_in_transaction(
                db, stream=run, workspace=writer.workspace, parent=writer.id, category=_MODEL_CATEGORY,
                expected_tail=0, command="open", kind=_OPENED,
                body={"path": str(recorder.path), "device": device, "inode": inode, "workflow_model": scope},
            )
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as exc:
        logger.warning("Could not index private workflow model trace (%s)", type(exc).__name__)
        return False
    return True


@dataclass(frozen=True)
class RecordedTrace:
    path: Path
    binding: TraceBinding
    at: str

    def follow(self):
        try:
            return start_trace_follow(self.path, binding=self.binding)
        except OSError:
            raise ValueError(f"Recorded trace {self.binding.run_id} is unavailable at its saved path") from None

    def show(self):
        try:
            with open_capture(self.path, binding=self.binding) as (stream, info):
                return format_trace(inspect_trace(stream, extent=info.st_size, local_replies=True))
        except OSError:
            raise ValueError(f"Recorded trace {self.binding.run_id} is unavailable at its saved path") from None

    def timing(self):
        from wairu.sessions.trace_timing import format_trace_timing, inspect_trace_timing

        try:
            with open_capture(self.path, binding=self.binding) as (stream, info):
                return format_trace_timing(inspect_trace_timing(stream, extent=info.st_size))
        except OSError:
            raise ValueError(f"Recorded trace {self.binding.run_id} is unavailable at its saved path") from None

    def context(self):
        from wairu.sessions.trace import inspect_context_progression
        from wairu.sessions.trace_context import format_context_progression

        try:
            with open_capture(self.path, binding=self.binding) as (stream, info):
                return format_context_progression(
                    inspect_context_progression(stream, extent=info.st_size, local_replies=True),
                )
        except OSError:
            raise ValueError(f"Recorded trace {self.binding.run_id} is unavailable at its saved path") from None

    def http(self, attempt: str | None):
        from wairu.sessions.trace_http import format_http, inspect_http

        try:
            with open_capture(self.path, binding=self.binding) as (stream, info):
                report = inspect_trace(stream, extent=info.st_size)
        except OSError:
            raise ValueError(f"Recorded trace {self.binding.run_id} is unavailable at its saved path") from None
        attempts = report.get("provider_attempts", ())
        if not attempts:
            raise ValueError("This capture has no observed provider attempts.")
        return format_http(inspect_http(report, attempt or str(len(attempts))))


def conversation_trace(
    args: str, conversation: str | None, *, latest: RecordedTrace | None = None,
) -> str | RecordedTrace | None:
    """Handle conversation lookups, leaving explicit file commands to the regular parser."""
    words = args.split()
    if words in (["timing", "latest"], ["context", "latest"]):
        action, params = words[0], []
    elif words[:2] == ["http", "latest"]:
        if len(words) > 3:
            raise ValueError("Use /trace http latest [ATTEMPT].")
        action, params = "http", []
    elif not words or words[0] not in ("recent", "latest", "open"):
        return None
    else:
        action, *params = words
    run = None
    if action == "open" and len(params) == 1 and re.fullmatch(r"[0-9a-f]{32}", params[0]):
        run = params[0]
    elif action == "open" or params:
        raise ValueError("Use /trace recent, /trace latest or /trace open CAPTURE_ID")
    if latest is not None and action != "recent" and (run is None or run == latest.binding.run_id):
        captures = [latest]
    else:
        captures = recorded_traces(conversation, run=run, limit=10 if action == "recent" else 1)
    if not captures:
        if run is not None:
            raise ValueError("Unknown trace capture in this conversation")
        return ("No saved trace captures for this conversation. "
                "Use /trace to inspect its recorded turn timeline. "
                "Use /trace capture on to capture upcoming recorded Lite turns.")
    if action == "timing":
        return captures[0].timing()
    if action == "context":
        return captures[0].context()
    if action == "http":
        return captures[0].http(words[2] if len(words) == 3 else None)
    if action != "recent":
        return captures[0]
    lines = [
        f"{item.binding.run_id}  Turn {item.binding.turn_id}  {item.at}"
        for item in captures
    ]
    return "\n".join(["Recent traces for this conversation", *lines, "Open with /trace latest or /trace open CAPTURE_ID"])


def recorded_traces(conversation: str | None, *, run: str | None = None, limit: int) -> list[RecordedTrace]:
    if not conversation:
        raise ValueError("No open Wairu conversation")
    workspace = str(Path.cwd().resolve())
    try:
        with default_journal().transaction() as db:
            return _catalog(db, workspace, conversation, run=run, limit=limit)
    except (FileNotFoundError, UninitializedJournal):
        return []


def recorded_turn_captures(journal, workspace, turn, *, parent=None, limit):
    scope = "conversation" if parent is not None else "workspace"
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT parent,category FROM streams WHERE workspace=? AND category IN ('coding',?,?) AND id=?",
                (workspace, DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING, turn),
            ).fetchone()
            if row is not None and (parent is None or (row["category"] != DARWIN_RECORDING and row["parent"] == parent)):
                return _catalog(db, workspace, row["parent"], turn=turn, limit=limit)
    except (FileNotFoundError, UninitializedJournal):
        pass
    raise ValueError(f"Unknown recorded coding turn in this {scope}")


def recorded_worker_captures(journal, workspace, batch, *, members=(), limit=256):
    with journal.transaction() as db:
        return worker_captures_in(db, workspace, batch, members=members, limit=limit)


def worker_captures_in(db, workspace, batch, *, members=(), limit, run=None):
    return _catalog(db, workspace, batch, run=run, limit=limit, category=_WORKER_CATEGORY, members=members)


def find_worker_capture(journal, workspace, batch, member, run) -> RecordedTrace:
    with journal.transaction() as db:
        captures = worker_captures_in(db, workspace, batch, members=(member,), run=run, limit=1)
    if not captures:
        raise ValueError("The registered capture is unavailable in this workspace and worker selection")
    return captures[0]


def recorded_council_captures(journal, workspace, council, *, limit, run=None):
    with journal.transaction() as db:
        return _catalog(db, workspace, council, run=run, limit=limit, category=_COUNCIL_CATEGORY)


def find_council_capture(journal, workspace, council, run) -> RecordedTrace:
    captures = recorded_council_captures(journal, workspace, council, run=run, limit=1)
    if not captures:
        raise ValueError("The registered capture is unavailable for this council and workspace")
    return captures[0]


def registered_model_capture_in(db, workspace, report):
    """Find the exact coding or worker capture registered to this workspace."""
    category = _WORKER_CATEGORY if report.get("worker") else _CATEGORY
    row = db.execute(
        "SELECT parent FROM streams WHERE id=? AND workspace=? AND category=?",
        (report["run"], workspace, category),
    ).fetchone()
    if row is None:
        return None
    captures = _catalog(db, workspace, row["parent"], category=category, run=report["run"],
                        turn=report["turn_id"], limit=1)
    if captures and captures[0].binding.worker == report.get("worker"):
        return captures[0]
    return None


def workflow_model_captures_in(db, workspace, scope, *, limit=16):
    from wairu.sessions.workflow_model_recovery import MODEL_RETRY

    allowed = {row["seq"] for row in db.execute(
        """SELECT seq FROM events WHERE stream=? AND seq<=?
           AND ((kind='step.started' AND command=?) OR (kind=? AND
                json_extract(body,'$.step')=? AND json_extract(body,'$.call_id')=?))""",
        (scope["workflow"], scope["start_sequence"], f"started:{scope['step']}", MODEL_RETRY,
         scope["step"], scope["call_id"]),
    )}
    candidates = _catalog(db, workspace, scope["workflow"], step=scope["step"], limit=limit, category=_MODEL_CATEGORY)
    return [item for item in candidates
            if (start := item.binding.workflow_model["start_sequence"]) in allowed
            and item.binding.workflow_model == {**scope, "start_sequence": start}]


def _catalog(db, workspace, parent, *, run=None, turn=None, step=None, limit, category=_CATEGORY, members=()):
    rows = db.execute(
        """SELECT s.id,e.at,e.body FROM streams s
           JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind=?
           WHERE s.workspace=? AND s.parent IS ? AND s.category=?
             AND (? IS NULL OR s.id=?) AND (? IS NULL OR json_extract(e.body,'$.turn')=?)
             AND (? IS NULL OR json_extract(e.body,'$.workflow_model.step')=?)
             AND (? IS NULL OR json_extract(e.body,'$.worker.member') IN (SELECT value FROM json_each(?)))
           ORDER BY e.rowid DESC LIMIT ?""",
        (_OPENED, workspace, parent, category, run, run, turn, turn, step, step, 1 if members else None,
         json.dumps(tuple(members)), limit),
    )
    captures = []
    for row in rows:
        body = json.loads(row["body"])
        worker = _worker_scope(body["worker"]) if category == _WORKER_CATEGORY else None
        council = parent if category == _COUNCIL_CATEGORY else None
        model = _workflow_model_scope(body["workflow_model"]) if category == _MODEL_CATEGORY else None
        turn = None if council is not None or model is not None else body["turn"]
        binding = TraceBinding(row["id"], turn, body["device"], body["inode"], worker, council, model)
        captures.append(RecordedTrace(Path(body["path"]), binding, row["at"]))
    return captures
