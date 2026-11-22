"""Workspace-scoped views and operator actions over existing journal receipts."""

from __future__ import annotations

import re
import sqlite3
from uuid import UUID

from wairu.host.protocol import HostError, require_fields
from wairu.sessions.coding_receipts import CodingReceipts, decide_interactive_approval
from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalConflict,
    SessionJournal,
    UninitializedJournal,
    contract_digest,
)
from wairu.sessions.swarm_addresses import (
    inspect_worker_address,
    read_worker_message,
    submit_worker_message,
)
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_control import request_member_stop
from wairu.sessions.swarm_inbox import validate_message_id, validate_message_text
from wairu.sessions.swarm_retry import read_retry, request_retry
from wairu.sessions.swarm_tree import inspect_swarm_tree
from wairu.sessions.swarm_wake import read_wake, request_wake

_READ = ("session.list", "session.load", "session.read", "interaction.read",
         "swarm.list", "swarm.tree", "swarm.read", "swarm.retry.status",
         "swarm.address", "swarm.steer.status", "swarm.wake.status")
_CONTROL = ("interaction.decide", "swarm.stop", "swarm.retry", "swarm.steer", "swarm.wake")
_MAX_CURSOR = 2**63 - 1
_DIGEST = re.compile(r"[0-9a-f]{64}")

# The public feed selects metadata in SQLite. Large tool replies, prompts,
# reports and request arguments stay off the wire.
_EVENT_COLUMNS = {
    "coding": """
        CASE WHEN kind IN ('approval.requested', 'approval.decided')
             THEN json_extract(body,'$.request_id') END AS request_id,
        CASE WHEN kind='approval.decided' THEN json_extract(body,'$.approved') END AS approved
    """,
    "swarm": """
        CASE WHEN kind IN ('batch.opened', 'batch.resumed', 'batch.closed', 'member.started', 'member.result')
             THEN json_extract(body,'$.generation') END AS generation,
        CASE WHEN kind IN ('member.started', 'member.result') THEN json_extract(body,'$.ordinal') END AS member,
        CASE WHEN kind='batch.closed' THEN json_extract(body,'$.state')
             WHEN kind='member.result' THEN
                 CASE WHEN json_extract(body,'$.result.cancelled')=1 THEN 'cancelled'
                      WHEN json_extract(body,'$.result.ok')=1 THEN 'completed'
                      ELSE 'failed' END END AS state
    """,
}


def _number(value, name, low, high=_MAX_CURSOR):
    if type(value) is not int or not low <= value <= high:
        raise HostError("invalid_params", f"{name} is outside its accepted integer range")
    return value


def _stream_id(value, name):
    if not isinstance(value, str) or len(value) not in (32, 36):
        raise HostError("invalid_params", f"{name} must be a UUID")
    try:
        return UUID(value).hex
    except ValueError as exc:
        raise HostError("invalid_params", f"{name} must be a UUID") from exc


def _digest(value, name):
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise HostError("invalid_params", f"{name} must be a lowercase SHA-256 digest")
    return value


def _boolean(value, name):
    if type(value) is not bool:
        raise HostError("invalid_params", f"{name} must be a boolean")
    return value


def _member_batch(value):
    try:
        return member_ref(value)[0]
    except ValueError as exc:
        raise HostError("invalid_params", str(exc)) from exc


class HostService:
    """Local companion access for the workspace selected by the launcher."""

    def __init__(self, journal: SessionJournal, workspace: str, *, read_only: bool = False):
        self.journal = journal
        self.workspace = workspace
        self.read_only = read_only
        self.capabilities = _READ if read_only else _READ + _CONTROL

    def call(self, method: str, params: dict) -> dict:
        if method in _CONTROL and self.read_only:
            raise HostError("forbidden", "This host is read-only")
        try:
            return self._dispatch(method, params)
        except HostError:
            raise
        except (FileNotFoundError, UninitializedJournal) as exc:
            raise HostError("not_found", "No recorded journal in this workspace") from exc
        except CoordinatorBusy as exc:
            raise HostError("busy", "A coordinator currently owns the requested operation") from exc
        except JournalConflict as exc:
            raise HostError("conflict", str(exc)) from exc
        except (OSError, sqlite3.Error) as exc:
            raise HostError("unavailable", "The workspace journal is unavailable") from exc
        except ValueError as exc:
            raise HostError("rejected", "The recorded state refused the requested operation") from exc

    def _dispatch(self, method, params):
        match method:
            case "session.list" | "swarm.list":
                require_fields(params, optional=("limit",))
                limit = _number(params.get("limit", 50), "limit", 1, 100)
                category = "coding" if method == "session.list" else "swarm"
                try:
                    return {"streams": self.journal.streams(self.workspace, category, limit=limit)}
                except (FileNotFoundError, UninitializedJournal):
                    return {"streams": []}
            case "session.load":
                require_fields(params, ("turn_id",))
                return self._load(params["turn_id"])
            case "session.read" | "swarm.read":
                category, field = ("coding", "turn_id") if method == "session.read" else ("swarm", "batch_id")
                require_fields(params, (field,), ("after_seq", "limit"))
                stream = _stream_id(params[field], field)
                after = _number(params.get("after_seq", 0), "after_seq", 0)
                limit = _number(params.get("limit", 50), "limit", 1, 100)
                return self._page(category, stream, after, limit)
            case "interaction.read":
                require_fields(params, ("turn_id", "request_id"))
                return self._interaction(params["turn_id"], params["request_id"])
            case "interaction.decide":
                require_fields(params, ("turn_id", "request_id", "at", "approved", "arguments_sha256"))
                return self._decide(params)
            case "swarm.tree":
                require_fields(params, ("batch_id",))
                batch = _stream_id(params["batch_id"], "batch_id")
                self._scope("swarm", batch)
                return inspect_swarm_tree(self.journal, self.workspace, batch)
            case "swarm.stop":
                require_fields(params, ("batch_id", "member", "generation"))
                batch = _stream_id(params["batch_id"], "batch_id")
                member = _number(params["member"], "member", 1)
                generation = _number(params["generation"], "generation", 1)
                self._scope("swarm", batch)
                return request_member_stop(self.journal, self.workspace, batch, member, generation)
            case "swarm.retry":
                require_fields(params, ("batch_id", "generation", "at", "members", "retry_unknown", "request_id"),
                               ("turn_id",))
                return self._retry(params)
            case "swarm.retry.status":
                require_fields(params, ("batch_id", "request_id"))
                batch = _stream_id(params["batch_id"], "batch_id")
                request_id = _stream_id(params["request_id"], "request_id")
                parent = self._scope("swarm", batch)["parent"]
                receipt = read_retry(self.journal, self.workspace, parent, request_id)
                if receipt["batch"] != batch:
                    raise HostError("not_found", "Unknown retry for this swarm")
                return receipt
            case "swarm.address":
                require_fields(params, ("worker_id",))
                worker = params["worker_id"]
                parent = self._scope("swarm", _member_batch(worker))["parent"]
                return inspect_worker_address(self.journal, self.workspace, parent, worker)
            case "swarm.steer" | "swarm.wake":
                require_fields(params, ("worker_id", "target", "generation", "message_id", "text"))
                return self._message(params, wake=method == "swarm.wake")
            case "swarm.steer.status":
                require_fields(params, ("worker_id", "message_id"))
                worker, message = params["worker_id"], params["message_id"]
                parent = self._scope("swarm", _member_batch(worker))["parent"]
                receipt = read_worker_message(self.journal, self.workspace, parent, worker, message)
                return {key: value for key, value in receipt.items() if key != "text"}
            case "swarm.wake.status":
                require_fields(params, ("worker_id", "request_id"))
                worker = params["worker_id"]
                request_id = _stream_id(params["request_id"], "request_id")
                parent = self._scope("swarm", _member_batch(worker))["parent"]
                receipt = read_wake(self.journal, self.workspace, parent, request_id)
                if receipt["worker_id"] != worker:
                    raise HostError("not_found", "Unknown wake for this worker")
                return receipt
        raise HostError("unknown_method", "The negotiated host does not provide that method")

    def _scope(self, category, stream):
        with self.journal.transaction() as db:
            return self._scope_in(db, category, stream)

    def _scope_in(self, db, category, stream):
        row = db.execute(
            "SELECT parent, tail FROM streams WHERE workspace=? AND category=? AND id=?",
            (self.workspace, category, stream),
        ).fetchone()
        if row is None:
            raise HostError("not_found", "Unknown stream in this workspace")
        return row

    def _page(self, category, stream, after, limit):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            tail = self._scope_in(db, category, stream)["tail"]
            if after > tail:
                raise HostError("cursor_ahead", "Cursor is ahead of the committed stream", through_seq=tail)
            rows = db.execute(
                f"SELECT seq,at,kind,{_EVENT_COLUMNS[category]} FROM events "
                "WHERE stream=? AND seq>? ORDER BY seq LIMIT ?",
                (stream, after, limit),
            ).fetchall()
        cursor = min(tail, after + limit)
        if len(rows) != cursor - after or any(row["seq"] != after + i for i, row in enumerate(rows, 1)):
            raise HostError("cursor_gone", "Committed events are missing from the requested range")
        records = [{key: value for key, value in dict(row).items() if value is not None} for row in rows]
        for row in records:
            if "approved" in row:
                row["approved"] = bool(row["approved"])
        return {"stream_id": stream, "through_seq": tail, "next_after": cursor,
                "has_more": cursor < tail, "events": records}

    def _turn(self, turn_id):
        stream = _stream_id(turn_id, "turn_id")
        parent = self._scope("coding", stream)["parent"]
        receipt = CodingReceipts(self.journal, self.workspace, stream, parent=parent)
        receipt.load()
        return receipt

    def _load(self, turn_id):
        turn = self._turn(turn_id)
        pending = []
        if turn.interactive and not (turn.closed or turn.archive_request):
            pending = [
                {field: request[field] for field in ("request_id", "sequence", "tool", "step")}
                for key, request in turn.requests.items() if key not in turn.approvals
            ]
        return {"turn_id": turn.id, "parent_session": turn.parent, "through_seq": turn.tail,
                "closed": turn.closed is not None, "pending_approvals": pending}

    def _interaction(self, turn_id, request_id):
        request_id = _digest(request_id, "request_id")
        turn = self._turn(turn_id)
        for key, request in turn.requests.items():
            if request["request_id"] != request_id:
                continue
            if key in turn.approvals:
                decision = turn.approvals[key]
                return {"state": "decided", "approved": decision["approved"],
                        "request_id": request_id, "sequence": turn.approval_sequences[key],
                        "through_seq": turn.tail, "turn_id": turn.id}
            if turn.closed or turn.archive_request:
                break
            call = next((
                call for call in turn.steps[request["step"]]["calls"]
                if call["id"] == request["call_id"] and call["name"] == request["tool"]
                and contract_digest(call["arguments"]) == request["arguments_sha256"]
            ), None)
            if call is None:
                raise HostError("unavailable", "Approval does not match its proposal")
            return {**request, "state": "pending", "through_seq": turn.tail, "arguments": call["arguments"]}
        raise HostError("not_found", "No such approval in this recorded turn")

    def _decide(self, params):
        turn_id = _stream_id(params["turn_id"], "turn_id")
        request_id = _digest(params["request_id"], "request_id")
        fingerprint = _digest(params["arguments_sha256"], "arguments_sha256")
        cursor = _number(params["at"], "at", 1)
        approved = _boolean(params["approved"], "approved")
        parent = self._scope("coding", turn_id)["parent"]
        result = decide_interactive_approval(
            self.journal, self.workspace, turn_id, parent, request_id, cursor, approved,
            arguments_sha256=fingerprint,
        )
        return {field: result[field] for field in ("turn_id", "request_id", "sequence", "approved")}

    def _retry(self, params):
        batch = _stream_id(params["batch_id"], "batch_id")
        request_id = _stream_id(params["request_id"], "request_id")
        turn = _stream_id(params["turn_id"], "turn_id") if "turn_id" in params else None
        generation = _number(params["generation"], "generation", 1)
        cursor = _number(params["at"], "at", 1)
        unknown = _boolean(params["retry_unknown"], "retry_unknown")
        members = params["members"]
        if (
            not isinstance(members, list) or not 1 <= len(members) <= 128
            or any(type(member) is not int or not 1 <= member <= 128 for member in members)
            or len(set(members)) != len(members)
        ):
            raise HostError("invalid_params", "Select each original member ordinal at most once")
        parent = self._scope("swarm", batch)["parent"]
        return request_retry(
            self.journal, self.workspace, parent, batch, generation, cursor, members, unknown, request_id,
            turn_id=turn,
        )

    def _message(self, params, *, wake):
        worker, target = params["worker_id"], params["target"]
        origin = _member_batch(worker)
        _member_batch(target)
        generation = _number(params["generation"], "generation", 1)
        message, text = params["message_id"], params["text"]
        try:
            validate_message_id(message)
            validate_message_text(text)
        except UnicodeError as exc:
            raise HostError("invalid_params", "Message text must be valid UTF-8") from exc
        except ValueError as exc:
            raise HostError("invalid_params", str(exc)) from exc
        parent = self._scope("swarm", origin)["parent"]
        operation = request_wake if wake else submit_worker_message
        return operation(self.journal, self.workspace, parent, worker, target, generation, message, text)
