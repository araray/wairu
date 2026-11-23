"""Private host receipts for built-in file reads made by one native swarm worker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from wairu.plugins.text_edits import file_revision
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_inbox import WorkerInbox, _scope

if TYPE_CHECKING:
    from wairu.sessions.swarm_streams import RecordedWorker


_PAIR_BOUNDARY = "completed_adapter_tool_pair"


def prepare_reads(inbox: WorkerInbox | RecordedWorker, session: str, request: str, results, messages, *, guarded=False) -> dict:
    """Bind successful local read results to the freshly constructed native tool messages."""
    pending = {}
    for result, message in zip(results, messages, strict=True):
        page = result.get("result")
        if (
            result["tool_name"] != "read_file_lines"
            or not result["success"]
            or not isinstance(page, dict)
        ):
            continue
        rows = page.get("lines")
        if not rows or not page.get("revision") or not page.get("path"):
            continue
        try:
            source = Path(page["path"]).relative_to(inbox.workspace).as_posix()
        except ValueError:
            continue
        first, column = page["offset"], page.get("column_offset", 0)
        last = first + len(rows) - 1
        body = {
            "schema": "wairu.swarm.line-read.v1",
            "workspace": inbox.workspace,
            "batch": inbox.batch,
            "generation": inbox.generation,
            "member": inbox.member,
            "session": session,
            "request": request,
            "call": result["call_id"],
            "feedback": message.id,
            "source": source,
            "revision": page["revision"],
            "first": first,
            "last": last,
            "first_column": column,
            "end_column": len(rows[-1].partition("|")[2]) + (column if first == last else 0),
            "rows_sha256": contract_digest({"lines": rows}),
            "feedback_sha256": hashlib.sha256(message.content.encode()).hexdigest(),
        }
        pending[message.id] = {**body, "id": contract_digest(body)}
    if not pending:
        return pending
    with inbox.journal.transaction(write=True) as db:
        admission = _scope(db, inbox.workspace, inbox.parent, inbox.batch, require_steering=not guarded)
        if (
            admission["generation"] != inbox.generation
            or not db.execute(
                "SELECT 1 FROM events WHERE stream=? AND command=? AND kind='member.started'",
                (inbox.batch, f"{inbox.generation}:start-{inbox.member}"),
            ).fetchone()
        ):
            raise ValueError("Read receipt does not belong to an admitted worker generation")
        db.execute("""CREATE TABLE IF NOT EXISTS swarm_file_reads (
            seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, batch TEXT NOT NULL REFERENCES streams(id),
            member INTEGER NOT NULL, generation INTEGER NOT NULL, body TEXT NOT NULL, confirmation TEXT
        )""")
        db.execute(
            "CREATE INDEX IF NOT EXISTS swarm_file_reads_by_batch ON swarm_file_reads(batch,seq)"
        )
        for feedback, record in pending.items():
            if guarded:
                previous = db.execute(
                    """SELECT body FROM swarm_file_reads WHERE batch=? AND member=?
                    AND json_extract(body,'$.feedback')=? ORDER BY seq LIMIT 1""",
                    (inbox.batch, inbox.member, feedback),
                ).fetchone()
                if previous:
                    original = json.loads(previous["body"])
                    if {**record, "id": original["id"], "generation": original["generation"]} != original:
                        raise ValueError("The replayed worker read differs from its original receipt")
                    pending[feedback] = original
                    continue
            db.execute(
                "INSERT INTO swarm_file_reads(id,batch,member,generation,body) VALUES(?,?,?,?,?) ON CONFLICT(id) DO NOTHING",
                (record["id"], inbox.batch, inbox.member, inbox.generation, json.dumps(record)),
            )
    return pending


def _matching_reads(pending, observations):
    """A completed adapter context must contain the exact message ID, wire ID and result bytes."""
    return [
        record
        for observed in observations
        if (record := pending.get(observed.message_id)) is not None
        and record["request"] == getattr(observed, "request_id", None)
        and (record["call"], record["feedback_sha256"])
        == (observed.call_id, observed.content_sha256)
    ]


def confirm_reads(inbox, pending, observations, response_id, service):
    matched = _matching_reads(pending, observations)
    if (
        not matched
        or not response_id
        or not service
        or not all(service.get(k) for k in ("provider", "model"))
    ):
        return
    with inbox.journal.transaction(write=True) as db:
        admission = _scope(db, inbox.workspace, inbox.parent, inbox.batch)
        if admission["generation"] != inbox.generation:
            return
        _commit_confirmed_reads(db, inbox, matched, response_id, service)


def verify_buffered_feedback(worker, calls, results):
    """Check current sources only when replaying already recorded native feedback."""
    [manifest] = worker.journal.events(worker.workspace, "swarm", worker.batch, limit=1)
    roots = manifest["body"]["policy"]["readers"]
    verified = {}
    for call, result in zip(calls, results, strict=True):
        page = result.get("result")
        if not result["success"] or (isinstance(page, dict) and page.get("error")):
            continue
        if call["name"] != "read_file_lines" or not isinstance(page, dict) or not page.get("revision"):
            raise UnsettledTurn("worker_read_unverifiable", f"Restart the worker to refresh {call['name']} evidence")
        path = call["arguments"]["path"]
        try:
            resolved = resolve_workspace_path(path, roots[call["name"]])
            if str(resolved) == page["path"] and resolved.is_file():
                if resolved not in verified:
                    verified[resolved] = file_revision(resolved)
                if verified[resolved] == page["revision"]:
                    continue
        except (OSError, ValueError, RuntimeError):
            pass
        raise UnsettledTurn("worker_source_changed", f"Restart the worker to refresh {path!r}")


def verify_worktree_feedback(checkout, calls, results):
    """Validate the last recorded file image per path before resending a round."""
    from wairu.plugins.patch_files import PATCH_FILES, inspect_patch_files
    from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WORKTREE_READS

    def inspect_path(path, *, write):
        return checkout.resolve(path, [], write=write, inspect_entry=True)

    latest = {}
    for call, result in zip(calls, results, strict=True):
        name, page = call["name"], result.get("result")
        if name == PATCH_FILES and result["success"]:
            rows = page["files"]
            manifest = [{key: value for key, value in row.items() if key != "state"} for row in rows]
            if inspect_patch_files(manifest, None, inspect_path) != rows:
                raise UnsettledTurn("worker_source_changed", "Recorded patch file states changed before feedback")
            continue
        if name not in WORKTREE_READS | WORKTREE_EDITS or not result["success"]:
            continue
        try:
            if not isinstance(page, dict):
                raise ValueError
            if page.get("error"):
                continue
            resolved = checkout.resolve(call["arguments"]["path"], [], write=name in WORKTREE_EDITS)
            if str(resolved) != page.get("path") or not page.get("revision"):
                raise ValueError
            latest[resolved] = page["revision"]
        except (OSError, ValueError) as exc:
            raise UnsettledTurn("worker_source_changed", "The recorded worktree effect no longer matches its path") from exc
    for path, revision in latest.items():
        try:
            if file_revision(path) == revision:
                continue
        except OSError:
            pass
        raise UnsettledTurn("worker_source_changed", f"The recorded worktree file changed: {path.name}")


def confirm_recorded_reads(
    db, worker, feedback_ids, completion, spending, observations, *, request_generation, recovered,
):
    observed = completion.usage.tool_results or observations
    if not feedback_ids or not observed:
        return
    pending = {}
    for key in feedback_ids:
        row = db.execute(
            """SELECT body FROM swarm_file_reads WHERE batch=? AND member=?
            AND json_extract(body,'$.feedback')=? ORDER BY seq LIMIT 1""",
            (worker.batch, worker.member, key),
        ).fetchone()
        if row:
            pending[key] = json.loads(row["body"])
    matched = _matching_reads(pending, observed)
    _commit_confirmed_reads(db, worker, matched, completion.assistant.id, {
        "provider": completion.usage.adapter_provider,
        "configured_instance": completion.usage.configured_instance,
        "model": completion.usage.model,
        "reported_model": completion.usage.reported_model,
        "request_generation": request_generation,
        "confirmed_generation": worker.generation,
        "recovered": recovered,
        **({"spend_attempt": spending} if spending else {}),
    })


def _commit_confirmed_reads(db, worker, matched, response_id, service):
    confirmation = json.dumps({"boundary": _PAIR_BOUNDARY, "response": response_id, **service})
    db.executemany(
        "UPDATE swarm_file_reads SET confirmation=? WHERE id=? AND batch=? AND member=? AND generation=? AND confirmation IS NULL",
        [(confirmation, record["id"], worker.batch, worker.member, record["generation"]) for record in matched],
    )


def read_counts(journal, workspace, batch):
    """Aggregate observed and unconfirmed reads without loading private receipt bodies."""
    with journal.transaction() as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_file_reads'"
        ).fetchone():
            return {}
        rows = db.execute(
            """SELECT r.member,r.generation,COUNT(CASE WHEN json_extract(r.confirmation,'$.boundary')=?
                                      THEN 1 END) AS confirmed, COUNT(*) AS total
               FROM swarm_file_reads r JOIN streams s ON s.id=r.batch
               WHERE r.batch=? AND s.workspace=? AND s.category='swarm'
               GROUP BY r.member,r.generation""",
            (_PAIR_BOUNDARY, batch, workspace),
        )
        return {
            (row["member"], row["generation"]): {
                "confirmed": row["confirmed"],
                "unconfirmed": row["total"] - row["confirmed"],
            }
            for row in rows
        }


def read_receipts(
    journal, workspace, batch, *, member=None, generation=None, after=0, limit=100, identifier=None, sequence=None,
):
    if after < 0 or not 1 <= limit <= 500:
        raise ValueError("Invalid read receipt cursor or limit")
    with journal.transaction() as db:
        if not db.execute(
            "SELECT 1 FROM streams WHERE id=? AND workspace=? AND category='swarm'",
            (batch, workspace),
        ).fetchone():
            raise ValueError("Unknown swarm in this workspace")
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_file_reads'"
        ).fetchone():
            return []
        where, args = ["batch=?", "seq>?"], [batch, after]
        for column, value in (("member", member), ("generation", generation), ("id", identifier), ("seq", sequence)):
            if value is not None:
                where.append(column + "=?")
                args.append(value)
        rows = db.execute(
            f"SELECT seq,body,confirmation FROM swarm_file_reads WHERE {' AND '.join(where)} ORDER BY seq LIMIT ?",
            (*args, limit),
        )
        receipts = []
        for row in rows:
            receipt = {**json.loads(row["body"]), "sequence": row["seq"], "confirmation": None}
            if row["confirmation"]:
                observed = json.loads(row["confirmation"])
                if observed.get("boundary") == _PAIR_BOUNDARY:
                    receipt["confirmation"] = observed
                else:
                    # Early preview writers observed the result without certifying its request.
                    receipt["legacy_observation"] = observed
            receipts.append(receipt)
        return receipts


def read_confirmation_label(read: dict) -> str:
    if not (confirmation := read.get("confirmation")):
        return "unconfirmed"
    if confirmation.get("recovered"):
        return (
            f"saved reply confirmed in generation {confirmation['confirmed_generation']} "
            f"(request generation {confirmation['request_generation']})"
        )
    confirmed = confirmation.get("confirmed_generation", read["generation"])
    return f"confirmed in generation {confirmed}" if confirmed != read["generation"] else "confirmed"
