"""Deliver scheduled workflow outcomes and approval alerts to an enrolled webhook."""

import asyncio
import http.client
import json
import os
import re
import sqlite3
import time
import uuid
from hashlib import sha256
from ipaddress import ip_address
from urllib.parse import urlsplit

from wairu.sessions.journal import CoordinatorBusy, JournalWriter, UninitializedJournal
from wairu.sessions.schedule_rules import local_owner_uid
from wairu.sessions.workflows import CATEGORY, YIELDED

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_TERMINAL = ("completed", "partial", "failed", "cancelled")
_DELIVERY_BATCH = 8
_MAX_ATTEMPTS = 6
_WAIT_FOR_ENV = 30
_ACTIVE = ("pending", "retrying", "waiting_for_destination")


def _destination(value):
    if not value or len(value) > 2048 or not value.isascii() or not value.isprintable() or any(c.isspace() for c in value):
        raise ValueError("Set the webhook environment variable to a valid HTTPS URL.")
    try:
        url = urlsplit(value)
        loopback_http = url.scheme == "http" and ip_address(url.hostname).is_loopback
        if (url.scheme != "https" and not loopback_http) or not url.hostname or url.username is not None or "#" in value:
            raise ValueError
        if url.port == 0:
            raise ValueError
    except ValueError:
        raise ValueError("Use an HTTPS webhook without userinfo or a fragment. HTTP requires a loopback IP.") from None
    return url


def enroll_webhook(name, *, approvals=False):
    if not isinstance(name, str) or not _ENV_NAME.fullmatch(name):
        raise ValueError("Supply the name of the environment variable holding the webhook URL.")
    value = os.environ.get(name)
    _destination(value)
    return {"env": name, "destination": sha256(value.encode("ascii")).hexdigest(),
            **({"approvals": True} if approvals else {})}


def _prepare(db):
    db.execute("""CREATE TABLE IF NOT EXISTS workflow_notifications (
        run TEXT PRIMARY KEY, workspace TEXT NOT NULL, schedule TEXT NOT NULL,
        due_utc INTEGER NOT NULL, owner_uid INTEGER, env TEXT NOT NULL, destination TEXT NOT NULL,
        state TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
        retry_at INTEGER NOT NULL DEFAULT 0, outcome TEXT, last_result TEXT, http_status INTEGER,
        approvals INTEGER NOT NULL DEFAULT 0, source_run TEXT, approval_seq INTEGER
    )""")
    columns = {row["name"] for row in db.execute("PRAGMA table_info(workflow_notifications)")}
    for name, kind in (("approvals", "INTEGER NOT NULL DEFAULT 0"), ("source_run", "TEXT"), ("approval_seq", "INTEGER")):
        if name not in columns:
            db.execute(f"ALTER TABLE workflow_notifications ADD COLUMN {name} {kind}")
    db.execute("""CREATE INDEX IF NOT EXISTS workflow_notification_pending
        ON workflow_notifications(workspace, owner_uid, state, retry_at, due_utc, run)""")
    db.execute("""CREATE INDEX IF NOT EXISTS workflow_notification_schedule
        ON workflow_notifications(workspace, schedule, due_utc DESC, run)""")


def enqueue_notification(db, workspace, schedule, run, due, owner, enrollment):
    _prepare(db)
    db.execute("""INSERT INTO workflow_notifications (run,workspace,schedule,due_utc,owner_uid,env,destination,approvals)
        VALUES (?,?,?,?,?,?,?,?)""",
        (run, workspace, schedule, due, owner, enrollment["env"], enrollment["destination"], bool(enrollment.get("approvals"))))


def _exists(db):
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='workflow_notifications'"
    ).fetchone() is not None


def _has_approval_columns(db):
    return any(row["name"] == "approval_seq" for row in db.execute("PRAGMA table_info(workflow_notifications)"))


def enqueue_approval_notification(db, workspace, run, sequence):
    if not _has_approval_columns(db):
        return
    notification_id = uuid.uuid5(uuid.UUID(run), f"approval:{sequence}").hex
    db.execute("""INSERT INTO workflow_notifications
        (run,workspace,schedule,due_utc,owner_uid,env,destination,source_run,approval_seq,outcome)
        SELECT ?,workspace,schedule,due_utc,owner_uid,env,destination,run,?,'awaiting_approval'
        FROM workflow_notifications WHERE run=? AND workspace=? AND approvals=1 AND state IN (?,?,?)""",
        (notification_id, sequence, run, workspace, *_ACTIVE))


def revoke_notifications(db, workspace, schedule):
    if _exists(db):
        db.execute("""UPDATE workflow_notifications SET state='revoked'
            WHERE workspace=? AND schedule=? AND state IN (?,?,?)""", (workspace, schedule, *_ACTIVE))


def notification_history(journal, workspace, schedule, limit):
    with journal.transaction() as db:
        if not _exists(db):
            return []
        origin = "COALESCE(source_run,run)" if _has_approval_columns(db) else "run"
        return [dict(row) for row in db.execute(f"""
            SELECT {origin} AS run_id, run AS notification_id, schedule AS schedule_id, due_utc,
                   state, attempts, outcome, last_result, http_status,
                   CASE WHEN state IN (?,?,?) AND retry_at>0 THEN retry_at END AS next_retry_utc
            FROM workflow_notifications WHERE workspace=? AND schedule=? AND owner_uid IS ?
            ORDER BY due_utc DESC, {origin}, CASE WHEN run={origin} THEN 0 ELSE 1 END, run LIMIT ?""",
            (*_ACTIVE, workspace, schedule, local_owner_uid(), limit))]


def _ready(journal, workspace, now):
    try:
        with journal.transaction() as db:
            if not _exists(db):
                return []
            has_approvals = _has_approval_columns(db)
            origin = "COALESCE(n.source_run,n.run)" if has_approvals else "n.run"
            approval = "n.source_run IS NOT NULL" if has_approvals else "0"
            return [dict(row) for row in db.execute(f"""
                SELECT n.run, CASE WHEN {approval} THEN 'awaiting_approval'
                              WHEN e.kind='workflow.cancelled' THEN 'cancelled'
                              ELSE json_extract(e.body,'$.state') END AS outcome
                FROM workflow_notifications n
                JOIN streams s ON s.id={origin} AND s.workspace=n.workspace AND s.category=?
                JOIN events e ON e.stream=s.id AND e.seq=s.tail
                WHERE n.workspace=? AND n.owner_uid IS ? AND n.state IN (?,?,?) AND n.retry_at<=?
                  AND ({approval} OR e.kind='workflow.cancelled'
                        OR (e.kind=? AND json_extract(e.body,'$.state') IN (?,?,?,?)))
                ORDER BY n.retry_at, n.due_utc, n.run LIMIT ?""",
                (CATEGORY, workspace, local_owner_uid(), *_ACTIVE, now, YIELDED, *_TERMINAL, _DELIVERY_BATCH))]
    except (FileNotFoundError, UninitializedJournal):
        return []


def _approval_status(db, workspace, source, sequence, now):
    receipt = db.execute("""
        SELECT json_extract(offer.body,'$.approval_expires_at') AS expires_at,
               EXISTS (SELECT 1 FROM events e WHERE e.stream=s.id AND e.seq>offer.seq AND
                 (e.kind='workflow.cancelled' OR (
                    e.kind IN ('step.decided','step.finished','step.started','step.approval_requested')
                    AND json_extract(e.body,'$.step')=json_extract(offer.body,'$.step')
                 ))) AS resolved
        FROM streams s JOIN events offer ON offer.stream=s.id AND offer.seq=?
        WHERE s.id=? AND s.workspace=? AND s.category=? AND offer.kind='step.approval_requested'""",
        (sequence, source, workspace, CATEGORY)).fetchone()
    if receipt is None or receipt["resolved"]:
        return None, "approval_resolved"
    expiry = receipt["expires_at"]
    if type(expiry) is not int or expiry <= now:
        return None, "approval_expired"
    return expiry, None


def _reserve(journal, workspace, notification_id, outcome, now):
    with journal.transaction(write=True) as db:
        row = db.execute("""SELECT * FROM workflow_notifications
            WHERE run=? AND workspace=? AND owner_uid IS ? AND state IN (?,?,?) AND retry_at<=?""",
            (notification_id, workspace, local_owner_uid(), *_ACTIVE, now)).fetchone()
        if row is None:
            return None
        source_run = row["run"]
        expiry = None
        if "source_run" in row.keys() and row["source_run"] is not None:
            source_run = row["source_run"]
            expiry, problem = _approval_status(db, workspace, source_run, row["approval_seq"], now)
            if problem is not None:
                db.execute("UPDATE workflow_notifications SET state='skipped',last_result=? WHERE run=?",
                           (problem, notification_id))
                return None
        value = os.environ.get(row["env"], "")
        if sha256(value.encode("utf-8", "surrogatepass")).hexdigest() != row["destination"]:
            db.execute("""UPDATE workflow_notifications
                SET state='waiting_for_destination',retry_at=?,outcome=?,last_result='destination_unavailable'
                WHERE run=?""", (now + _WAIT_FOR_ENV, outcome, notification_id))
            return None
        if row["attempts"] >= _MAX_ATTEMPTS:
            db.execute("""UPDATE workflow_notifications SET state='failed',last_result='acknowledgement_unknown'
                WHERE run=?""", (notification_id,))
            return None
        attempt = row["attempts"] + 1
        # Persist an in-flight attempt before sending. Recovery reuses the same idempotency key.
        db.execute("""UPDATE workflow_notifications
            SET state='retrying',attempts=?,retry_at=?,outcome=?,last_result='sending',http_status=NULL WHERE run=?""",
            (attempt, now + 5 * 2 ** (attempt - 1), outcome, notification_id))
        payload = {
            "schema": "wairu.workflow.notification.v1" if expiry is None else "wairu.workflow.approval_notification.v1",
            "run_id": source_run, "schedule_id": row["schedule"], "due_utc": row["due_utc"], "outcome": outcome,
            **({"approval_expires_utc": expiry} if expiry is not None else {}),
        }
        return attempt, _destination(value), payload


def _post(url, notification_id, payload):
    connection_class = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = connection_class(url.hostname, url.port, timeout=4)
    path = url.path or "/"
    if url.query:
        path += "?" + url.query
    body = json.dumps(payload, separators=(",", ":")).encode("ascii")
    try:
        connection.request("POST", path, body, headers={"Content-Type": "application/json", "Idempotency-Key": notification_id})
        with connection.getresponse() as response:
            return response.status
    finally:
        connection.close()


def _deliver(journal, workspace, row, may_start):
    notification_id, outcome = row["run"], row["outcome"]
    lease = JournalWriter(journal, workspace, "", CATEGORY, notification_id)
    try:
        with lease.claim():
            if may_start is not None and not may_start():
                return
            reservation = _reserve(journal, workspace, notification_id, outcome, int(time.time()))
            if reservation is None:
                return
            attempt, url, payload = reservation
            try:
                code = _post(url, notification_id, payload)
            except (OSError, http.client.HTTPException):
                code, retryable, result = None, True, "transport_unconfirmed"
            else:
                retryable = code in (408, 429) or 500 <= code <= 599
                result = "accepted" if 200 <= code <= 299 else "http_rejected"
            state = "delivered" if result == "accepted" else (
                "retrying" if retryable and attempt < _MAX_ATTEMPTS else "failed"
            )
            with journal.transaction(write=True) as db:
                db.execute("""UPDATE workflow_notifications SET state=?,last_result=?,http_status=?
                    WHERE run=? AND state='retrying' AND attempts=?""", (state, result, code, notification_id, attempt))
    except (CoordinatorBusy, sqlite3.OperationalError):
        # Another worker or writer owns the occurrence. The durable retry cursor still applies.
        return


async def deliver_notifications(journal, workspace, *, may_start=None):
    try:
        rows = await asyncio.to_thread(_ready, journal, workspace, int(time.time()))
    except sqlite3.OperationalError:
        return
    await asyncio.gather(*(asyncio.to_thread(_deliver, journal, workspace, row, may_start) for row in rows))
