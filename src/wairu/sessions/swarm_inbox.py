"""Local, generation-fenced steering for a Swarm worker."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from collections.abc import Callable

from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.swarm_control import StopBeforeDispatch, ensure_stop_table
from wairu.sessions.swarm_history import (
    content_digest,
    conversation,
    fork_worker,
    verify_review_prefix,
)
from wairu.sessions.swarm_nested import require_nested_message_target
from wairu.sessions.swarm_peer_groups import has_cross_peer_messages, has_peer_broadcast_links
from wairu.sessions.swarm_routes import MemberRoute
from wairu.sessions.swarm_wake import has_wakes


def enable_inbox(db: sqlite3.Connection) -> None:
    ensure_stop_table(db)
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_messages (
        seq INTEGER PRIMARY KEY, batch TEXT NOT NULL REFERENCES streams(id), member INTEGER NOT NULL,
        origin INTEGER NOT NULL, message_id TEXT NOT NULL, text TEXT NOT NULL, UNIQUE(batch,message_id))""")
    db.execute(
        "CREATE INDEX IF NOT EXISTS swarm_message_target ON swarm_messages(batch,member,seq)"
    )
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_deliveries (
        message INTEGER NOT NULL REFERENCES swarm_messages(seq), generation INTEGER NOT NULL,
        checkpoint TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(message,generation))""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_inbox_closed (
        batch TEXT NOT NULL REFERENCES streams(id), member INTEGER NOT NULL, generation INTEGER NOT NULL,
        PRIMARY KEY(batch,member,generation))""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_inbox BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND coalesce(json_extract(NEW.body,'$.steering'),0)!=1
        AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream AND kind='batch.opened'
          AND json_extract(body,'$.steering')=1)
        BEGIN SELECT RAISE(ABORT,'This batch requires worker steering support'); END""")


def _scope(db, workspace, parent, batch, *, require_steering=True):
    row = db.execute(
        """SELECT e.kind,e.body FROM events e JOIN streams s ON s.id=e.stream
        WHERE s.workspace=? AND s.parent=? AND s.category='swarm' AND s.id=?
        AND e.kind IN ('batch.opened','batch.resumed') ORDER BY e.seq DESC LIMIT 1""",
        (workspace, parent, batch),
    ).fetchone()
    if not row:
        raise ValueError("Unknown swarm for this parent session and workspace")
    admission = json.loads(row["body"])
    if require_steering and admission.get("steering") != 1:
        raise ValueError("This swarm generation does not support steering")
    return admission


def _active(db, batch, member, generation, admission, *, dispatch=False):
    if admission["generation"] != generation:
        raise ValueError(f"Stale generation. This swarm is on generation {admission['generation']}")
    if member not in (
        admission["ordinals"] if "ordinals" in admission else range(1, len(admission["items"]) + 1)
    ):
        raise ValueError("Member was not admitted in this generation")
    if time.time() >= admission["generation_deadline"]:
        raise ValueError("Swarm generation deadline elapsed")
    if _stopped(db, batch, member, generation):
        if dispatch:
            raise StopBeforeDispatch
        raise ValueError("Worker has stopped")
    if db.execute(
        """SELECT 1 FROM swarm_inbox_closed WHERE batch=? AND member=? AND generation=?
        UNION ALL SELECT 1 FROM events WHERE stream=? AND command IN (?,?) LIMIT 1""",
        (batch, member, generation, batch, f"{generation}:close", f"{generation}:result-{member}"),
    ).fetchone():
        raise ValueError("Worker has closed its inbox")


def _stopped(db, batch, member, generation):
    return (
        db.execute(
            "SELECT 1 FROM swarm_member_stops WHERE batch=? AND member=? AND generation<=?",
            (batch, member, generation),
        ).fetchone()
        is not None
    )


def validate_message_text(text):
    if not isinstance(text, str) or not text.strip() or len(text.encode()) > 16_384:
        raise ValueError("A steering message must contain 1 to 16384 UTF-8 bytes")


def validate_message_id(message_id):
    if not isinstance(message_id, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", message_id):
        raise ValueError("Invalid message ID")


def _operator_target(db, journal, batch, member, generation, admission):
    _active(db, batch, member, generation, admission)
    require_nested_message_target(db, journal, batch)
    opened = db.execute(
        "SELECT json_extract(body,'$.member_engines') FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'",
        (batch,),
    ).fetchone()
    engine = json.loads(opened[0])[member - 1] if opened and opened[0] is not None else None
    if engine is not None and engine.get("phase_steering") is not True:
        raise ValueError("This Darwin assignment was opened with phase steering disabled.")


def _store_operator_message(db, journal, batch, member, generation, message_id, text, admission, *, before_insert=None):
    prior = db.execute(
        "SELECT * FROM swarm_messages WHERE batch=? AND message_id=?", (batch, message_id)
    ).fetchone()
    if prior:
        if (prior["member"], prior["origin"], prior["text"]) != (member, generation, text):
            raise ValueError("Message ID already used for a different submission")
        return prior["seq"]
    _operator_target(db, journal, batch, member, generation, admission)
    if before_insert is not None:
        before_insert()
    return db.execute(
        """INSERT INTO swarm_messages(batch,member,origin,message_id,text)
           VALUES(?,?,?,?,?)""",
        (batch, member, generation, message_id, text),
    ).lastrowid


def submit_message(
    journal: SessionJournal,
    workspace: str,
    parent: str,
    batch: str,
    member: int,
    generation: int,
    message_id: str,
    text: str,
) -> dict:
    validate_message_text(text)
    validate_message_id(message_id)
    if type(member) is not int or type(generation) is not int or min(member, generation) < 1:
        raise ValueError("Member and generation must be positive integers")
    with journal.transaction(write=True) as db:
        admission = _scope(db, workspace, parent, batch)
        seq = _store_operator_message(db, journal, batch, member, generation, message_id, text, admission)
    return {
        "batch_id": batch,
        "member": member,
        "generation": generation,
        "message_id": message_id,
        "sequence": seq,
    }


def read_message(
    journal: SessionJournal, workspace: str, parent: str, batch: str,
    message_id: str | None = None, *, sequence: int | None = None,
) -> dict:
    """Read the original message and its provenance within the owning parent session."""
    if (message_id is None) == (sequence is None):
        raise ValueError("Provide a message ID or use --sequence")
    if sequence is not None and (type(sequence) is not int or not 1 <= sequence <= 2**63 - 1):
        raise ValueError("Invalid inbox receipt sequence")
    selector = "m.seq" if sequence is not None else "m.message_id"
    value = sequence if sequence is not None else message_id
    with journal.transaction() as db:
        db.execute("BEGIN")
        _scope(db, workspace, parent, batch)
        fields, join = _cross_peer_fields(db)
        broadcast_fields, broadcast_join = _broadcast_fields(db)
        row = db.execute(
            f"SELECT m.*{fields}{broadcast_fields} FROM swarm_messages m {join} {broadcast_join} "
            f"WHERE m.batch=? AND {selector}=?",
            (batch, value),
        ).fetchone()
        if row is None:
            raise ValueError("Unknown message in this swarm")
        return {
            "batch_id": batch,
            "member": row["member"],
            "sequence": row["seq"],
            "generation": row["origin"],
            "message_id": row["message_id"],
            "text": row["text"],
            "delivery": message_delivery_summary(db, row["seq"]),
            **_broadcast_ref(row),
            **message_source(row),
        }


class QueuedInstructionWithdrawn(ValueError):
    """A withdrawal committed while the worker was preparing its next request."""


def _has_withdrawals(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_message_withdrawals'"
    ).fetchone() is not None


def withdrawal_generation(db, sequence):
    if not _has_withdrawals(db):
        return None
    row = db.execute("SELECT generation FROM swarm_message_withdrawals WHERE message=?", (sequence,)).fetchone()
    return row["generation"] if row else None


def parse_withdrawal(values):
    if len(values) != 3 or any(
        not value.isascii() or not value.isdecimal() or len(value) > 19 for value in values
    ):
        raise ValueError("Enter the reviewed generation, member and inbox sequence")
    generation, member, sequence = map(int, values)
    if not 1 <= member <= 128 or not all(1 <= value <= 2**63 - 1 for value in (generation, sequence)):
        raise ValueError("Invalid generation, member or inbox sequence")
    return generation, member, sequence


def withdraw_message(journal, workspace, parent, batch, member, generation, sequence):
    """Withdraw a queued operator instruction before its first dispatch checkpoint."""
    if not all(type(value) is int and 1 <= value <= 2**63 - 1 for value in (member, generation, sequence)):
        raise ValueError("Member, generation and sequence must be positive integers")
    with journal.transaction(write=True) as db:
        admission = _scope(db, workspace, parent, batch)
        fields, join = _cross_peer_fields(db)
        row = db.execute(
            f"SELECT m.*{fields} FROM swarm_messages m {join} WHERE m.batch=? AND m.member=? AND m.seq=?",
            (batch, member, sequence),
        ).fetchone()
        if row is None:
            raise ValueError("Unknown message for this swarm member")
        prior = withdrawal_generation(db, sequence)
        if prior != generation:
            if prior is not None:
                raise ValueError("This instruction was withdrawn in a different generation")
            if admission["generation"] != generation:
                raise ValueError(f"Stale generation. This swarm is on generation {admission['generation']}")
            require_nested_message_target(db, journal, batch)
            if message_source(row) or (
                has_wakes(db) and db.execute("SELECT 1 FROM swarm_wakes WHERE message=?", (sequence,)).fetchone()
            ):
                raise ValueError("Choose a queued operator instruction")
            if db.execute("SELECT 1 FROM swarm_deliveries WHERE message=?", (sequence,)).fetchone():
                raise ValueError("The instruction is already bound to a model request")
            db.execute("""CREATE TABLE IF NOT EXISTS swarm_message_withdrawals (
                message INTEGER PRIMARY KEY REFERENCES swarm_messages(seq), generation INTEGER NOT NULL)""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS prevent_withdrawn_swarm_delivery
                BEFORE INSERT ON swarm_deliveries
                WHEN EXISTS(SELECT 1 FROM swarm_message_withdrawals WHERE message=NEW.message)
                BEGIN SELECT RAISE(ABORT,'This worker instruction was withdrawn'); END""")
            db.execute("INSERT INTO swarm_message_withdrawals VALUES(?,?)", (sequence, generation))
    return {"batch_id": batch, "member": member, "generation": generation,
            "sequence": sequence, "state": "withdrawn"}


def message_source(row):
    if "sender_worker" in row.keys() and row["sender_worker"] is not None:
        return {"source": {
            "kind": "peer", "worker_id": row["sender_worker"], "batch_id": row["sender_batch"],
            "member": row["sender_member"], "generation": row["sender_generation"],
            "group_id": row["group_id"],
        }}
    if "peer_sender" in row.keys() and row["peer_sender"] is not None:
        return {
            "source": {"kind": "peer", "member": row["peer_sender"], "generation": row["origin"]}
        }
    return {}


def _cross_peer_fields(db):
    if not has_cross_peer_messages(db):
        return "", ""
    return (
        ",p.sender_worker,p.sender_batch,p.sender_member,p.sender_generation,p.group_id,p.recipient_worker",
        "LEFT JOIN swarm_cross_peer_messages p ON p.message=m.seq",
    )


def _broadcast_fields(db):
    if has_peer_broadcast_links(db):
        return ",b.broadcast_id", "LEFT JOIN swarm_peer_broadcast_links b ON b.message=m.seq"
    return "", ""


def _broadcast_ref(row):
    return {"broadcast_id": row["broadcast_id"]} if "broadcast_id" in row.keys() and row["broadcast_id"] else {}


def has_addressed_messages(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_addressed_messages'"
    ).fetchone() is not None


def message_delivery_summary(db, sequence):
    """Keep a prior confirmation visible alongside the newest attempt."""
    latest = db.execute(
        """SELECT generation, delivered, json_extract(checkpoint,'$.budget_denied') AS budget_denied
           FROM swarm_deliveries WHERE message=? ORDER BY generation DESC LIMIT 1""",
        (sequence,),
    ).fetchone()
    if latest is None:
        generation = withdrawal_generation(db, sequence)
        return ({"state": "withdrawn", "withdrawn_generation": generation} if generation is not None
                else {"state": "queued"})
    confirmed = db.execute(
        """SELECT MAX(generation) FROM swarm_deliveries
           WHERE message=? AND delivered=1 AND NOT coalesce(json_extract(checkpoint,'$.budget_denied'),0)""",
        (sequence,),
    ).fetchone()[0]
    latest_state = "budget_denied" if latest["budget_denied"] else (
        "delivered" if latest["delivered"] else "unconfirmed"
    )
    return {
        "state": "delivered" if confirmed is not None else latest_state,
        "confirmed_generation": confirmed,
        "latest": {"generation": latest["generation"], "state": latest_state},
    }


def restart_operator_inputs_in(db, batch, member, origin):
    """Read the confirmed owner instructions preceding a fresh writer origin."""
    columns = {row["name"] for row in db.execute("PRAGMA table_info(swarm_messages)")}
    if not columns:
        return []
    sender = "m.peer_sender" if "peer_sender" in columns else "NULL"
    fields, join = _cross_peer_fields(db)
    wake = ("EXISTS(SELECT 1 FROM swarm_wakes w WHERE w.message=m.seq)" if has_wakes(db) else "0")
    withdrawal = (
        "AND NOT EXISTS(SELECT 1 FROM swarm_message_withdrawals x WHERE x.message=m.seq)"
        if _has_withdrawals(db) else ""
    )
    rows = db.execute(
        f"""SELECT m.seq,m.text,{sender} AS peer_sender,{wake} AS wake{fields},
            min(CASE WHEN d.delivered=1 AND NOT coalesce(json_extract(d.checkpoint,'$.budget_denied'),0)
                THEN d.generation END) AS confirmed_generation,count(d.message) AS delivery_attempts
            FROM swarm_messages m {join}
            LEFT JOIN swarm_deliveries d ON d.message=m.seq AND d.generation<?
            WHERE m.batch=? AND m.member=? AND m.origin<? {withdrawal}
            GROUP BY m.seq ORDER BY m.seq""",
        (origin, batch, member, origin),
    )
    instructions = []
    for row in rows:
        if row["wake"] or message_source(row):
            raise ValueError("Resolve the writer's peer or wake input before starting a fresh session")
        confirmed = row["confirmed_generation"]
        if confirmed is not None:
            validate_message_text(row["text"])
            instructions.append({"sequence": row["seq"], "generation": confirmed, "text": row["text"]})
        elif row["delivery_attempts"]:
            raise ValueError("Resolve the writer's unconfirmed operator instruction before starting a fresh session")
    return instructions


def restart_operator_input_pins(instructions):
    return [
        {"sequence": item["sequence"], "generation": item["generation"], "input_sha256": contract_digest(item)}
        for item in instructions
    ]


def message_receipts(journal: SessionJournal, workspace: str, batch: str) -> dict[int, list[dict]]:
    """Public projection omits input text and the provider-context checkpoint."""
    with journal.transaction() as db:
        db.execute("BEGIN")
        has_sender = any(
            r["name"] == "peer_sender" for r in db.execute("PRAGMA table_info(swarm_messages)")
        )
        sender = "m.peer_sender" if has_sender else "NULL"
        addressed = has_addressed_messages(db)
        address_fields = "a.worker,a.client_id" if addressed else "NULL AS worker,NULL AS client_id"
        address_join = "LEFT JOIN swarm_addressed_messages a ON a.message=m.seq" if addressed else ""
        cross_fields, cross_join = _cross_peer_fields(db)
        broadcast_fields, broadcast_join = _broadcast_fields(db)
        wakes = has_wakes(db)
        wake_fields = ",w.id AS wake_id,w.client_id AS wake_client" if wakes else ""
        wake_join = "LEFT JOIN swarm_wakes w ON w.message=m.seq" if wakes else ""
        withdrawals = _has_withdrawals(db)
        withdrawal_field = "x.generation" if withdrawals else "NULL"
        withdrawal_join = "LEFT JOIN swarm_message_withdrawals x ON x.message=m.seq" if withdrawals else ""
        rows = db.execute(
            f"""SELECT {sender} AS peer_sender,m.seq,m.member,m.origin,m.message_id,d.generation,d.delivered,
            {address_fields},json_extract(d.checkpoint,'$.budget_denied') AS budget_denied
            ,{withdrawal_field} AS withdrawn_generation{cross_fields}{wake_fields}{broadcast_fields}
            FROM swarm_messages m
            JOIN streams s ON s.id=m.batch LEFT JOIN swarm_deliveries d ON d.message=m.seq
            {address_join} {cross_join} {wake_join} {broadcast_join} {withdrawal_join}
            WHERE m.batch=? AND s.workspace=? AND s.category='swarm' ORDER BY m.seq,d.generation""",
            (batch, workspace),
        )
        by_member = {}
        for row in rows:
            group = by_member.setdefault(row["member"], [])
            if not group or group[-1]["sequence"] != row["seq"]:
                group.append(
                    {
                        "sequence": row["seq"],
                        "message_id": row["message_id"],
                        "generation": row["origin"],
                        **({"worker_id": row["worker"], "target": f"{batch}/{row['member']}",
                            "client_message_id": row["client_id"]}
                           if row["worker"] else {}),
                        **({"worker_id": row["recipient_worker"], "target": f"{batch}/{row['member']}"}
                           if cross_fields and row["recipient_worker"] else {}),
                        **({"wake_id": row["wake_id"], "client_message_id": row["wake_client"]}
                           if wakes and row["wake_id"] else {}),
                        **_broadcast_ref(row),
                        **message_source(row),
                        "attempts": [],
                        **({"state": "withdrawn", "withdrawn_generation": row["withdrawn_generation"]}
                           if row["withdrawn_generation"] is not None else {"state": "queued"}),
                    }
                )
            if row["generation"] is not None:
                state = "delivered" if row["delivered"] else "unconfirmed"
                if row["budget_denied"]:
                    state = "budget_denied"
                group[-1]["attempts"].append({"generation": row["generation"], "state": state})
                if group[-1]["state"] != "delivered":
                    group[-1]["state"] = state
        return by_member


def outgoing_peer_receipts(journal, workspace, parent, batch):
    """Project a sender's receipts using the destination delivery state."""
    from wairu.sessions.swarm_peer_wakes import pending_wakes_from

    with journal.transaction() as db:
        db.execute("BEGIN")
        if not has_cross_peer_messages(db):
            return {}
        wakes = has_wakes(db)
        wake_fields = (",w.id AS wake_id,w.sequence AS wake_sequence,w.source AS wake_origin,"
                       "w.member AS wake_member,w.generation AS wake_generation" if wakes else "")
        wake_join = "LEFT JOIN swarm_wakes w ON w.message=m.seq" if wakes else ""
        broadcast_fields, broadcast_join = _broadcast_fields(db)
        rows = db.execute(
            f"""SELECT p.sender_member,p.sender_generation,p.recipient_worker,p.group_id,
               m.seq,m.batch,m.member,m.origin,m.message_id,
               EXISTS(SELECT 1 FROM swarm_deliveries x WHERE x.message=m.seq AND x.delivered=1) AS delivered,
               d.generation AS attempted,json_extract(d.checkpoint,'$.budget_denied') AS budget_denied{wake_fields}{broadcast_fields}
               FROM swarm_cross_peer_messages p JOIN swarm_messages m ON m.seq=p.message
               {wake_join} {broadcast_join}
               JOIN streams s ON s.id=p.sender_batch
               LEFT JOIN swarm_deliveries d ON d.message=m.seq AND d.generation=(
                   SELECT MAX(x.generation) FROM swarm_deliveries x WHERE x.message=m.seq)
               WHERE p.sender_batch=? AND s.workspace=? AND s.parent=? ORDER BY m.seq""",
            (batch, workspace, parent),
        )
        sent = {}
        for row in rows:
            if row["delivered"]:
                state = "delivered"
            elif row["attempted"] is not None:
                state = "budget_denied" if row["budget_denied"] else "unconfirmed"
            else:
                state = "queued"
                try:
                    admission = _scope(db, workspace, parent, row["batch"])
                    _active(db, row["batch"], row["member"], row["origin"], admission)
                except ValueError:
                    state = "parked"
            sent.setdefault(row["sender_member"], []).append({
                "worker_id": row["recipient_worker"], "batch_id": row["batch"], "member": row["member"],
                "generation": row["sender_generation"], "target_generation": row["origin"],
                "group_id": row["group_id"], "sequence": row["seq"], "message_id": row["message_id"],
                "state": state,
                **_broadcast_ref(row),
                **({"wake_id": row["wake_id"], "wake_sequence": row["wake_sequence"],
                    "wake_origin": f"{row['wake_origin']}/{row['wake_member']}",
                    "wake_origin_generation": row["wake_generation"]}
                   if wakes and row["wake_id"] else {}),
            })
        for ordinal, pending in pending_wakes_from(db, workspace, parent, batch):
            sent.setdefault(ordinal, []).append(pending)
        return sent


class SteeringError(ValueError):
    """A worker cannot safely dispatch an accepted instruction."""


def next_queued_message(db, batch, member):
    fields, join = _cross_peer_fields(db)
    withdrawal = ("AND NOT EXISTS(SELECT 1 FROM swarm_message_withdrawals x WHERE x.message=m.seq)"
                  if _has_withdrawals(db) else "")
    return db.execute(
        f"""SELECT m.*{fields} FROM swarm_messages m {join} WHERE m.batch=? AND m.member=?
            AND NOT EXISTS(SELECT 1 FROM swarm_deliveries d WHERE d.message=m.seq)
            {withdrawal} ORDER BY m.seq LIMIT 1""",
        (batch, member),
    ).fetchone()


def close_idle_inbox_in(db, batch, member, generation) -> bool:
    if _stopped(db, batch, member, generation):
        raise StopBeforeDispatch
    if next_queued_message(db, batch, member):
        return False
    db.execute("INSERT OR IGNORE INTO swarm_inbox_closed VALUES(?,?,?)", (batch, member, generation))
    return True


class WorkerInbox:
    """One original member ordinal in one coordinator generation.

    The private fork freezes the prefix immediately preceding a steered model call.
    An attempt becomes public before dispatch and is acknowledged after the pinned
    service returns. Explicit recovery can reproduce that boundary in a new session.
    """

    def __init__(
        self, journal, workspace, parent, batch, member, generation, check_route: Callable
    ):
        self.journal, self.workspace, self.parent = journal, workspace, parent
        self.batch, self.member, self.generation = batch, member, generation
        self.check_route = check_route
        self.peers = None
        self.initial_route: MemberRoute | None = None
        self.inflight = None
        self.replay = None

    @property
    def checkpoint(self) -> dict | None:
        return self.replay[1] if self.replay else None

    def close_if_empty(self) -> bool:
        with self.journal.write_receipts() as db:
            return close_idle_inbox_in(db, self.batch, self.member, self.generation)

    def _record_dispatch(self, sequence, checkpoint):
        with self.journal.write_receipts() as db:
            admission = _scope(db, self.workspace, self.parent, self.batch)
            _active(db, self.batch, self.member, self.generation, admission, dispatch=True)
            sequences = checkpoint.get("wake_messages", [sequence])
            if any(withdrawal_generation(db, item) is not None for item in sequences):
                raise QueuedInstructionWithdrawn
            if "wake_messages" in checkpoint:
                rows = db.execute(
                    "SELECT message FROM swarm_wakes WHERE destination=? ORDER BY sequence",
                    (self.batch,),
                )
                if sequences != [row["message"] for row in rows]:
                    raise ValueError("The admitted wake instructions differ from their checkpoint")
            body = json.dumps(checkpoint, ensure_ascii=False, allow_nan=False)
            db.executemany(
                "INSERT INTO swarm_deliveries(message,generation,checkpoint) VALUES(?,?,?)",
                [(sequence, self.generation, body) for sequence in sequences],
            )
        self.inflight = tuple(sequences)

    def budget_denied(self):
        """Keep the frozen request for retry when the ledger proves zero paid admissions."""
        if self.inflight is None:
            return
        with self.journal.write_receipts() as db:
            db.executemany(
                """UPDATE swarm_deliveries SET checkpoint=json_set(checkpoint,'$.budget_denied',1)
                   WHERE message=? AND generation=? AND delivered=0""",
                [(sequence, self.generation) for sequence in self.inflight],
            )
        self.inflight = None

    def confirm(self):
        if self.inflight is None:
            return
        with self.journal.write_receipts() as db:
            db.executemany(
                "UPDATE swarm_deliveries SET delivered=1 WHERE message=? AND generation=?",
                [(sequence, self.generation) for sequence in self.inflight],
            )
        self.inflight = None

    def previous(self):
        with self.journal.transaction() as db:
            row = db.execute(
                """SELECT d.message,d.checkpoint FROM swarm_deliveries d
                JOIN swarm_messages m ON m.seq=d.message WHERE m.batch=? AND m.member=?
                AND d.generation<? ORDER BY d.generation DESC,m.seq DESC LIMIT 1""",
                (self.batch, self.member, self.generation),
            ).fetchone()
            return (row["message"], json.loads(row["checkpoint"])) if row else None

    async def recover(self, client):
        previous = await asyncio.to_thread(self.previous)
        if not previous:
            return None
        seq, checkpoint = previous
        checkpoint.pop("budget_denied", None)
        await verify_review_prefix(client, checkpoint["history"])
        route = await asyncio.to_thread(self.check_route, checkpoint["service"])
        if route.record() != checkpoint["route"]:
            raise ValueError("Steered worker's configured route changed")
        self.replay = (seq, checkpoint, route)
        return checkpoint

    async def _fork_feedback_ids(self, client, session_id: str, checkpoint: dict) -> tuple[str, ...]:
        if "required_feedback_start" not in checkpoint:
            return ()
        from llmcore.context.tool_feedback import required_tool_exchange

        start = checkpoint["required_feedback_start"]
        history = checkpoint["history"]
        session = await client.get_session(session_id)
        messages = conversation(session)
        if (
            type(start) is not int or not 0 < start < len(messages)
            or len(messages) != history["messages"] or content_digest(messages) != history["digest"]
        ):
            raise ValueError("Required feedback differs from the verified worker prefix")
        result_ids = tuple(message.id for message in messages[start:])
        required_tool_exchange(session.messages, result_ids)
        return result_ids

    async def prepare(
        self,
        client,
        session_id: str,
        system: str,
        base: str,
        extras,
        service: dict | None,
        tools: list[dict],
        rounds: int,
        iteration: int,
        *,
        required_tool_result_ids: tuple[str, ...] = (),
    ) -> tuple[str, MemberRoute, str, tuple[str, ...]] | None:
        if self.replay is not None:
            seq, checkpoint, route = self.replay
            if (
                checkpoint["tools"] != tools
                or checkpoint["rounds"] != rounds
                or checkpoint["prompt"] != base
                or required_tool_result_ids
            ):
                raise ValueError("Worker retry differs from its saved request")
            await asyncio.to_thread(self.check_route, checkpoint["service"])
            required = await self._fork_feedback_ids(client, session_id, checkpoint)
            await asyncio.to_thread(self._record_dispatch, seq, checkpoint)
            self.replay = None
            return base, route, session_id, required
        initial = service is None and self.initial_route is not None
        if service is None and not initial:
            return None

        def pending():
            with self.journal.transaction() as db:
                if initial:
                    fields, join = _cross_peer_fields(db)
                    return db.execute(
                        f"""SELECT m.*{fields} FROM swarm_wakes w JOIN swarm_messages m ON m.seq=w.message {join}
                           WHERE w.destination=? AND m.member=? AND NOT EXISTS(
                           SELECT 1 FROM swarm_deliveries d WHERE d.message=m.seq)
                           ORDER BY w.sequence""",
                        (self.batch, self.member),
                    ).fetchall()
                row = next_queued_message(db, self.batch, self.member)
                return [row] if row else []

        rows = await asyncio.to_thread(pending)
        if not rows:
            return None
        if initial:
            service = {"provider": self.initial_route.provider, "model": self.initial_route.model,
                       "configured_instance": self.initial_route.instance}
        sequences = [row["seq"] for row in rows]
        route = await asyncio.to_thread(self.check_route, service)
        snapshot = await client.fork_session(
            session_id,
            new_name=f"steer-{self.batch}-{sequences[0]}",
            include_context_items=True,
            **({"feedback_messages": extras} if extras else {}),
        )
        working_copy = None
        try:
            from llmcore.context.messages import sanitize_tool_message_pairs

            saved = await client.get_session(snapshot)
            messages = conversation(saved)
            if sanitize_tool_message_pairs(messages) != messages:
                raise ValueError("Worker steering requires a complete native tool group")
            history = {
                "session_id": snapshot,
                "messages": len(messages),
                "digest": content_digest(messages),
                "instruction_digest": contract_digest({"system": system}),
            }
            await verify_review_prefix(client, history)
            working_copy = await fork_worker(
                client, history, f"worker-{self.batch}-{sequences[0]}", system
            )
            prompt = base
            for row in rows:
                prompt = _append_instruction(prompt, row)
            checkpoint = {
                "history": history,
                "prompt": prompt,
                "service": service,
                "route": route.record(),
                "tools": tools,
                "rounds": rounds,
                "iteration": iteration,
                **({"wake_messages": sequences} if initial else {}),
            }
            if required_tool_result_ids:
                count = len(required_tool_result_ids)
                replies = extras[-count:] if extras else []
                if (
                    tuple(message.id for message in replies) != required_tool_result_ids
                    or content_digest(messages[-count:]) != content_digest(replies)
                ):
                    raise ValueError("Worker checkpoint lost the required tool feedback")
                checkpoint["required_feedback_start"] = len(messages) - count
            required = await self._fork_feedback_ids(client, working_copy, checkpoint)
            if await asyncio.to_thread(self.check_route, service) != route:
                raise ValueError("Worker route changed while capturing its checkpoint")
            await asyncio.to_thread(self._record_dispatch, sequences[0], checkpoint)
        except Exception:
            if working_copy:
                await client.delete_session(working_copy)
            await client.delete_session(snapshot)
            raise
        return prompt, route, working_copy, required


def _append_instruction(base, row):
    if source := message_source(row):
        from wairu.integrations.grimoire_runtime import bundled_runtime

        envelope = json.dumps({**source["source"], "observation": row["text"]}, ensure_ascii=False)
        observation = bundled_runtime().render("wairu/subagents/peer_observation", envelope=envelope)
        return f"{base}\n\n{observation}" if base else observation
    return f"{base}\n\nOperator instruction:\n{row['text']}" if base else row["text"]
