"""Parent-granted observations between running reviewers in one local batch."""

from __future__ import annotations

import asyncio
import json

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_inbox import _active, _scope, validate_message_text


def peer_grant(members):
    return {"version": 1, "members": list(members), "generation_limit": 128, "pending_limit": 8}


def enable_peers(db):
    """Migrate existing operator inboxes in the batch opening transaction."""
    if not any(r["name"] == "peer_sender" for r in db.execute("PRAGMA table_info(swarm_messages)")):
        db.execute("ALTER TABLE swarm_messages ADD COLUMN peer_sender INTEGER")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_peer_quota ON swarm_messages(batch,origin,member)
                  WHERE peer_sender IS NOT NULL""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_peer_revocations (
        batch TEXT NOT NULL REFERENCES streams(id), generation INTEGER NOT NULL,
        PRIMARY KEY(batch,generation))""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_peer_protocol BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND EXISTS(
          SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.kind='batch.opened'
          AND json_type(e.body,'$.peer_messages')='object'
          AND json_extract(e.body,'$.peer_messages') IS NOT json_extract(NEW.body,'$.peer_messages'))
        BEGIN SELECT RAISE(ABORT,'This batch requires the original peer messaging contract'); END""")


def _revoked(db, batch, generation):
    return (
        db.execute(
            "SELECT 1 FROM swarm_peer_revocations WHERE batch=? AND generation=?",
            (batch, generation),
        ).fetchone()
        is not None
    )


def revoke_peers(journal, workspace, parent, batch, generation):
    with journal.transaction(write=True) as db:
        admission = _scope(db, workspace, parent, batch)
        if admission["generation"] != generation:
            raise ValueError(
                f"Stale generation. This swarm is on generation {admission['generation']}"
            )
        if not admission.get("peer_messages"):
            raise ValueError("This batch has no peer messaging grant")
        db.execute("INSERT OR IGNORE INTO swarm_peer_revocations VALUES(?,?)", (batch, generation))
    return {"batch_id": batch, "generation": generation, "peer_messages": "revoked"}


def peer_revoked(journal, workspace, parent, batch, generation):
    with journal.transaction() as db:
        admission = _scope(db, workspace, parent, batch)
        return (
            admission["generation"] != generation
            or not admission.get("peer_messages")
            or _revoked(db, batch, generation)
        )


class PeerMessenger:
    """Worker-bound tool source. The caller supplies only the destination and observation."""

    name = "swarm-peers"

    def __init__(self, inbox, grant, enabled):
        self.inbox = inbox
        self.grant = grant
        self.enabled = enabled
        self.last_sequence = 0
        self.tool = ToolDefinition(
            name="send_peer_message",
            description="Share a file observation with a running reviewer in this batch. A receipt means queued.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "required": ["member", "generation", "text"],
                "properties": {
                    "member": {"type": "integer", "minimum": 1, "maximum": 128},
                    "generation": {"type": "integer", "minimum": 1},
                    "text": {"type": "string", "minLength": 1, "maxLength": 16384},
                },
            },
            handler=self.execute,
        )

    def get_tool_definitions(self):
        worker = self.inbox
        if not self.enabled() or peer_revoked(
            worker.journal, worker.workspace, worker.parent, worker.batch, worker.generation
        ):
            return []
        return [self.tool]

    async def execute(self, tool_name, arguments):
        raise ValueError("Peer delivery requires the worker's persisted native tool request")

    async def send(self, client, session_id, wire_id, arguments, *, expected_request_id=None):
        if set(arguments) != {"member", "generation", "text"}:
            raise ValueError("Peer messages require exactly member, generation and text")
        member, generation, text = arguments["member"], arguments["generation"], arguments["text"]
        validate_message_text(text)
        if type(member) is not int or type(generation) is not int or min(member, generation) < 1:
            raise ValueError("Peer member and generation must be positive integers")
        saved = await client.get_session(session_id)
        request = saved.messages[-1] if saved.messages else None
        if expected_request_id and (not request or request.id != expected_request_id):
            raise ValueError("The worker no longer owns this native request")
        calls = (
            [c for c in (request.tool_calls or []) if c.get("id") == wire_id]
            if (request and request.role == "assistant" and request.id)
            else []
        )
        if len(calls) != 1 or calls[0]["function"]["name"] != self.tool.name:
            raise ValueError("No matching persisted peer invocation")
        original = calls[0]["function"]["arguments"]
        decoded = json.loads(original) if isinstance(original, str) else original
        if contract_digest(decoded) != contract_digest(arguments):
            raise ValueError("Peer invocation differs from the saved request")
        receipt = await asyncio.to_thread(self.admit, request.id, wire_id, member, generation, text)
        self.last_sequence = max(self.last_sequence, receipt["sequence"])
        return receipt

    def admit(self, request_id, wire_id, member, generation, text):
        sender = self.inbox
        message_id = "peer:" + contract_digest(
            {
                "sender": sender.member,
                "generation": sender.generation,
                "request": request_id,
                "call": wire_id,
            }
        )
        with sender.journal.transaction(write=True) as db:
            admission = _scope(db, sender.workspace, sender.parent, sender.batch)
            if (
                admission.get("peer_messages") != self.grant
                or not self.enabled()
                or _revoked(db, sender.batch, sender.generation)
            ):
                raise ValueError("Peer messaging grant is inactive")
            if sender.generation != generation or admission["generation"] != generation:
                raise ValueError(
                    f"Stale peer generation. Current generation is {admission['generation']}"
                )
            if sender.member == member or not {sender.member, member}.issubset(
                self.grant["members"]
            ):
                raise ValueError("Choose a different reviewer covered by this peer grant")
            prior = db.execute(
                "SELECT * FROM swarm_messages WHERE batch=? AND message_id=?",
                (sender.batch, message_id),
            ).fetchone()
            if prior:
                if (prior["peer_sender"], prior["member"], prior["text"]) != (
                    sender.member,
                    member,
                    text,
                ):
                    raise ValueError("Conflicting replay of a peer invocation")
                seq = prior["seq"]
            else:
                for ordinal in (sender.member, member):
                    _active(db, sender.batch, ordinal, generation, admission)
                    if not db.execute(
                        "SELECT 1 FROM events WHERE stream=? AND command=? AND kind='member.started'",
                        (sender.batch, f"{generation}:start-{ordinal}"),
                    ).fetchone():
                        raise ValueError(f"Member {ordinal} has not started")
                # A transferred position has a terminal result and cannot pass _active.
                total, pending = db.execute(
                    """SELECT count(*) FILTER(WHERE origin=?),
                    count(*) FILTER(WHERE member=? AND NOT EXISTS(
                      SELECT 1 FROM swarm_deliveries d WHERE d.message=m.seq AND d.delivered=1))
                    FROM swarm_messages m WHERE batch=? AND peer_sender IS NOT NULL""",
                    (generation, member, sender.batch),
                ).fetchone()
                if (
                    total >= self.grant["generation_limit"]
                    or pending >= self.grant["pending_limit"]
                ):
                    raise ValueError("Peer message quota reached")
                seq = db.execute(
                    """INSERT INTO swarm_messages(batch,member,origin,message_id,text,peer_sender)
                    VALUES(?,?,?,?,?,?)""",
                    (sender.batch, member, generation, message_id, text, sender.member),
                ).lastrowid
        return {
            "batch_id": sender.batch,
            "member": member,
            "generation": generation,
            "sequence": seq,
            "message_id": message_id,
            "sender": sender.member,
        }
