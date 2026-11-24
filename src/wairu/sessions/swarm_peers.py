"""Native request ownership for parent-granted peer observations."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_inbox import _active, _scope, validate_message_text
from wairu.sessions.swarm_nested import NESTED_PEER_VERSION
from wairu.sessions.swarm_peer_groups import (
    SENDER_LIMIT,
    admit_cross_peer,
    admit_peer_broadcast,
    discover_peer_workers,
    peer_group_active,
)
from wairu.sessions.swarm_peer_wakes import WAKE_PEER_TOOL, discover_parked_peers, queue_peer_wake


@dataclass(frozen=True)
class GuardedPeerInvocation:
    """Original dispatch generation and a check for its settled native round."""

    generation: int
    require_spend: Callable
    spend: dict
    retry_unknown: bool = False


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


def _nested_peer_policy(db, batch):
    return db.execute(
        """SELECT json_extract(body,'$.parent_effect.root_batch') AS root FROM events
           WHERE stream=? AND seq=1 AND kind='batch.opened' AND json_extract(body,'$.nested_peers')=?""",
        (batch, NESTED_PEER_VERSION),
    ).fetchone()


def _has_peer_grant(db, batch, admission):
    if admission.get("peer_messages"):
        return True
    nested = _nested_peer_policy(db, batch)
    return nested is not None and nested["root"] is None


def _revoked(db, batch, generation, *, inherit=False):
    if db.execute(
        "SELECT 1 FROM swarm_peer_revocations WHERE batch=? AND generation<=? AND (generation=? OR ?)",
        (batch, generation, generation, inherit),
    ).fetchone():
        return True
    nested = _nested_peer_policy(db, batch)
    return (
        nested is not None and nested["root"] is not None
        and db.execute("SELECT 1 FROM swarm_peer_revocations WHERE batch=?", (nested["root"],)).fetchone() is not None
    )


def revoke_peers(journal, workspace, parent, batch, generation):
    with journal.transaction(write=True) as db:
        admission = _scope(db, workspace, parent, batch)
        if admission["generation"] != generation:
            raise ValueError(
                f"Stale generation. This swarm is on generation {admission['generation']}"
            )
        if not _has_peer_grant(db, batch, admission):
            raise ValueError("This batch has no peer messaging grant")
        db.execute("INSERT OR IGNORE INTO swarm_peer_revocations VALUES(?,?)", (batch, generation))
    return {"batch_id": batch, "generation": generation, "peer_messages": "revoked"}


def peer_revoked(journal, workspace, parent, batch, generation):
    with journal.transaction() as db:
        db.execute("BEGIN")
        admission = _scope(db, workspace, parent, batch)
        return (
            admission["generation"] != generation
            or not _has_peer_grant(db, batch, admission)
            or _revoked(db, batch, generation, inherit=bool(
                admission.get("guarded_peer_effects") or admission.get("worker_transport")
            ))
        )


class PeerMessenger:
    """Worker-bound tool source. The caller supplies only the destination and observation."""

    name = "swarm-peers"

    def __init__(self, inbox, grant, enabled, *, group=None, worker_id=None, group_enabled=None, on_wake=None,
                 on_tree_wake=None, broadcast=False):
        self.inbox = inbox
        self.grant = grant
        self.enabled = enabled
        self.group = group
        self.worker_id = worker_id
        self.group_enabled = group_enabled
        self.on_wake = on_wake
        self.on_tree_wake = on_tree_wake
        self.broadcast_enabled = broadcast
        self.last_receipt = None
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
        self.discover_tool = ToolDefinition(
            name="list_peer_workers",
            description="Inspect permitted running workers in other batches and their current target and generation.",
            parameters={"type": "object", "additionalProperties": False, "properties": {}},
            handler=self.execute,
        )
        self.cross_tool = ToolDefinition(
            name="send_worker_observation",
            description="Queue an observation for a permitted running worker at the address from list_peer_workers.",
            parameters={
                "type": "object", "additionalProperties": False,
                "required": ["worker", "target", "generation", "text"],
                "properties": {
                    "worker": {"type": "string", "pattern": r"^[a-f0-9]{32}/[1-9][0-9]{0,2}$"},
                    "target": {"type": "string", "pattern": r"^[a-f0-9]{32}/[1-9][0-9]{0,2}$"},
                    "generation": {"type": "integer", "minimum": 1},
                    "text": {"type": "string", "minLength": 1, "maxLength": 16384},
                },
            },
            handler=self.execute,
        )
        cross_fields = self.cross_tool.parameters["properties"]
        self.broadcast_tool = ToolDefinition(
            name="broadcast_worker_observation",
            description="Send one observation to selected linked reviewers in other batches. Copy distinct recipient "
            "records from list_peer_workers. Each result reports its queue admission or why it was skipped.",
            parameters={
                "type": "object", "additionalProperties": False, "required": ["recipients", "text"],
                "properties": {
                    "text": cross_fields["text"],
                    "recipients": {"type": "array", "minItems": 1, "maxItems": SENDER_LIMIT, "items": {
                        "type": "object", "additionalProperties": False,
                        "required": ["worker_id", "target", "generation"], "properties": {
                            "worker_id": cross_fields["worker"], "target": cross_fields["target"],
                            "generation": cross_fields["generation"],
                        },
                    }},
                },
            },
            handler=self.execute,
        )
        self.parked_tool = ToolDefinition(
            name="list_parked_peer_workers",
            description="Inspect parked reviewers that an explicit owner grant allows this worker to wake.",
            parameters=self.discover_tool.parameters,
            handler=self.execute,
        )
        self.wake_tool = ToolDefinition(
            name=WAKE_PEER_TOOL,
            description="Queue an observation for a parked reviewer using its address from list_parked_peer_workers.",
            parameters=self.cross_tool.parameters,
            handler=self.execute,
        )
        self.tool_names = {tool.name for tool in (
            self.tool, self.discover_tool, self.cross_tool, self.broadcast_tool, self.parked_tool, self.wake_tool,
        )}

    def _group_tools(self):
        tools = [self.discover_tool, self.cross_tool]
        if self.broadcast_enabled:
            tools.append(self.broadcast_tool)
        if self.on_wake or self.on_tree_wake:
            tools.extend((self.parked_tool, self.wake_tool))
        return tools

    def get_tool_definitions(self):
        worker = self.inbox
        tools = []
        if self.grant and self.enabled() and not peer_revoked(
            worker.journal, worker.workspace, worker.parent, worker.batch, worker.generation
        ):
            tools.append(self.tool)
        if self.group and self.group_enabled() and peer_group_active(
            worker.journal, worker.workspace, worker.parent, self.group,
        ):
            tools.extend(self._group_tools())
        return tools

    def admitted_tool_definitions(self):
        """Describe the original schemas for verifying a saved guarded proposal."""
        tools = [self.tool] if self.grant else []
        if self.group:
            tools.extend(self._group_tools())
        return tools

    async def execute(self, tool_name, arguments):
        raise ValueError("Peer delivery requires the worker's persisted native tool request")

    async def send(self, client, session_id, wire_id, arguments, *, expected_request_id=None, tool_name=None, guarded=None):
        tool_name = tool_name or self.tool.name
        discovery = tool_name in {self.discover_tool.name, self.parked_tool.name}
        broadcast = tool_name == self.broadcast_tool.name
        if tool_name == self.tool.name:
            if not self.grant or set(arguments) != {"member", "generation", "text"}:
                raise ValueError("Peer messages require exactly member, generation and text")
            member = arguments["member"]
            if type(member) is not int or member < 1:
                raise ValueError("Peer member must be a positive integer")
        elif broadcast or tool_name in {self.discover_tool.name, self.cross_tool.name, self.parked_tool.name, self.wake_tool.name}:
            if not self.group or not expected_request_id:
                raise ValueError("Cross-batch peers require a bound group and native request")
            if tool_name in {self.parked_tool.name, self.wake_tool.name} and not (self.on_wake or self.on_tree_wake):
                raise ValueError("This batch lacks native wake authority")
            if discovery:
                if arguments:
                    raise ValueError("Peer discovery takes no arguments")
            elif broadcast:
                if not self.broadcast_enabled:
                    raise ValueError("This batch lacks peer broadcast authority")
            else:
                if set(arguments) != {"worker", "target", "generation", "text"}:
                    raise ValueError("Use the worker, target and generation from peer discovery")
                member_ref(arguments["worker"])
                member_ref(arguments["target"])
        else:
            raise ValueError("Unknown peer tool")
        if not (discovery or broadcast):
            generation, text = arguments["generation"], arguments["text"]
            validate_message_text(text)
            if type(generation) is not int or generation < 1:
                raise ValueError("Peer generation must be a positive integer")
        saved = await client.get_session(session_id)
        request = saved.messages[-1] if saved.messages else None
        if expected_request_id and (not request or request.id != expected_request_id):
            raise ValueError("The worker no longer owns this native request")
        calls = (
            [c for c in (request.tool_calls or []) if c.get("id") == wire_id]
            if (request and request.role == "assistant" and request.id)
            else []
        )
        if len(calls) != 1 or calls[0]["function"]["name"] != tool_name:
            raise ValueError("No matching persisted peer invocation")
        original = calls[0]["function"]["arguments"]
        decoded = json.loads(original) if isinstance(original, str) else original
        if contract_digest(decoded) != contract_digest(arguments):
            raise ValueError("Peer invocation differs from the saved request")
        if discovery:
            if not self.group_enabled():
                raise ValueError("Peer group is inactive in this coordinator")
            inspect_workers = discover_parked_peers if tool_name == self.parked_tool.name else discover_peer_workers
            return await asyncio.to_thread(
                inspect_workers, self.inbox, self.group, self.worker_id,
                **({"guarded": guarded} if guarded else {}),
            )
        if tool_name == self.wake_tool.name:
            receipt = await asyncio.to_thread(
                queue_peer_wake, self.inbox, self.group, self.worker_id,
                request.id, wire_id, arguments, self.group_enabled,
                **({"guarded": guarded} if guarded else {}),
            )
            self.last_receipt = f"wake request {receipt['id']}"
            if self.on_tree_wake:
                return await self.on_tree_wake(receipt["id"], retry_unknown=bool(guarded and guarded.retry_unknown))
            self.on_wake()
            return receipt
        if broadcast:
            receipt = await asyncio.to_thread(
                admit_peer_broadcast, self.inbox, self.group, self.worker_id,
                request.id, wire_id, arguments, self.group_enabled, guarded=guarded,
            )
            if any(result["state"] == "queued" for result in receipt["recipients"]):
                self.last_receipt = f"peer broadcast {receipt['broadcast_id']}"
            return receipt
        if tool_name == self.cross_tool.name:
            receipt = await asyncio.to_thread(
                admit_cross_peer, self.inbox, self.group, self.worker_id,
                request.id, wire_id, arguments, self.group_enabled, **({"guarded": guarded} if guarded else {}),
            )
        else:
            receipt = await asyncio.to_thread(
                self.admit, request.id, wire_id, member, generation, text, **({"guarded": guarded} if guarded else {}),
            )
        self.last_receipt = f"peer message {receipt['sequence']}"
        return receipt

    def admit(self, request_id, wire_id, member, generation, text, *, guarded=None):
        sender = self.inbox
        original_generation = guarded.generation if guarded else sender.generation
        message_id = "peer:" + contract_digest(
            {
                "sender": sender.member,
                "generation": original_generation,
                "request": request_id,
                "call": wire_id,
            }
        )
        with sender.journal.transaction(write=True) as db:
            if guarded:
                guarded.require_spend(db)
                if prior := self._previous_send(db, message_id, member, generation, text):
                    return prior
            admission = _scope(db, sender.workspace, sender.parent, sender.batch)
            if (
                admission.get("peer_messages") != self.grant
                or not self.enabled()
                or _revoked(db, sender.batch, sender.generation, inherit=bool(guarded))
            ):
                raise ValueError("Peer messaging grant is inactive")
            if not sender.generation == admission["generation"] == original_generation == generation:
                raise ValueError(
                    f"Stale peer generation. Current generation is {admission['generation']}"
                )
            if sender.member == member or not {sender.member, member}.issubset(
                self.grant["members"]
            ):
                raise ValueError("Choose a different reviewer covered by this peer grant")
            if not guarded and (prior := self._previous_send(db, message_id, member, generation, text)):
                return prior
            for ordinal in (sender.member, member):
                _active(db, sender.batch, ordinal, generation, admission)
                if not db.execute(
                    "SELECT 1 FROM events WHERE stream=? AND command=? AND kind='member.started'",
                    (sender.batch, f"{generation}:start-{ordinal}"),
                ).fetchone():
                    raise ValueError(f"Member {ordinal} has not started")
            total, pending = db.execute(
                """SELECT count(*) FILTER(WHERE origin=?),
                count(*) FILTER(WHERE member=? AND NOT EXISTS(
                  SELECT 1 FROM swarm_deliveries d WHERE d.message=m.seq AND d.delivered=1))
                FROM swarm_messages m WHERE batch=? AND peer_sender IS NOT NULL""",
                (generation, member, sender.batch),
            ).fetchone()
            if total >= self.grant["generation_limit"] or pending >= self.grant["pending_limit"]:
                raise ValueError("Peer message quota reached")
            seq = db.execute(
                """INSERT INTO swarm_messages(batch,member,origin,message_id,text,peer_sender)
                VALUES(?,?,?,?,?,?)""",
                (sender.batch, member, generation, message_id, text, sender.member),
            ).lastrowid
        return self._receipt(message_id, seq, member, generation)

    def _previous_send(self, db, message_id, member, generation, text):
        row = db.execute(
            "SELECT * FROM swarm_messages WHERE batch=? AND message_id=?", (self.inbox.batch, message_id),
        ).fetchone()
        if row is None:
            return None
        if (row["peer_sender"], row["member"], row["origin"], row["text"]) != (self.inbox.member, member, generation, text):
            raise ValueError("Conflicting replay of a peer invocation")
        return self._receipt(message_id, row["seq"], member, generation)

    def _receipt(self, message_id, seq, member, generation):
        return {
            "batch_id": self.inbox.batch,
            "member": member,
            "generation": generation,
            "sequence": seq,
            "message_id": message_id,
            "sender": self.inbox.member,
        }
