"""Durable worker identity across batches. Each conversation head has one successor."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from wairu.sessions.journal import JournalConflict, SessionJournal, contract_digest
from wairu.sessions.swarm_routes import SWARM_ROLE_VERSIONS, swarm_manifest_version


def member_ref(value: str) -> tuple[str, int]:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}/[1-9][0-9]{0,2}", value):
        raise ValueError("Use a swarm member ID from the roster")
    batch, ordinal = value.split("/")
    if int(ordinal) > 128:
        raise ValueError("Member ordinal exceeds the swarm limit")
    return batch, int(ordinal)


def _has_links(db) -> bool:
    return (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_continuations'"
        ).fetchone()
        is not None
    )


def current_member(journal: SessionJournal, workspace: str, parent: str, ref: str) -> str:
    """A stable agent ID follows its head. A particular attempt ID addresses that receipt."""
    member_ref(ref)
    with journal.transaction() as db:
        if _has_links(db):
            row = db.execute(
                """SELECT c.destination,c.position FROM swarm_continuations c
                JOIN streams s ON s.id=c.destination
                WHERE c.agent=? AND s.workspace=? AND s.parent=? ORDER BY c.rowid DESC LIMIT 1""",
                (ref, workspace, parent),
            ).fetchone()
            if row:
                return f"{row['destination']}/{row['position']}"
    return ref


def successors(journal: SessionJournal, batch: str, workspace: str) -> dict[int, str]:
    with journal.transaction() as db:
        if not _has_links(db):
            return {}
        return {
            row["member"]: f"{row['destination']}/{row['position']}"
            for row in db.execute(
                """SELECT c.member,c.destination,c.position FROM swarm_continuations c
                JOIN streams s ON s.id=c.source WHERE c.source=? AND s.workspace=?""",
                (batch, workspace),
            )
        }


@dataclass(frozen=True)
class WorkerAddress:
    """The stable worker and the batch position and generation observed by the caller."""

    worker_id: str
    position: str
    generation: int


@dataclass(frozen=True)
class WorkerPosition:
    batch: str
    member: int
    source: dict | None = None

    @property
    def id(self) -> str:
        return f"{self.batch}/{self.member}"


def source_pin(agent_id, source_id, generation, history):
    return {"agent_id": agent_id, "source_id": source_id, "generation": generation, "history_sha256": contract_digest(history)}


def continued_source_pins(sources):
    return [source_pin(row["agent_id"], row["source_id"], row["generation"], row["history"]) for row in sources]


def valid_source_pins(pins, expected_agents):
    if not isinstance(pins, list) or len(pins) != len(expected_agents):
        return False
    for pin, agent in zip(pins, expected_agents, strict=True):
        if (not isinstance(pin, dict) or pin.keys() != {"agent_id", "source_id", "generation", "history_sha256"}
                or pin["agent_id"] != agent or type(pin["generation"]) is not int or pin["generation"] < 1
                or not isinstance(pin["history_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", pin["history_sha256"])):
            return False
        try:
            member_ref(pin["source_id"])
        except ValueError:
            return False
    return bool(pins)


def stable_worker_head(db, workspace: str, parent: str, worker: str) -> str:
    return stable_worker_chain(db, workspace, parent, worker)[-1].id


def stable_worker_chain(db, workspace: str, parent: str, worker: str) -> list[WorkerPosition]:
    """Follow verified continuation claims from an original worker in this root."""
    batch, ordinal = member_ref(worker)
    origin = db.execute(
        """SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
           WHERE s.id=? AND s.category='swarm' AND s.workspace=? AND s.parent=?
           AND e.kind='batch.opened'""",
        (batch, workspace, parent),
    ).fetchone()
    if origin is None:
        raise ValueError("Unknown worker in this parent session and workspace")
    opened = json.loads(origin["body"])
    if ordinal > len(opened["items"]):
        raise ValueError("Unknown worker in this swarm")
    if ordinal <= len(continuation_records(opened)):
        raise ValueError("Use the original stable worker ID from the roster")
    chain = [WorkerPosition(batch, ordinal)]
    if not _has_links(db):
        return chain

    head = batch, ordinal
    seen = {head}
    rows = db.execute(
        """SELECT c.source,c.member,c.destination,c.position,s.workspace,s.parent,s.category,e.body
           FROM swarm_continuations c LEFT JOIN streams s ON s.id=c.destination
           LEFT JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='batch.opened'
           WHERE c.agent=? ORDER BY c.rowid""",
        (worker,),
    )
    for row in rows:
        successor = row["destination"], row["position"]
        if (
            (row["source"], row["member"]) != head
            or successor in seen
            or (row["workspace"], row["parent"], row["category"]) != (workspace, parent, "swarm")
            or row["body"] is None
        ):
            raise ValueError("Invalid worker continuation chain")
        sources = continuation_records(json.loads(row["body"]))
        position = row["position"]
        if (
            not 1 <= position <= len(sources)
            or sources[position - 1]["agent_id"] != worker
            or sources[position - 1]["source_id"] != f"{head[0]}/{head[1]}"
        ):
            raise ValueError("Invalid worker continuation claim")
        seen.add(successor)
        head = successor
        chain.append(WorkerPosition(*successor, sources[position - 1]))
    if db.execute(
        "SELECT 1 FROM swarm_continuations WHERE source=? AND member=?", head,
    ).fetchone():
        raise ValueError("Invalid worker continuation identity")
    return chain


def claim_sources(db, destination: str, workspace: str, parent: str, sources: list[dict], *, effect=None,
                  engines=None, keep_engine=False) -> None:
    """Run inside the new batch's journal append. Any failed claim rolls back the entire batch."""
    from wairu.sessions.swarm_darwin import member_engine
    from wairu.sessions.swarm_required_paths import ESCALATION_NEEDS_NEW_TURN, partial_writer_waits_for_owner

    db.execute("""CREATE TABLE IF NOT EXISTS swarm_continuations (
        source TEXT NOT NULL REFERENCES streams(id), member INTEGER NOT NULL,
        destination TEXT NOT NULL REFERENCES streams(id), position INTEGER NOT NULL,
        agent TEXT NOT NULL, PRIMARY KEY(source,member), UNIQUE(destination,position))""")
    db.execute("CREATE INDEX IF NOT EXISTS swarm_continuation_agent ON swarm_continuations(agent)")
    # Keep an old coordinator from retrying a relinquished member, including one that
    # inspected eligibility before this transaction took the write lock.
    db.execute("""CREATE TRIGGER IF NOT EXISTS protect_continued_swarm_member
        BEFORE INSERT ON events WHEN NEW.kind='batch.resumed' AND EXISTS (
            SELECT 1 FROM swarm_continuations c JOIN json_each(NEW.body,'$.ordinals') chosen
            ON c.member=chosen.value WHERE c.source=NEW.stream)
        BEGIN SELECT RAISE(ABORT,'Swarm member already continued in another batch'); END""")
    for position, source in enumerate(sources, 1):
        batch, member = member_ref(source["source_id"])
        row = db.execute(
            "SELECT tail FROM streams WHERE id=? AND category='swarm' AND workspace=? AND parent=?",
            (batch, workspace, parent),
        ).fetchone()
        if row is None or row["tail"] != source["through_seq"]:
            raise JournalConflict(
                "Source swarm changed during admission. Inspect its current roster."
            )
        opening = db.execute(
            "SELECT body FROM events WHERE stream=? AND seq=1", (batch,),
        ).fetchone()
        manifest = json.loads(opening["body"]) if opening else None
        if manifest is None or (manifest.get("parent_effect") or {}).get("goal") != (effect or {}).get("goal"):
            raise JournalConflict("Continue this writer through its original goal runner")
        if (turn := (effect or {}).get("turn")) and turn == (manifest.get("parent_effect") or {}).get("turn"):
            terminal = db.execute(
                "SELECT body FROM events WHERE stream=? AND command=? AND kind='member.result'",
                (batch, f"{source['generation']}:result-{member}"),
            ).fetchone()
            if terminal and partial_writer_waits_for_owner(json.loads(terminal["body"])["result"]):
                raise JournalConflict(ESCALATION_NEEDS_NEW_TURN)
        earlier = continuation_records(manifest)
        inherited = (earlier[member - 1]["authority"] == "inherited" if member <= len(earlier)
                     else bool(manifest.get("inherited_worker_route")))
        if inherited != (source["authority"] == "inherited"):
            raise JournalConflict("The original worker route authority changed")
        binding = engines[position - 1] if engines else None
        original = member_engine(manifest, member) if binding is not None or keep_engine or (effect or {}).get("turn") else None
        if binding is None and original is not None:
            raise JournalConflict("A recorded Darwin continuation must keep its original worker engine")
        if binding is not None:
            replaceable = {"follow_history", "draft_check_feedback", "apply_edit_tool_reserve"}
            if not original or (
                {key: value for key, value in original.items() if key not in replaceable}
                != {key: value for key, value in binding.items() if key not in replaceable}
            ):
                raise JournalConflict("Darwin follow-up must retain its original engine policy")
        if db.execute(
            "SELECT 1 FROM swarm_continuations WHERE source=? AND member=?", (batch, member)
        ).fetchone():
            raise JournalConflict("This member already has a continuation")
        db.execute(
            "INSERT INTO swarm_continuations VALUES (?,?,?,?,?)",
            (batch, member, destination, position, source["agent_id"]),
        )


def continuation_records(opened: dict[str, Any]) -> list[dict]:
    """Validate the durable prefix of continuing members before reading or recovering a v3 batch."""
    version = swarm_manifest_version(opened)
    if version in SWARM_ROLE_VERSIONS and "continuations" not in opened:
        return []
    if version not in (3, *SWARM_ROLE_VERSIONS):
        return []
    sources, prompts, items = (opened.get(k) for k in ("continuations", "member_prompts", "items"))
    if (
        "fork" in opened
        or not isinstance(items, list)
        or not 1 <= len(items) <= 128
        or any(not isinstance(item, str) or not item.strip() for item in items)
        or not isinstance(sources, list)
        or not 1 <= len(sources) <= len(items)
        or not isinstance(prompts, list)
        or len(prompts) != len(items)
        or any(not isinstance(p, str) or not p.strip() for p in prompts)
    ):
        raise ValueError("Invalid continuation manifest")
    agents = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Invalid continuation source")
        for field in ("agent_id", "source_id"):
            member_ref(source.get(field))
        history = source.get("history")
        if (
            source["agent_id"] in agents
            or source.get("authority") not in {"grant", "session", "parent", "inherited"}
            or type(source.get("generation")) is not int
            or source["generation"] < 1
            or type(source.get("through_seq")) is not int
            or source["through_seq"] < 1
            or not isinstance(history, dict)
            or not isinstance(history.get("session_id"), str)
            or not history["session_id"]
            or type(history.get("messages")) is not int
            or history["messages"] < 1
            or not isinstance(history.get("digest"), str)
            or not re.fullmatch("[0-9a-f]{64}", history["digest"])
            or (
                "instruction_digest" in history
                and (
                    not isinstance(history["instruction_digest"], str)
                    or not re.fullmatch("[0-9a-f]{64}", history["instruction_digest"])
                )
            )
        ):
            raise ValueError("Invalid continuation source evidence")
        agents.add(source["agent_id"])
    return sources
