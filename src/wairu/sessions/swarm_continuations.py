"""Durable worker identity across batches. Each conversation head has one successor."""

from __future__ import annotations

import re
from typing import Any

from wairu.sessions.journal import JournalConflict, SessionJournal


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


def claim_sources(db, destination: str, workspace: str, parent: str, sources: list[dict]) -> None:
    """Run inside the new batch's journal append. Any failed claim rolls back the entire batch."""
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
    if opened.get("version") == 4 and "continuations" not in opened:
        return []
    if opened.get("version") not in (3, 4):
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
            or source.get("authority") not in {"grant", "session", "parent"}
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
