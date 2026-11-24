"""Conversation-scoped index of jobs and recorded swarm batches."""

from __future__ import annotations

import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from wairu.sessions.journal import JournalWriter, default_journal
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, ProcessJobs
from wairu.sessions.swarm_addresses import submit_worker_message
from wairu.sessions.swarm_continuations import WorkerAddress
from wairu.sessions.swarm_control import request_worker_stop
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_retry import request_retry
from wairu.sessions.swarm_view import project_swarm_view, read_swarm_roster

_MAX_SWARMS = 16


@dataclass(frozen=True)
class WorkerRetry:
    batch: str
    ordinal: int
    generation: int
    cursor: int
    unknown: bool


def _label(text: str, limit: int = 150) -> str:
    return "".join(char if char.isprintable() else " " for char in text[:limit]).strip()


class ConversationTasks:
    def __init__(self, journal, workspace: Path, conversation: str, parent: str) -> None:
        if not conversation or not parent:
            raise ValueError("No open Wairu conversation")
        self.journal = journal
        self.workspace = str(workspace.resolve())
        self.conversation, self.parent = conversation, parent
        self.jobs = ProcessJobs(journal, workspace, conversation)

    @classmethod
    def for_session(cls, session):
        if not (conversation := getattr(session, "session_id", None)):
            raise ValueError("No open Wairu conversation")
        swarm = getattr(session, "_swarm", None)
        journal = getattr(swarm, "journal", None) or default_journal()
        parent = getattr(session, "llmcore_session_id", None) or conversation
        return cls(journal, Path.cwd(), conversation, parent)

    def _swarms(self, batch: str | None = None):
        try:
            with self.journal.transaction() as db:
                return db.execute(
                    """SELECT s.id, s.created FROM streams s
                       JOIN events opened ON opened.stream=s.id AND opened.seq=1 AND opened.kind='batch.opened'
                       WHERE s.workspace=? AND s.parent=? AND s.category='swarm' AND (? IS NULL OR s.id=?)
                       ORDER BY (SELECT e.kind FROM events e WHERE e.stream=s.id
                                 AND e.kind IN ('batch.opened','batch.resumed','batch.closed')
                                 ORDER BY e.seq DESC LIMIT 1) = 'batch.closed', s.created DESC, s.id
                       LIMIT ?""",
                    (self.workspace, self.parent, batch, batch, _MAX_SWARMS),
                ).fetchall()
        except FileNotFoundError:
            return []

    def rows(self) -> list[dict]:
        rows = [{
            "kind": "job", "id": job["id"], "label": _label(job["label"]) or "Shell job",
            "state": job["state"].replace("_", " "),
            "active": job["state"] in ACTIVE_JOB_STATES or job["state"] == "unknown",
            "created": job["created"], "returncode": job["returncode"],
        } for job in self.jobs.list()]
        for row in self._swarms():
            batch = row["id"]
            created = datetime.fromisoformat(row["created"]).timestamp()
            try:
                roster = read_swarm(self.journal, self.workspace, batch)
                active = roster["state"] == "open"
                state = roster["state"].replace("_", " ")
                if active:
                    coordinator = JournalWriter(self.journal, self.workspace, self.parent, "swarm", batch)
                    state = "running" if coordinator.claimed() else "needs recovery"
                rows.append({
                    "kind": "swarm", "id": batch, "state": state, "created": created, "active": active,
                    "label": _label(roster["description"]) or "Swarm", "generation": roster["generation"],
                    "workers": dict(Counter(member["state"] for member in roster["members"])),
                })
            except (OSError, ValueError, sqlite3.Error):
                rows.append({
                    "kind": "swarm", "id": batch, "state": "unavailable", "created": created, "active": False,
                    "label": "Recorded swarm",
                })
        return sorted(rows, key=lambda row: (not row["active"], -row["created"], row["id"]))

    def swarm(self, batch: str) -> dict:
        if not self._swarms(batch):
            raise ValueError("No matching swarm in this conversation")
        roster = read_swarm_roster(self.journal, self.workspace, batch)
        view = project_swarm_view(batch, roster)
        generation = view["generation"]
        active = {
            member["id"]: WorkerAddress(member["agent_id"], member["id"], generation)
            for member in roster["members"]
            if roster["state"] == "open" and member["state"] in {"queued", "started"}
            and member.get("generation", 1) == generation and not member.get("continued_as")
        }
        view["stop_targets"] = {
            position: address for position, address in active.items() if position in view["eligible"]
        }
        steering = roster.get("steering") == 1 and time.time() < roster.get("generation_deadline", 0)
        view["message_targets"] = active if steering else {}
        view["retry_targets"] = {
            position: WorkerRetry(batch, ordinal, generation, view["through_seq"], unknown)
            for position, (ordinal, unknown) in view["retryable"].items()
        }
        view["retry_pending"] = any(request["state"] == "queued" for request in roster["retry_requests"])
        return view

    def stop_worker(self, target: WorkerAddress) -> dict:
        return request_worker_stop(self.journal, self.workspace, self.parent, target)

    def message_worker(self, target: WorkerAddress, message_id: str, text: str) -> dict:
        return submit_worker_message(
            self.journal, self.workspace, self.parent, target.worker_id, target.position, target.generation,
            message_id, text,
        )

    def retry_worker(self, target: WorkerRetry, request_id: str) -> dict:
        return request_retry(
            self.journal, self.workspace, self.parent, target.batch, target.generation, target.cursor,
            [target.ordinal], target.unknown, request_id,
        )


def task_label(row: dict) -> str:
    if row["kind"] == "job":
        outcome = f" · exit {row['returncode']}" if row["returncode"] is not None else ""
        return f"Job · {row['state']}{outcome} · {row['label']}"
    workers = row.get("workers") or {}
    progress = ", ".join(f"{count} {state.replace('_', ' ')}" for state, count in sorted(workers.items()))
    generation = f"g{row['generation']} · " if "generation" in row else ""
    return f"Swarm · {generation}{row['state']} · {row['label']}" + (f" · {progress}" if progress else "")


def format_tasks(rows: list[dict]) -> str:
    if not rows:
        return "No jobs or swarms in this conversation."
    lines = [f"{row['id']}  {task_label(row)}" for row in rows]
    return "\n".join([*lines, "", "/jobs read ID for job output · /swarm timeline ID for worker receipts"])
