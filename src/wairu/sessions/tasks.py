"""Conversation-scoped index of jobs and recorded swarm batches."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from wairu.sessions.council_blind import completed_finding, swarm_finding
from wairu.sessions.journal import (
    JournalWriter,
    UninitializedJournal,
    contract_digest,
    default_journal,
)
from wairu.sessions.operator_swarm_jobs import queue_swarm_follow, queue_swarm_retry
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, ProcessJobs
from wairu.sessions.swarm_addresses import submit_worker_message
from wairu.sessions.swarm_continuations import WorkerAddress, member_ref
from wairu.sessions.swarm_control import request_worker_stop
from wairu.sessions.swarm_follow_up import can_follow_review, saved_reviewer
from wairu.sessions.swarm_inbox import read_message
from wairu.sessions.swarm_receipts import (
    operator_settlement_command,
    operator_settlement_offer,
    read_swarm,
    settle_operator_swarm,
    settle_saved_swarm,
)
from wairu.sessions.swarm_retry import request_retry
from wairu.sessions.swarm_submissions import operator_manifest, operator_parent
from wairu.sessions.swarm_view import (
    WorkerResultRef,
    project_swarm_view,
    read_swarm_roster,
    read_worker_result_page,
    select_worker_attempt,
    worker_result_ref,
)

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
    def __init__(self, journal, workspace: Path, conversation: str, parent: str, *, config_path=None,
                 credential_session=None) -> None:
        if not conversation or not parent:
            raise ValueError("No open Wairu conversation")
        self.journal = journal
        self.workspace = str(workspace.resolve())
        self.conversation, self.parent = conversation, parent
        self.config_path = config_path
        self.credential_session = credential_session
        self.jobs = ProcessJobs(journal, workspace, conversation)

    @classmethod
    def for_session(cls, session):
        if not (conversation := getattr(session, "session_id", None)):
            raise ValueError("No open Wairu conversation")
        swarm = getattr(session, "_swarm", None)
        journal = getattr(swarm, "journal", None) or default_journal()
        parent = getattr(session, "llmcore_session_id", None) or conversation
        return cls(journal, Path.cwd(), conversation, parent, config_path=getattr(session, "config_path", None),
                   credential_session=session)

    def _swarms(self, batch: str | None = None):
        try:
            with self.journal.transaction() as db:
                return db.execute(
                    """SELECT s.id, s.created FROM streams s
                       JOIN events opened ON opened.stream=s.id AND opened.seq=1 AND opened.kind='batch.opened'
                       WHERE s.workspace=? AND s.parent=? AND s.category='swarm' AND (? IS NULL OR s.id=?)
                       AND json_type(opened.body,'$.operator_submission') IS NULL
                       AND (? IS NOT NULL OR (
                           json_type(opened.body,'$.parent_effect.root_batch') IS NULL
                           AND json_type(opened.body,'$.wake_ancestry.native_group') IS NULL
                       ))
                       ORDER BY (SELECT e.kind FROM events e WHERE e.stream=s.id
                                 AND e.kind IN ('batch.opened','batch.resumed','batch.closed')
                                 ORDER BY e.seq DESC LIMIT 1) = 'batch.closed', s.created DESC, s.id
                       LIMIT ?""",
                    (self.workspace, self.parent, batch, batch, batch, _MAX_SWARMS),
                ).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            return []

    def owns_background_swarm(self, batch, *, job_id=None):
        try:
            opening = operator_manifest(self.journal, self.workspace, batch)
        except ValueError:
            return False
        if opening is None or (marker := opening["operator_submission"])["version"] == 2:
            return False
        if job_id is not None:
            return self.jobs.swarm_review(job_id) == {"batch": batch, "sha256": marker["sha256"]}
        return self.jobs.owns_swarm_review(batch, marker["sha256"])

    def _batch_parent(self, batch):
        if self._swarms(batch):
            return self.parent
        if self.owns_background_swarm(batch):
            return operator_parent(self.workspace)
        raise ValueError("No matching swarm in this conversation")

    def _batch_row(self, batch, created, *, job_id=None):
        roster = read_swarm(self.journal, self.workspace, batch)
        active = roster["state"] == "open"
        state = roster["state"].replace("_", " ")
        settlement = None
        if active:
            coordinator = JournalWriter(self.journal, self.workspace, roster["session_id"], "swarm", batch)
            if coordinator.claimed():
                state = "running"
            elif job_id is not None and (settlement := operator_settlement_offer(roster)):
                state = "ready to settle"
            else:
                state = "needs recovery"
        return {
            "kind": "swarm", "id": batch, "state": state, "created": created, "active": active,
            "label": _label(roster["description"]) or "Swarm", "generation": roster["generation"],
            "workers": dict(Counter(member["state"] for member in roster["members"])),
            **({"job_id": job_id} if job_id is not None else {}),
            **({"settlement": settlement} if settlement is not None else {}),
        }

    @staticmethod
    def _launch_row(batch, job):
        active = job["state"] in ACTIVE_JOB_STATES
        if active:
            state = "awaiting admission"
        elif job.get("swarm_relaunchable"):
            state = "launch never started"
        elif job["state"] == "unknown":
            state = "launch outcome unknown"
        else:
            state = "launch stopped"
        return {
            "kind": "swarm", "id": batch, "state": state,
            "label": f"Job {job['state'].replace('_', ' ')}", "active": active, "created": job["created"],
            "job_id": job["id"], "unadmitted": True, "returncode": job["returncode"],
        }

    def review_launch(self, batch, job_id):
        """Read an owned launch until its bound batch is admitted."""
        if self.jobs.swarm_review(job_id)["batch"] != batch:
            raise ValueError("This job started a different swarm review.")
        job = self.jobs.inspect(job_id)
        if self.owns_background_swarm(batch, job_id=job_id):
            return None
        return self._launch_row(batch, job)

    def rows(self, *, swarms_only=False) -> list[dict]:
        rows, reviews = [], set()
        for job in self.jobs.list():
            batch = job.get("swarm_batch")
            if swarms_only and (not batch or batch in reviews):
                continue
            if batch and batch not in reviews:
                try:
                    if self.owns_background_swarm(batch, job_id=job["id"]):
                        rows.append(self._batch_row(batch, job["created"], job_id=job["id"]))
                    else:
                        rows.append(self._launch_row(batch, job))
                    reviews.add(batch)
                    continue
                except (OSError, ValueError, sqlite3.Error):
                    pass
            rows.append({
                "kind": "job", "id": job["id"], "label": _label(job["label"]) or "Shell job",
                "state": job["state"].replace("_", " "),
                "active": job["state"] in ACTIVE_JOB_STATES or job["state"] == "unknown",
                "created": job["created"], "returncode": job["returncode"],
            })
        for row in self._swarms():
            batch = row["id"]
            created = datetime.fromisoformat(row["created"]).timestamp()
            try:
                rows.append(self._batch_row(batch, created))
            except (OSError, ValueError, sqlite3.Error):
                rows.append({
                    "kind": "swarm", "id": batch, "state": "unavailable", "created": created, "active": False,
                    "label": "Recorded swarm",
                })
        return sorted(rows, key=lambda row: (not row["active"], -row["created"], row["id"]))

    def live_worker(self, batch: str, member: int, generation: int) -> dict:
        from wairu.sessions.swarm_live import read_swarm_live

        self._batch_parent(batch)
        return read_swarm_live(self.journal, self.workspace, batch, member, generation=generation)

    def swarm(self, batch: str) -> dict:
        self._batch_parent(batch)
        roster = read_swarm_roster(self.journal, self.workspace, batch, include_result_sequences=True)
        background = roster.get("submission") == "operator"
        view = project_swarm_view(batch, roster)
        view["has_review_tree"] = any(key in roster for key in ("nested_reviewers", "delegated_by", "peer_tree_root"))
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
        view["message_inboxes"] = {member["id"]: member["messages"] for member in roster["members"]
                                  if member.get("messages")}
        view["retry_targets"] = {
            position: WorkerRetry(batch, ordinal, generation, view["through_seq"], unknown)
            for position, (ordinal, unknown) in view["retryable"].items()
        }
        view["retry_pending"] = any(request["state"] == "queued" for request in roster["retry_requests"])
        if background and not view["retry_pending"] and (offer := operator_settlement_offer(roster)):
            if not JournalWriter(self.journal, self.workspace, roster["session_id"], "swarm", batch).claimed():
                view["settlement"] = offer
        view["follow_targets"] = {
            member["id"]: WorkerAddress(member["agent_id"], member["id"], member.get("generation", 1))
            for member in roster["members"] if background and can_follow_review(member)
        }
        view["council_targets"] = {
            row["id"]: (member["ordinal"], contract_digest(row), roster.get("budget_id"))
            for member in roster["members"] if completed_finding(row := swarm_finding(member))
        }
        view["result_targets"] = {}
        view["edit_targets"] = {}
        for member in roster["members"]:
            refs = tuple(
                ref
                for attempt in (*member.get("history", []), member)
                if (ref := worker_result_ref(batch, member["ordinal"], attempt)) is not None
            )
            if refs:
                view["result_targets"][member["id"]] = refs
                if member.get("worktree"):
                    view["edit_targets"][member["id"]] = refs
        return view

    def swarm_tree(self, batch: str, *, before=None) -> dict:
        from wairu.sessions.swarm_tree import inspect_swarm_tree

        self._batch_parent(batch)
        report = inspect_swarm_tree(self.journal, self.workspace, batch, before=before)
        self._batch_parent(report["root_batch"])
        return report

    def worker_result(self, ref: WorkerResultRef, page: int):
        self._batch_parent(ref.batch)
        return read_worker_result_page(self.journal, self.workspace, ref, page)

    def worker_timeline(self, ref: WorkerResultRef):
        from wairu.sessions.swarm_timeline import inspect_swarm_timeline

        self._batch_parent(ref.batch)
        return inspect_swarm_timeline(self.journal, self.workspace, ref.batch, ref.ordinal)

    def worker_assignment(self, batch: str, ordinal: int):
        from wairu.sessions.swarm_assignments import read_worker_assignment

        self._batch_parent(batch)
        return read_worker_assignment(self.journal, self.workspace, batch, ordinal)

    def worker_edits(self, ref: WorkerResultRef, *, operation=None, page=1):
        from wairu.sessions.swarm_diff import read_swarm_diff

        self._batch_parent(ref.batch)
        return read_swarm_diff(self.journal, self.workspace, ref.batch, ref.ordinal, generation=ref.generation,
                               receipt=ref.receipt, operation=operation, page=page)

    def commit_worker(self, ref: WorkerResultRef, *, expected=None):
        from wairu.sessions.swarm_commits import commit_worker_result

        self._batch_parent(ref.batch)
        return commit_worker_result(self.journal, self.workspace, ref.batch, ref.ordinal,
                                    generation=ref.generation, receipt=ref.receipt, expected=expected)

    def compare_workers(self, left: WorkerResultRef, right: WorkerResultRef):
        from wairu.sessions.swarm_view import read_worker_comparison

        if left.batch != right.batch:
            raise ValueError("Select two results from the same swarm.")
        self._batch_parent(left.batch)
        reports = read_worker_comparison(
            self.journal, self.workspace, left.batch,
            f"{left.ordinal}@{left.generation}", f"{right.ordinal}@{right.generation}",
        )
        if tuple(report.page.ref for report in reports) != (left, right):
            raise ValueError("A selected result receipt changed. Choose the reports again.")
        return reports

    def stop_worker(self, target: WorkerAddress) -> dict:
        parent = self._batch_parent(member_ref(target.position)[0])
        return request_worker_stop(self.journal, self.workspace, parent, target)

    def message_worker(self, target: WorkerAddress, message_id: str, text: str) -> dict:
        parent = self._batch_parent(member_ref(target.position)[0])
        return submit_worker_message(
            self.journal, self.workspace, parent, target.worker_id, target.position, target.generation,
            message_id, text,
        )

    def worker_message_text(self, position: str, sequence: int) -> str:
        batch, ordinal = member_ref(position)
        parent = self._batch_parent(batch)
        receipt = read_message(self.journal, self.workspace, parent, batch, sequence=sequence)
        if receipt["member"] != ordinal:
            raise ValueError("The message belongs to another worker.")
        return receipt["text"]

    def retry_worker(self, target: WorkerRetry, request_id: str) -> dict:
        return self.retry_workers((target,), request_id)

    def retry_workers(self, targets: tuple[WorkerRetry, ...], request_id: str) -> dict:
        if not targets:
            raise ValueError("Select at least one worker to retry")
        target = targets[0]
        if any((item.batch, item.generation, item.cursor) != (target.batch, target.generation, target.cursor)
               for item in targets):
            raise ValueError("Review all retry workers at the same roster cursor and generation")
        members = [item.ordinal for item in targets]
        unconfirmed = [item.ordinal for item in targets if item.unknown]
        if self.owns_background_swarm(target.batch):
            scoped = unconfirmed if 0 < len(unconfirmed) < len(members) else None
            return self.retry_background_swarm(
                target.batch, target.generation, target.cursor, members, bool(unconfirmed) and scoped is None, request_id,
                retry_unknown_members=scoped,
            )
        if not self._swarms(target.batch):
            raise ValueError("No matching swarm in this conversation")
        return request_retry(
            self.journal, self.workspace, self.parent, target.batch, target.generation, target.cursor,
            members, bool(unconfirmed), request_id,
        )

    def retry_background_swarm(self, batch, generation, cursor, members, retry_unknown, request_id, *,
                               retry_unknown_members=None):
        return queue_swarm_retry(
            self.jobs, batch, generation, members, retry_unknown, request_id,
            config_path=self.config_path, cursor=cursor, credential_session=self.credential_session,
            retry_unknown_members=retry_unknown_members,
        )

    async def settle_background_swarm(self, batch, generation, cursor):
        if not await asyncio.to_thread(self.owns_background_swarm, batch):
            raise ValueError("No matching background swarm in this conversation")
        return await settle_operator_swarm(
            self.journal, self.workspace, batch, generation, cursor, config_path=self.config_path,
        )

    async def settle_swarm(self, batch, generation, cursor, *, selection=()):
        await asyncio.to_thread(self._batch_parent, batch)
        return await settle_saved_swarm(
            self.journal, self.workspace, batch, generation, cursor, config_path=self.config_path, selection=selection,
        )

    def reviewer_at(self, ref: WorkerResultRef):
        if not self.owns_background_swarm(ref.batch):
            raise ValueError("Use a saved background reviewer from this conversation")
        roster = read_swarm(self.journal, self.workspace, ref.batch, include_result_sequences=True)
        member, _ = select_worker_attempt(roster, ref.ordinal, None)
        if worker_result_ref(ref.batch, ref.ordinal, member) != ref:
            raise ValueError("Open the current result before following up with this reviewer")
        if not can_follow_review(member):
            raise ValueError("This result is no longer available for follow-up. Open the latest saved reviewer.")
        return saved_reviewer(member)

    def follow_worker(self, target: WorkerAddress, request_id: str, text: str) -> dict:
        if not self.owns_background_swarm(member_ref(target.position)[0]):
            raise ValueError("Use a saved background reviewer from this conversation")
        return queue_swarm_follow(self.jobs, target.worker_id, text, request_id, config_path=self.config_path,
                                  expected=target, credential_session=self.credential_session)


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
    lines = []
    for row in rows:
        lines.append(f"{row['id']}  {task_label(row)}" + (f" · job {row['job_id']}" if "job_id" in row else ""))
        if offer := row.get("settlement"):
            command = operator_settlement_command(row["id"], offer["generation"], offer["through_seq"], repl=True)
            lines.append(f"  {command}")
    return "\n".join([*lines, "", "/jobs read ID for job output · /swarm timeline ID for worker receipts"])
