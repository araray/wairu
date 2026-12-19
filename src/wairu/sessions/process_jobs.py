"""Owner-scoped local jobs and retained byte cursors, shared across processes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import closing, contextmanager, nullcontext, suppress
from pathlib import Path
from threading import Thread
from uuid import NAMESPACE_URL, uuid4, uuid5

from wairu.sessions.journal import JournalWriter, SessionJournal, contract_digest
from wairu.sessions.live_process_usage import valid_process_sample
from wairu.sessions.local_process import shell_command_argv
from wairu.sessions.process_usage import valid_resource_usage
from wairu.sessions.workspace_shell import recorded_shell_matches

START_JOB = "start_job"
START_CODE_INDEX = "start_code_index"
START_SWARM_REVIEW = "start_swarm_review"
FOLLOW_SWARM_REVIEW = "follow_swarm_review"
STEER_SWARM = "steer_swarm"
START_TERMINAL = "start_terminal"
TERMINAL_CONTROL_TOOLS = frozenset({"send_terminal", "signal_terminal"})
TERMINAL_TOOLS = TERMINAL_CONTROL_TOOLS | {START_TERMINAL}
TERMINAL_ADOPTED = "terminal_admission_reused"
TERMINAL_CONTROL_ADOPTED = "terminal_dispatch_reused"
TERMINAL_INPUT_BYTES = 16 * 1024
SWARM_REVIEW_RECONCILED = "swarm_review_admission_reconciled"
SWARM_JOB_START_TOOLS = frozenset({START_SWARM_REVIEW, FOLLOW_SWARM_REVIEW})
SWARM_JOB_APPROVAL_TOOLS = SWARM_JOB_START_TOOLS | {STEER_SWARM}
JOB_START_TOOLS = SWARM_JOB_START_TOOLS | {START_JOB, START_CODE_INDEX, START_TERMINAL}
WAIT_JOBS = "wait_jobs"
WAIT_SWARM = "wait_swarm"
READ_SWARM_RESULT = "read_swarm_result"
PROPOSE_COUNCIL_READS = "propose_council_reads"
SWARM_ARCHIVE_READERS = frozenset({READ_SWARM_RESULT, PROPOSE_COUNCIL_READS})
PAGED_SWARM_RESULT_SOURCES = 2
COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES = 3
FOREGROUND_SWARM_RESULT_SOURCES = 4
GROUPED_COUNCIL_ARCHIVE_SOURCES = 5
SWARM_REVIEW_TOOLS = SWARM_JOB_APPROVAL_TOOLS | {WAIT_SWARM, READ_SWARM_RESULT}
JOB_WAIT_TOOLS = frozenset({WAIT_JOBS, WAIT_SWARM})
FOREGROUND_TOOL = "run_command"
FOREGROUND_STARTUP_FIELDS = (
    "supervisor_start_deadline", "supervisor_exit_code", "startup_retries_used", "startup_retries_remaining",
    "supervisor_dispatch_ms", "supervisor_claim_ms",
)
STREAMS = {"stdout": 1, "stderr": 2}
RETAIN_BYTES = 512 * 1024
PAGE_BYTES = 32 * 1024
MAX_JOB_ARGUMENT_BYTES = 16 * 1024
MAX_JOB_TIMEOUT_SECONDS = 86400
START_GRACE = 10
DEFAULT_FOREGROUND_START_RETRIES = 1
MAX_ACTIVE = 4
MAX_JOB_WAIT_SECONDS = 10
COMPLETION_LIMIT = 24
MAX_SWARM_INPUT_BYTES = 16 * 1024
MAX_LARGE_SWARM_INPUT_BYTES = 1024 * 1024
ACTIVE_JOB_STATES = frozenset(("queued", "running", "stopping"))
_ID = re.compile(r"[a-f0-9]{32}")
_ACTIVE = frozenset(("queued", "running"))
_PROCESS_SAMPLE_TTL_NS = 5_000_000_000


class JobError(ValueError):
    pass


class JobNotFound(JobError):
    """The job has no admission in the requested workspace and owner scope."""


class JobCursorError(JobError):
    def __init__(self, through):
        super().__init__("Job cursor is ahead of the retained completion history")
        self.through = through


def foreground_job_observation(view):
    """Project supervisor evidence without commands, labels, or output content."""
    fields = ("attachment", "attachment_required", "detach_reason", "stdout_bytes", "stderr_bytes",
              "resource_usage", "process_sample", *FOREGROUND_STARTUP_FIELDS)
    return {
        "job_state": view["state"], "output_basis": "retained",
        **{field: view[field] for field in fields if field in view},
        **({"returncode": view["returncode"]} if view["returncode"] is not None else {}),
    }


def recorded_job_id(turn: str, step: int, call_id: str) -> str:
    return uuid5(NAMESPACE_URL, json.dumps(["wairu/local-process", turn, step, call_id])).hex


def job_command_digest(argv, cwd, label, timeout_seconds) -> str:
    return contract_digest({
        "argv": argv, "cwd": cwd, "label": label, "timeout_seconds": timeout_seconds,
    })


def fits_supervised_shell(command: str, *, timeout_seconds: int, pipefail: bool) -> bool:
    """Check the supervisor's argument and timeout bounds before selecting it."""
    if (os.name not in ("posix", "nt") or type(timeout_seconds) is not int
            or not 1 <= timeout_seconds <= MAX_JOB_TIMEOUT_SECONDS):
        return False
    try:
        argv = shell_command_argv(command, pipefail=pipefail)
        return len(shlex.join(argv).encode()) <= MAX_JOB_ARGUMENT_BYTES
    except (OSError, ValueError):
        return False


def terminal_control_digest(tool, arguments):
    return contract_digest({"tool": tool, "arguments": arguments})


def terminal_control_result(call):
    args = call["arguments"]
    job = args.get("job_id")
    if not isinstance(job, str) or not _ID.fullmatch(job):
        return None
    if call["name"] == "send_terminal" and args.keys() == {"job_id", "text"} and isinstance(args["text"], str):
        try:
            size = len(args["text"].encode("utf-8"))
        except UnicodeError:
            return None
        if 0 < size <= TERMINAL_INPUT_BYTES:
            return {"job_id": job, "sent_bytes": size}
    if (call["name"] == "signal_terminal" and args.keys() == {"job_id", "signal"}
            and args["signal"] in ("interrupt", "terminate")):
        return {"job_id": job, "signal": args["signal"]}
    return None


def terminal_control_proof(turn, step, call):
    if terminal_control_result(call) is None:
        return None
    return {"terminal_control": recorded_job_id(turn, step, call["id"]), "job_id": call["arguments"]["job_id"],
            "request_sha256": terminal_control_digest(call["name"], call["arguments"])}


class ProcessJobs:
    """Store job facts next to the session journal in a separate SQLite database."""

    def __init__(self, journal: SessionJournal, workspace: Path | str, owner: str | None = None, *,
                 startup_timeout_seconds=START_GRACE, foreground_start_retries=DEFAULT_FOREGROUND_START_RETRIES):
        self.session_journal = journal
        self.journal = SessionJournal(journal.path.parent / "process-jobs")
        self.workspace = str(Path(workspace).resolve())
        self.owner = owner
        self.startup_timeout_seconds = startup_timeout_seconds
        self.foreground_start_retries = foreground_start_retries

    @classmethod
    def for_worker(cls, journal_dir: Path):
        jobs = cls.__new__(cls)
        jobs.journal = SessionJournal(journal_dir)
        jobs.workspace = jobs.owner = None
        jobs.startup_timeout_seconds = START_GRACE
        jobs.foreground_start_retries = 0
        return jobs

    @contextmanager
    def _db(self, *, write=False, timeout=None):
        with self.journal.transaction(write=write, timeout=timeout) as db:
            if write:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS local_jobs (
                        id TEXT PRIMARY KEY, workspace TEXT NOT NULL, owner TEXT NOT NULL,
                        argv TEXT NOT NULL, cwd TEXT NOT NULL, label TEXT NOT NULL, seconds INTEGER NOT NULL,
                        state TEXT NOT NULL, created REAL NOT NULL, started REAL, finished REAL,
                        cancel_requested INTEGER NOT NULL DEFAULT 0, returncode INTEGER, detail TEXT,
                        stdout_bytes INTEGER NOT NULL DEFAULT 0, stderr_bytes INTEGER NOT NULL DEFAULT 0,
                        foreground_turn TEXT, detached_at REAL,
                        detach_after_seconds INTEGER NOT NULL DEFAULT 0, detach_reason TEXT,
                        terminal INTEGER NOT NULL DEFAULT 0, swarm_review TEXT, swarm_input TEXT,
                        launch_retry_at REAL, resource_usage TEXT, process_sample TEXT,
                        verifier_edit_plan TEXT, verifier_edit_inputs TEXT,
                        spec_verifier_item TEXT, spec_verifier_observations TEXT,
                        require_attachment INTEGER NOT NULL DEFAULT 0, absolute_deadline REAL,
                        startup_timeout_seconds INTEGER, launch_confirmed_at REAL, launch_exit_code INTEGER,
                        startup_retry_limit INTEGER NOT NULL DEFAULT 0, startup_retries_used INTEGER NOT NULL DEFAULT 0
                    ) WITHOUT ROWID
                """)
                columns = {row["name"] for row in db.execute("PRAGMA table_info(local_jobs)")}
                if "foreground_turn" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN foreground_turn TEXT")
                if "detached_at" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN detached_at REAL")
                if "detach_after_seconds" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN detach_after_seconds INTEGER NOT NULL DEFAULT 0")
                if "detach_reason" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN detach_reason TEXT")
                if "terminal" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN terminal INTEGER NOT NULL DEFAULT 0")
                if "swarm_review" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN swarm_review TEXT")
                if "swarm_input" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN swarm_input TEXT")
                if "launch_retry_at" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN launch_retry_at REAL")
                if "resource_usage" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN resource_usage TEXT")
                if "process_sample" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN process_sample TEXT")
                if "verifier_edit_plan" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN verifier_edit_plan TEXT")
                if "verifier_edit_inputs" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN verifier_edit_inputs TEXT")
                if "spec_verifier_item" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN spec_verifier_item TEXT")
                if "spec_verifier_observations" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN spec_verifier_observations TEXT")
                if "require_attachment" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN require_attachment INTEGER NOT NULL DEFAULT 0")
                if "absolute_deadline" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN absolute_deadline REAL")
                if "startup_timeout_seconds" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN startup_timeout_seconds INTEGER")
                if "launch_confirmed_at" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN launch_confirmed_at REAL")
                if "launch_exit_code" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN launch_exit_code INTEGER")
                if "startup_retry_limit" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN startup_retry_limit INTEGER NOT NULL DEFAULT 0")
                if "startup_retries_used" not in columns:
                    db.execute("ALTER TABLE local_jobs ADD COLUMN startup_retries_used INTEGER NOT NULL DEFAULT 0")
                db.execute("""
                    CREATE INDEX IF NOT EXISTS local_jobs_scope ON local_jobs(workspace, owner, created DESC, id)
                """)
                db.execute("""
                    CREATE INDEX IF NOT EXISTS local_jobs_capacity ON local_jobs(workspace, state, finished DESC)
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS local_job_bytes (
                        job TEXT NOT NULL REFERENCES local_jobs(id), fd INTEGER NOT NULL,
                        offset INTEGER NOT NULL, data BLOB NOT NULL,
                        PRIMARY KEY(job, fd, offset)
                    ) WITHOUT ROWID
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS local_job_completions (
                        workspace TEXT NOT NULL, owner TEXT NOT NULL, sequence INTEGER NOT NULL,
                        job TEXT NOT NULL UNIQUE REFERENCES local_jobs(id),
                        PRIMARY KEY(workspace, owner, sequence)
                    ) WITHOUT ROWID
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS terminal_dispatches (
                        operation TEXT PRIMARY KEY, job TEXT NOT NULL REFERENCES local_jobs(id),
                        request_sha256 TEXT NOT NULL, acknowledged INTEGER NOT NULL DEFAULT 0
                    ) WITHOUT ROWID
                """)
                db.execute("""
                    CREATE TRIGGER IF NOT EXISTS record_local_job_completion
                    AFTER UPDATE OF finished ON local_jobs
                    WHEN OLD.finished IS NULL AND NEW.finished IS NOT NULL
                    BEGIN
                        INSERT INTO local_job_completions
                        SELECT NEW.workspace, NEW.owner, coalesce(max(sequence), 0) + 1, NEW.id
                        FROM local_job_completions WHERE workspace=NEW.workspace AND owner=NEW.owner;
                    END
                """)
            elif not db.execute("SELECT 1 FROM sqlite_schema WHERE name='local_jobs'").fetchone():
                raise FileNotFoundError("No local jobs database")
            yield db

    @contextmanager
    def worker_lease(self, job_id, *, wait_seconds=0):
        if not isinstance(job_id, str) or not _ID.fullmatch(job_id):
            raise JobError("Unknown local job")
        with JournalWriter(self.journal, "", "", "process_job", job_id).claim(wait_seconds=wait_seconds):
            yield

    def _alive(self, job_id):
        return JournalWriter(self.journal, "", "", "process_job", job_id).claimed()

    def _view(self, row, *, refresh=True, alive=None, include_sample=False):
        data = {key: row[key] for key in (
            "id", "owner", "label", "state", "created", "started", "finished", "returncode",
            "detail", "stdout_bytes", "stderr_bytes",
        )}
        if "resource_usage" in row.keys() and row["resource_usage"] is not None:
            with suppress(ValueError, TypeError, RecursionError):
                usage = json.loads(row["resource_usage"])
                if valid_resource_usage(usage):
                    data["resource_usage"] = usage
        if "terminal" in row.keys() and row["terminal"]:
            data["terminal"] = "pty"
        if "swarm_review" in row.keys() and row["swarm_review"] is not None:
            data["swarm_batch"] = json.loads(row["swarm_review"])["batch"]
        if "foreground_turn" in row.keys() and row["foreground_turn"] is not None:
            data["turn_id"] = row["foreground_turn"]
            data["attachment"] = "foreground" if row["detached_at"] is None else "detached"
            if any(key in row.keys() and row[key] for key in ("require_attachment", "spec_verifier_item")):
                data["attachment_required"] = True
            if "absolute_deadline" in row.keys() and row["absolute_deadline"] is not None:
                data["absolute_deadline"] = row["absolute_deadline"]
            if "detach_reason" in row.keys() and row["detach_reason"] is not None:
                data["detach_reason"] = row["detach_reason"]
            if "startup_retries_used" in row.keys() and row["startup_retries_used"]:
                data["startup_retries_used"] = row["startup_retries_used"]
            dispatched = row["launch_confirmed_at"] if "launch_confirmed_at" in row.keys() else None
            requested = self._launch_requested_at(row)
            if dispatched is not None and dispatched > requested:
                data["supervisor_dispatch_ms"] = int((dispatched - requested) * 1000)
                if row["started"] is not None and row["started"] >= dispatched:
                    data["supervisor_claim_ms"] = int((row["started"] - dispatched) * 1000)
        state = row["state"]
        startup_exit = self._supervisor_startup_exit(row)
        if state in _ACTIVE:
            launch_requested = self._launch_requested_at(row)
            probe_alive = alive or self._alive
            if (state == "running" or startup_exit is not None or self._startup_expired(row)) and not probe_alive(row["id"]):
                if refresh:
                    with self._db() as latest_db:
                        latest = latest_db.execute("SELECT * FROM local_jobs WHERE id=?", (row["id"],)).fetchone()
                    if latest["state"] != state or self._launch_requested_at(latest) != launch_requested:
                        return self._view(latest, refresh=False, alive=alive, include_sample=include_sample)
                detail = "The supervising process is unavailable. The command outcome is unknown."
                if self._unstarted_foreground(row):
                    detail = "The foreground command did not start. Resume the turn to recover it."
                data.update(state="unknown", detail=detail)
            elif row["cancel_requested"]:
                data["state"] = "stopping"
            elif state == "queued" and self._has_startup_policy(row) and row["launch_retry_at"] is not None:
                data["supervisor_start_deadline"] = self._startup_deadline(row)
        if data["state"] == "unknown" and startup_exit is not None:
            data["detail"] = "The supervisor exited before the foreground command started. Resume the turn to recover it."
            data["supervisor_exit_code"] = startup_exit
        if (data["state"] == "unknown" and "startup_retry_limit" in row.keys()
                and self._unstarted_foreground(row) and self._startup_retryable(row)):
            data["startup_retries_remaining"] = row["startup_retry_limit"] - row["startup_retries_used"]
        if include_sample and data["state"] in {"running", "stopping"} and "process_sample" in row.keys():
            if sample := self._fresh_process_sample(row["process_sample"]):
                data["process_sample"] = sample
        if data["state"] == "unknown" and self._unstarted_swarm(row):
            data["swarm_relaunchable"] = True
        return data

    @staticmethod
    def _fresh_process_sample(encoded):
        if not encoded:
            return None
        with suppress(ValueError, TypeError, RecursionError):
            record = json.loads(encoded)
            if isinstance(record, dict) and type(observed_ns := record.get("observed_ns")) is int:
                if 0 <= time.monotonic_ns() - observed_ns <= _PROCESS_SAMPLE_TTL_NS:
                    sample = record.get("sample")
                    if valid_process_sample(sample):
                        return sample
        return None

    @staticmethod
    def _launch_requested_at(row):
        if "launch_retry_at" in row.keys() and row["launch_retry_at"] is not None:
            return row["launch_retry_at"]
        return row["created"]

    @staticmethod
    def _has_startup_policy(row):
        return "startup_timeout_seconds" in row.keys() and row["startup_timeout_seconds"] is not None

    def _startup_expired(self, row):
        return time.time() >= self._startup_deadline(row)

    def _startup_deadline(self, row, dispatched_at=None):
        allowance = row["startup_timeout_seconds"] if self._has_startup_policy(row) else START_GRACE
        confirmed = row["launch_confirmed_at"] if "launch_confirmed_at" in row.keys() else None
        return (confirmed or dispatched_at or self._launch_requested_at(row)) + allowance

    @staticmethod
    def _unstarted(row):
        return (
            row["state"] in ("queued", "unknown") and row["started"] is None and row["finished"] is None
            and not row["cancel_requested"]
        )

    def _unstarted_foreground(self, row):
        return "foreground_turn" in row.keys() and row["foreground_turn"] is not None and self._unstarted(row)

    def _supervisor_startup_exit(self, row):
        if "launch_exit_code" in row.keys() and self._unstarted_foreground(row):
            return row["launch_exit_code"]
        return None

    def _startup_retryable(self, row):
        # The worker must claim this launch in begin before its saved deadline.
        return self._supervisor_startup_exit(row) is not None or (
            self._has_startup_policy(row) and row["launch_retry_at"] is not None and self._startup_expired(row)
        )

    def _unstarted_swarm(self, row):
        return "swarm_review" in row.keys() and row["swarm_review"] is not None and self._unstarted(row)

    def _row(self, db, job_id):
        row = db.execute("SELECT * FROM local_jobs WHERE id=?", (job_id,)).fetchone()
        if (row is None or (self.workspace is not None and row["workspace"] != self.workspace)
                or (self.owner is not None and row["owner"] != self.owner)):
            raise JobNotFound("Unknown local job in this scope")
        return row

    def _checked_cwd(self, cwd):
        if not isinstance(cwd, str) or not cwd.strip() or "\0" in cwd:
            raise JobError("Supply a working directory in this workspace")
        try:
            path = (Path(self.workspace) / cwd).resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise JobError("The working directory is unavailable") from exc
        if not path.is_relative_to(self.workspace) or not path.is_dir():
            raise JobError("Choose a working directory inside this workspace")
        return str(path)

    def start(
        self, argv, *, cwd=".", label="", timeout_seconds=1800, blocked=(), job_id=None,
        foreground_turn=None, detach_after_seconds=0, terminal=False, swarm_review=None, swarm_input=None,
        large_swarm_input=False, env=None, _windows_shell=False, defer_supervisor=False, verifier_edit_plan=None,
        spec_verifier_item=None, require_attachment=False, absolute_deadline=None, startup_timeout_seconds=None,
        workspace_shell=None,
    ):
        if os.name not in ("posix", "nt"):
            raise JobError("Persistent local jobs require a POSIX or Windows supervisor")
        if type(terminal) is not bool or (terminal and foreground_turn is not None):
            raise JobError("Terminal mode requires a background job")
        if terminal and os.name != "posix":
            raise JobError("Interactive local jobs require a POSIX terminal")
        if not self.owner:
            raise JobError("A job must belong to a session")
        if swarm_review is not None:
            if (terminal or foreground_turn is not None or not isinstance(swarm_review, dict)
                    or swarm_review.keys() != {"batch", "sha256"}
                    or not isinstance(swarm_review["batch"], str) or not _ID.fullmatch(swarm_review["batch"])
                    or not isinstance(swarm_review["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", swarm_review["sha256"])):
                raise JobError("Invalid background swarm binding")
            swarm_review = json.dumps(swarm_review, sort_keys=True)
        if swarm_input is not None:
            if swarm_review is None or not isinstance(swarm_input, dict):
                raise JobError("Inline assignments require a bound background swarm")
            swarm_input = json.dumps(swarm_input, ensure_ascii=False, allow_nan=False)
            limit = MAX_LARGE_SWARM_INPUT_BYTES if large_swarm_input else MAX_SWARM_INPUT_BYTES
            if len(swarm_input.encode()) > limit:
                raise JobError("Captured Git assignments exceed 1 MiB. Narrow the selected paths." if large_swarm_input else
                               "Inline assignments must fit within 16 KiB. Use --manifest for larger reviews.")
        if (not isinstance(argv, list) or not 1 <= len(argv) <= 128
                or any(not isinstance(part, str) or "\0" in part for part in argv) or not argv[0]):
            raise JobError("Supply a nonempty executable and argument array")
        command = shlex.join(argv)
        if len(command.encode()) > MAX_JOB_ARGUMENT_BYTES:
            raise JobError("Job arguments exceed 16 KiB")
        if any(rule in (argv[-1] if _windows_shell else command) for rule in blocked):
            raise JobError("Command matches a blocked shell pattern")
        if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= MAX_JOB_TIMEOUT_SECONDS:
            raise JobError(f"Job timeout must be between 1 and {MAX_JOB_TIMEOUT_SECONDS} seconds")
        startup = self.startup_timeout_seconds if startup_timeout_seconds is None else startup_timeout_seconds
        if type(startup) is not int or not 1 <= startup <= MAX_JOB_TIMEOUT_SECONDS:
            raise JobError(f"jobs.startup_timeout_seconds must be between 1 and {MAX_JOB_TIMEOUT_SECONDS} seconds")
        startup_retries = self.foreground_start_retries if defer_supervisor else 0
        if type(startup_retries) is not int or not 0 <= startup_retries < 2**63:
            raise JobError("jobs.foreground_start_retries must be a nonnegative integer that fits in a job record")
        if not isinstance(label, str) or (label and (not label.isprintable() or len(label.encode()) > 200)):
            raise JobError("Use a one-line job label up to 200 UTF-8 bytes")
        label = label or "".join(char for char in Path(argv[0]).name[:48] if char.isprintable()) or "Command"
        requested = self._checked_cwd(cwd)
        if workspace_shell is not None:
            if terminal:
                raise JobError("Local PTYs are unavailable under workspace shell isolation. Use an isolated shell command or background job.")
            argv = workspace_shell.process_argv(argv, Path(self.workspace), Path(requested))
            if len(shlex.join(argv).encode()) > MAX_JOB_ARGUMENT_BYTES:
                raise JobError("Isolated job arguments exceed 16 KiB")
            env = {}
        job_id = job_id or uuid4().hex
        if not _ID.fullmatch(job_id):
            raise JobError("Invalid local job identity")
        if foreground_turn is not None and (not isinstance(foreground_turn, str) or not _ID.fullmatch(foreground_turn)):
            raise JobError("Invalid foreground turn identity")
        if (type(detach_after_seconds) is not int or not 0 <= detach_after_seconds <= 86400
                or (detach_after_seconds and foreground_turn is None)):
            raise JobError("Automatic detachment requires a foreground job and a whole number from 0 to 86400")
        if defer_supervisor and foreground_turn is None:
            raise JobError("Only a recorded foreground job can wait for its start receipt")
        if type(require_attachment) is not bool or (require_attachment and (not defer_supervisor or detach_after_seconds)):
            raise JobError("A required attachment needs a deferred foreground job without a detach deadline")
        if absolute_deadline is not None and (
            not require_attachment or type(absolute_deadline) not in (int, float) or not 0 < absolute_deadline < float("inf")
        ):
            raise JobError("An absolute deadline requires a finite timestamp on an attached job")
        if verifier_edit_plan is not None:
            if not defer_supervisor or not isinstance(verifier_edit_plan, list):
                raise JobError("An approved verifier edit plan requires a deferred foreground job")
            verifier_edit_plan = json.dumps(verifier_edit_plan, ensure_ascii=False, allow_nan=False)
        if spec_verifier_item is not None:
            if not defer_supervisor or detach_after_seconds or not isinstance(spec_verifier_item, dict):
                raise JobError("A spec verifier requires an attached, deferred foreground job")
            spec_verifier_item = json.dumps(spec_verifier_item, ensure_ascii=False, allow_nan=False)
        args = json.dumps({"windows_shell": argv} if _windows_shell else argv, ensure_ascii=False)
        with self._db(write=True) as db:
            previous = db.execute("SELECT 1 FROM local_jobs WHERE id=?", (job_id,)).fetchone()
            if previous:
                row = self._row(db, job_id)
                if (row["argv"], row["cwd"], row["label"], row["seconds"], row["foreground_turn"],
                    row["detach_after_seconds"], row["terminal"], row["swarm_review"], row["swarm_input"],
                    row["verifier_edit_plan"], row["spec_verifier_item"], row["require_attachment"], row["absolute_deadline"]) != (
                    args, requested, label, timeout_seconds, foreground_turn, detach_after_seconds, terminal,
                    swarm_review, swarm_input, verifier_edit_plan, spec_verifier_item, require_attachment, absolute_deadline,
                ):
                    raise JobError("The job ID already refers to different arguments")
                return self._admission(row)
            self._check_start_capacity(db, job_id)
            now = time.time()
            db.execute("""INSERT INTO local_jobs (
                            id,workspace,owner,argv,cwd,label,seconds,state,created,foreground_turn,
                            detach_after_seconds,terminal,swarm_review,swarm_input,verifier_edit_plan,spec_verifier_item,
                            require_attachment,absolute_deadline,startup_timeout_seconds,launch_retry_at,startup_retry_limit
                          ) VALUES (?,?,?,?,?,?,?,'queued',?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (job_id, self.workspace, self.owner, args, requested, label, timeout_seconds,
                        now, foreground_turn, detach_after_seconds, terminal, swarm_review, swarm_input,
                        verifier_edit_plan, spec_verifier_item, require_attachment, absolute_deadline,
                        startup, None if defer_supervisor else now, startup_retries))
        if not defer_supervisor:
            self._launch_supervisor(job_id, env=env, foreground_launch_at=now if foreground_turn is not None else None)
        return self._admission({"id": job_id, "owner": self.owner, "label": label, "terminal": terminal})

    def start_shell(self, command, *, pipefail=False, workspace_shell=None, **options):
        return self.start(shell_command_argv(command, pipefail=pipefail), _windows_shell=os.name == "nt",
                          workspace_shell=workspace_shell, **options)

    def _check_start_capacity(self, db, job_id):
        rows = db.execute(
            "SELECT * FROM local_jobs WHERE workspace=? AND id!=? AND state IN ('queued','running')",
            (self.workspace, job_id),
        ).fetchall()
        active = 0
        for row in rows:
            view = self._view(row, refresh=False)
            if view["state"] == "unknown":
                db.execute("UPDATE local_jobs SET state='unknown', detail=? WHERE id=?", (view["detail"], row["id"]))
            else:
                active += 1
        if active >= MAX_ACTIVE:
            raise JobError(f"This workspace already has {MAX_ACTIVE} active local jobs")

    def _launch_supervisor(self, job_id, *, env=None, foreground_launch_at=None):
        if os.name == "nt":
            # The worker passes the workspace to the command explicitly. Keep
            # the supervisor's own current directory out of the job checkout.
            startup = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=subprocess.SW_HIDE)
            isolation = {"creationflags": subprocess.DETACHED_PROCESS, "cwd": Path(sys.executable).parent,
                         "startupinfo": startup}
        else:
            isolation = {"start_new_session": True}
        # The request timestamp fences stale supervisors. Authorization commits
        # before this dispatch and must not consume the worker's startup window.
        dispatched_at = time.time() if foreground_launch_at is not None else None
        launch_scope = [str(dispatched_at), str(foreground_launch_at)] if dispatched_at is not None else []
        try:
            proc = subprocess.Popen(
                [sys.executable, "-P", "-m", "wairu.sessions.job_worker", str(self.journal.path.parent), *launch_scope, job_id],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=env, **isolation,
            )
        except OSError:
            self._settle(job_id, "queued", "failed", detail="Could not launch the local job supervisor.",
                         foreground_launch_at=foreground_launch_at)
        else:
            if foreground_launch_at is not None:
                # The worker lease still governs execution if the launcher
                # exits after spawning and before saving this acknowledgement.
                with suppress(OSError, sqlite3.Error):
                    with self._db(write=True) as db:
                        db.execute(
                            """UPDATE local_jobs SET launch_confirmed_at=?
                               WHERE id=? AND state='queued' AND launch_retry_at=?""",
                            (dispatched_at, job_id, foreground_launch_at),
                        )
            Thread(target=self._wait_supervisor, args=(proc, job_id, foreground_launch_at), daemon=True).start()

    def _wait_supervisor(self, proc, job_id, foreground_launch_at):
        exit_code = proc.wait()
        if foreground_launch_at is None:
            return
        uri = self.journal.path.absolute().as_uri() + "?mode=rw"
        unstarted = "id=? AND launch_retry_at=? AND state='queued' AND started IS NULL AND finished IS NULL"
        scope = job_id, foreground_launch_at
        with suppress(OSError, sqlite3.Error), closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
            if db.execute(f"SELECT 1 FROM local_jobs WHERE {unstarted}", scope).fetchone() is not None:
                db.execute(
                    f"UPDATE local_jobs SET launch_exit_code=? WHERE {unstarted}", (exit_code, *scope),
                )

    @staticmethod
    def _verifier_plan_digest(row, column):
        plan = row[column] if column in row.keys() else None
        return contract_digest(json.loads(plan)) if plan is not None else None

    def foreground_needs_launch(self, job_id, turn):
        with self._db() as db:
            row = self._row(db, job_id)
            if row["foreground_turn"] != turn:
                raise JobError("The foreground command does not belong to this turn")
            return self._foreground_launch_needed(row)

    def _foreground_launch_needed(self, row):
        if not self._unstarted_foreground(row):
            return False
        confirmed = row["launch_confirmed_at"] if "launch_confirmed_at" in row.keys() else None
        if confirmed is not None and self._supervisor_startup_exit(row) is None and not self._startup_expired(row):
            return False
        return not self._alive(row["id"])

    def resume_foreground(self, job_id, turn, command, *, allow_launch, env=None, pipefail=False, before_launch=None,
                          verifier_edit_plan_sha256=None, spec_verifier_item_sha256=None, automatic=False,
                          workspace_shell=None):
        """Reissue an unstarted job if needed and return its admitted pipefail setting."""
        from wairu.sessions.turn_cancellation import require_no_cancel
        from wairu.sessions.turn_pausing import require_no_pause

        authorization = self.session_journal.transaction(write=True) if allow_launch else nullcontext()
        with authorization as session_db, self._db(write=True) as db:
            row = self._row(db, job_id)
            if row["foreground_turn"] != turn:
                raise JobError("The foreground command does not belong to this turn")
            if (self._verifier_plan_digest(row, "verifier_edit_plan") != verifier_edit_plan_sha256
                    or self._verifier_plan_digest(row, "spec_verifier_item") != spec_verifier_item_sha256):
                raise JobError("The foreground verifier plan differs from its start receipt")
            admitted = json.loads(row["argv"])
            if os.name == "nt":
                shell = admitted.get("windows_shell") if isinstance(admitted, dict) else None
                matches = (isinstance(shell, list) and len(shell) == 3 and isinstance(shell[0], str)
                           and Path(shell[0]).is_absolute() and shell[1:] == ["/c", command])
            else:
                matches = any(recorded_shell_matches(admitted, shell_command_argv(command, pipefail=choice))
                              for choice in (False, True))
                shell = admitted
            if not matches:
                raise JobError("The queued job differs from the approved command")
            admitted_pipefail = os.name != "nt" and recorded_shell_matches(shell, shell_command_argv(command, pipefail=True))
            if not self._foreground_launch_needed(row):
                return admitted_pipefail
            if automatic and not self._startup_retryable(row):
                return admitted_pipefail
            if not allow_launch:
                raise JobError("Current shell policy blocks launching the queued command")
            expected = shell_command_argv(command, pipefail=pipefail)
            if workspace_shell is not None:
                expected = workspace_shell.process_argv(expected, Path(self.workspace), Path(self._checked_cwd(row["cwd"])))
            if shell != expected:
                raise JobError("Current shell policy differs from the queued command's shell")
            if automatic and row["startup_retries_used"] >= row["startup_retry_limit"]:
                raise JobError("Automatic supervisor startup retries are exhausted. Resume the turn to recover the job.")
            if automatic and row["absolute_deadline"] is not None and row["absolute_deadline"] <= time.time():
                raise JobError("The recorded turn deadline elapsed before the queued command started.")
            require_no_cancel(session_db, self.workspace, turn, "effect.started")
            require_no_pause(session_db, self.workspace, turn)
            if before_launch is not None:
                before_launch(session_db)
            launch_at = self._requeue_supervisor(db, job_id)
            if automatic:
                db.execute("UPDATE local_jobs SET startup_retries_used=startup_retries_used+1 WHERE id=?", (job_id,))
        # The lease and the saved launch time let only this launch claim the queued row.
        self._launch_supervisor(job_id, env={} if workspace_shell is not None else env, foreground_launch_at=launch_at)
        return admitted_pipefail

    def relaunch_swarm(self, job_id, batch):
        """Reissue the same scoped job only when no supervisor began execution."""
        if not self.owner:
            raise JobError("Relaunch the swarm from its submitting conversation.")
        with self._db(write=True) as db:
            row = self._row(db, job_id)
            if row["swarm_review"] is None or json.loads(row["swarm_review"])["batch"] != batch:
                raise JobError("The background job is bound to a different swarm.")
            if self._view(row, refresh=False)["state"] in ACTIVE_JOB_STATES:
                return False
            if not self._unstarted_swarm(row):
                raise JobError(
                    f"You can only relaunch an unstarted, uncancelled swarm job. Use /jobs read {job_id} stderr."
                )
            if row["state"] == "unknown" and self._alive(job_id):
                return False
            self._requeue_supervisor(db, job_id)
        self._launch_supervisor(job_id)
        return True

    def _requeue_supervisor(self, db, job_id):
        self._check_start_capacity(db, job_id)
        launch_at = time.time()
        db.execute(
            """UPDATE local_jobs SET state='queued', detail=NULL, launch_retry_at=?, launch_confirmed_at=NULL,
               launch_exit_code=NULL WHERE id=?""",
            (launch_at, job_id),
        )
        return launch_at

    @staticmethod
    def _admission(row):
        admission = {"job_id": row["id"], "owner": row["owner"], "label": row["label"]}
        if "terminal" in row.keys() and row["terminal"]:
            admission["terminal"] = "pty"
        return admission

    def admission(self, job_id, *, command_digest=None, terminal=None, swarm_review=None):
        try:
            with self._db() as db:
                row = self._row(db, job_id)
                is_terminal = "terminal" in row.keys() and bool(row["terminal"])
                if terminal is not None and terminal is not is_terminal:
                    raise JobError("The job uses a different execution mode")
                if command_digest is not None:
                    if is_terminal or command_digest != job_command_digest(
                        json.loads(row["argv"]), row["cwd"], row["label"], row["seconds"],
                    ):
                        raise JobError("The job differs from the approved command")
                if swarm_review is not None and (
                    "swarm_review" not in row.keys() or row["swarm_review"] is None
                    or json.loads(row["swarm_review"]) != swarm_review
                ):
                    raise JobError("The background job differs from the approved review")
                return self._admission(row)
        except FileNotFoundError as exc:
            raise JobNotFound("Unknown local job in this scope") from exc

    def list(self, *, include_sample=False):
        try:
            with self._db() as db:
                rows = db.execute("""SELECT * FROM local_jobs WHERE workspace=? AND (? IS NULL OR owner=?)
                                     ORDER BY created DESC, id LIMIT 50""", (self.workspace, self.owner, self.owner))
                return [self._view(row, include_sample=include_sample) for row in rows]
        except FileNotFoundError:
            return []

    def inspect(self, job_id, *, include_sample=False):
        try:
            with self._db() as db:
                return self._view(self._row(db, job_id), include_sample=include_sample)
        except FileNotFoundError as exc:
            raise JobNotFound("Unknown local job in this scope") from exc

    def begin_terminal_dispatch(self, job_id, operation, digest):
        """Reserve one supervisor dispatch. An unanswered reservation never dispatches again."""
        with self._db(write=True) as db:
            job = self._row(db, job_id)
            if not job["terminal"] or job["cancel_requested"] or job["state"] not in _ACTIVE:
                raise JobError("The job's terminal is no longer accepting input")
            inserted = db.execute("""
                INSERT INTO terminal_dispatches (operation, job, request_sha256) VALUES (?, ?, ?)
                ON CONFLICT(operation) DO NOTHING
            """, (operation, job_id, digest)).rowcount
            if inserted:
                return True
            if self._terminal_acknowledged(db, job_id, operation, digest):
                return False
            raise JobError("The original terminal dispatch is unconfirmed")

    def acknowledge_terminal_dispatch(self, job_id, operation, digest):
        with self._db(write=True) as db:
            self._row(db, job_id)
            updated = db.execute("""
                UPDATE terminal_dispatches SET acknowledged=1
                WHERE operation=? AND job=? AND request_sha256=? AND acknowledged=0
            """, (operation, job_id, digest)).rowcount
            if updated != 1:
                raise JobError("The terminal dispatch receipt does not match its reservation")

    @staticmethod
    def _terminal_acknowledged(db, job_id, operation, digest):
        return db.execute("""
            SELECT 1 FROM terminal_dispatches WHERE operation=? AND job=? AND request_sha256=? AND acknowledged=1
        """, (operation, job_id, digest)).fetchone() is not None

    def terminal_dispatch_acknowledged(self, proof):
        with self._db() as db:
            job_id = proof["job_id"]
            if (not self._row(db, job_id)["terminal"]
                    or not db.execute("SELECT 1 FROM sqlite_schema WHERE name='terminal_dispatches'").fetchone()):
                return False
            return self._terminal_acknowledged(db, job_id, proof["terminal_control"], proof["request_sha256"])

    def swarm_review(self, job_id):
        """Resolve a typed review admission in one conversation."""
        if not self.owner or not isinstance(job_id, str) or not _ID.fullmatch(job_id):
            raise JobError("Use a background swarm job ID owned by this conversation")
        try:
            with self._db() as db:
                row = self._row(db, job_id)
                if "swarm_review" in row.keys() and row["swarm_review"] is not None:
                    return json.loads(row["swarm_review"])
        except FileNotFoundError:
            pass
        raise JobError("Use a background swarm job ID owned by this conversation")

    def owns_swarm_review(self, batch, digest):
        return digest is not None and self._swarm_review_id(batch, digest) is not None

    def swarm_launch_job(self, batch):
        """Find the newest launch bound to this batch in the current conversation."""
        job_id = self._swarm_review_id(batch)
        return self.inspect(job_id) if job_id is not None else None

    def _swarm_review_id(self, batch, digest=None):
        if not self.owner:
            return None
        try:
            with self._db() as db:
                if not any(row["name"] == "swarm_review" for row in db.execute("PRAGMA table_info(local_jobs)")):
                    return None
                row = db.execute("""
                    SELECT id FROM local_jobs WHERE workspace=? AND owner=? AND swarm_review IS NOT NULL
                    AND json_extract(swarm_review,'$.batch')=?
                    AND (? IS NULL OR json_extract(swarm_review,'$.sha256')=?)
                    ORDER BY created DESC, id LIMIT 1
                """, (self.workspace, self.owner, batch, digest, digest)).fetchone()
                return row["id"] if row is not None else None
        except FileNotFoundError:
            return None

    def swarm_input(self, job_id, *, binding):
        """Load the exact assignments for a scoped supervisor admission."""
        if self.owner and isinstance(job_id, str) and _ID.fullmatch(job_id):
            try:
                with self._db() as db:
                    row = self._row(db, job_id)
                    if ("swarm_input" in row.keys() and row["swarm_input"] is not None
                            and row["state"] == "running" and not row["cancel_requested"]
                            and row["swarm_review"] is not None and json.loads(row["swarm_review"]) == binding):
                        return json.loads(row["swarm_input"])
            except FileNotFoundError:
                pass
        raise JobError("No matching inline swarm input is available for this running job")

    def inspect_many(self, job_ids):
        try:
            with self._db() as db:
                db.execute("BEGIN")
                rows = [self._row(db, job_id) for job_id in job_ids]
        except FileNotFoundError as exc:
            raise JobError("Unknown local job in this scope") from exc
        return [self._view(row) for row in rows]

    def completions(self, after=None, limit=COMPLETION_LIMIT):
        """Read committed outcomes at a conversation cursor. None starts at the current tip."""
        if self.owner is None:
            raise JobError("A completion cursor belongs to one conversation")
        if ((after is not None and (type(after) is not int or not 0 <= after <= 2**63 - 1))
                or type(limit) is not int or not 1 <= limit <= COMPLETION_LIMIT):
            raise JobError("Use a nonnegative completion cursor and a bounded page")
        rows, through = [], 0
        try:
            with self._db() as db:
                db.execute("BEGIN")
                if db.execute("SELECT 1 FROM sqlite_schema WHERE name='local_job_completions'").fetchone():
                    scope = self.workspace, self.owner
                    through = db.execute("""
                        SELECT coalesce(max(sequence),0) FROM local_job_completions WHERE workspace=? AND owner=?
                    """, scope).fetchone()[0]
                    if after is not None and after < through:
                        rows = db.execute("""
                            SELECT j.*, c.sequence FROM local_job_completions c
                            JOIN local_jobs j ON j.id=c.job
                            WHERE c.workspace=? AND c.owner=? AND c.sequence>? ORDER BY c.sequence LIMIT ?
                        """, (*scope, after, limit)).fetchall()
        except FileNotFoundError:
            pass
        if after is not None and after > through:
            raise JobCursorError(through)
        cursor = rows[-1]["sequence"] if rows else through
        return {"records": [{**self._view(row), "sequence": row["sequence"]} for row in rows],
                "next_after": cursor, "through": through, "has_more": cursor < through}

    def review_completions(self, after=None, limit=COMPLETION_LIMIT):
        from wairu.sessions.swarm_job_notices import review_completions

        if self.owner is None:
            raise JobError("A review completion cursor belongs to one conversation")
        return review_completions(self.session_journal, self, after, limit)

    def review_history(self, before=None, limit=20):
        from wairu.sessions.swarm_job_notices import review_history

        return review_history(self.session_journal, self, before, limit)

    def read(self, job_id, stream, offset, limit, *, include_sample=False):
        if not isinstance(stream, str) or stream not in STREAMS:
            raise JobError("Choose stdout or stderr")
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= PAGE_BYTES:
            raise JobError(f"Use a nonnegative byte cursor and a page up to {PAGE_BYTES} bytes")
        while True:
            row, page, data = self._read_page(job_id, stream, offset, limit)
            view = self._view(row, include_sample=include_sample)
            if view[f"{stream}_bytes"] == page["total_bytes"]:
                return {"job": view, **page}, data

    def _read_page(self, job_id, stream, offset, limit):
        fd = STREAMS[stream]
        try:
            with self._db() as db:
                db.execute("BEGIN")
                row = self._row(db, job_id)
                total = row[f"{stream}_bytes"]
                if offset > total:
                    raise JobError("The byte cursor is beyond the observed stream")
                first = db.execute("SELECT min(offset) FROM local_job_bytes WHERE job=? AND fd=?", (job_id, fd)).fetchone()[0]
                start = max(offset, first if first is not None else total)
                end = min(total, start + limit)
                chunks = db.execute("""
                    SELECT offset,data FROM local_job_bytes WHERE job=? AND fd=? AND offset<?
                      AND offset+length(data)>? ORDER BY offset
                """, (job_id, fd, end, start))
                data = b"".join(data[max(0, start - at):end - at] for at, data in chunks)
                return row, {"stream": stream, "offset": start, "next_offset": end, "total_bytes": total,
                             "gap": [offset, start] if start != offset else None}, data
        except FileNotFoundError as exc:
            raise JobError("Unknown local job in this scope") from exc

    def foreground(self, job_id, turn, *, verifier_edit_plan_sha256=None, spec_verifier_item_sha256=None):
        try:
            with self._db() as db:
                row = self._row(db, job_id)
                if "foreground_turn" not in row.keys() or row["foreground_turn"] != turn:
                    raise JobError("The foreground command does not belong to this turn")
                job = self._view(row, include_sample=True)
                for digest, plan, observations in (
                    (verifier_edit_plan_sha256, "verifier_edit_plan", "verifier_edit_inputs"),
                    (spec_verifier_item_sha256, "spec_verifier_item", "spec_verifier_observations"),
                ):
                    if digest is None:
                        continue
                    if self._verifier_plan_digest(row, plan) != digest or row[observations] is None:
                        raise JobError("The foreground verifier has no matching execution-time edit observations")
                    job[observations] = json.loads(row[observations])
                return job
        except FileNotFoundError as exc:
            raise JobNotFound("Unknown local job in this scope") from exc

    def retained_foreground_streams(self, job_id, turn, streams):
        """Read contiguous retained bytes from one settled, still-attached shell job."""
        if not self.owner:
            raise JobError("A foreground output snapshot requires the conversation owner")
        snapshots = {}
        with self._db() as db:
            db.execute("BEGIN")
            row = self._row(db, job_id)
            if row["foreground_turn"] != turn or row["detached_at"] is not None or row["finished"] is None:
                raise JobError("The local job is not a settled foreground command of this turn")
            for stream in streams:
                total = row[f"{stream}_bytes"]
                start = max(0, total - RETAIN_BYTES)
                chunks = db.execute("SELECT offset,data FROM local_job_bytes WHERE job=? AND fd=? ORDER BY offset",
                                    (job_id, STREAMS[stream]))
                cursor, data = start, bytearray()
                for offset, segment in chunks:
                    if offset != cursor or len(segment) > total - cursor:
                        raise JobError("The retained job output has an unexpected byte range")
                    data.extend(segment)
                    cursor += len(segment)
                if data and cursor == total:
                    snapshots[stream] = (start, total, data)
        return snapshots

    def observe_foreground(self, job_id, turn):
        """Read one scoped supervisor checkpoint without acquiring a job lease."""
        if not self.owner:
            raise JobError("A foreground checkpoint requires the conversation owner")

        with self._db() as db:
            row = self._row(db, job_id)
            if "foreground_turn" not in row.keys() or row["foreground_turn"] != turn:
                raise JobError("The foreground command does not belong to this turn")
        view = self._view(row, include_sample=True)
        return foreground_job_observation(view)

    def detach(self, job_id):
        self.admission(job_id)
        with self._db(write=True) as db:
            row = self._row(db, job_id)
            if not row["foreground_turn"]:
                raise JobError("This job already runs in the background")
            state = self._view(row, refresh=False)["state"]
            if state in _ACTIVE and row["detached_at"] is None:
                if row["require_attachment"] or row["spec_verifier_item"] is not None:
                    raise JobError("The required verifier must stay attached through its exit.")
                db.execute("UPDATE local_jobs SET detached_at=? WHERE id=?", (time.time(), job_id))
            return self._view(self._row(db, job_id), refresh=False)

    def stop(self, job_id, *, foreground_turn=None):
        self.admission(job_id)
        with self._db(write=True) as db:
            row = self._row(db, job_id)
            if foreground_turn is not None:
                if row["foreground_turn"] != foreground_turn:
                    raise JobError("The foreground command does not belong to this turn")
                if row["detached_at"] is not None:
                    return self._view(row, refresh=False)
            state = self._view(row, refresh=False)["state"]
            if state == "queued" or self._unstarted_foreground(row) or self._unstarted_swarm(row):
                db.execute("""UPDATE local_jobs SET state='cancelled', cancel_requested=1, finished=?,
                              detail='Stopped before launch.' WHERE id=?""", (time.time(), job_id))
            elif state == "running":
                db.execute("UPDATE local_jobs SET cancel_requested=1 WHERE id=?", (job_id,))
            return self._view(self._row(db, job_id), refresh=False)

    def foreground_start_wait(self, job_id, launch_at, *, dispatched_at=None):
        """Bound lease contention by the remaining time for this admitted launch."""
        with self._db() as db:
            row = self._row(db, job_id)
            if not self._unstarted_foreground(row) or row["launch_retry_at"] != launch_at:
                return None
            return max(0, self._startup_deadline(row, dispatched_at) - time.time())

    def begin(self, job_id, *, foreground_launch_at=None, dispatched_at=None, claim_deadline=None):
        timeout = max(0.0, claim_deadline - time.monotonic()) if claim_deadline is not None else None
        with self._db(write=True, timeout=timeout) as db:
            row = self._row(db, job_id)
            if (row["state"] != "queued"
                    or foreground_launch_at is not None and row["launch_retry_at"] != foreground_launch_at):
                return None
            now = time.time()
            if now >= self._startup_deadline(row, dispatched_at):
                if self._unstarted_foreground(row):
                    return None
                db.execute("UPDATE local_jobs SET state='failed', finished=?, detail=? WHERE id=?",
                           (now, "The local job supervisor started too late.", job_id))
                return None
            db.execute(
                """UPDATE local_jobs SET state='running', started=?,
                   launch_confirmed_at=coalesce(launch_confirmed_at, ?) WHERE id=?""",
                (now, dispatched_at, job_id),
            )
            return dict(row)

    def cancelled(self, job_id):
        with self._db() as db:
            return bool(self._row(db, job_id)["cancel_requested"])

    def detach_at_deadline(self, job_id):
        with self._db(write=True) as db:
            row = self._row(db, job_id)
            if (row["foreground_turn"] and 0 < row["detach_after_seconds"] < row["seconds"]
                    and not row["require_attachment"] and row["spec_verifier_item"] is None
                    and row["state"] == "running" and not row["cancel_requested"] and row["detached_at"] is None):
                db.execute("UPDATE local_jobs SET detached_at=?, detach_reason='foreground_deadline' WHERE id=?",
                           (time.time(), job_id))

    @contextmanager
    def output_connection(self):
        """Keep the WAL open across flushes while committing each retained page."""
        uri = self.journal.path.absolute().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            yield db

    def output(self, db, job_id, buffers):
        with db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, job_id)
            for stream, fd in STREAMS.items():
                data = buffers[fd]
                if not data:
                    continue
                offset = row[f"{stream}_bytes"]
                total = offset + len(data)
                first = max(0, total - RETAIN_BYTES)
                db.execute("DELETE FROM local_job_bytes WHERE job=? AND fd=? AND offset+length(data)<=?",
                           (job_id, fd, first))
                db.execute("""UPDATE local_job_bytes SET offset=?, data=substr(data,? - offset + 1)
                              WHERE job=? AND fd=? AND offset<?""", (first, first, job_id, fd, first))
                db.execute("INSERT INTO local_job_bytes VALUES (?,?,?,?)",
                           (job_id, fd, max(first, offset), data[max(0, first - offset):]))
                db.execute(f"UPDATE local_jobs SET {stream}_bytes=? WHERE id=?", (total, job_id))

    def publish_process_sample(self, job_id, sample):
        """Try to publish one observation without waiting for another writer."""
        uri = self.journal.path.absolute().as_uri() + "?mode=rw"
        record = json.dumps({"observed_ns": time.monotonic_ns(), "sample": sample}, separators=(",", ":"))
        with suppress(OSError, sqlite3.Error), closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=0)) as db:
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("UPDATE local_jobs SET process_sample=? WHERE id=? AND state='running'", (record, job_id))

    def _settle(self, job_id, expected, state, *, returncode=None, detail=None, resource_usage=None,
                verifier_edit_inputs=None, spec_verifier_observations=None, foreground_launch_at=None):
        with self._db(write=True) as db:
            row = self._row(db, job_id)
            if (row["state"] != expected
                    or foreground_launch_at is not None and row["launch_retry_at"] != foreground_launch_at):
                return
            encoded = json.dumps(resource_usage, separators=(",", ":")) if valid_resource_usage(resource_usage) else None
            observations = json.dumps(verifier_edit_inputs) if verifier_edit_inputs is not None else None
            spec = json.dumps(spec_verifier_observations) if spec_verifier_observations is not None else None
            db.execute("""UPDATE local_jobs SET state=?, finished=?, returncode=?, detail=?, resource_usage=?,
                          process_sample=NULL, verifier_edit_inputs=?, spec_verifier_observations=? WHERE id=?""",
                       (state, time.time(), returncode, detail, encoded, observations, spec, job_id))
            db.execute("""DELETE FROM local_job_bytes WHERE job IN (
                            SELECT id FROM local_jobs WHERE workspace=? AND state NOT IN ('queued','running')
                            ORDER BY coalesce(finished,started,created) DESC, id LIMIT -1 OFFSET 20
                          )""", (row["workspace"],))

    def finish(self, job_id, state, *, returncode=None, detail=None, resource_usage=None, verifier_edit_inputs=None,
               spec_verifier_observations=None):
        self._settle(job_id, "running", state, returncode=returncode, detail=detail, resource_usage=resource_usage,
                     verifier_edit_inputs=verifier_edit_inputs, spec_verifier_observations=spec_verifier_observations)


async def wait_for_job_output(jobs, job_id, stream, offset, limit, wait_seconds, *, include_sample=False):
    if type(wait_seconds) not in (int, float) or not 0 <= wait_seconds <= 10:
        raise JobError("Wait must be between 0 and 10 seconds")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_seconds
    while True:
        page, data = await asyncio.to_thread(jobs.read, job_id, stream, offset, limit, include_sample=include_sample)
        if data or page["gap"] or page["job"]["state"] not in ACTIVE_JOB_STATES:
            return page, data
        if (remaining := deadline - loop.time()) <= 0:
            return page, data
        await asyncio.sleep(min(0.1, remaining))


async def wait_for_jobs(jobs, job_ids, wait_seconds, *, mode="all", steering_pending: Callable[[], bool] | None = None):
    if (not isinstance(job_ids, list) or not 1 <= len(job_ids) <= MAX_ACTIVE
            or any(not isinstance(job_id, str) or not _ID.fullmatch(job_id) for job_id in job_ids)
            or len(set(job_ids)) != len(job_ids)):
        raise JobError(f"Supply one to {MAX_ACTIVE} distinct local job IDs")
    if not valid_job_wait_seconds(wait_seconds):
        raise JobError(f"Wait must be between 0 and {MAX_JOB_WAIT_SECONDS} seconds")
    if mode not in ("all", "any"):
        raise JobError("Wait for all or any named jobs")
    settled = all if mode == "all" else any
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_seconds
    while True:
        rows = await asyncio.to_thread(jobs.inspect_many, job_ids)
        if settled(row["state"] not in ACTIVE_JOB_STATES for row in rows):
            return {"jobs": rows, "timed_out": False}
        if (remaining := deadline - loop.time()) <= 0:
            return {"jobs": rows, "timed_out": True}
        if steering_pending is not None and await asyncio.to_thread(steering_pending):
            return {"jobs": rows, "timed_out": False, "interrupted": "steering"}
        await asyncio.sleep(min(0.1, remaining))


def valid_job_wait_seconds(value):
    return type(value) in (int, float) and 0 <= value <= MAX_JOB_WAIT_SECONDS
