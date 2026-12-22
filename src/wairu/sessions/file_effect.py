"""Admit an approved native edit at the locked pre-image boundary."""

import asyncio
import sqlite3
from contextlib import contextmanager

from wairu.plugins.patch_files import admit_file_stage, observe_staged_postimages
from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.journal import JournalConflict, _is_contention
from wairu.sessions.swarm_control import MEMBER_STOP, StopBeforeDispatch
from wairu.sessions.turn_cancellation import CancellationQueued, require_no_cancel
from wairu.sessions.turn_pausing import HeadlessPauseQueued, require_no_pause


class FileEffectAdmission:
    """The file worker commits the start, then the owner projects it after the worker drains."""

    def __init__(self, turn, step, call_id, proof, *, authorize=None, verify_draft=None, retain_postimages=False):
        self.turn = turn
        self.expected_tail = turn.tail
        self.key = turn.call_key(step, call_id)
        self.body = {"step": step, "call_id": call_id, "proof": proof}
        turn.check_native_file_effect(self.body)
        self.authorize = authorize
        self.verify_draft = verify_draft
        self.retain_postimages = retain_postimages
        self.sequence = None
        self.failure = None

    def _check(self, db):
        turn = self.turn
        if turn.cancellation_enabled:
            require_no_cancel(db, turn.workspace, turn.id, "effect.started")
        if turn.opened.get("headless_pause"):
            require_no_pause(db, turn.workspace, turn.id)
        if self.authorize is not None:
            self.authorize(db)

    def _retry_start(self, record):
        admitted_new = False
        refusal = None

        def admit(db):
            nonlocal admitted_new
            self._check(db)
            admitted_new = True

        with self.turn.journal.transaction(write=True) as db:
            sequence = self.turn.journal.append_in_transaction(db, **record, before_insert=admit)
            tail = db.execute("SELECT tail FROM streams WHERE id=?", (self.turn.id,)).fetchone()[0]
            if tail != sequence:
                raise JournalConflict("The file write start is outside the current turn boundary")
            if not admitted_new:
                # Project the existing receipt even if its physical write is now refused.
                try:
                    self._check(db)
                except (OSError, sqlite3.Error, ValueError, StopBeforeDispatch) as exc:
                    refusal = exc
        self.sequence = sequence
        if refusal is not None:
            raise refusal

    def _start(self):
        turn = self.turn
        if self.sequence is not None:
            raise ValueError("This edit has already entered the filesystem writer")
        record = {
            "stream": turn.id, "workspace": turn.workspace, "parent": turn.parent, "category": turn.category,
            "expected_tail": self.expected_tail, "command": f"effect.started/{self.key}", "kind": "effect.started",
            "body": self.body,
        }
        try:
            if self.verify_draft is not None:
                self.verify_draft()
            try:
                self.sequence = turn.journal.append(**record, before_insert=self._check)
            except sqlite3.OperationalError as exc:
                if not _is_contention(exc):
                    raise
                if self.verify_draft is not None:
                    self.verify_draft()
                self._retry_start(record)
        except (OSError, sqlite3.Error, ValueError, StopBeforeDispatch) as exc:
            self.failure = exc
            raise InterruptedError("File write admission failed") from exc

    @contextmanager
    def stage(self, on_start):
        loop = asyncio.get_running_loop()

        def start():
            self._start()
            loop.call_soon_threadsafe(on_start, self.sequence)

        with admit_file_stage(start), observe_staged_postimages(self._retain if self.retain_postimages else None):
            try:
                yield
            finally:
                if self.sequence is not None:
                    self.turn.adopt_file_effect(self.body, self.sequence)
        if isinstance(self.failure, StopBeforeDispatch):
            raise asyncio.CancelledError(MEMBER_STOP) from None
        if isinstance(self.failure, (CancellationQueued, HeadlessPauseQueued, UnsettledTurn)):
            raise self.failure
        if self.failure is not None:
            if _is_contention(self.failure):
                detail = "The journal stayed busy recording the approved file write"
            elif isinstance(self.failure, JournalConflict):
                detail = "The recorded turn changed before the approved file write"
            else:
                detail = "Could not record the approved file write"
            raise UnsettledTurn("file_admission_unavailable", detail) from self.failure

    def _retain(self, images):
        from wairu.sessions.swarm_repair_postimages import save_repair_postimages

        save_repair_postimages(self.turn, self.sequence, self.body, images)
